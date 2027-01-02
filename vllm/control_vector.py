# SPDX-License-Identifier: Apache-2.0
"""Tier 1 runtime control vectors (GLP v1–v6 projective & llama.cpp additive GGUF v3) for vLLM.

Provides:
- Fail-closed GGUF v3 / GLP v1–v6 parser and validator (`ControlVector`).
- Canonical `runtime_digest` matching the Hademarus / GLP v6 specification for vLLM v1
  prefix-cache isolation (`cache_salt`).
- Named preset registry (`ControlVectorRegistry`) with `<model>@<preset>`, `<model>@stock`,
  and optional default preset resolution.
- CUDA-graph-safe static-buffer runtime (`ControlVectorRuntime`) supporting multi-site
  steering (`residual_stream_post_layer`, `attn_out_pre_residual`, `ffn_out_pre_residual`),
  algebraic no-op bit-identity at `alpha == 0`, per-request isolation in continuous batches,
  GLP v5 `decode_only` / `preserve_norm`, and GLP v6 `response_knee` / `gate.<L>` / `mod.<L>`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import re
import struct
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_GGUF_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_DIRECTION_RE = re.compile(r"direction\.(\d+)(?:\.(\d+))?")
_PROBE_RE = re.compile(r"probe\.(\d+)(?:\.(\d+))?")
_GATE_RE = re.compile(r"gate\.(\d+)")
_MOD_RE = re.compile(r"mod\.(\d+)")

VALID_HOOK_POINTS = frozenset(
    {
        "residual_stream_post_layer",
        "attn_out_pre_residual",
        "ffn_out_pre_residual",
        "hc_fold_pre_engram",
    }
)
SUPPORTED_APPLY_HOOKS = frozenset(
    {
        "residual_stream_post_layer",
        "attn_out_pre_residual",
        "ffn_out_pre_residual",
    }
)
VALID_STREAM_CONVENTIONS = frozenset({"single", "mean", "per_stream", "concat"})
VALID_APPLY_SCOPES = frozenset({"all", "decode_only"})

SALT_PREFIX = "cv:v1:"
SALT_RE = re.compile(r"(?:^|\|)cv:v1:([^:|]+):([0-9a-fA-F]{16})(?::([^|]*))?(?=$|\|)")


class ControlVectorError(ValueError):
    """Raised when a control-vector container or request fails fail-closed validation."""


def _read_gguf_v3_bytes(
    data: bytes, source_label: str
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Minimal dependency-free GGUF v3 reader for float32 1-D control-vector tensors."""
    if len(data) < 24 or data[:4] != b"GGUF":
        raise ControlVectorError(f"{source_label}: invalid magic header (expected GGUF)")
    try:
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
        if ver != 3:
            raise ControlVectorError(f"{source_label}: GGUF version {ver}, expected 3")
        off = 24

        def rd_string(pos: int) -> tuple[str, int]:
            (n,) = struct.unpack_from("<Q", data, pos)
            pos += 8
            if pos + n > len(data):
                raise ControlVectorError(f"{source_label}: truncated GGUF string")
            return data[pos : pos + n].decode("utf-8"), pos + n

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key, off = rd_string(off)
            (vtype,) = struct.unpack_from("<I", data, off)
            off += 4
            if vtype == 8:
                val, off = rd_string(off)
            elif vtype == 9:
                etype, cnt = struct.unpack_from("<IQ", data, off)
                off += 12
                if etype == 8:
                    arr_s: list[str] = []
                    for _ in range(cnt):
                        s, off = rd_string(off)
                        arr_s.append(s)
                    val = arr_s
                else:
                    if etype not in _GGUF_SCALAR_FMT:
                        raise ControlVectorError(
                            f"{source_label}: unsupported GGUF array element type={etype}"
                        )
                    val = struct.unpack_from(f"<{cnt}{_GGUF_SCALAR_FMT[etype][1]}", data, off)
                    off += _GGUF_SCALAR_SIZE[etype] * cnt
            elif vtype == 7:
                (bval,) = struct.unpack_from("<B", data, off)
                off += 1
                val = bool(bval)
            else:
                if vtype not in _GGUF_SCALAR_FMT:
                    raise ControlVectorError(
                        f"{source_label}: unsupported GGUF scalar type={vtype}"
                    )
                (val,) = struct.unpack_from(_GGUF_SCALAR_FMT[vtype], data, off)
                off += _GGUF_SCALAR_SIZE[vtype]
            meta[key] = val

        infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, off = rd_string(off)
            (nd,) = struct.unpack_from("<I", data, off)
            off += 4
            dims = struct.unpack_from(f"<{nd}Q", data, off)
            off += 8 * nd
            (ttype,) = struct.unpack_from("<I", data, off)
            off += 4
            (toff,) = struct.unpack_from("<Q", data, off)
            off += 8
            infos.append((name, dims, ttype, toff))

        align = max(1, int(meta.get("general.alignment", 32)))
        base = (off + align - 1) // align * align
        tensors: dict[str, np.ndarray] = {}
        for name, dims, ttype, toff in infos:
            if ttype != 0:
                raise ControlVectorError(
                    f"{source_label}: tensor {name!r} is not F32 (type={ttype})"
                )
            numel = 1
            for d in dims:
                numel *= d
            byte_start = base + toff
            byte_end = byte_start + numel * 4
            if byte_start < 0 or byte_end > len(data):
                raise ControlVectorError(f"{source_label}: tensor {name!r} out of bounds")
            tensors[name] = np.frombuffer(
                data, dtype="<f4", count=numel, offset=byte_start
            ).copy()
        return meta, tensors
    except ControlVectorError:
        raise
    except (struct.error, UnicodeDecodeError, KeyError, IndexError, ValueError) as exc:
        raise ControlVectorError(f"{source_label}: malformed GGUF v3 payload ({exc})") from exc


def _as_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        raise ControlVectorError(f"Expected integer, got bool {val!r}")
    return int(float(str(val)))


def _parse_dir_scales(raw: Any, rank: int) -> list[float]:
    if raw is None or raw == "":
        return [1.0] * rank
    parts = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if len(parts) != rank or not all(np.isfinite(p) for p in parts):
        raise ControlVectorError(f"Invalid glp.dir_scales={raw!r} for rank={rank}")
    return parts


def _parse_layer_map(raw: Any, key_name: str) -> dict[int, float]:
    if raw is None or raw == "":
        return {}
    out: dict[int, float] = {}
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        if ":" not in s:
            raise ControlVectorError(f"Malformed {key_name} entry {s!r}")
        k_s, v_s = s.split(":", 1)
        val = float(v_s.strip())
        if not np.isfinite(val):
            raise ControlVectorError(f"Non-finite {key_name} value {s!r}")
        out[int(k_s.strip())] = val
    return out


def _parse_layer_biases(raw: Any, rank: int) -> dict[int, np.ndarray]:
    if raw is None or raw == "":
        return {}
    grouped: dict[int, dict[int, float]] = {}
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        if ":" not in s:
            raise ControlVectorError(f"Malformed glp.layer_biases entry {s!r}")
        k_s, v_s = s.split(":", 1)
        k_s = k_s.strip()
        if "." in k_s:
            l_part, j_part = k_s.split(".", 1)
            layer_idx, dir_idx = int(l_part.strip()), int(j_part.strip())
        else:
            layer_idx, dir_idx = int(k_s), 0
        if dir_idx < 0 or dir_idx >= rank:
            raise ControlVectorError(
                f"glp.layer_biases index {dir_idx} out of range for rank={rank}"
            )
        val = float(v_s.strip())
        if not np.isfinite(val):
            raise ControlVectorError(f"Non-finite glp.layer_biases value {s!r}")
        grouped.setdefault(layer_idx, {})[dir_idx] = val
    out: dict[int, np.ndarray] = {}
    for layer_idx, dmap in sorted(grouped.items()):
        if sorted(dmap) != list(range(rank)):
            raise ControlVectorError(
                f"glp.layer_biases layer {layer_idx} missing indices "
                f"(got {sorted(dmap)}, expected 0..{rank - 1})"
            )
        out[layer_idx] = np.asarray([dmap[j] for j in range(rank)], dtype=np.float64)
    return out


class ControlVector:
    """Validated runtime control vector supporting GLP v1–v6 and llama.cpp additive GGUF."""

    def __init__(
        self,
        *,
        name: str,
        layout: str,
        mode: str,
        spec_version: int,
        rank: int,
        hook_point: str,
        alpha_default: float,
        layers: dict[int, np.ndarray],
        layer_alphas: dict[int, np.ndarray],
        hidden_size: int,
        content_sha256: str,
        stream_mode: str = "mean",
        projection_clamp: str = "none",
        projection_tau: float = 0.0,
        layer_taus: dict[int, float] | None = None,
        apply_scope: str = "all",
        preserve_norm: bool = False,
        probes: dict[int, np.ndarray] | None = None,
        layer_biases: dict[int, np.ndarray] | None = None,
        response_knee: float = 0.0,
        layer_knees: dict[int, float] | None = None,
        gate_layer: int | None = None,
        gate_vec: np.ndarray | None = None,
        gate_bias: float = 0.0,
        gate_beta: float = 4.0,
        gate_floor: float = 0.05,
        gate_ceil: float = 0.95,
        mod_vecs: dict[int, np.ndarray] | None = None,
        mod_biases: dict[int, float] | None = None,
        mod_beta: float = 1.0,
        provenance_warnings: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.layout = layout
        self.mode = mode
        self.spec_version = spec_version
        self.rank = rank
        self.hook_point = hook_point
        self.alpha_default = float(alpha_default)
        self.layers = layers
        self.layer_alphas = layer_alphas
        self.probes = probes
        self.layer_biases = layer_biases or {}
        self.hidden_size = hidden_size
        self.content_sha256 = content_sha256
        self.stream_mode = stream_mode
        self.projection_clamp = projection_clamp
        self.projection_tau = float(projection_tau)
        self.layer_taus = layer_taus or {}
        self.apply_scope = apply_scope
        self.preserve_norm = bool(preserve_norm)
        self.response_knee = float(response_knee)
        self.layer_knees = layer_knees or {}
        self.gate_layer = gate_layer
        self.gate_vec = gate_vec
        self.gate_bias = float(gate_bias)
        self.gate_beta = float(gate_beta)
        self.gate_floor = float(gate_floor)
        self.gate_ceil = float(gate_ceil)
        self.mod_vecs = mod_vecs or {}
        self.mod_biases = mod_biases or {}
        self.mod_beta = float(mod_beta)
        self.provenance_warnings = list(provenance_warnings or [])
        self.metadata = metadata or {}
        self.runtime_digest = self._compute_runtime_digest()
        self._device_cache: dict[tuple[int, Any], Any] = {}
        self._gate_device_cache: dict[Any, Any] = {}

    @property
    def sorted_layers(self) -> list[int]:
        return sorted(self.layers)

    @property
    def has_gate(self) -> bool:
        return self.gate_layer is not None and self.gate_vec is not None

    def _compute_runtime_digest(self) -> str:
        """Canonical SHA-256 of the full runtime operator (matches Hademarus spec)."""
        h = hashlib.sha256()
        h.update(b"cvec-runtime-v1\0")
        h.update(self.content_sha256.encode("utf-8"))
        h.update(b"\0")
        payload: dict[str, Any] = {
            "layout": self.layout,
            "mode": self.mode,
            "hook_point": self.hook_point,
            "stream_mode": self.stream_mode,
            "rank": self.rank,
            "hidden_size": self.hidden_size,
            "alpha_default": round(float(self.alpha_default), 8),
            "projection_clamp": self.projection_clamp,
            "projection_tau": round(float(self.projection_tau), 8),
            "apply_scope": self.apply_scope,
            "preserve_norm": bool(self.preserve_norm),
            "layers": self.sorted_layers,
            "layer_alphas": {
                str(L): [round(float(a), 8) for a in self.layer_alphas[L].tolist()]
                for L in self.sorted_layers
            },
            "layer_taus": {
                str(L): round(float(t), 8) for L, t in sorted(self.layer_taus.items())
            },
        }
        if self.probes is not None:
            ph = hashlib.sha256()
            for L in self.sorted_layers:
                ph.update(np.ascontiguousarray(self.probes[L], dtype="<f4").tobytes())
            payload["probes_sha256"] = ph.hexdigest()
        if self.layer_biases:
            payload["layer_biases"] = {
                str(L): [round(float(b), 8) for b in self.layer_biases[L].tolist()]
                for L in sorted(self.layer_biases)
            }
        if self.response_knee > 0.0:
            payload["response_knee"] = round(float(np.float32(self.response_knee)), 6)
        if self.layer_knees:
            payload["layer_knees"] = {
                str(L): round(float(np.float32(k)), 6)
                for L, k in sorted(self.layer_knees.items())
            }
        if self.gate_layer is not None and self.gate_vec is not None:
            gh = hashlib.sha256(
                np.ascontiguousarray(self.gate_vec, dtype="<f4").tobytes()
            ).hexdigest()
            payload["gate"] = {
                "layer": int(self.gate_layer),
                "vec_sha256": gh,
                "bias": round(float(np.float32(self.gate_bias)), 6),
                "beta": round(float(np.float32(self.gate_beta)), 6),
                "floor": round(float(np.float32(self.gate_floor)), 6),
                "ceil": round(float(np.float32(self.gate_ceil)), 6),
            }
        if self.mod_vecs:
            mh = hashlib.sha256()
            for L in sorted(self.mod_vecs):
                mh.update(str(L).encode("utf-8"))
                mh.update(b":")
                mh.update(np.ascontiguousarray(self.mod_vecs[L], dtype="<f4").tobytes())
            payload["mod_vecs_sha256"] = mh.hexdigest()
            payload["mod_beta"] = round(float(np.float32(self.mod_beta)), 6)
        if self.mod_biases:
            payload["mod_biases"] = {
                str(L): round(float(np.float32(b)), 6)
                for L, b in sorted(self.mod_biases.items())
            }
        h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()

    def to_info_dict(self, model_id: str | None = None) -> dict[str, Any]:
        info: dict[str, Any] = {
            "name": self.name,
            "layout": self.layout,
            "mode": self.mode,
            "spec_version": self.spec_version,
            "rank": self.rank,
            "hook_point": self.hook_point,
            "alpha_default": self.alpha_default,
            "layers": self.sorted_layers,
            "content_sha256": self.content_sha256,
            "runtime_digest": self.runtime_digest,
            "provenance_warnings": list(self.provenance_warnings),
        }
        if model_id:
            info["model_alias"] = f"{model_id}@{self.name}"
        return info

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        name: str | None = None,
        expected_hidden_size: int | None = None,
        expected_num_streams: int = 1,
        num_layers: int | None = None,
        quant_sha256: str | None = None,
        kv_cache_quant: str | None = None,
    ) -> ControlVector:
        p = Path(path)
        return cls.from_bytes(
            p.read_bytes(),
            name=name or p.stem,
            source_label=str(p),
            expected_hidden_size=expected_hidden_size,
            expected_num_streams=expected_num_streams,
            num_layers=num_layers,
            quant_sha256=quant_sha256,
            kv_cache_quant=kv_cache_quant,
        )

    @classmethod
    def from_bytes(
        cls,
        raw_bytes: bytes,
        *,
        name: str = "control_vector",
        source_label: str = "<bytes>",
        expected_hidden_size: int | None = None,
        expected_num_streams: int = 1,
        num_layers: int | None = None,
        quant_sha256: str | None = None,
        kv_cache_quant: str | None = None,
    ) -> ControlVector:
        meta, tensors = _read_gguf_v3_bytes(raw_bytes, source_label)
        has_glp = any(k.startswith("glp.") for k in meta)
        layout = "glp" if has_glp else "llama_cpp"
        warnings_list: list[str] = []

        if has_glp:
            raw_mode = meta.get("glp.mode")
            if raw_mode in ("project", "add"):
                mode = str(raw_mode)
            else:
                raise ControlVectorError(
                    f"{source_label}: missing or unrecognized glp.mode={raw_mode!r}"
                )
            spec_ver = _as_int(meta.get("glp.spec_version"), 1)
            if spec_ver not in (1, 2, 3, 4, 5, 6):
                raise ControlVectorError(
                    f"{source_label}: unsupported glp.spec_version={spec_ver!r}"
                )
            hook_point = str(meta.get("glp.hook_point") or "residual_stream_post_layer")
            if hook_point not in VALID_HOOK_POINTS:
                raise ControlVectorError(f"{source_label}: unknown glp.hook_point={hook_point!r}")
            if mode == "project" and hook_point not in SUPPORTED_APPLY_HOOKS:
                raise ControlVectorError(
                    f"{source_label}: glp.hook_point={hook_point!r} is not supported by this runtime"
                )
            rank = _as_int(meta.get("glp.rank"), 1)
            if rank < 1:
                raise ControlVectorError(f"{source_label}: invalid glp.rank={rank}")
            if spec_ver == 1 and (
                rank > 1 or "glp.dir_scales" in meta or "glp.layer_scales" in meta
            ):
                raise ControlVectorError(
                    f"{source_label}: rank > 1 / alpha-scaling keys require glp.spec_version >= 2"
                )
            alpha_default = float(meta.get("glp.alpha_default", 1.0))
            if not math.isfinite(alpha_default):
                raise ControlVectorError(f"{source_label}: non-finite glp.alpha_default")
            dir_scales = _parse_dir_scales(meta.get("glp.dir_scales"), rank)
            layer_scales = _parse_layer_map(meta.get("glp.layer_scales"), "glp.layer_scales")
        else:
            mode = "add"
            spec_ver = 1
            hook_point = "residual_stream_post_layer"
            rank = 1
            alpha_default = 1.0
            dir_scales = [1.0]
            layer_scales = {}

        grouped: dict[int, dict[int, np.ndarray]] = {}
        grouped_probes: dict[int, dict[int, np.ndarray]] = {}
        grouped_gates: dict[int, np.ndarray] = {}
        grouped_mods: dict[int, np.ndarray] = {}
        widths: set[int] = set()
        raw_ordered: list[tuple[tuple[int, int], bytes]] = []

        for tname, arr in tensors.items():
            gm = _GATE_RE.fullmatch(tname)
            if gm is not None:
                if spec_ver < 6:
                    raise ControlVectorError(
                        f"{source_label}: {tname!r} requires glp.spec_version >= 6"
                    )
                g_layer = int(gm.group(1))
                if num_layers is not None and g_layer >= num_layers:
                    raise ControlVectorError(
                        f"{source_label}: {tname} exceeds model num_layers={num_layers}"
                    )
                g_vec = np.asarray(arr, dtype=np.float32).reshape(-1)
                if not np.isfinite(g_vec).all() or not np.any(g_vec):
                    raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
                grouped_gates[g_layer] = np.ascontiguousarray(g_vec, dtype="<f4")
                continue
            if tname.startswith("gate."):
                raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")

            mm = _MOD_RE.fullmatch(tname)
            if mm is not None:
                if spec_ver < 6:
                    raise ControlVectorError(
                        f"{source_label}: {tname!r} requires glp.spec_version >= 6"
                    )
                if mode != "project":
                    raise ControlVectorError(
                        f"{source_label}: {tname!r} requires glp.mode='project'"
                    )
                m_layer = int(mm.group(1))
                m_vec = np.asarray(arr, dtype=np.float32).reshape(-1)
                if not np.isfinite(m_vec).all() or not np.any(m_vec):
                    raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
                grouped_mods[m_layer] = np.ascontiguousarray(m_vec, dtype="<f4")
                continue
            if tname.startswith("mod."):
                raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")

            pm = _PROBE_RE.fullmatch(tname)
            if pm is not None:
                if spec_ver < 4:
                    raise ControlVectorError(
                        f"{source_label}: {tname!r} requires glp.spec_version >= 4"
                    )
                if mode != "project":
                    raise ControlVectorError(
                        f"{source_label}: {tname!r} requires glp.mode='project'"
                    )
                p_layer = int(pm.group(1))
                p_dir = int(pm.group(2)) if pm.group(2) is not None else 0
                p_vec = np.asarray(arr, dtype=np.float32).reshape(-1)
                if not np.isfinite(p_vec).all() or not np.any(p_vec):
                    raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
                grouped_probes.setdefault(p_layer, {})[p_dir] = p_vec
                continue
            if tname.startswith("probe."):
                raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")

            m = _DIRECTION_RE.fullmatch(tname)
            if m is None:
                if tname.startswith("direction."):
                    raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")
                continue
            layer_idx = int(m.group(1))
            dir_idx = int(m.group(2)) if m.group(2) is not None else 0
            if layer_idx < 1:
                raise ControlVectorError(
                    f"{source_label}: direction.0 is invalid; layer 0 cannot be steered."
                )
            if num_layers is not None and layer_idx >= num_layers:
                raise ControlVectorError(
                    f"{source_label}: direction.{layer_idx} exceeds model num_layers={num_layers}"
                )
            vec = np.asarray(arr, dtype=np.float32).reshape(-1)
            if not np.isfinite(vec).all() or not np.any(vec):
                raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
            widths.add(int(vec.size))
            grouped.setdefault(layer_idx, {})[dir_idx] = vec
            raw_ordered.append(
                ((layer_idx, dir_idx), np.ascontiguousarray(vec, dtype="<f4").tobytes())
            )

        if not grouped:
            raise ControlVectorError(f"{source_label}: no direction.<N> tensors found")
        if len(widths) != 1:
            raise ControlVectorError(f"{source_label}: non-uniform tensor widths {sorted(widths)}")
        hidden_size = next(iter(widths))
        if expected_hidden_size is not None:
            valid_widths = {expected_hidden_size}
            if expected_num_streams > 1:
                valid_widths.add(expected_hidden_size * expected_num_streams)
            if hidden_size not in valid_widths:
                raise ControlVectorError(
                    f"{source_label}: hidden_size={hidden_size} not in expected "
                    f"{sorted(valid_widths)}"
                )

        for layer_idx, dmap in sorted(grouped.items()):
            js = sorted(dmap)
            if js != list(range(len(js))) or len(js) != rank:
                raise ControlVectorError(
                    f"{source_label}: layer {layer_idx} direction indices {js} != 0..{rank - 1}"
                )

        declared_ids = meta.get("glp.layer_ids_zero_based")
        if declared_ids:
            want = [int(x.strip()) for x in str(declared_ids).split(",") if x.strip()]
            if want != sorted(grouped):
                raise ControlVectorError(
                    f"{source_label}: glp.layer_ids_zero_based does not match tensor layers"
                )

        h = hashlib.sha256()
        for _, raw in sorted(raw_ordered, key=lambda item: item[0]):
            h.update(raw)
        if grouped_probes:
            for l_idx in sorted(grouped_probes):
                for j_idx in sorted(grouped_probes[l_idx]):
                    h.update(
                        np.ascontiguousarray(grouped_probes[l_idx][j_idx], dtype="<f4").tobytes()
                    )
        if len(grouped_gates) == 1:
            _, g_arr_h = next(iter(grouped_gates.items()))
            h.update(np.ascontiguousarray(g_arr_h, dtype="<f4").tobytes())
        if grouped_mods:
            for l_idx in sorted(grouped_mods):
                h.update(np.ascontiguousarray(grouped_mods[l_idx], dtype="<f4").tobytes())
        computed_sha = h.hexdigest()
        declared_sha = meta.get("glp.content_sha256")
        if declared_sha is not None and str(declared_sha) != computed_sha:
            raise ControlVectorError(
                f"{source_label}: glp.content_sha256 mismatch "
                f"(declared {str(declared_sha)[:16]} != computed {computed_sha[:16]})"
            )

        layers_out: dict[int, np.ndarray] = {}
        layer_alphas: dict[int, np.ndarray] = {}
        for layer_idx, dmap in sorted(grouped.items()):
            rows = [dmap[j].astype(np.float64) for j in range(rank)]
            if mode == "project":
                if rank > 1:
                    if meta.get("glp.orthonormal") is not True:
                        raise ControlVectorError(
                            f"{source_label}: glp.rank={rank} requires glp.orthonormal=true"
                        )
                    for a, b in itertools.combinations(range(rank), 2):
                        na = float(np.linalg.norm(rows[a]))
                        nb = float(np.linalg.norm(rows[b]))
                        cos = abs(float(np.dot(rows[a], rows[b])) / max(na * nb, 1e-12))
                        if cos > 1e-3:
                            raise ControlVectorError(
                                f"{source_label}: layer {layer_idx} not orthonormal (|cos|={cos:.2e})"
                            )
                unit_rows = [
                    (r / max(float(np.linalg.norm(r)), 1e-12)).astype(np.float32) for r in rows
                ]
                layers_out[layer_idx] = np.ascontiguousarray(
                    np.stack(unit_rows, axis=0), dtype=np.float32
                )
            else:
                layers_out[layer_idx] = np.ascontiguousarray(
                    np.stack([r.astype(np.float32) for r in rows], axis=0), dtype=np.float32
                )
            l_scale = layer_scales.get(layer_idx, 1.0)
            layer_alphas[layer_idx] = np.asarray(
                [alpha_default * dir_scales[j] * l_scale for j in range(rank)], dtype=np.float64
            )

        if "glp.stream_convention" in meta:
            if spec_ver < 4:
                raise ControlVectorError(
                    f"{source_label}: glp.stream_convention requires glp.spec_version >= 4"
                )
            stream_mode = str(meta["glp.stream_convention"]).strip().lower()
            if stream_mode not in VALID_STREAM_CONVENTIONS:
                raise ControlVectorError(
                    f"{source_label}: unsupported glp.stream_convention={stream_mode!r}"
                )
        else:
            raw_sc = str(
                meta.get("controlvector.env.stream_convention")
                or meta.get("cvec.env.stream_convention")
                or ("single" if expected_num_streams == 1 else "mean")
            ).strip().lower()
            if (
                expected_hidden_size is not None
                and expected_num_streams > 1
                and hidden_size == expected_hidden_size * expected_num_streams
            ):
                stream_mode = "concat"
            else:
                stream_mode = raw_sc if raw_sc in VALID_STREAM_CONVENTIONS else "mean"

        has_native_clamp = "glp.clamp" in meta
        if has_native_clamp and spec_ver < 4:
            raise ControlVectorError(f"{source_label}: glp.clamp requires glp.spec_version >= 4")
        raw_clamp_val = (
            meta.get("glp.clamp")
            if has_native_clamp
            else meta.get("controlvector.projection_clamp")
        )
        clamp_str = "none" if raw_clamp_val is None else str(raw_clamp_val).strip().lower()
        if clamp_str not in ("none", "relu"):
            raise ControlVectorError(f"{source_label}: unsupported glp.clamp={raw_clamp_val!r}")
        if clamp_str != "none" and mode != "project":
            raise ControlVectorError(f"{source_label}: glp.clamp requires glp.mode='project'")

        raw_tau = (
            meta.get("glp.clamp_tau")
            if "glp.clamp_tau" in meta
            else meta.get("controlvector.projection_tau", 0.0)
        )
        projection_tau = float(raw_tau)
        if not math.isfinite(projection_tau) or projection_tau < 0.0:
            raise ControlVectorError(f"{source_label}: invalid glp.clamp_tau={raw_tau!r}")
        raw_ltaus = (
            meta.get("glp.layer_taus")
            if "glp.layer_taus" in meta
            else meta.get("controlvector.layer_taus")
        )
        layer_taus = _parse_layer_map(raw_ltaus, "glp.layer_taus")
        for l_idx, t_val in layer_taus.items():
            if l_idx not in layers_out or t_val < 0.0:
                raise ControlVectorError(f"{source_label}: invalid glp.layer_taus[{l_idx}]={t_val}")

        probes_out: dict[int, np.ndarray] | None = None
        if grouped_probes:
            if sorted(grouped_probes) != sorted(grouped):
                raise ControlVectorError(
                    f"{source_label}: probe.* layers {sorted(grouped_probes)} != direction.* layers"
                )
            probes_out = {}
            ph = hashlib.sha256()
            eye_k = np.eye(rank, dtype=np.float64)
            for layer_idx, pmap in sorted(grouped_probes.items()):
                if sorted(pmap) != list(range(rank)):
                    raise ControlVectorError(
                        f"{source_label}: probe.{layer_idx} indices != 0..{rank - 1}"
                    )
                p_rows = [pmap[j] for j in range(rank)]
                if any(int(r.size) != hidden_size for r in p_rows):
                    raise ControlVectorError(f"{source_label}: probe.{layer_idx} width mismatch")
                pmat = np.ascontiguousarray(np.stack(p_rows, axis=0), dtype=np.float32)
                for j in range(rank):
                    ph.update(np.ascontiguousarray(pmat[j], dtype="<f4").tobytes())
                vmat = layers_out[layer_idx].astype(np.float64)
                wmat = pmat.astype(np.float64)
                biorth = float(np.max(np.abs(wmat @ vmat.T - eye_k)))
                if not math.isfinite(biorth) or biorth > 1e-3:
                    raise ControlVectorError(
                        f"{source_label}: layer {layer_idx} oblique probe fails biorthogonality "
                        f"(max |W V^T - I|={biorth:.2e} > 1e-3)"
                    )
                max_wn = float(np.max(np.linalg.norm(wmat, axis=1)))
                if max_wn > 4.0:
                    warnings_list.append(
                        f"Layer {layer_idx} oblique probe norm {max_wn:.2f} > 4.0"
                    )
                probes_out[layer_idx] = pmat
            declared_psha = meta.get("glp.probe_sha256")
            if declared_psha is not None and str(declared_psha) != ph.hexdigest():
                raise ControlVectorError(f"{source_label}: glp.probe_sha256 mismatch")
        elif "glp.probe_sha256" in meta:
            raise ControlVectorError(
                f"{source_label}: glp.probe_sha256 present without probe.* tensors"
            )

        layer_biases: dict[int, np.ndarray] = {}
        if "glp.layer_biases" in meta:
            if spec_ver < 4 or mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.layer_biases requires spec_version >= 4 and mode='project'"
                )
            layer_biases = _parse_layer_biases(meta["glp.layer_biases"], rank)
            for l_idx in layer_biases:
                if l_idx not in layers_out:
                    raise ControlVectorError(
                        f"{source_label}: glp.layer_biases layer {l_idx} not in tensor layers"
                    )

        apply_scope = "all"
        if "glp.apply_scope" in meta:
            if spec_ver < 5 or not isinstance(meta["glp.apply_scope"], str):
                raise ControlVectorError(f"{source_label}: invalid glp.apply_scope")
            apply_scope = meta["glp.apply_scope"].strip().lower()
            if apply_scope not in VALID_APPLY_SCOPES:
                raise ControlVectorError(
                    f"{source_label}: unsupported glp.apply_scope={apply_scope!r}"
                )

        preserve_norm = False
        if "glp.preserve_norm" in meta:
            if spec_ver < 5 or not isinstance(meta["glp.preserve_norm"], bool):
                raise ControlVectorError(f"{source_label}: invalid glp.preserve_norm")
            preserve_norm = meta["glp.preserve_norm"]
        if preserve_norm and mode != "project":
            raise ControlVectorError(
                f"{source_label}: glp.preserve_norm=true requires glp.mode='project'"
            )

        response_knee = 0.0
        if "glp.response_knee" in meta:
            if spec_ver < 6 or mode != "project" or isinstance(meta["glp.response_knee"], bool):
                raise ControlVectorError(f"{source_label}: invalid glp.response_knee")
            response_knee = float(meta["glp.response_knee"])
            if not math.isfinite(response_knee) or response_knee < 0.0:
                raise ControlVectorError(f"{source_label}: glp.response_knee must be >= 0")
            if response_knee > 0.0 and clamp_str != "relu":
                raise ControlVectorError(
                    f"{source_label}: glp.response_knee > 0 requires glp.clamp='relu'"
                )

        layer_knees: dict[int, float] = {}
        if "glp.layer_knees" in meta:
            if spec_ver < 6 or mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.layer_knees requires spec_version >= 6 and mode='project'"
                )
            layer_knees = _parse_layer_map(meta["glp.layer_knees"], "glp.layer_knees")
            for l_idx, kv in layer_knees.items():
                if l_idx not in layers_out or kv < 0.0:
                    raise ControlVectorError(f"{source_label}: invalid glp.layer_knees[{l_idx}]")
            if any(kv > 0.0 for kv in layer_knees.values()) and clamp_str != "relu":
                raise ControlVectorError(
                    f"{source_label}: glp.layer_knees > 0 require glp.clamp='relu'"
                )

        gate_layer: int | None = None
        gate_vec: np.ndarray | None = None
        gate_bias = 0.0
        gate_beta = 4.0
        gate_floor = 0.05
        gate_ceil = 0.95
        has_gate_param = "glp.gate_layer" in meta
        if len(grouped_gates) > 1:
            raise ControlVectorError(f"{source_label}: at most one gate.<L> tensor is allowed")
        for gkey in ("glp.gate_bias", "glp.gate_beta", "glp.gate_floor", "glp.gate_ceil"):
            if gkey in meta:
                has_gate_param = True
                if spec_ver < 6 or isinstance(meta[gkey], bool):
                    raise ControlVectorError(f"{source_label}: invalid {gkey}")
                val_f = float(meta[gkey])
                if not math.isfinite(val_f):
                    raise ControlVectorError(f"{source_label}: non-finite {gkey}")
                if gkey == "glp.gate_bias":
                    gate_bias = val_f
                elif gkey == "glp.gate_beta":
                    if val_f < 0.0:
                        raise ControlVectorError(f"{source_label}: glp.gate_beta must be >= 0")
                    gate_beta = val_f
                elif gkey == "glp.gate_floor":
                    if not (0.0 <= val_f <= 1.0):
                        raise ControlVectorError(f"{source_label}: glp.gate_floor out of [0, 1]")
                    gate_floor = val_f
                elif gkey == "glp.gate_ceil":
                    if not (0.0 <= val_f <= 1.0):
                        raise ControlVectorError(f"{source_label}: glp.gate_ceil out of [0, 1]")
                    gate_ceil = val_f
        if gate_ceil < gate_floor:
            raise ControlVectorError(f"{source_label}: glp.gate_ceil < glp.gate_floor")
        if grouped_gates:
            gate_layer, gate_vec = next(iter(grouped_gates.items()))
            if apply_scope != "decode_only":
                raise ControlVectorError(
                    f"{source_label}: gated files require glp.apply_scope='decode_only'"
                )
            if layers_out and gate_layer > min(layers_out):
                raise ControlVectorError(
                    f"{source_label}: gate.{gate_layer} must be <= first steered layer "
                    f"({min(layers_out)})"
                )
            if int(gate_vec.size) != hidden_size:
                raise ControlVectorError(
                    f"{source_label}: gate.{gate_layer} width {gate_vec.size} != {hidden_size}"
                )
            if "glp.gate_layer" in meta and _as_int(meta["glp.gate_layer"], -1) != gate_layer:
                raise ControlVectorError(
                    f"{source_label}: glp.gate_layer != gate.{gate_layer} tensor"
                )
        elif has_gate_param:
            raise ControlVectorError(f"{source_label}: gate parameters present without gate.<L>")

        mod_beta = 1.0
        if "glp.mod_beta" in meta:
            if spec_ver < 6 or mode != "project" or isinstance(meta["glp.mod_beta"], bool):
                raise ControlVectorError(f"{source_label}: invalid glp.mod_beta")
            if not grouped_mods:
                raise ControlVectorError(f"{source_label}: glp.mod_beta present without mod.<L>")
            mod_beta = float(meta["glp.mod_beta"])
            if not math.isfinite(mod_beta) or mod_beta < 0.0:
                raise ControlVectorError(f"{source_label}: glp.mod_beta must be finite and >= 0")
        mod_biases: dict[int, float] = {}
        if "glp.mod_biases" in meta:
            if spec_ver < 6 or mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.mod_biases requires spec_version >= 6 and mode='project'"
                )
            mod_biases = _parse_layer_map(meta["glp.mod_biases"], "glp.mod_biases")
            for l_idx in mod_biases:
                if l_idx not in grouped_mods:
                    raise ControlVectorError(
                        f"{source_label}: glp.mod_biases layer {l_idx} has no matching mod.{l_idx}"
                    )
        for m_idx, m_vec in grouped_mods.items():
            if m_idx not in layers_out:
                raise ControlVectorError(
                    f"{source_label}: mod.{m_idx} layer not in direction.* layers"
                )
            if int(m_vec.size) != hidden_size:
                raise ControlVectorError(
                    f"{source_label}: mod.{m_idx} width {m_vec.size} != {hidden_size}"
                )

        env_q = meta.get("controlvector.env.quant_sha256")
        if quant_sha256 and env_q and str(env_q) != quant_sha256:
            warnings_list.append(
                f"quant_sha256 mismatch (vector={str(env_q)[:12]}, server={quant_sha256[:12]})"
            )
        env_kv = meta.get("controlvector.env.kv_cache_quant")
        if kv_cache_quant and env_kv and str(env_kv) != kv_cache_quant:
            warnings_list.append(
                f"kv_cache_quant mismatch (vector={env_kv!r}, server={kv_cache_quant!r})"
            )

        return cls(
            name=name,
            layout=layout,
            mode=mode,
            spec_version=spec_ver,
            rank=rank,
            hook_point=hook_point,
            alpha_default=alpha_default,
            layers=layers_out,
            layer_alphas=layer_alphas,
            hidden_size=hidden_size,
            content_sha256=computed_sha,
            stream_mode=stream_mode,
            projection_clamp=clamp_str,
            projection_tau=projection_tau,
            layer_taus=layer_taus,
            apply_scope=apply_scope,
            preserve_norm=preserve_norm,
            probes=probes_out,
            layer_biases=layer_biases,
            response_knee=response_knee,
            layer_knees=layer_knees,
            gate_layer=gate_layer,
            gate_vec=gate_vec,
            gate_bias=gate_bias,
            gate_beta=gate_beta,
            gate_floor=gate_floor,
            gate_ceil=gate_ceil,
            mod_vecs=grouped_mods,
            mod_biases=mod_biases,
            mod_beta=mod_beta,
            provenance_warnings=warnings_list,
            metadata=meta,
        )

    def _get_layer_tensors(self, layer_idx: int, device: Any) -> tuple[Any, Any, Any, Any, Any]:
        key = (layer_idx, device)
        cached = self._device_cache.get(key)
        if cached is not None:
            return cached
        v_t = torch.from_numpy(self.layers[layer_idx]).to(device=device, dtype=torch.float32)
        w_np = self.probes[layer_idx] if self.probes is not None else self.layers[layer_idx]
        w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        a_t = torch.from_numpy(self.layer_alphas[layer_idx]).to(device=device, dtype=torch.float32)
        b_t = (
            torch.from_numpy(self.layer_biases[layer_idx]).to(device=device, dtype=torch.float32)
            if layer_idx in self.layer_biases
            else None
        )
        m_t = (
            torch.from_numpy(self.mod_vecs[layer_idx]).to(device=device, dtype=torch.float32)
            if layer_idx in self.mod_vecs
            else None
        )
        tup = (v_t, w_t, a_t, b_t, m_t)
        self._device_cache[key] = tup
        return tup

    def eval_gate_tensor(self, h: Any) -> Any:
        assert self.gate_vec is not None
        g_t = self._gate_device_cache.get(h.device)
        if g_t is None:
            g_t = torch.from_numpy(self.gate_vec).to(device=h.device, dtype=torch.float32)
            self._gate_device_cache[h.device] = g_t
        hf = h.to(torch.float32)
        z = torch.matmul(hf, g_t) - self.gate_bias
        if self.gate_beta == 0.0:
            raw = torch.where(z > 0.0, torch.ones_like(z), torch.zeros_like(z))
        else:
            raw = torch.sigmoid(self.gate_beta * z)
        out = torch.where(raw < self.gate_floor, torch.zeros_like(raw), raw)
        out = torch.where(out > self.gate_ceil, torch.ones_like(out), out)
        return out

    def apply_layer_tensor(
        self,
        x: Any,
        residual: Any,
        layer_idx: int,
        *,
        row_scale: Any,
    ) -> Any:
        """Apply GLP v1–v6 operator in FP32 with algebraic no-op bit-identity at `row_scale == 0`."""
        if layer_idx not in self.layers:
            return x
        orig_dtype = x.dtype
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        r_flat = residual.reshape(-1, orig_shape[-1]) if residual is not None else None
        n_rows = x_flat.shape[0]
        scale = row_scale[:n_rows].to(dtype=torch.float32)

        xf = x_flat.to(torch.float32)
        h = xf if r_flat is None else (xf + r_flat.to(torch.float32))
        v_t, w_t, a_t, b_t, m_t = self._get_layer_tensors(layer_idx, x.device)

        if self.mode == "add":
            delta = torch.matmul(a_t, v_t)
            out_f = xf + scale.unsqueeze(-1) * delta.unsqueeze(0)
            out = out_f.to(orig_dtype)
            active = (scale != 0.0).unsqueeze(-1)
            return torch.where(active, out, x_flat).reshape(orig_shape)

        dots = torch.matmul(h, w_t.t())
        if b_t is not None:
            dots = dots - b_t.unsqueeze(0)

        tau = float(self.layer_taus.get(layer_idx, self.projection_tau))
        coeffs = torch.relu(dots - tau) if self.projection_clamp == "relu" else dots

        knee = float(self.layer_knees.get(layer_idx, self.response_knee))
        if knee > 0.0:
            if self.projection_clamp == "relu":
                coeffs = coeffs * (coeffs / (coeffs + knee))
            else:
                abs_c = coeffs.abs()
                coeffs = coeffs * (abs_c / (abs_c + knee))

        eff_scale = scale
        if m_t is not None:
            mod_bias = float(self.mod_biases.get(layer_idx, 0.0))
            m_dot = torch.matmul(h, m_t) - mod_bias
            if self.mod_beta == 0.0:
                m_val = torch.where(m_dot > 0.0, torch.ones_like(m_dot), torch.zeros_like(m_dot))
            else:
                m_val = torch.sigmoid(self.mod_beta * m_dot)
            eff_scale = eff_scale * m_val

        weighted = coeffs * a_t.unsqueeze(0) * eff_scale.unsqueeze(-1)
        delta = torch.matmul(weighted, v_t)
        h_new = h - delta

        if self.preserve_norm:
            orig_norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
            new_norm = torch.linalg.vector_norm(h_new, dim=-1, keepdim=True)
            edited = torch.linalg.vector_norm(delta, dim=-1, keepdim=True) > 1e-12
            safe = edited & (orig_norm > 1e-6) & (new_norm > 1e-6)
            factor = torch.where(
                safe, orig_norm / torch.clamp(new_norm, min=1e-6), torch.ones_like(orig_norm)
            )
            h_new = h_new * factor

        out_f = h_new if r_flat is None else (h_new - r_flat.to(torch.float32))
        out = out_f.to(orig_dtype)
        active = (eff_scale != 0.0).unsqueeze(-1)
        return torch.where(active, out, x_flat).reshape(orig_shape)


def encode_control_vector_salt(
    name: str,
    runtime_digest: str,
    *,
    alpha_override: float | None = None,
    user_salt: str | None = None,
) -> str:
    a_part = f"{float(alpha_override):.8g}" if alpha_override is not None else ""
    tag = f"{SALT_PREFIX}{name}:{runtime_digest[:16]}:{a_part}"
    return f"{user_salt}|{tag}" if user_salt else tag


def parse_control_vector_salt(
    salt: str | None,
) -> tuple[str | None, str | None, float | None]:
    if not salt or not isinstance(salt, str):
        return None, None, None
    m = SALT_RE.search(salt)
    if m is None:
        return None, None, None
    name, dig, raw_a = m.group(1), m.group(2), m.group(3)
    alpha_ov: float | None = None
    if raw_a:
        try:
            fv = float(raw_a)
            if math.isfinite(fv):
                alpha_ov = fv
        except ValueError:
            return None, None, None
    return name, dig, alpha_ov


def parse_control_vector_spec(spec: str) -> tuple[str, float | None]:
    s = spec.strip()
    if not s:
        raise ControlVectorError("Empty control_vector specification")
    if ":" in s:
        nm, a_s = s.split(":", 1)
        try:
            alpha_ov = float(a_s.strip())
        except ValueError as exc:
            raise ControlVectorError(f"Invalid alpha override in control_vector={spec!r}") from exc
        if not math.isfinite(alpha_ov):
            raise ControlVectorError(f"Non-finite alpha override in control_vector={spec!r}")
        return nm.strip(), alpha_ov
    return s, None


class ControlVectorRegistry:
    """Thread-safe registry of named Tier 1 & ephemeral Tier 2 control vectors."""

    def __init__(self, *, default_name: str | None = None) -> None:
        self._lock = threading.RLock()
        self._vectors: dict[str, ControlVector] = {}
        self.default_control_vector: str | None = default_name

    def register(self, cv: ControlVector) -> ControlVector:
        with self._lock:
            self._vectors[cv.name] = cv
            return cv

    def register_bytes(
        self,
        name: str,
        raw_bytes: bytes,
        *,
        expected_hidden_size: int | None = None,
        expected_num_streams: int = 1,
        num_layers: int | None = None,
        quant_sha256: str | None = None,
        kv_cache_quant: str | None = None,
    ) -> ControlVector:
        cv = ControlVector.from_bytes(
            raw_bytes,
            name=name,
            source_label=f"ephemeral:{name}",
            expected_hidden_size=expected_hidden_size,
            expected_num_streams=expected_num_streams,
            num_layers=num_layers,
            quant_sha256=quant_sha256,
            kv_cache_quant=kv_cache_quant,
        )
        return self.register(cv)

    def register_file(
        self,
        name: str,
        path: str | Path,
        *,
        expected_hidden_size: int | None = None,
        expected_num_streams: int = 1,
        num_layers: int | None = None,
        quant_sha256: str | None = None,
        kv_cache_quant: str | None = None,
    ) -> ControlVector:
        cv = ControlVector.from_file(
            path,
            name=name,
            expected_hidden_size=expected_hidden_size,
            expected_num_streams=expected_num_streams,
            num_layers=num_layers,
            quant_sha256=quant_sha256,
            kv_cache_quant=kv_cache_quant,
        )
        return self.register(cv)

    def unregister(self, name: str) -> bool:
        with self._lock:
            existed = name in self._vectors
            self._vectors.pop(name, None)
            if self.default_control_vector == name:
                self.default_control_vector = None
            return existed

    def get(self, name: str) -> ControlVector | None:
        with self._lock:
            return self._vectors.get(name)

    def list_infos(self, model_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [cv.to_info_dict(model_id=model_id) for cv in self._vectors.values()]

    def load_startup_specs(
        self,
        specs: Sequence[str],
        *,
        default_name: str | None = None,
        expected_hidden_size: int | None = None,
        expected_num_streams: int = 1,
        num_layers: int | None = None,
        quant_sha256: str | None = None,
        kv_cache_quant: str | None = None,
    ) -> None:
        for item in specs:
            tok = item.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ControlVectorError(
                    f"Invalid --control-vector spec {tok!r}; expected NAME=PATH"
                )
            nm, fpath = tok.split("=", 1)
            self.register_file(
                nm.strip(),
                fpath.strip(),
                expected_hidden_size=expected_hidden_size,
                expected_num_streams=expected_num_streams,
                num_layers=num_layers,
                quant_sha256=quant_sha256,
                kv_cache_quant=kv_cache_quant,
            )
        if default_name:
            if self.get(default_name) is None:
                raise ControlVectorError(
                    f"--default-control-vector={default_name!r} is not registered"
                )
            self.default_control_vector = default_name

    def resolve_request(
        self,
        *,
        model: str,
        served_model_name: str,
        explicit_control_vector: Any,
        control_vector_provided: bool,
    ) -> tuple[str, ControlVector | None, float | None]:
        base_model = model
        alias_spec: str | None = None
        if "@" in model and model != served_model_name:
            cand_base, cand_alias = model.rsplit("@", 1)
            if cand_base == served_model_name or not cand_base:
                base_model = cand_base or served_model_name
                alias_spec = cand_alias.strip()

        if control_vector_provided and explicit_control_vector is None:
            return base_model, None, None

        if control_vector_provided and explicit_control_vector is not None:
            req_spec = str(explicit_control_vector).strip()
            if alias_spec is not None and (alias_spec == "stock" or alias_spec != req_spec):
                raise ControlVectorError(
                    f"Conflicting model alias @{alias_spec} and control_vector={req_spec!r}"
                )
            nm, alpha_ov = parse_control_vector_spec(req_spec)
            cv = self.get(nm)
            if cv is None:
                raise ControlVectorError(f"Unknown control_vector {nm!r}")
            return base_model, cv, alpha_ov

        if alias_spec is not None:
            if alias_spec == "stock":
                return base_model, None, None
            nm, alpha_ov = parse_control_vector_spec(alias_spec)
            cv = self.get(nm)
            if cv is None:
                raise ControlVectorError(f"Unknown control_vector alias @{alias_spec}")
            return base_model, cv, alpha_ov

        if self.default_control_vector:
            return base_model, self.get(self.default_control_vector), None
        return base_model, None, None


@dataclass
class ActiveStepSteering:
    active_vectors: list[tuple[ControlVector, Any]]
    gate_row_indices: dict[int, list[tuple[str, int]]]
    req_row_slices: dict[str, tuple[int, int]]
    req_gate_scales: dict[str, float]


def discover_model_layers(model: Any) -> list[Any]:
    candidates = (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("transformer", "layers"),
        ("decoder", "layers"),
        ("layers",),
    )
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return list(cur)
    return []


def _find_child(module: Any, names: Sequence[str]) -> Any | None:
    for attr in names:
        child = getattr(module, attr, None)
        if child is not None:
            return child
    return None


def _find_router_module(layer: Any) -> Any | None:
    mlp = _find_child(layer, ("mlp", "feed_forward", "ffn", "block_sparse_moe", "moe"))
    if mlp is None:
        return None
    for attr in ("gate", "router", "router_gate"):
        sub = getattr(mlp, attr, None)
        if sub is not None and callable(sub):
            return sub
    return None


class ControlVectorRuntime:
    """Multi-site CUDA-graph-safe steering & Tier 2 capture hook manager for vLLM."""

    def __init__(
        self,
        model: Any,
        registry: ControlVectorRegistry,
        *,
        device: Any = None,
    ) -> None:
        self.model = model
        self.registry = registry
        self.layers = discover_model_layers(model)
        self.num_layers = len(self.layers)
        self.device = device
        self._handles: list[Any] = []
        self._active_step: ActiveStepSteering | None = None
        self._capture_callback: Callable[[str, int, Any], None] | None = None
        self._req_gate_cache: dict[str, float] = {}
        self.supported_sites: list[str] = ["residual_stream_post_layer"]
        self._install_hooks()

    def _install_hooks(self) -> None:
        if torch is None:
            return
        has_attn = False
        has_ffn = False
        has_router = False
        for layer_idx, layer in enumerate(self.layers):
            self._handles.append(
                layer.register_forward_hook(self._make_post_layer_hook(layer_idx))
            )
            attn = _find_child(layer, ("self_attn", "attn", "attention", "linear_attn"))
            if attn is not None:
                self._handles.append(
                    attn.register_forward_hook(
                        self._make_sublayer_hook("attn_out_pre_residual", layer_idx)
                    )
                )
                has_attn = True
            ffn = _find_child(layer, ("mlp", "feed_forward", "ffn", "block_sparse_moe", "moe"))
            if ffn is not None:
                self._handles.append(
                    ffn.register_forward_hook(
                        self._make_sublayer_hook("ffn_out_pre_residual", layer_idx)
                    )
                )
                has_ffn = True
            router = _find_router_module(layer)
            if router is not None:
                self._handles.append(
                    router.register_forward_hook(self._make_router_capture_hook(layer_idx))
                )
                has_router = True
        if has_attn:
            self.supported_sites.append("attn_out_pre_residual")
        if has_ffn:
            self.supported_sites.append("ffn_out_pre_residual")
        if has_router:
            self.supported_sites.append("router_logits")

    def set_capture_callback(
        self, cb: Callable[[str, int, Any], None] | None
    ) -> None:
        self._capture_callback = cb

    def _apply_site(
        self,
        site: str,
        layer_idx: int,
        hidden: Any,
        residual: Any = None,
    ) -> Any:
        plan = self._active_step
        out_hidden = hidden
        if plan is not None and plan.active_vectors:
            if site == "residual_stream_post_layer" and layer_idx in plan.gate_row_indices:
                h_full = (
                    out_hidden.to(torch.float32)
                    if residual is None
                    else (out_hidden.to(torch.float32) + residual.to(torch.float32))
                )
                h_2d = h_full.reshape(-1, h_full.shape[-1])
                for cv, scale_buf in plan.active_vectors:
                    if cv.has_gate and cv.gate_layer == layer_idx:
                        for rid, tok_row in plan.gate_row_indices[layer_idx]:
                            if 0 <= tok_row < h_2d.shape[0]:
                                g_val = float(cv.eval_gate_tensor(h_2d[tok_row]).item())
                                self._req_gate_cache[rid] = g_val
                                plan.req_gate_scales[rid] = g_val
                                seg = plan.req_row_slices.get(rid)
                                if seg is not None:
                                    scale_buf[seg[0] : seg[1]].mul_(g_val)
            for cv, scale_buf in plan.active_vectors:
                if cv.hook_point == site and layer_idx in cv.layers:
                    out_hidden = cv.apply_layer_tensor(
                        out_hidden, residual, layer_idx, row_scale=scale_buf
                    )
        if self._capture_callback is not None:
            cap_t = (
                out_hidden
                if residual is None
                else (out_hidden.to(torch.float32) + residual.to(torch.float32))
            )
            self._capture_callback(site, layer_idx, cap_t)
        return out_hidden

    def _make_post_layer_hook(self, layer_idx: int) -> Callable[..., Any]:
        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if self._active_step is None and self._capture_callback is None:
                return output
            if isinstance(output, tuple) and len(output) >= 2:
                hidden, residual = output[0], output[1]
                new_hidden = self._apply_site(
                    "residual_stream_post_layer", layer_idx, hidden, residual
                )
                if new_hidden is hidden:
                    return output
                return (new_hidden, residual, *output[2:])
            if torch is not None and isinstance(output, torch.Tensor):
                return self._apply_site("residual_stream_post_layer", layer_idx, output, None)
            return output

        return _hook

    def _make_sublayer_hook(self, site: str, layer_idx: int) -> Callable[..., Any]:
        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if self._active_step is None and self._capture_callback is None:
                return output
            if isinstance(output, tuple) and len(output) >= 1:
                first = output[0]
                if torch is not None and isinstance(first, torch.Tensor):
                    new_first = self._apply_site(site, layer_idx, first, None)
                    if new_first is first:
                        return output
                    return (new_first, *output[1:])
                return output
            if torch is not None and isinstance(output, torch.Tensor):
                return self._apply_site(site, layer_idx, output, None)
            return output

        return _hook

    def _make_router_capture_hook(self, layer_idx: int) -> Callable[..., Any]:
        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if self._capture_callback is None:
                return output
            tensor = output[0] if isinstance(output, tuple) else output
            if torch is not None and isinstance(tensor, torch.Tensor):
                self._capture_callback("router_logits", layer_idx, tensor)
            return output

        return _hook

    def prepare_step(
        self,
        *,
        req_ids: Sequence[str],
        num_scheduled_tokens: Sequence[int],
        num_computed_tokens: Sequence[int],
        req_salts: dict[str, str | None],
        req_prompt_lens: dict[str, int],
        total_tokens: int,
        device: Any = None,
        dummy_run: bool = False,
    ) -> None:
        """Bind per-token steering scales outside CUDA graph replay."""
        if dummy_run or not req_ids:
            self._active_step = None
            return
        dev = device or self.device
        per_cv_rows: dict[str, tuple[ControlVector, np.ndarray]] = {}
        gate_rows: dict[int, list[tuple[str, int]]] = {}
        req_slices: dict[str, tuple[int, int]] = {}
        cursor = 0

        for i, rid in enumerate(req_ids):
            seg_len = int(num_scheduled_tokens[i])
            seg_start = cursor
            seg_end = min(total_tokens, cursor + seg_len)
            cursor += seg_len
            req_slices[rid] = (seg_start, seg_end)
            salt = req_salts.get(rid)
            name, _dig, alpha_ov = parse_control_vector_salt(salt)
            if not name:
                continue
            cv = self.registry.get(name)
            if cv is None:
                continue
            if name not in per_cv_rows:
                per_cv_rows[name] = (cv, np.zeros((total_tokens,), dtype=np.float32))
            _, row_arr = per_cv_rows[name]

            scale_mul = (
                (alpha_ov / cv.alpha_default)
                if (alpha_ov is not None and abs(cv.alpha_default) > 1e-12)
                else 1.0
            )
            if cv.has_gate and rid in self._req_gate_cache:
                scale_mul *= self._req_gate_cache[rid]

            pref = int(num_computed_tokens[i]) if i < len(num_computed_tokens) else 0
            plen = int(req_prompt_lens.get(rid, pref + seg_len))
            if cv.has_gate and cv.gate_layer is not None and rid not in self._req_gate_cache:
                gate_pos = plen - 1
                if pref <= gate_pos < pref + seg_len:
                    tok_row = seg_start + (gate_pos - pref)
                    gate_rows.setdefault(cv.gate_layer, []).append((rid, tok_row))

            if cv.apply_scope == "decode_only":
                steer_from = max(0, plen - 1)
                for local_off in range(seg_end - seg_start):
                    if pref + local_off >= steer_from:
                        row_arr[seg_start + local_off] = scale_mul
            else:
                row_arr[seg_start:seg_end] = scale_mul

        if not per_cv_rows:
            self._active_step = None
            return

        active_list: list[tuple[ControlVector, Any]] = []
        for cv, arr in per_cv_rows.values():
            t_buf = torch.from_numpy(arr).to(device=dev, dtype=torch.float32, non_blocking=True)
            active_list.append((cv, t_buf))
        self._active_step = ActiveStepSteering(
            active_vectors=active_list,
            gate_row_indices=gate_rows,
            req_row_slices=req_slices,
            req_gate_scales=dict(self._req_gate_cache),
        )

    def clear_step(self) -> None:
        self._active_step = None

    def forget_request(self, req_id: str) -> None:
        self._req_gate_cache.pop(req_id, None)

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


_GLOBAL_REGISTRY = ControlVectorRegistry()


def get_global_control_vector_registry() -> ControlVectorRegistry:
    return _GLOBAL_REGISTRY


def init_registry_from_env_and_args(
    *,
    control_vectors: Sequence[str] | None = None,
    default_control_vector: str | None = None,
    expected_hidden_size: int | None = None,
    expected_num_streams: int = 1,
    num_layers: int | None = None,
) -> ControlVectorRegistry:
    specs: list[str] = list(control_vectors or [])
    env_specs = os.environ.get("VLLM_CONTROL_VECTORS", "").strip()
    if env_specs:
        specs.extend([s for s in env_specs.split(",") if s.strip()])
    def_name = default_control_vector or os.environ.get("VLLM_DEFAULT_CONTROL_VECTOR") or None
    _GLOBAL_REGISTRY.load_startup_specs(
        specs,
        default_name=def_name,
        expected_hidden_size=expected_hidden_size,
        expected_num_streams=expected_num_streams,
        num_layers=num_layers,
    )
    return _GLOBAL_REGISTRY
