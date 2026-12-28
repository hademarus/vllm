# SPDX-License-Identifier: Apache-2.0
"""Tier 2 hidden-state diagnostics engine (`/v1/diagnostics/*`) for vLLM.

Implements strictly neutral diagnostics primitives on top of Tier 1 (`vllm.control_vector`):
- Binary `.safetensors` serialization for multi-site hidden-state & MoE `router_logits` capture.
- Post-apply activation capture (`residual_stream_post_layer`, `attn_out_pre_residual`,
  `ffn_out_pre_residual`, `router_logits`).
- Exact FP64 teacher-forced `logprobs` with fixed-support `target_token_ids`, enforcing
  GLP v5 `decode_only` (`T - 1`) and GLP v6 prompt-latched `gate.<L>` semantics.
- Ephemeral in-memory control-vector registration & removal across TP/PP workers.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import struct
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from vllm.control_vector import (
    ControlVectorError,
    ControlVectorRuntime,
    encode_control_vector_salt,
    get_global_control_vector_registry,
)

logger = logging.getLogger(__name__)


def encode_safetensors(
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> bytes:
    """Encode contiguous float32 NumPy arrays into binary `.safetensors` bytes."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        arr = np.ascontiguousarray(tensors[key], dtype="<f4")
        raw = arr.tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def resolve_capture_positions(position: str | int, seq_len: int) -> tuple[list[int], bool]:
    """Return `(token_indices, squeeze_single_position)` for a capture position specifier."""
    if seq_len <= 0:
        raise ValueError("Cannot capture from empty sequence (seq_len == 0)")
    if isinstance(position, int) and not isinstance(position, bool):
        idx = position if position >= 0 else (seq_len + position)
        idx = max(0, min(seq_len - 1, idx))
        return [idx], True
    pos = str(position).strip().lower()
    if pos in ("last_prompt_token", "last", "after_think"):
        return [seq_len - 1], True
    if pos == "all":
        return list(range(seq_len)), False
    if pos.startswith("sample_"):
        k = max(1, int(pos.split("_", 1)[1]))
        n = min(k, seq_len)
        idxs = [int(x) for x in np.linspace(0, seq_len - 1, num=n, dtype=int).tolist()]
        return idxs, False
    try:
        idx = int(pos)
        idx = idx if idx >= 0 else (seq_len + idx)
        idx = max(0, min(seq_len - 1, idx))
        return [idx], True
    except ValueError as exc:
        raise ValueError(f"Unsupported capture position specifier {position!r}") from exc


def compute_quant_sha256(model_path: str, quant_spec: str = "") -> str:
    """Fast deterministic fingerprint of the served checkpoint & quantization config."""
    h = hashlib.sha256()
    p = Path(model_path)
    if p.is_dir():
        cfg_file = p / "config.json"
        if cfg_file.is_file():
            h.update(cfg_file.read_bytes())
        idx_file = p / "model.safetensors.index.json"
        if idx_file.is_file():
            h.update(idx_file.read_bytes())
        else:
            for s in sorted(p.glob("*.safetensors")):
                st = s.stat()
                h.update(f"{s.name}:{st.st_size}\n".encode("utf-8"))
    else:
        h.update(f"{model_path}:{quant_spec}".encode("utf-8"))
    return h.hexdigest()


def compute_logprobs_from_logits(
    logits: Any,
    full_ids: Sequence[int],
    *,
    prompt_len: int,
    has_continuation: bool,
    top_k: int = 64,
    max_positions: int = 50,
    include_prompt_nll: bool = False,
    target_token_ids: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Compute exact FP64 teacher-forced top-k / fixed-support logprobs from `[T, V]` logits."""
    if logits.ndim == 3:
        logits = logits[0]
    seq_len = int(logits.shape[0])
    vocab_size = int(logits.shape[-1])
    if seq_len == 0:
        return {"num_tokens": 0, "mean_nll": 0.0, "positions": []}

    scored_pairs: list[tuple[int, int | None]] = []
    if has_continuation:
        n_cont = min(max(0, len(full_ids) - prompt_len), max_positions)
        for i in range(n_cont):
            lpos = prompt_len - 1 + i
            if 0 <= lpos < seq_len:
                scored_pairs.append((lpos, int(full_ids[prompt_len + i])))
    elif include_prompt_nll:
        if seq_len == 1:
            scored_pairs.append((0, None))
        else:
            n_sc = min(seq_len - 1, max_positions)
            start = seq_len - n_sc
            for t_idx in range(start, seq_len):
                scored_pairs.append((t_idx - 1, int(full_ids[t_idx])))
    else:
        scored_pairs.append((seq_len - 1, None))

    positions_out: list[dict[str, Any]] = []
    nll_sum = 0.0
    nll_cnt = 0
    k_eff = max(1, min(int(top_k), vocab_size))

    for row_idx, (lpos, tok_id) in enumerate(scored_pairs):
        row_f64 = logits[lpos].to(torch.float64)
        lsm = torch.log_softmax(row_f64, dim=-1)

        row_targets: list[int] | None = None
        if target_token_ids:
            raw_row = (
                target_token_ids[row_idx]
                if row_idx < len(target_token_ids)
                else target_token_ids[-1]
            )
            seen: set[int] = set()
            filtered: list[int] = []
            for tid in raw_row:
                itid = int(tid)
                if 0 <= itid < vocab_size and itid not in seen:
                    seen.add(itid)
                    filtered.append(itid)
            if filtered:
                row_targets = filtered

        if row_targets is not None:
            idx_t = torch.tensor(row_targets, dtype=torch.long, device=lsm.device)
            vals = lsm.index_select(0, idx_t).detach().cpu().tolist()
            out_ids = row_targets
            out_lps = [float(v) for v in vals]
        else:
            top_vals, top_idx = torch.topk(lsm, k=k_eff)
            out_ids = [int(i) for i in top_idx.detach().cpu().tolist()]
            out_lps = [float(v) for v in top_vals.detach().cpu().tolist()]

        if tok_id is None:
            best_pos = int(torch.argmax(lsm).item())
            chosen_id = best_pos
            chosen_lp = float(lsm[best_pos].item())
        else:
            chosen_id = tok_id
            chosen_lp = float(lsm[tok_id].item())
            nll_sum += -chosen_lp
            nll_cnt += 1

        positions_out.append(
            {
                "token_id": chosen_id,
                "token_logprob": chosen_lp,
                "top_k_ids": out_ids,
                "top_k_logprobs": out_lps,
            }
        )

    mean_nll = (
        (nll_sum / nll_cnt)
        if nll_cnt > 0
        else (-positions_out[0]["token_logprob"] if positions_out else 0.0)
    )
    return {
        "num_tokens": len(positions_out),
        "mean_nll": float(mean_nll),
        "positions": positions_out,
    }


class DiagnosticsEngine:
    """Worker-resident Tier 2 diagnostics engine attached to `GPUModelRunner`."""

    def __init__(
        self,
        model_runner: Any,
        cv_runtime: ControlVectorRuntime | None,
    ) -> None:
        self.model_runner = model_runner
        self.cv_runtime = cv_runtime

    def _run_eager_prefill(
        self,
        token_ids: Sequence[int],
        *,
        control_vector_name: str | None = None,
        prompt_len: int | None = None,
        return_logits: bool = False,
    ) -> Any | None:
        """Run an isolated eager forward pass through the resident model."""
        device = self.model_runner.device
        t_len = len(token_ids)
        input_ids = torch.tensor(list(token_ids), dtype=torch.long, device=device)
        positions = torch.arange(t_len, dtype=torch.long, device=device)
        rid = f"__diag_{time.time_ns()}"

        salt: str | None = None
        if control_vector_name:
            reg = get_global_control_vector_registry()
            cv = reg.get(control_vector_name)
            if cv is None:
                raise ControlVectorError(f"Unknown control_vector {control_vector_name!r}")
            salt = encode_control_vector_salt(cv.name, cv.runtime_digest)

        if self.cv_runtime is not None:
            self.cv_runtime.prepare_step(
                req_ids=[rid],
                num_scheduled_tokens=[t_len],
                num_computed_tokens=[0],
                req_salts={rid: salt},
                req_prompt_lens={rid: prompt_len if prompt_len is not None else t_len},
                total_tokens=t_len,
                device=device,
                dummy_run=False,
            )

        # Temporarily wrap Attention impl.forward so attn_metadata=None executes exact
        # in-memory causal SDPA without touching or polluting the serving KV cache.
        saved_impls: list[tuple[Any, Any]] = []
        try:
            import torch.nn.functional as F
            from vllm.forward_context import set_forward_context

            sfc = getattr(
                getattr(self.model_runner.vllm_config, "compilation_config", None),
                "static_forward_context",
                None,
            )
            if isinstance(sfc, dict):
                seen_impls: set[int] = set()
                for attn_mod in sfc.values():
                    impl = getattr(attn_mod, "impl", None)
                    if impl is None or id(impl) in seen_impls:
                        continue
                    seen_impls.add(id(impl))
                    orig_fwd = impl.forward

                    def _make_sdpa_fwd(orig_fn: Any) -> Any:
                        def _sdpa_fwd(
                            layer: Any,
                            query: Any,
                            key: Any,
                            value: Any,
                            kv_cache: Any,
                            attn_metadata: Any,
                            output: Any = None,
                            output_scale: Any = None,
                            output_block_scale: Any = None,
                        ) -> Any:
                            if attn_metadata is not None or key is None or value is None:
                                return orig_fn(
                                    layer,
                                    query,
                                    key,
                                    value,
                                    kv_cache,
                                    attn_metadata,
                                    output=output,
                                    output_scale=output_scale,
                                    output_block_scale=output_block_scale,
                                )
                            nh = int(getattr(layer, "num_heads"))
                            nkv = int(getattr(layer, "num_kv_heads", nh))
                            hd = int(getattr(layer, "head_size"))
                            hd_v = int(getattr(layer, "head_size_v", hd))
                            scale = float(getattr(layer, "scale", hd**-0.5))
                            sw = getattr(layer, "sliding_window", None)
                            t_q = int(query.shape[0])
                            q_4 = query.reshape(t_q, nh, hd).transpose(0, 1).unsqueeze(0)
                            k_4 = key.reshape(t_q, nkv, hd).transpose(0, 1).unsqueeze(0)
                            v_4 = value.reshape(t_q, nkv, hd_v).transpose(0, 1).unsqueeze(0)
                            if nkv != nh:
                                rep = nh // nkv
                                k_4 = k_4.repeat_interleave(rep, dim=1)
                                v_4 = v_4.repeat_interleave(rep, dim=1)
                            if isinstance(sw, tuple):
                                sw_win = sw[0] if sw[0] and sw[0] > 0 else None
                            elif isinstance(sw, int) and sw > 0:
                                sw_win = sw
                            else:
                                sw_win = None
                            if sw_win is not None and sw_win < t_q:
                                idx = torch.arange(t_q, device=q_4.device)
                                diff = idx[:, None] - idx[None, :]
                                mask = (diff >= 0) & (diff < sw_win)
                                out_4 = F.scaled_dot_product_attention(
                                    q_4, k_4, v_4, attn_mask=mask, scale=scale
                                )
                            else:
                                out_4 = F.scaled_dot_product_attention(
                                    q_4, k_4, v_4, is_causal=True, scale=scale
                                )
                            out_t = out_4.squeeze(0).transpose(0, 1).contiguous()
                            if output is not None:
                                output.copy_(out_t.reshape(output.shape).to(output.dtype))
                                return output
                            return out_t.reshape(t_q, nh * hd_v).to(query.dtype)

                        return _sdpa_fwd

                    saved_impls.append((impl, orig_fwd))
                    impl.forward = _make_sdpa_fwd(orig_fwd)

            with torch.inference_mode(), set_forward_context(
                None, self.model_runner.vllm_config, num_tokens=t_len
            ):
                hidden = self.model_runner.model(
                    input_ids=input_ids,
                    positions=positions,
                )
                if not return_logits:
                    return None
                if hasattr(self.model_runner.model, "compute_logits"):
                    return self.model_runner.model.compute_logits(hidden)
                return hidden
        finally:
            for impl, orig_fwd in saved_impls:
                impl.forward = orig_fwd
            if self.cv_runtime is not None:
                self.cv_runtime.clear_step()
                self.cv_runtime.forget_request(rid)

    def register_control_vector_bytes(self, name: str, raw_bytes_b64: str) -> dict[str, Any]:
        reg = get_global_control_vector_registry()
        raw = base64.b64decode(raw_bytes_b64)
        mc = self.model_runner.model_config
        cv = reg.register_bytes(
            name,
            raw,
            expected_hidden_size=mc.get_hidden_size(),
            num_layers=mc.get_total_num_hidden_layers(),
        )
        return {
            "name": cv.name,
            "content_sha256": cv.content_sha256,
            "runtime_digest": cv.runtime_digest,
            "layers": cv.sorted_layers,
            "cache_isolated": True,
            "provenance_warnings": cv.provenance_warnings,
        }

    def unregister_control_vector(self, name: str) -> dict[str, Any]:
        existed = get_global_control_vector_registry().unregister(name)
        return {"deleted": existed}

    def get_worker_info(self) -> dict[str, Any]:
        mc = self.model_runner.model_config
        supported = (
            list(self.cv_runtime.supported_sites)
            if self.cv_runtime is not None
            else ["residual_stream_post_layer"]
        )
        return {
            "supported_sites": supported,
            "num_layers": int(mc.get_total_num_hidden_layers()),
            "hidden_size": int(mc.get_hidden_size()),
            "kv_cache_quant": str(getattr(self.model_runner.cache_config, "cache_dtype", "auto")),
            "quant_spec": str(getattr(mc, "quantization", None) or getattr(mc, "dtype", "bf16")),
        }

    def capture_hidden_states(
        self,
        *,
        prompts_token_ids: list[list[int]],
        sites: list[str],
        layers: list[int] | None,
        position: str | int,
        stream_mode: str,
        control_vector_name: str | None,
    ) -> str:
        t0 = time.perf_counter()
        if self.cv_runtime is None:
            raise RuntimeError("ControlVectorRuntime is not initialized on GPUModelRunner")
        want_sites = set(sites or ["residual_stream_post_layer"])
        want_layers = (
            set(layers) if layers is not None else set(range(self.cv_runtime.num_layers))
        )
        tensors_out: dict[str, np.ndarray] = {}
        token_counts: list[int] = []

        for p_idx, tok_ids in enumerate(prompts_token_ids):
            seq_len = len(tok_ids)
            token_counts.append(seq_len)
            pos_indices, squeeze_pos = resolve_capture_positions(position, seq_len)
            recorded: dict[tuple[str, int], np.ndarray] = {}

            def _cb(site: str, layer_idx: int, tensor: Any) -> None:
                if site not in want_sites or layer_idx not in want_layers:
                    return
                t = tensor.detach().to(torch.float32)
                if t.ndim == 3 and t.shape[0] == 1:
                    t = t[0]
                idx_t = torch.tensor(pos_indices, dtype=torch.long, device=t.device)
                sliced = t.index_select(0, idx_t)
                if squeeze_pos:
                    sliced = sliced[0]
                recorded[(site, layer_idx)] = sliced.cpu().numpy()

            self.cv_runtime.set_capture_callback(_cb)
            try:
                self._run_eager_prefill(
                    tok_ids,
                    control_vector_name=control_vector_name,
                    prompt_len=seq_len,
                    return_logits=False,
                )
            finally:
                self.cv_runtime.set_capture_callback(None)

            for (site, layer_idx), arr in recorded.items():
                tensors_out[f"p{p_idx}.layer.{layer_idx}.{site}"] = arr

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mc = self.model_runner.model_config
        q_sha = compute_quant_sha256(
            str(getattr(mc, "model", "")),
            str(getattr(mc, "quantization", "") or ""),
        )
        meta = {
            "quant_sha256": q_sha,
            "kv_cache_quant": str(getattr(self.model_runner.cache_config, "cache_dtype", "auto")),
            "stream_mode": str(stream_mode),
            "position": str(position),
            "token_counts": json.dumps(token_counts),
            "elapsed_ms": f"{elapsed_ms:.3f}",
        }
        return base64.b64encode(encode_safetensors(tensors_out, metadata=meta)).decode("ascii")

    def teacher_forced_logprobs(
        self,
        *,
        prompt_ids: list[int],
        continuation_ids: list[int],
        top_k: int = 64,
        max_positions: int = 50,
        include_prompt_nll: bool = False,
        control_vector_name: str | None = None,
        target_token_ids: list[list[int]] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        full_ids = list(prompt_ids) + list(continuation_ids)
        logits = self._run_eager_prefill(
            full_ids,
            control_vector_name=control_vector_name,
            prompt_len=len(prompt_ids),
            return_logits=True,
        )
        if logits is None:
            raise RuntimeError("Model forward did not return logits for diagnostics_logprobs")
        res = compute_logprobs_from_logits(
            logits,
            full_ids,
            prompt_len=len(prompt_ids),
            has_continuation=bool(continuation_ids),
            top_k=top_k,
            max_positions=max_positions,
            include_prompt_nll=include_prompt_nll,
            target_token_ids=target_token_ids,
        )
        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return res
