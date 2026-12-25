# SPDX-License-Identifier: Apache-2.0
"""Tier 2 diagnostics HTTP routes (`/v1/diagnostics/*`) for vLLM."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import vllm
from vllm.control_vector import ControlVectorError, get_global_control_vector_registry
from vllm.diagnostics import compute_quant_sha256

router = APIRouter(prefix="/v1/diagnostics", tags=["Diagnostics"])


class CaptureRequestBody(BaseModel):
    prompts: list[str]
    tokenized: bool = False
    sites: list[str] = Field(default_factory=lambda: ["residual_stream_post_layer"])
    layers: list[int] | None = None
    position: str | int = "last_prompt_token"
    stream_mode: str = "single"
    max_think_tokens: int = 1400
    control_vector: str | None = None


class LogprobsRequestBody(BaseModel):
    prompt: str
    continuation: str | None = None
    top_k: int = 64
    max_positions: int = 50
    include_prompt_nll: bool = False
    control_vector: str | None = None
    target_token_ids: list[list[int]] | None = None


def _get_tokenizer(raw_request: Request) -> Any:
    ec = raw_request.app.state.engine_client
    renderer = getattr(ec, "renderer", None)
    tok = getattr(renderer, "tokenizer", None) if renderer is not None else None
    if tok is None and hasattr(ec, "get_tokenizer"):
        tok = ec.get_tokenizer()
    if tok is None:
        raise HTTPException(status_code=503, detail="Tokenizer unavailable")
    return tok


@router.get("/info")
async def diagnostics_info(raw_request: Request) -> JSONResponse:
    ec = raw_request.app.state.engine_client
    vllm_config = ec.vllm_config
    mc = vllm_config.model_config
    models_handler = getattr(raw_request.app.state, "openai_serving_models", None)
    model_id = (
        models_handler.base_model_paths[0].name
        if (models_handler is not None and models_handler.base_model_paths)
        else str(mc.served_model_name or mc.model)
    )
    worker_results = await ec.collective_rpc("diagnostics_info")
    w_info = worker_results[0] if worker_results else {}

    tok = _get_tokenizer(raw_request)
    chat_tmpl = getattr(tok, "chat_template", None)
    if isinstance(chat_tmpl, dict):
        chat_tmpl = chat_tmpl.get("default") or next(iter(chat_tmpl.values()), None)
    tmpl_sha = (
        hashlib.sha256(chat_tmpl.encode("utf-8")).hexdigest()
        if isinstance(chat_tmpl, str) and chat_tmpl
        else ""
    )
    q_spec = str(w_info.get("quant_spec") or getattr(mc, "quantization", None) or mc.dtype)
    return JSONResponse(
        content={
            "protocol_version": 1,
            "engine": "vllm",
            "engine_version": str(getattr(vllm, "__version__", "unknown")),
            "server": "vllm",
            "model_id": model_id,
            "quant_sha256": compute_quant_sha256(str(mc.model), q_spec),
            "quant_spec": q_spec,
            "num_layers": int(w_info.get("num_layers") or mc.get_total_num_hidden_layers()),
            "hidden_size": int(w_info.get("hidden_size") or mc.get_hidden_size()),
            "num_streams": 1,
            "kv_cache_quant": str(w_info.get("kv_cache_quant") or "auto"),
            "context_length": int(mc.max_model_len),
            "supported_sites": w_info.get("supported_sites") or ["residual_stream_post_layer"],
            "supported_stream_modes": ["single", "mean"],
            "chat_template_sha256": tmpl_sha,
            "chat_template": chat_tmpl if isinstance(chat_tmpl, str) else None,
            "reasoning_tags": ["<think>", "</think>"],
        }
    )


@router.post("/control_vectors")
async def diagnostics_register_control_vector(
    request: Request,
    name: str | None = Query(default=None),
) -> JSONResponse:
    ctype = (request.headers.get("content-type") or "").lower()
    vec_name = name or request.headers.get("x-control-vector-name")
    if "multipart/form-data" in ctype:
        form = await request.form()
        if not vec_name:
            fn = form.get("name")
            if isinstance(fn, str) and fn:
                vec_name = fn
        fitem = form.get("file")
        if fitem is None or not hasattr(fitem, "read"):
            raise HTTPException(status_code=400, detail="Missing 'file' field in multipart upload")
        raw_bytes = await fitem.read()
    else:
        raw_bytes = await request.body()

    if not vec_name or not raw_bytes:
        raise HTTPException(status_code=400, detail="Missing 'name' or control vector payload")

    ec = request.app.state.engine_client
    mc = ec.vllm_config.model_config
    try:
        cv = get_global_control_vector_registry().register_bytes(
            vec_name,
            raw_bytes,
            expected_hidden_size=mc.get_hidden_size(),
            num_layers=mc.get_total_num_hidden_layers(),
        )
    except ControlVectorError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    try:
        results = await ec.collective_rpc(
            "diagnostics_control_vector_register",
            args=(vec_name, b64),
        )
    except Exception as exc:
        get_global_control_vector_registry().unregister(vec_name)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = results[0] if results else {
        "name": cv.name,
        "content_sha256": cv.content_sha256,
        "runtime_digest": cv.runtime_digest,
        "layers": cv.sorted_layers,
        "cache_isolated": True,
        "provenance_warnings": cv.provenance_warnings,
    }
    return JSONResponse(content=payload)


@router.delete("/control_vectors/{name}")
async def diagnostics_unregister_control_vector(name: str, request: Request) -> JSONResponse:
    existed = get_global_control_vector_registry().unregister(name)
    ec = request.app.state.engine_client
    await ec.collective_rpc("diagnostics_control_vector_unregister", args=(name,))
    if not existed:
        raise HTTPException(status_code=404, detail=f"Control vector {name!r} not found")
    return JSONResponse(content={"deleted": True})


@router.post("/capture")
async def diagnostics_capture(body: CaptureRequestBody, raw_request: Request) -> Response:
    ec = raw_request.app.state.engine_client
    tok = _get_tokenizer(raw_request)
    prompt_ids: list[list[int]] = []
    for p in body.prompts:
        if body.tokenized:
            prompt_ids.append([int(x) for x in json.loads(p)])
        else:
            prompt_ids.append(tok.encode(p, add_special_tokens=False))
    try:
        results = await ec.collective_rpc(
            "diagnostics_capture",
            kwargs={
                "prompts_token_ids": prompt_ids,
                "sites": body.sites,
                "layers": body.layers,
                "position": body.position,
                "stream_mode": body.stream_mode,
                "control_vector_name": body.control_vector,
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raw_st = base64.b64decode(results[0])
    return Response(content=raw_st, media_type="application/octet-stream")


@router.post("/logprobs")
async def diagnostics_logprobs(body: LogprobsRequestBody, raw_request: Request) -> JSONResponse:
    ec = raw_request.app.state.engine_client
    tok = _get_tokenizer(raw_request)
    prompt_ids = tok.encode(body.prompt, add_special_tokens=False)
    cont_ids = (
        tok.encode(body.continuation, add_special_tokens=False)
        if body.continuation
        else []
    )
    try:
        results = await ec.collective_rpc(
            "diagnostics_logprobs",
            kwargs={
                "prompt_ids": prompt_ids,
                "continuation_ids": cont_ids,
                "top_k": body.top_k,
                "max_positions": body.max_positions,
                "include_prompt_nll": body.include_prompt_nll,
                "control_vector_name": body.control_vector,
                "target_token_ids": body.target_token_ids,
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(content=results[0])


def attach_router(app: FastAPI):
    app.include_router(router)
