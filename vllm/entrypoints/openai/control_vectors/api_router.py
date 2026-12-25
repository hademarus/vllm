# SPDX-License-Identifier: Apache-2.0
"""Tier 1 runtime control-vector HTTP routes (`/v1/control_vectors`) & request resolver."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.control_vector import (
    ControlVectorError,
    encode_control_vector_salt,
    get_global_control_vector_registry,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse

router = APIRouter()


def apply_control_vector_to_request(
    request: Any, raw_request: Request
) -> ErrorResponse | None:
    """Resolve `control_vector` / `<model>@<preset>` / default preset and salt `cache_salt`."""
    reg = get_global_control_vector_registry()
    models_handler = getattr(raw_request.app.state, "openai_serving_models", None)
    served_model = (
        models_handler.base_model_paths[0].name
        if (models_handler is not None and models_handler.base_model_paths)
        else (getattr(request, "model", None) or "")
    )
    fields_set = getattr(request, "model_fields_set", set())
    cv_provided = "control_vector" in fields_set
    explicit_cv = getattr(request, "control_vector", None)
    req_model = getattr(request, "model", None) or served_model

    try:
        base_model, cv, alpha_ov = reg.resolve_request(
            model=req_model,
            served_model_name=served_model,
            explicit_control_vector=explicit_cv,
            control_vector_provided=cv_provided,
        )
    except ControlVectorError as exc:
        return ErrorResponse(
            error={
                "message": str(exc),
                "type": "BadRequestError",
                "code": HTTPStatus.BAD_REQUEST.value,
            }
        )

    if base_model != req_model and hasattr(request, "model"):
        request.model = base_model
    if cv is not None:
        request.cache_salt = encode_control_vector_salt(
            cv.name,
            cv.runtime_digest,
            alpha_override=alpha_ov,
            user_salt=getattr(request, "cache_salt", None),
        )
    return None


@router.get("/v1/control_vectors")
async def list_control_vectors(raw_request: Request):
    """List registered Tier 1 runtime control vectors."""
    reg = get_global_control_vector_registry()
    models_handler = getattr(raw_request.app.state, "openai_serving_models", None)
    base_name = (
        models_handler.base_model_paths[0].name
        if (models_handler is not None and models_handler.base_model_paths)
        else None
    )
    return JSONResponse(
        content={
            "default_control_vector": reg.default_control_vector,
            "control_vectors": reg.list_infos(model_id=base_name),
        }
    )


def attach_router(app: FastAPI):
    app.include_router(router)
