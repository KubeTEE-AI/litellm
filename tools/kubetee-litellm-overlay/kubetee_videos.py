"""Video create fixes for the gateway's OpenAI-style ``POST /v1/videos`` lane.

Two upstream gaps on the proxy path, both closed here without touching core:

1. Deployment pricing is invisible to the create call. ``litellm.videos.main``
   rebuilds the call's logged ``litellm_params`` from the request parameters
   only, so a per-second price set on the deployment's ``litellm_params``
   (the only place the admin API keeps a price since 1.112: model_info
   pricing is stripped on write) never marks the call as custom-priced. The
   cost calculator then looks up the backend model name, finds the router's
   unpriced backend registration and records 0 with "No cost information
   found for video model ...". Before the create request is sent, this module
   copies the deployment's own pricing fields, as the router registered them
   under the deployment id in ``litellm.model_cost``, onto the logged
   ``litellm_params``. Nothing from the request body is read, so a caller
   cannot set its own price. A call without a router deployment, or whose
   deployment has no price, is untouched.

2. Repeated ``input_references`` files are lost. The proxy reads a multipart
   body into a plain dict, which keeps only the last value of a repeated field,
   and the hosted_vllm (vLLM-Omni) config then sends that ``UploadFile``'s
   ``repr()`` as a form string. The video endpoints' body reader is wrapped so
   every ``input_references`` upload is read, in form order, into a
   ``ReferenceUpload`` (filename and content type kept), and the hosted_vllm
   create request sends each one as its own ``input_references`` file part.
   Non-file values keep upstream's form-field behaviour.

3. A create the backend can only fail is accepted and billed. vLLM-Omni
   queues the job and reports the fault on the first status read, after the
   create call succeeded and was charged for the requested seconds. Two such
   requests are refused here with a 400, before anything is sent or billed:
   text-to-video (no reference of any kind) without ``aspect_ratio``, and
   ``seconds`` below the backend's minimum of 4.

sitecustomize installs all three patches after their modules execute;
kubetee-entrypoint.sh asserts them before LiteLLM starts.
"""

from __future__ import annotations

import io
import mimetypes
import os
from collections.abc import Callable, Mapping
from typing import Any, Final

HANDLER_MODULE: Final = "litellm.llms.custom_httpx.llm_http_handler"
HOSTED_VLLM_MODULE: Final = "litellm.llms.hosted_vllm.videos.transformation"
ENDPOINTS_MODULE: Final = "litellm.proxy.video_endpoints.endpoints"
FIELD: Final = "input_references"
_MARKER: Final = "_kubetee_videos"
_DEFAULT_CONTENT_TYPE: Final = "application/octet-stream"
_REFERENCE_FIELDS: Final = (FIELD, "input_reference", "image_reference", "video_reference", "audio_reference")
MIN_SECONDS: Final = 4.0


class ReferenceUpload(io.BytesIO):
    """One uploaded reference file, read in full (as upstream reads ``input_reference``)."""

    def __init__(self, content: bytes = b"", filename: str = "", content_type: str = "") -> None:
        super().__init__(content)
        self.name = filename
        self.content_type = content_type

    def __repr__(self) -> str:
        with self.getbuffer() as view:
            size = view.nbytes
        return f"ReferenceUpload(filename={self.name!r}, content_type={self.content_type!r}, size={size})"

    __str__ = __repr__


def _content_type(filename: str, declared: str | None) -> str:
    return declared or mimetypes.guess_type(filename)[0] or _DEFAULT_CONTENT_TYPE


# --- 1. deployment pricing on the create call --------------------------------


def _pricing_fields() -> frozenset[str]:
    from litellm.types.router import CustomPricingLiteLLMParams

    return frozenset(CustomPricingLiteLLMParams.model_fields)


def deployment_pricing(logging_obj: Any) -> Mapping[str, object]:
    """The pricing fields the router registered for this call's deployment, or nothing."""
    import litellm

    get_id = getattr(logging_obj, "get_router_model_id", None)
    model_id = get_id() if callable(get_id) else None
    if not isinstance(model_id, str):
        return {}
    entry = litellm.model_cost.get(model_id)
    if not isinstance(entry, Mapping):
        return {}
    return {field: entry[field] for field in _pricing_fields() if entry.get(field) is not None}


def carry_deployment_pricing(logging_obj: Any) -> bool:
    """Put the deployment's own prices on the logged ``litellm_params``; True if any."""
    pricing = deployment_pricing(logging_obj)
    if not pricing:
        return False
    logged = getattr(logging_obj, "litellm_params", None)
    if not isinstance(logged, dict):
        return False
    logged.update(pricing)
    details = getattr(logging_obj, "model_call_details", None)
    if isinstance(details, dict):
        detail_params = details.get("litellm_params")
        if isinstance(detail_params, dict) and detail_params is not logged:
            detail_params.update(pricing)
    logging_obj.custom_pricing = True
    return True


def _priced_handler(original: Callable[..., Any]) -> Callable[..., Any]:
    def video_generation_handler(self: Any, *args: Any, **kwargs: Any) -> Any:
        logging_obj = kwargs.get("logging_obj")
        if logging_obj is not None:
            carry_deployment_pricing(logging_obj)
        return original(self, *args, **kwargs)

    video_generation_handler.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(video_generation_handler, _MARKER, True)
    return video_generation_handler


def install_handler(module: Any) -> None:
    handler_cls = module.BaseLLMHTTPHandler
    current = handler_cls.video_generation_handler
    if getattr(current, _MARKER, False):
        return
    handler_cls.video_generation_handler = _priced_handler(current)


# --- 2a. every input_references upload from the multipart body ---------------


async def _read_upload(upload: Any, index: int) -> ReferenceUpload:
    content = await upload.read()
    filename = os.path.basename(upload.filename or "") or f"{FIELD}_{index}"
    return ReferenceUpload(content, filename, _content_type(filename, upload.content_type))


async def with_reference_uploads(request: Any, data: Any) -> Any:
    """Replace ``data[FIELD]`` with every upload of a repeated multipart field, in order."""
    from starlette.datastructures import UploadFile

    if not isinstance(data, dict):
        return data
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        return data
    values = (await request.form()).getlist(FIELD)
    if not any(isinstance(value, UploadFile) for value in values):
        return data
    data[FIELD] = [
        await _read_upload(value, index) if isinstance(value, UploadFile) else value
        for index, value in enumerate(values)
    ]
    return data


def _all_reference_uploads(original: Callable[..., Any]) -> Callable[..., Any]:
    async def read_request_body(request: Any, *args: Any, **kwargs: Any) -> Any:
        data = await original(request, *args, **kwargs)
        return await with_reference_uploads(request, data)

    read_request_body.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(read_request_body, _MARKER, True)
    return read_request_body


def install_endpoints(module: Any) -> None:
    current = module.read_request_body
    if getattr(current, _MARKER, False):
        return
    module.read_request_body = _all_reference_uploads(current)


# --- 2b. one input_references file part per reference ------------------------


def _is_file_value(value: object) -> bool:
    return isinstance(value, (bytes, bytearray)) or hasattr(value, "read")


def _is_file_tuple(value: object) -> bool:
    return isinstance(value, tuple) and 2 <= len(value) <= 4 and _is_file_value(value[1])


def _file_part(index: int, item: object) -> tuple[str, object] | None:
    """The httpx file part for one reference, or None for a value that stays a form field."""
    if isinstance(item, ReferenceUpload):
        name = item.name or f"{FIELD}_{index}"
        return FIELD, (name, item.getvalue(), _content_type(name, item.content_type))
    if _is_file_tuple(item):
        return FIELD, item
    if isinstance(item, (bytes, bytearray)):
        return FIELD, (f"{FIELD}_{index}", bytes(item), _DEFAULT_CONTENT_TYPE)
    if hasattr(item, "read"):
        name = os.path.basename(str(getattr(item, "name", "") or "")) or f"{FIELD}_{index}"
        return FIELD, (name, item, _content_type(name, getattr(item, "content_type", None)))
    return None


def _references(value: object) -> list[object]:
    if isinstance(value, (list, tuple)) and not _is_file_tuple(value):
        return list(value)
    return [value]


def _present(value: object) -> bool:
    return value is not None and value != "" and value != [] and value != ()


def refusal(params: Mapping[str, object]) -> str | None:
    """Why the backend would accept and then fail this create, or None."""
    seconds = params.get("seconds")
    if _present(seconds):
        try:
            too_short = float(seconds) < MIN_SECONDS  # type: ignore[arg-type]
        except (TypeError, ValueError):
            too_short = False
        if too_short:
            return f"seconds must be at least {MIN_SECONDS:g}"
    if not _present(params.get("aspect_ratio")) and not any(_present(params.get(name)) for name in _REFERENCE_FIELDS):
        return "aspect_ratio is required for a text-to-video request (for example 16:9, 9:16 or 1:1)"
    return None


def _refuse(model: str, message: str) -> None:
    import litellm

    raise litellm.BadRequestError(message=message, model=model, llm_provider="hosted_vllm")


def _multi_reference_transform(module: Any, original: Callable[..., Any]) -> Callable[..., Any]:
    def transform_video_create_request(
        self: Any,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: dict,
        litellm_params: Any,
        headers: dict,
    ) -> Any:
        reason = refusal(video_create_optional_request_params)
        if reason is not None:
            _refuse(model, reason)
        references = video_create_optional_request_params.get(FIELD)
        items = _references(references) if references is not None else []
        parts = [_file_part(index, item) for index, item in enumerate(items)]
        if not any(part is not None for part in parts):
            return original(
                self, model, prompt, api_base, video_create_optional_request_params, litellm_params, headers
            )
        rest = {key: value for key, value in video_create_optional_request_params.items() if key != FIELD}
        data, files, resolved_api_base = original(self, model, prompt, api_base, rest, litellm_params, headers)
        fields = [module._form_value(FIELD, item) for item, part in zip(items, parts) if part is None]
        if fields:
            data = {**data, FIELD: fields}
        return data, (*files, *(part for part in parts if part is not None)), resolved_api_base

    transform_video_create_request.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(transform_video_create_request, _MARKER, True)
    return transform_video_create_request


def install_hosted_vllm(module: Any) -> None:
    config_cls = module.HostedVLLMVideoConfig
    current = config_cls.transform_video_create_request
    if getattr(current, _MARKER, False):
        return
    config_cls.transform_video_create_request = _multi_reference_transform(module, current)


# --- wiring ------------------------------------------------------------------

_INSTALLERS: Final = (
    (HANDLER_MODULE, install_handler),
    (HOSTED_VLLM_MODULE, install_hosted_vllm),
    (ENDPOINTS_MODULE, install_endpoints),
)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    for module_name, install in _INSTALLERS:
        after_import(module_name, install)


def assert_installed() -> None:
    """Fail unless all three patches are in place on the real modules."""
    import importlib

    handler = importlib.import_module(HANDLER_MODULE).BaseLLMHTTPHandler.video_generation_handler
    transform = importlib.import_module(HOSTED_VLLM_MODULE).HostedVLLMVideoConfig.transform_video_create_request
    reader = importlib.import_module(ENDPOINTS_MODULE).read_request_body
    for name, patched in (
        ("video create pricing", handler),
        ("hosted_vllm input_references", transform),
        ("video endpoint input_references", reader),
    ):
        if not getattr(patched, _MARKER, False):
            raise RuntimeError(f"kubetee_videos: {name} patch is not installed in pid {os.getpid()}")


__all__ = [
    "ReferenceUpload",
    "assert_installed",
    "carry_deployment_pricing",
    "deployment_pricing",
    "install_endpoints",
    "install_handler",
    "install_hosted_vllm",
    "install_on_import",
    "refusal",
    "with_reference_uploads",
]
