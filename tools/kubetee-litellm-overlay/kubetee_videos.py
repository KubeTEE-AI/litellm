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

3. A create is billed at submission for the backend's ``seconds`` echo
   (``usage.duration_seconds``), which is the request's ``seconds`` or "4"
   when it is absent. The clip length MiniMax H3 generates comes from other
   fields first: ``extra_params.target.duration_seconds``, then
   ``extra_params.duration_seconds``, then ``extra_params.duration`` (which
   replaces the value ``seconds`` sets), then ``num_frames``, then its own
   default of 209 frames (124 for Ref2VA). ``num_outputs_per_prompt`` makes up
   to 10 clips on one charge. So the create is refused with a 400, before
   anything is sent or billed, unless the billed length is the generated
   length: ``seconds`` is required and must be a whole number; a length key in
   ``extra_params`` must equal it; ``num_frames`` is refused (set ``seconds``);
   ``num_outputs_per_prompt`` must be 1. The output size is capped at 2K
   (``MAX_OUTPUT_EDGE``, ``MAX_OUTPUT_PIXELS``), after the backend's flooring
   to multiples of 32, for ``size`` and ``width``/``height`` at the top level and
   in ``extra_params``; an ``extra_params.size`` must equal ``size``.

   A create the backend can only fail is also accepted and billed: vLLM-Omni
   queues the job and reports the fault on the first status read. These are
   refused the same way: ``seconds`` below 4 or above the backend's limit
   (15, or with ``extra_params.long_video`` 30 in full mode and 300 in Ref2VA
   continuation), and text-to-video (no reference of any kind) without
   ``aspect_ratio``.

sitecustomize installs all three patches after their modules execute;
kubetee-entrypoint.sh asserts them before LiteLLM starts.
"""

from __future__ import annotations

import io
import json
import math
import mimetypes
import os
import re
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
MAX_SECONDS: Final = 15.0
MAX_LONG_FULL_SECONDS: Final = 30.0
MAX_LONG_CONTINUATION_SECONDS: Final = 300.0
# vLLM-Omni's ``SecondStr``: the backend refuses any other form of ``seconds``.
_WHOLE_SECONDS: Final = re.compile(r"[1-9][0-9]*")
# extra_params keys that set the clip length (MiniMax H3 reads the first two;
# MAGI-style pipelines read ``seconds``), and target.duration_seconds.
_EXTRA_LENGTH_KEYS: Final = ("duration_seconds", "duration", "seconds")
_LENGTH_HINT: Final = "set the clip length with seconds only"
# The price is flat per second and the backend sets no size limit: cap the output at 2K (after its 32-px flooring).
MAX_OUTPUT_EDGE: Final = 2560
MAX_OUTPUT_PIXELS: Final = 2560 * 1440
_SIZE: Final = re.compile(r"([0-9]+)x([0-9]+)")
_SIZE_ALIGN: Final = 32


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


def _number(value: object) -> float | None:
    """A finite number from an int, float or numeric string; None for anything else (bool included)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _seconds(value: object) -> float | str:
    """The billed length in seconds, or why it is refused."""
    if not _present(value):
        return f"seconds is required: the clip is billed by seconds ({MIN_SECONDS:g} to {MAX_SECONDS:g})"
    number = _number(value)
    if number is not None and number < MIN_SECONDS:
        return f"seconds must be at least {MIN_SECONDS:g}"
    text = value if isinstance(value, str) else str(value)
    if number is None or isinstance(value, bool) or not _WHOLE_SECONDS.fullmatch(text):
        return 'seconds must be a whole number of seconds, for example "8"'
    return number


def _extra_params(value: object) -> Mapping[str, object] | str:
    """extra_params as the backend will parse it (a JSON object), or why it is refused."""
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return "extra_params must be a JSON object"
    if not isinstance(value, Mapping):
        return "extra_params must be a JSON object"
    return value


def _length_disagreement(extra: Mapping[str, object], seconds: float) -> str | None:
    """A length-setting extra_params key that is not exactly ``seconds``, or None."""
    target = extra.get("target")
    if target is not None and not isinstance(target, Mapping):
        return "extra_params.target must be an object"
    named = [(f"extra_params.{key}", extra[key]) for key in _EXTRA_LENGTH_KEYS if key in extra]
    if isinstance(target, Mapping) and "duration_seconds" in target:
        named.insert(0, ("extra_params.target.duration_seconds", target["duration_seconds"]))
    for name, value in named:
        if _number(value) != seconds:
            shown = repr(value)[:40]
            return f"{name} ({shown}) must equal seconds ({seconds:g}): the clip is billed by seconds; {_LENGTH_HINT}"
    if "num_frames" in extra:
        return f"extra_params.num_frames is not accepted: {_LENGTH_HINT}"
    return None


def _pixels(name: str, value: object) -> int | str:
    """A whole number of pixels, or why it is refused."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return f"{name} must be a whole number of pixels"


def _size(name: str, value: object) -> tuple[int, int] | str:
    match = _SIZE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return f"{name} must be WIDTHxHEIGHT, for example 1280x720"
    return int(match[1]), int(match[2])


def _above_limit(name: str, width: int | None, height: int | None) -> str | None:
    """Refuse an output above 2K, measured as the backend floors it to multiples of 32."""
    edges = [edge // _SIZE_ALIGN * _SIZE_ALIGN for edge in (width, height) if edge is not None]
    if any(edge > MAX_OUTPUT_EDGE for edge in edges) or (len(edges) == 2 and edges[0] * edges[1] > MAX_OUTPUT_PIXELS):
        shown = "x".join(str(edge) for edge in (width, height) if edge is not None)
        return (
            f"{name} {shown} is above the 2K output limit "
            f"(at most {MAX_OUTPUT_EDGE} px per edge and 2560x1440 pixels in all)"
        )
    return None


def _size_refusal(params: Mapping[str, object], extra: Mapping[str, object]) -> str | None:
    """The output size, wherever it is given, must be within 2K; an extra_params size must equal size."""
    top_size = _size("size", params["size"]) if _present(params.get("size")) else None
    if isinstance(top_size, str):
        return top_size
    if "size" in extra:
        extra_size = _size("extra_params.size", extra["size"])
        if isinstance(extra_size, str):
            return extra_size
        if extra_size != top_size:
            return f"extra_params.size ({repr(extra['size'])[:40]}) must equal size ({params.get('size')!r})"
    if top_size is not None and (reason := _above_limit("size", *top_size)):
        return reason
    for prefix, source in (("", params), ("extra_params.", extra)):
        dimensions: list[int | None] = []
        for key in ("width", "height"):
            value = source.get(key)
            if not _present(value):
                dimensions.append(None)
                continue
            pixels = _pixels(f"{prefix}{key}", value)
            if isinstance(pixels, str):
                return pixels
            dimensions.append(pixels)
        if reason := _above_limit(f"{prefix}width/height", *dimensions):
            return reason
    return None


def _max_seconds(params: Mapping[str, object], extra: Mapping[str, object]) -> float | str:
    """The backend's length limit for this request, or why it is refused."""
    long_video = extra.get("long_video", False)
    if not isinstance(long_video, bool):
        return "extra_params.long_video must be true or false"
    mode = extra.get("long_video_mode")
    if mode is not None and mode not in ("full", "continuation"):
        return "extra_params.long_video_mode must be full or continuation"
    if not long_video:
        return MAX_SECONDS
    if mode == "continuation":
        return MAX_LONG_CONTINUATION_SECONDS
    if mode == "full":
        return MAX_LONG_FULL_SECONDS
    # The backend defaults to continuation for Ref2VA only. Without a reference
    # the task is text-to-video; with one, an explicit task decides, and
    # otherwise the backend's own check applies.
    task = extra.get("task")
    has_reference = any(_present(params.get(name)) for name in _REFERENCE_FIELDS)
    if (task is None and not has_reference) or str(task).lower() in ("t2va", "fl2va"):
        return MAX_LONG_FULL_SECONDS
    return MAX_LONG_CONTINUATION_SECONDS


def refusal(params: Mapping[str, object]) -> str | None:
    """Why this create must not be sent and billed, or None.

    The billed length (``seconds``) must be the generated length, and the
    backend must not be able to accept the job only to fail it.
    """
    seconds = _seconds(params.get("seconds"))
    if isinstance(seconds, str):
        return seconds
    outputs = params.get("num_outputs_per_prompt")
    if _present(outputs) and (isinstance(outputs, bool) or _number(outputs) != 1):
        return "num_outputs_per_prompt must be 1: each create makes and bills one video"
    if _present(params.get("num_frames")):
        return f"num_frames is not accepted: {_LENGTH_HINT}"
    extra = _extra_params(params.get("extra_params"))
    if isinstance(extra, str):
        return extra
    disagreement = _length_disagreement(extra, seconds) or _size_refusal(params, extra)
    if disagreement is not None:
        return disagreement
    limit = _max_seconds(params, extra)
    if isinstance(limit, str):
        return limit
    if seconds > limit:
        if limit == MAX_SECONDS:
            return (
                f"seconds must be at most {MAX_SECONDS:g}; longer clips need extra_params.long_video=true "
                f"(up to {MAX_LONG_FULL_SECONDS:g}, or {MAX_LONG_CONTINUATION_SECONDS:g} for reference-to-video continuation)"
            )
        return f"seconds must be at most {limit:g} for this long-video request"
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
