# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Video fixes for the gateway's OpenAI-style ``/v1/videos`` lane.

Upstream gaps on the proxy path, closed here without touching core:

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
   every output-count key (``num_outputs_per_prompt``, ``n``, ...) must be 1,
   top level, in ``extra_params`` or its ``target``. Output dimensions come only from the
   top-level ``size`` (or the default canvas from ``aspect_ratio``): every
   other dimension key, top level, in ``extra_params`` or its ``target``, is
   refused, and ``size`` is capped at 2K (``MAX_OUTPUT_EDGE``,
   ``MAX_OUTPUT_PIXELS``) after the backend's flooring to multiples of 32.

   A create the backend can only fail is also accepted and billed: vLLM-Omni
   queues the job and reports the fault on the first status read. These are
   refused the same way: ``seconds`` below 4 or above the backend's limit
   (15, or with ``extra_params.long_video`` 30 in full mode and 300 in Ref2VA
   continuation), and text-to-video (no reference of any kind) without
   ``aspect_ratio``.

4. The download drops every response header the gateway set. Upstream's
   ``video_content`` (``GET /v1/videos/{video_id}/content``) runs the request
   through the common processing, which puts the ``x-litellm-*`` headers and
   every callback header (``X-KubeTEE-*`` evidence and proof) on the injected
   ``fastapi_response``, then returns its own ``Response`` for the MP4 bytes.
   FastAPI merges the injected response's headers only into a response it
   builds itself, so all of them were lost. The route's endpoint is wrapped so
   the returned ``Response`` also carries the injected response's headers,
   as FastAPI does for every route that does not return its own response; a
   header the download sets itself (content type, length, disposition) wins.
   The wrapper replaces ``route.endpoint`` on the module router right after the
   module executes, before ``proxy_server`` copies the routes with
   ``include_router``. A process that loaded the proxy before the hook ran
   (importing ``kubetee_attestation`` first does) already holds the app's
   copies: those routes get the wrapper as their endpoint and as the call
   their request handler makes. ``assert_installed`` checks the routes of the
   real app.

sitecustomize installs the patches after their modules execute (one callback
per module: patches 2a and 4 share the endpoints module's);
kubetee-entrypoint.sh asserts them before LiteLLM starts.
"""

from __future__ import annotations

import functools
import io
import json
import math
import mimetypes
import os
import re
import sys
from collections.abc import Callable, Mapping
from typing import Any, Final

HANDLER_MODULE: Final = "litellm.llms.custom_httpx.llm_http_handler"
HOSTED_VLLM_MODULE: Final = "litellm.llms.hosted_vllm.videos.transformation"
ENDPOINTS_MODULE: Final = "litellm.proxy.video_endpoints.endpoints"
FIELD: Final = "input_references"
# Both paths upstream registers for the download (video_endpoints/endpoints.py).
CONTENT_PATHS: Final = ("/v1/videos/{video_id}/content", "/videos/{video_id}/content")
# Never copied from the injected response onto the download: they describe its own body.
_BODY_HEADERS: Final = frozenset({b"content-length", b"content-type", b"content-encoding", b"transfer-encoding"})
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
# Output-count keys: each must be 1 wherever it appears. vLLM-Omni 14d4fb9b76a5 reads only the
# top-level form field num_outputs_per_prompt (helpers.py:1118 -> serving_video.py:495, up to 10
# clips); the others are names other providers or a later backend could read.
_OUTPUT_COUNT_KEYS: Final = ("num_outputs_per_prompt", "num_outputs", "n", "num_videos", "video_count", "batch_size")
# The price is flat per second and the backend sets no size limit: cap the output at 2K (after its 32-px flooring).
MAX_OUTPUT_EDGE: Final = 2560
MAX_OUTPUT_PIXELS: Final = 2560 * 1440
_SIZE: Final = re.compile(r"([0-9]+)x([0-9]+)")
_SIZE_ALIGN: Final = 32
_SIZE_HINT: Final = "set the output size with the top-level size (WIDTHxHEIGHT) or aspect_ratio only"
# Output dimensions come only from the top-level ``size`` (or the default
# canvas from ``aspect_ratio``). Every other key vLLM-Omni 14d4fb9b76a5 lets set
# them is refused: top-level width/height (serving_video.py:489), short_edge
# (:502); in extra_params, which replace those values (:555), aspect_ratio and
# short_edge and the same under target (encoder_processing.py:245,253),
# latent_upscale (latent_upscaler.py:589) and regenerate
# (pipeline_minimax_h3.py:3224). The rest are names other providers or a
# later backend could read.
_TOP_DIMENSION_KEYS: Final = ("width", "height", "short_edge", "resolution", "video_params", "canvas")
_EXTRA_DIMENSION_KEYS: Final = (
    "size",
    "width",
    "height",
    "short_edge",
    "aspect_ratio",
    "resolution",
    "canvas",
    "latent_upscale",
    "regenerate",
)
_TARGET_DIMENSION_KEYS: Final = ("size", "width", "height", "short_edge", "aspect_ratio", "resolution", "canvas")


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
    """Patches 2a and 4: the one after-import callback on the endpoints module."""
    current = module.read_request_body
    if not getattr(current, _MARKER, False):
        module.read_request_body = _all_reference_uploads(current)
    install_content_headers(module)


# --- 4. the download keeps the headers set on the injected response ----------


def with_injected_headers(result: Any, injected: Any) -> Any:
    """Copy ``injected``'s headers onto the ``Response`` an endpoint returned, keeping its own."""
    from starlette.responses import Response

    if not isinstance(result, Response) or not isinstance(injected, Response) or result is injected:
        return result
    present = {name for name, _ in result.raw_headers} | _BODY_HEADERS
    result.raw_headers.extend((name, value) for name, value in injected.raw_headers if name not in present)
    return result


def _keeping_response_headers(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    async def video_content(*args: Any, **kwargs: Any) -> Any:
        result = await original(*args, **kwargs)
        return with_injected_headers(result, kwargs.get("fastapi_response"))

    setattr(video_content, _MARKER, True)
    return video_content


def _content_routes(routes: Any) -> list[Any]:
    return [
        route
        for route in routes
        if getattr(route, "path", None) in CONTENT_PATHS and "GET" in (getattr(route, "methods", None) or ())
    ]


def install_content_headers(module: Any) -> None:
    """Wrap the download endpoint on the module router, and on the app's routes if the proxy already has them."""
    wrapped: dict[int, Callable[..., Any]] = {}
    for route in _content_routes(module.router.routes):
        current = route.endpoint
        if getattr(current, _MARKER, False):
            continue
        route.endpoint = wrapped.setdefault(id(current), _keeping_response_headers(current))
    proxy = sys.modules.get("litellm.proxy.proxy_server")
    app = getattr(proxy, "app", None)
    for route in _content_routes(getattr(app, "routes", ())):
        current = route.endpoint
        if getattr(current, _MARKER, False):
            continue
        wrapper = wrapped.setdefault(id(current), _keeping_response_headers(current))
        # The request handler FastAPI built for this route calls dependant.call at request time.
        route.endpoint = wrapper
        route.dependant.call = wrapper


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


def _size_refusal(params: Mapping[str, object], extra: Mapping[str, object]) -> str | None:
    """Output dimensions only from the top-level ``size``, within 2K as the backend floors it."""
    for key in _TOP_DIMENSION_KEYS:
        if _present(params.get(key)):
            return f"{key} is not accepted: {_SIZE_HINT}"
    for key in _EXTRA_DIMENSION_KEYS:
        if key in extra:
            return f"extra_params.{key} is not accepted: {_SIZE_HINT}"
    target = extra.get("target")
    if isinstance(target, Mapping):
        for key in _TARGET_DIMENSION_KEYS:
            if key in target:
                return f"extra_params.target.{key} is not accepted: {_SIZE_HINT}"
    size = params.get("size")
    if "continue_from" in extra and not _present(size) and not _present(params.get("aspect_ratio")):
        # Without either, the backend keeps the source clip's canvas, which this request does not show.
        return "a continue_from request must name its size or aspect_ratio"
    if not _present(size):
        return None
    match = _SIZE.fullmatch(size) if isinstance(size, str) else None
    if match is None:
        return "size must be WIDTHxHEIGHT, for example 1280x720"
    width, height = (int(match[1]) // _SIZE_ALIGN * _SIZE_ALIGN, int(match[2]) // _SIZE_ALIGN * _SIZE_ALIGN)
    if max(width, height) > MAX_OUTPUT_EDGE or width * height > MAX_OUTPUT_PIXELS:
        return (
            f"size {size} is above the 2K output limit "
            f"(at most {MAX_OUTPUT_EDGE} px per edge and 2560x1440 pixels in all)"
        )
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


def _output_count_refusal(params: Mapping[str, object], extra: Mapping[str, object]) -> str | None:
    """Any output-count key, top level, in extra_params or under its target, that is not 1."""
    target = extra.get("target")
    places = [("", params), ("extra_params.", extra)]
    if isinstance(target, Mapping):
        places.append(("extra_params.target.", target))
    for prefix, source in places:
        for key in _OUTPUT_COUNT_KEYS:
            if key not in source or (prefix == "" and not _present(source[key])):
                continue
            value = source[key]
            if isinstance(value, bool) or _number(value) != 1:
                return f"{prefix}{key} must be 1: each create makes and bills one video"
    return None


def refusal(params: Mapping[str, object]) -> str | None:
    """Why this create must not be sent and billed, or None.

    The billed length (``seconds``) must be the generated length, and the
    backend must not be able to accept the job only to fail it.
    """
    seconds = _seconds(params.get("seconds"))
    if isinstance(seconds, str):
        return seconds
    extra = _extra_params(params.get("extra_params"))
    if isinstance(extra, str):
        return extra
    outputs = _output_count_refusal(params, extra)
    if outputs is not None:
        return outputs
    if _present(params.get("num_frames")):
        return f"num_frames is not accepted: {_LENGTH_HINT}"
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


def _assert_content_routes(app: Any) -> None:
    routes = _content_routes(app.routes)
    found = sorted(route.path for route in routes)
    if found != sorted(CONTENT_PATHS):
        raise RuntimeError(f"kubetee_videos: video download routes are {found}, expected {sorted(CONTENT_PATHS)}")
    for route in routes:
        if not getattr(route.endpoint, _MARKER, False) or route.dependant.call is not route.endpoint:
            raise RuntimeError(
                f"kubetee_videos: video download response headers patch is not installed on {route.path} "
                f"in pid {os.getpid()}"
            )


def assert_installed() -> None:
    """Fail unless every patch is in place on the real modules and the proxy's download routes."""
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
    _assert_content_routes(importlib.import_module("litellm.proxy.proxy_server").app)


__all__ = [
    "ReferenceUpload",
    "assert_installed",
    "carry_deployment_pricing",
    "deployment_pricing",
    "install_content_headers",
    "install_endpoints",
    "install_handler",
    "install_hosted_vllm",
    "install_on_import",
    "refusal",
    "with_injected_headers",
    "with_reference_uploads",
]
