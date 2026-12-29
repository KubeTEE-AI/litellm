# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Chutes image chutes on ``/v1/images/generations`` and ``/v1/images/edits``.

Chutes has no OpenAI-shaped image route. Each image model is its own chute with its own host
(``https://<slug>.chutes.ai/generate``) that takes a JSON body and answers with the raw image
bytes, Bearer auth with the Chutes key. LiteLLM serves such an endpoint through a ``CustomLLM``
registered in ``litellm.custom_provider_map`` (docs: providers/custom_llm_server). This module is
that handler, registered under the provider name ``kubetee_chutes_image`` right after ``litellm`` is
imported (``install_on_import``, from ``sitecustomize``), so no config file names it. Importing this
module does not import LiteLLM: the handler class is built on first use (``handler``). A
``litellm_settings.custom_provider_map`` in the config (or its database overlay) replaces LiteLLM's
list when the proxy loads it and drops this provider: the image rows then fail as an unknown
provider (closed, nothing is sent). Neither gateway sets one; do not add one.

A row served by it:

- ``model``: ``kubetee_chutes_image/<label>``. The label is not sent anywhere: the chute is the
  row's ``api_base``.
- ``api_base``: ``https://<host>/generate`` for one of the ``ALLOWED_HOSTS`` exactly: HTTPS,
  port 443, path ``/generate``, no user, query or fragment. Anything else, another ``*.chutes.ai``
  chute included, is refused before a connection is opened (``endpoint_url``). Chute subdomains
  belong to Chutes users: a row aimed at another user's chute would hand that user
  ``CHUTES_API_KEY``. The allowlist is measured with the image, so adding a chute is a code change
  shipped on a release train (orchestrator decision, 2026-12-20).
- ``api_key``: ``os.environ/CHUTES_API_KEY``, resolved by the router.
- tags ``origin=chutes`` and ``tee``, plus the forwarded-row contract every Chutes row carries;
  ``redpill_tee.validate_public_upstream_deployment`` checks it on every write and router build
  (``validate_row_endpoint`` holds the image-specific part).
- ``output_cost_per_image`` in ``litellm_params``: the price of one image (Chutes' price for the
  chute). The image routes read a deployment's price from the call's parameters
  (``CustomPricingLiteLLMParams``); the admin API drops pricing keys from ``model_info`` on every
  write (``without_server_derived_pricing``), so a price there is never stored.

Billing: base 1.115.0 hands a custom provider's edit its call before the edit's pre-call logging,
so on the proxy an edit's logging object never learned its deployment and the edit cost $0, with
no model group on the spend-log row. The handler fills it in (``log_edit_call``), so an edit is
charged the row's ``output_cost_per_image`` like a generation.

The OpenAI request is mapped to the chute's body (``generation_body``, ``edit_body``): ``size``
``WxH`` to ``width``/``height`` within 128 to 2048; ``seed``, ``negative_prompt``,
``num_inference_steps`` and ``true_cfg_scale`` pass through when the client sends them; an edit's
uploaded images (1 to 3) become ``image_b64s`` and its ``true_cfg_scale`` is always 1. One image
per call: ``n`` other than 1 is a 400, and so is ``response_format: url`` (no public URL exists).
The image bytes come back as ``b64_json``.

An upstream 4xx or 5xx, a timeout, a failed connection, an empty body or a content type that is not
``image/*`` is the request's failure, with the upstream status where there is one: never a 200 with
no image. No request or response body, prompt or upstream error text is logged or put in an error:
an upstream's error text can quote the request.
"""

from __future__ import annotations

import base64
import inspect
import math
import os
import re
import ssl
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit

import certifi
import httpx

PROVIDER: Final = "kubetee_chutes_image"
MODEL_PREFIX: Final = f"{PROVIDER}/"
ENDPOINT_PATH: Final = "/generate"
# The approved image chutes, exactly (Chutes' public listing marks both ``tee: true``, 2026-12-20):
# Qwen-Image (generation) and Qwen-Image-Edit-2511 (edits). No other host receives the key.
ALLOWED_HOSTS: Final[frozenset[str]] = frozenset({
    "vonkaiser-qwen-image-tee.chutes.ai",
    "vonkaiser-qwen-image-edit-2511.chutes.ai",
})
_SIZE: Final = re.compile(r"([0-9]{1,5})x([0-9]{1,5})")
_INTEGER: Final = re.compile(r"[+-]?[0-9]{1,12}")
MAX_INPUT_IMAGES: Final = 3
# A 2048 x 2048 JPEG is a few MiB; more than this is not an image answer from these chutes.
MAX_RESPONSE_BYTES: Final = 64 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS: Final = 300.0
ROW_ERROR: Final = (
    "Chutes image deployments require model 'kubetee_chutes_image/<name>', tags ['origin=chutes', 'tee'], "
    f"HTTPS api_base https://<host>/generate for a host in {sorted(ALLOWED_HOSTS)}, and os.environ/CHUTES_API_KEY"
)


@dataclass(frozen=True, slots=True)
class Bounds:
    """What one chute accepts, as its own validation states it."""

    side: tuple[int, int]
    steps: tuple[int, int]
    cfg: tuple[float, float]


# Qwen-Image (generation): width/height 128-2048, num_inference_steps 5-75, true_cfg_scale 0-10.
GENERATION: Final = Bounds(side=(128, 2048), steps=(5, 75), cfg=(0.0, 10.0))
# Qwen-Image-Edit-2511: the same sizes; true_cfg_scale must stay 1 (checked apart from these bounds).
EDIT: Final = Bounds(side=(128, 2048), steps=(1, 75), cfg=(1.0, 1.0))


class ChutesImageRequestError(ValueError):
    """The client's request cannot be served by the chute: a 400 that names the field."""

    def __init__(self, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param


def is_image_model(model: object) -> bool:
    return isinstance(model, str) and model.startswith(MODEL_PREFIX) and bool(model.removeprefix(MODEL_PREFIX).strip("/"))


def endpoint_url(api_base: object) -> str:
    """The chute URL a row names, or ``ValueError``: only ``https://<allowed host>/generate``."""
    if not isinstance(api_base, str):
        raise ValueError(ROW_ERROR)  # noqa: TRY004 - a configuration refusal is a ValueError API boundary
    try:
        url = urlsplit(api_base)
        port = url.port
    except ValueError as error:
        raise ValueError(ROW_ERROR) from error
    host = url.hostname
    if (
        url.scheme != "https"
        or host is None
        or host not in ALLOWED_HOSTS
        or url.netloc.lower() not in (host, f"{host}:443")  # no user or password, no other port
        or port not in (None, 443)
        or url.path != ENDPOINT_PATH
        or url.query
        or url.fragment
    ):
        raise ValueError(ROW_ERROR)
    return f"https://{host}{ENDPOINT_PATH}"


def validate_row_endpoint(values: Mapping[str, Any], tags: set[str], origin_tag: str) -> None:
    """The image-specific part of the Chutes row contract; ``redpill_tee`` checks the rest.

    Only TEE chutes are served here: Chutes marks each chute ``tee`` in its own listing, and the
    image chute names do not all carry a TEE suffix, so the row says it with its tags.
    """
    if not is_image_model(values.get("model")):
        raise ValueError(ROW_ERROR)
    if not {origin_tag, "tee"}.issubset(tags):
        raise ValueError(ROW_ERROR)
    endpoint_url(values.get("api_base"))


# ---------------------------------------------------------------------------- request mapping


def _fields(optional_params: Mapping[str, Any] | None) -> dict[str, Any]:
    """The client's fields: top level first, then ``extra_body`` for the names not at the top."""
    values = dict(optional_params or {})
    extra = values.get("extra_body")
    if isinstance(extra, Mapping):
        for key, value in extra.items():
            values.setdefault(key, value)
    return values


def _integer(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool):
        raise ChutesImageRequestError(f"{name} must be an integer", name)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and _INTEGER.fullmatch(value.strip()):
        value = int(value.strip())
    if not isinstance(value, int):
        raise ChutesImageRequestError(f"{name} must be an integer", name)
    if not low <= value <= high:
        raise ChutesImageRequestError(f"{name} must be between {low} and {high}", name)
    return value


def _number(name: str, value: object, low: float, high: float) -> float:
    if isinstance(value, bool):
        raise ChutesImageRequestError(f"{name} must be a number", name)
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError as error:
            raise ChutesImageRequestError(f"{name} must be a number", name) from error
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ChutesImageRequestError(f"{name} must be a number", name)
    if not low <= value <= high:
        if low == high:
            raise ChutesImageRequestError(f"{name} must be {low:g} for this model", name)
        raise ChutesImageRequestError(f"{name} must be between {low:g} and {high:g}", name)
    return float(value)


def _common(prompt: object, fields: Mapping[str, Any], bounds: Bounds) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ChutesImageRequestError("prompt is required", "prompt")
    n = fields.get("n")
    if n is not None and _integer("n", n, 1, 1_000_000) != 1:
        raise ChutesImageRequestError("n must be 1: this model returns one image per request", "n")
    response_format = fields.get("response_format")
    if response_format is not None and response_format != "b64_json":
        raise ChutesImageRequestError("response_format must be b64_json: this model returns no image URL", "response_format")
    body: dict[str, Any] = {"prompt": prompt}
    size = fields.get("size")
    if size is not None and size != "auto":
        match = _SIZE.fullmatch(size) if isinstance(size, str) else None
        if match is None:
            raise ChutesImageRequestError("size must be WIDTHxHEIGHT, for example 1024x1024", "size")
        low, high = bounds.side
        width, height = int(match.group(1)), int(match.group(2))
        if not (low <= width <= high and low <= height <= high):
            raise ChutesImageRequestError(f"size: width and height must each be between {low} and {high}", "size")
        body["width"], body["height"] = width, height
    negative_prompt = fields.get("negative_prompt")
    if negative_prompt is not None:
        if not isinstance(negative_prompt, str):
            raise ChutesImageRequestError("negative_prompt must be a string", "negative_prompt")
        body["negative_prompt"] = negative_prompt
    if fields.get("num_inference_steps") is not None:
        body["num_inference_steps"] = _integer("num_inference_steps", fields["num_inference_steps"], *bounds.steps)
    if fields.get("seed") is not None:
        body["seed"] = _integer("seed", fields["seed"], 0, 2**32 - 1)
    return body


def generation_body(prompt: object, optional_params: Mapping[str, Any] | None) -> dict[str, Any]:
    fields = _fields(optional_params)
    body = _common(prompt, fields, GENERATION)
    if fields.get("true_cfg_scale") is not None:
        body["true_cfg_scale"] = _number("true_cfg_scale", fields["true_cfg_scale"], *GENERATION.cfg)
    return body


def _image_bytes(item: object) -> bytes:
    if isinstance(item, tuple) and len(item) >= 2:  # (filename, content[, content_type[, headers]])
        item = item[1]
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    read = getattr(item, "read", None)
    if callable(read) and not isinstance(item, (str, os.PathLike)):
        seek = getattr(item, "seek", None)
        if callable(seek):
            try:
                seek(0)
            except (OSError, ValueError):
                pass
        data = read()
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)
    raise ChutesImageRequestError("image must be an uploaded file", "image")


def edit_body(prompt: object, images: Sequence[object] | None, optional_params: Mapping[str, Any] | None) -> dict[str, Any]:
    fields = _fields(optional_params)
    if fields.get("mask") is not None:
        raise ChutesImageRequestError("mask is not supported by this model", "mask")
    body = _common(prompt, fields, EDIT)
    if fields.get("true_cfg_scale") is not None:
        _number("true_cfg_scale", fields["true_cfg_scale"], *EDIT.cfg)
    body["true_cfg_scale"] = 1
    uploaded = list(images or ())
    if not 1 <= len(uploaded) <= MAX_INPUT_IMAGES:
        raise ChutesImageRequestError(f"image: send 1 to {MAX_INPUT_IMAGES} images", "image")
    encoded = []
    for item in uploaded:
        data = _image_bytes(item)
        if not data:
            raise ChutesImageRequestError("image: an uploaded image is empty", "image")
        encoded.append(base64.b64encode(data).decode("ascii"))
    body["image_b64s"] = encoded
    return body


# ---------------------------------------------------------------------------- transport


def tls_context() -> ssl.SSLContext:
    """Public web PKI (certifi) only, TLS 1.3: never the east-west CA or client identity."""
    context = ssl.create_default_context(cafile=certifi.where())
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    return context


def _timeout(timeout: object) -> httpx.Timeout:
    if isinstance(timeout, httpx.Timeout):
        return timeout
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0:
        return httpx.Timeout(float(timeout))
    return httpx.Timeout(DEFAULT_TIMEOUT_SECONDS)


def _litellm_errors() -> Any:
    import litellm

    return litellm


def _request_error(error: ChutesImageRequestError, model: str) -> Exception:
    litellm = _litellm_errors()
    return litellm.BadRequestError(message=str(error), model=model, llm_provider=PROVIDER)


def _status_error(status: int, model: str) -> Exception:
    litellm = _litellm_errors()
    message = f"the image upstream answered HTTP {status}"
    if status == 400:
        return litellm.BadRequestError(message=message, model=model, llm_provider=PROVIDER)
    if status == 429:
        return litellm.RateLimitError(message=message, model=model, llm_provider=PROVIDER)
    return litellm.APIError(status_code=status, message=message, model=model, llm_provider=PROVIDER)


def _image_or_error(response: httpx.Response, model: str) -> bytes:
    litellm = _litellm_errors()
    if response.status_code != 200:
        if 400 <= response.status_code <= 599:
            raise _status_error(response.status_code, model)
        raise litellm.BadGatewayError(
            message=f"the image upstream answered HTTP {response.status_code}", model=model, llm_provider=PROVIDER,
        )
    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if not content_type.startswith("image/"):
        raise litellm.BadGatewayError(
            message="the image upstream answered without an image", model=model, llm_provider=PROVIDER,
        )
    data = response.content
    if not data or len(data) > MAX_RESPONSE_BYTES:
        raise litellm.BadGatewayError(
            message="the image upstream answered without an image", model=model, llm_provider=PROVIDER,
        )
    return data


def _transport_error(error: httpx.HTTPError, model: str) -> Exception:
    litellm = _litellm_errors()
    if isinstance(error, httpx.TimeoutException):
        return litellm.Timeout(message="the image upstream did not answer in time", model=model, llm_provider=PROVIDER)
    return litellm.APIConnectionError(message="the image upstream could not be reached", model=model, llm_provider=PROVIDER)


def _filled(model_response: Any, data: bytes) -> Any:
    from litellm.types.utils import ImageObject

    model_response.data = [ImageObject(b64_json=base64.b64encode(data).decode("ascii"), url=None)]
    model_response.created = int(time.time())
    return model_response


def _headers(api_key: object, model: str) -> dict[str, str]:
    if not isinstance(api_key, str) or not api_key.strip():
        litellm = _litellm_errors()
        raise litellm.AuthenticationError(
            message="the Chutes image deployment has no API key configured", model=model, llm_provider=PROVIDER,
        )
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "image/*"}


# ---------------------------------------------------------------------------- edit logging

# The fields of the chute's body an edit logs: the numbers only. The prompt, the negative prompt and
# the images are the client's content, never logged.
_LOGGED_BODY_FIELDS: Final = frozenset({"width", "height", "seed", "num_inference_steps", "true_cfg_scale"})
_ROUTER_METADATA_FIELDS: Final = ("metadata", "litellm_metadata")


def log_edit_call(logging_obj: Any, model: str, optional_params: Mapping[str, Any] | None,
                  body: Mapping[str, Any]) -> None:
    """Give an edit's logging object its deployment, as base 1.115.0 does for a built-in provider.

    ``litellm.images.main.image_edit`` hands a provider in ``litellm._custom_providers`` its call
    before the edit's pre-call ``update_from_kwargs`` (``image_generation`` makes that call before
    it dispatches). The proxy makes the call's logging object from the request alone
    (``base_process_llm_request``), so an edit never learned its deployment: no
    ``output_cost_per_image``, no ``model_info`` id, no router metadata. It cost $0, with no
    ``x-litellm-response-cost`` header and no model group on the spend-log row (staging gate,
    2026-12-20). This makes that call with the values the base passes for a built-in provider: the
    router's ``metadata`` and ``litellm_metadata``, the call's pricing fields and ``model_info``,
    the call id, the provider, and the numeric fields sent to the chute (never the prompt, the
    negative prompt or the images). A custom handler's ``optional_params`` holds the call's keyword arguments
    (``_custom_handler_edit_params``), and the proxy refuses pricing fields in a request body
    (``is_request_body_safe``), so the price is the row's.
    """
    update = getattr(logging_obj, "update_from_kwargs", None)
    if not callable(update):
        return
    from litellm.types.router import CustomPricingLiteLLMParams

    params = dict(optional_params or {})
    litellm_params = {
        field: params[field]
        for field in (*CustomPricingLiteLLMParams.model_fields, "litellm_call_id", "model_info")
        if params.get(field) is not None
    }
    update(
        kwargs={field: params[field] for field in _ROUTER_METADATA_FIELDS if isinstance(params.get(field), dict)},
        model=model,
        user=params.get("user"),
        optional_params={key: value for key, value in body.items() if key in _LOGGED_BODY_FIELDS},
        litellm_params=litellm_params,
        custom_llm_provider=PROVIDER,
    )


# ---------------------------------------------------------------------------- handler


def _custom_llm_base() -> type:
    from litellm.llms.custom_llm import CustomLLM

    return CustomLLM


def _handler_class() -> type:
    """The handler class, built on first use: importing this module does not import LiteLLM."""

    class ChutesImageLLM(_custom_llm_base()):  # type: ignore[misc]
        """The ``kubetee_chutes_image`` provider. ``transport`` is for tests (an ``httpx`` transport)."""

        def __init__(self, transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None) -> None:
            super().__init__()
            self.transport = transport

        def _prepare(self, model: str, api_key: object, api_base: object, build: Any) -> tuple[str, dict[str, str], dict]:
            try:
                url = endpoint_url(api_base)
            except ValueError as error:
                litellm = _litellm_errors()
                raise litellm.BadRequestError(
                    message="the deployment's api_base is not a Chutes image endpoint", model=model, llm_provider=PROVIDER,
                ) from error
            try:
                body = build()
            except ChutesImageRequestError as error:
                raise _request_error(error, model) from error
            return url, _headers(api_key, model), body

        async def _apost(self, model: str, url: str, headers: dict[str, str], body: dict, timeout: object) -> bytes:
            transport = self.transport if isinstance(self.transport, httpx.AsyncBaseTransport) else httpx.AsyncHTTPTransport(
                verify=tls_context(),
            )
            try:
                async with httpx.AsyncClient(transport=transport, timeout=_timeout(timeout), follow_redirects=False) as http:
                    response = await http.post(url, headers=headers, json=body)
            except httpx.HTTPError as error:
                raise _transport_error(error, model) from None
            return _image_or_error(response, model)

        def _post(self, model: str, url: str, headers: dict[str, str], body: dict, timeout: object) -> bytes:
            transport = self.transport if isinstance(self.transport, httpx.BaseTransport) else httpx.HTTPTransport(
                verify=tls_context(),
            )
            try:
                with httpx.Client(transport=transport, timeout=_timeout(timeout), follow_redirects=False) as http:
                    response = http.post(url, headers=headers, json=body)
            except httpx.HTTPError as error:
                raise _transport_error(error, model) from None
            return _image_or_error(response, model)

        async def aimage_generation(self, model: str, prompt: str, model_response: Any, api_key: str | None,
                                    api_base: str | None, optional_params: dict, logging_obj: Any,
                                    timeout: Any = None, client: Any = None) -> Any:
            url, headers, body = self._prepare(model, api_key, api_base, lambda: generation_body(prompt, optional_params))
            return _filled(model_response, await self._apost(model, url, headers, body, timeout))

        def image_generation(self, model: str, prompt: str, api_key: str | None, api_base: str | None,
                             model_response: Any, optional_params: dict, logging_obj: Any,
                             timeout: Any = None, client: Any = None) -> Any:
            url, headers, body = self._prepare(model, api_key, api_base, lambda: generation_body(prompt, optional_params))
            return _filled(model_response, self._post(model, url, headers, body, timeout))

        async def aimage_edit(self, model: str, image: Sequence[Any], prompt: str | None, model_response: Any,
                              api_key: str | None, api_base: str | None, optional_params: dict, logging_obj: Any,
                              timeout: Any = None, client: Any = None) -> Any:
            url, headers, body = self._prepare(model, api_key, api_base, lambda: edit_body(prompt, image, optional_params))
            log_edit_call(logging_obj, model, optional_params, body)
            return _filled(model_response, await self._apost(model, url, headers, body, timeout))

        def image_edit(self, model: str, image: Sequence[Any], prompt: str | None, model_response: Any,
                       api_key: str | None, api_base: str | None, optional_params: dict, logging_obj: Any,
                       timeout: Any = None, client: Any = None) -> Any:
            url, headers, body = self._prepare(model, api_key, api_base, lambda: edit_body(prompt, image, optional_params))
            log_edit_call(logging_obj, model, optional_params, body)
            return _filled(model_response, self._post(model, url, headers, body, timeout))

    return ChutesImageLLM


_HANDLER: Any = None


def handler() -> Any:
    """The one registered handler instance (``chutes_image_handler``)."""
    global _HANDLER  # noqa: PLW0603 - one instance per process, built on first use
    if _HANDLER is None:
        _HANDLER = _handler_class()()
    return _HANDLER


def __getattr__(name: str) -> Any:
    if name == "chutes_image_handler":
        return handler()
    if name == "ChutesImageLLM":
        return type(handler())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")




# ---------------------------------------------------------------------------- registration


def register(module: Any = None) -> None:
    """Add the provider to ``litellm.custom_provider_map``; idempotent.

    ``custom_llm_setup`` (run by LiteLLM on every call) copies a map entry into
    ``provider_list`` and ``_custom_providers``; this does it at once, so the router accepts
    ``kubetee_chutes_image/`` rows as soon as it loads them.
    """
    import litellm

    entries = [item for item in litellm.custom_provider_map if item.get("provider") != PROVIDER]
    entries.append({"provider": PROVIDER, "custom_handler": handler()})
    litellm.custom_provider_map = entries
    if PROVIDER not in litellm.provider_list:
        litellm.provider_list.append(PROVIDER)
    if PROVIDER not in litellm._custom_providers:
        litellm._custom_providers.append(PROVIDER)




def install_on_import() -> None:
    """Register right after ``litellm`` is imported in this process (now, if it already is)."""
    from kubetee_import_hooks import after_import

    after_import("litellm", register)


# The CustomLLM methods LiteLLM calls, with the keyword names it calls them with (base 1.115.0,
# litellm/images/main.py). A base that renames one stops the start instead of failing each call.
_CALLED_WITH: Final = {
    "aimage_generation": ("model", "prompt", "api_key", "api_base", "model_response", "optional_params",
                          "logging_obj", "timeout", "client"),
    "image_generation": ("model", "prompt", "api_key", "api_base", "model_response", "optional_params",
                         "logging_obj", "timeout", "client"),
    "aimage_edit": ("model", "image", "prompt", "model_response", "api_key", "api_base", "optional_params",
                    "logging_obj", "timeout", "client"),
    "image_edit": ("model", "image", "prompt", "model_response", "api_key", "api_base", "optional_params",
                   "logging_obj", "timeout", "client"),
}


def assert_installed() -> None:
    """Fail unless the provider is registered with this handler and the base still calls it this way."""
    import litellm

    entries = [item for item in litellm.custom_provider_map if item.get("provider") == PROVIDER]
    if len(entries) != 1 or entries[0].get("custom_handler") is not handler():
        raise RuntimeError(f"kubetee_chutes_image: provider {PROVIDER} is not registered in pid {os.getpid()}")
    if PROVIDER not in litellm._custom_providers or PROVIDER not in litellm.provider_list:
        raise RuntimeError(f"kubetee_chutes_image: provider {PROVIDER} is not set up in pid {os.getpid()}")
    base = _custom_llm_base()
    for name, keywords in _CALLED_WITH.items():
        for cls in (base, type(handler())):
            parameters = tuple(inspect.signature(getattr(cls, name)).parameters)
            if set(keywords) - set(parameters):
                raise RuntimeError(f"kubetee_chutes_image: {cls.__name__}.{name} no longer takes {keywords}")


__all__ = [
    "ALLOWED_HOSTS",
    "EDIT",
    "GENERATION",
    "MODEL_PREFIX",
    "PROVIDER",
    "ROW_ERROR",
    "ChutesImageLLM",
    "ChutesImageRequestError",
    "assert_installed",
    "chutes_image_handler",
    "edit_body",
    "endpoint_url",
    "generation_body",
    "handler",
    "install_on_import",
    "is_image_model",
    "log_edit_call",
    "register",
    "tls_context",
    "validate_row_endpoint",
]
