# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Public Web-PKI transport for tagged models on third-party upstreams (RedPill, Chutes, sayGM, Phala, NEAR AI).

The OpenAI adapter remains LiteLLM's native request/streaming/response path.
Only admin-declared deployment tags replace its HTTP client. The KBS east-west
CA and client certificate remain on all other OpenAI clients.

RedPill and Phala serve TEE models only, so every row of theirs carries 'tee'. Chutes and
sayGM also serve non-TEE models: a row there carries 'tee' exactly when its
upstream model is the provider's TEE SKU, which both mark with a name suffix
that matches their own confidential flag. NEAR AI lists other providers' models and
aliases beside its own TEE models, without a mark in the id: a row there names one
of a fixed list of ids (``NEAR.models``), every model request forbids aliases, a
request for another model or for a search the provider would run never leaves the
client (``pinned_refusal``), and an answer that names another serving provider is a
failed one (``other_provider_refusal``). With ``KUBETEE_NEAR_EVIDENCE`` its machines
are checked too (``kubetee_near_evidence``, ``NearTransport``).

A row of any of them gives its address in ``api_base`` only: LiteLLM would take a
``base_url`` before it, and a ``custom_llm_provider`` before the one the model names.

Chutes image chutes are the exception to the OpenAI adapter: each is its own host
(``https://<slug>.chutes.ai/generate``) served by the ``kubetee_chutes_image``
provider. Their rows keep the Chutes origin tag and the forwarded-row contract
checked here; ``kubetee_chutes_image.validate_row_endpoint`` checks their model,
host (one of ``kubetee_chutes_image.ALLOWED_HOSTS``, exactly) and path, and admits
TEE chutes only.
"""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import hmac
import importlib
import inspect
import json
import logging
import os
import re
import ssl
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final
from urllib.parse import urlsplit

import certifi
import httpx
import kubetee_chutes_e2ee
import kubetee_chutes_image
import openai
from pydantic import BaseModel

from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import stamp_litellm_bill_on_usage
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.openai.openai import OpenAIChatCompletion

import kubetee_aci_evidence
import kubetee_near_evidence
import kubetee_provider_evidence
import kubetee_redpill_receipts
import kubetee_served


@dataclass(frozen=True, slots=True)
class PublicUpstream:
    name: str
    origin: str
    host: str
    key_env: str
    tee_suffix: str | None
    access_group: str | None
    models: tuple[str, ...] | None = None  # the only upstream ids a row may name, exactly; None: any id

    @property
    def api_base(self) -> str:
        return f"https://{self.host}/v1"

    @property
    def origin_tag(self) -> str:
        return f"origin={self.origin}"

    @property
    def error(self) -> str:
        if self.tee_suffix is None:
            return (
                f"TEE-only {self.name} deployments require tags ['{self.origin_tag}', 'tee'], "
                f"HTTPS api_base {self.api_base}, and os.environ/{self.key_env}"
            )
        return (
            f"{self.name} deployments require tag '{self.origin_tag}', HTTPS api_base {self.api_base}, "
            f"and os.environ/{self.key_env}; tag 'tee' exactly when the upstream model ends with '{self.tee_suffix}'"
        )


REDPILL: Final = PublicUpstream("RedPill", "redpill", "tee.redpill.ai", "REDPILL_API_KEY", None, "origin-redpill-models")
CHUTES: Final = PublicUpstream("Chutes", "chutes", "llm.chutes.ai", "CHUTES_API_KEY", "-TEE", None)
SAYGM: Final = PublicUpstream("sayGM", "saygm", "api.saygm.com", "SAYGM_API_KEY", "-tee", None)
# Phala's Private AI API: every model it lists is TEE-only (``is_tee: true`` on GET /v1/models, 2026-12-20) and its ids
# carry no TEE suffix, so, as on RedPill, every row needs 'tee'. No access group: a RedPill-style group only gates rows
# for keys and teams that already name it, and a new group would need admin-API writes before any row could serve.
PHALA: Final = PublicUpstream("Phala", "phala", "inference.phala.com", "PHALA_AI_API_KEY", None, None)
# NEAR AI's Cloud API: GET /v1/models lists its own TEE models beside models other providers serve and aliases, and no id
# says which it is, so the ids a row may name are listed here, spelled as that list spells them (2026-12-31).
NEAR: Final = PublicUpstream("NEAR AI", "near", "cloud-api.near.ai", "NEAR_API_KEY", None, None, (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214", "moonshotai/kimi-k3.1-pro", "z-ai/glm-5.3-flash"))
UPSTREAMS: Final = (REDPILL, CHUTES, SAYGM, PHALA, NEAR)

TEE_API_BASE: Final = REDPILL.api_base
ERROR: Final = REDPILL.error


def deployment_tags(params: object) -> set[str]:
    if not isinstance(params, Mapping):
        return set()
    info = params.get("model_info")
    values = (info.get("tags") if isinstance(info, Mapping) else None) or params.get("tags") or []
    return {tag for tag in values if isinstance(tag, str)}


def effective_params(litellm_params: Any, tags_only: bool = False, **_: Any) -> dict:
    """The router puts model_info in litellm_metadata before request dispatch."""
    values = litellm_params.model_dump(exclude_none=True) if hasattr(litellm_params, "model_dump") else dict(litellm_params or {})
    if not tags_only:
        return values
    metadata = values.get("litellm_metadata") or values.get("metadata") or {}
    info = dict(values.get("model_info") or metadata.get("model_info") or {})
    return {"model_info": info, "model": values.get("model")}


def _host(api_base: object) -> str | None:
    if not isinstance(api_base, str):
        return None
    try:
        return urlsplit(api_base).hostname
    except ValueError:
        return None


def upstream_for(params: object, api_base: object) -> PublicUpstream | None:
    """The upstream a row is governed by: its origin tag, else the host its api_base names."""
    tags = deployment_tags(params)
    tagged = tuple(upstream for upstream in UPSTREAMS if upstream.origin_tag in tags)
    if len(tagged) > 1:
        raise ValueError(f"a deployment names one upstream origin, not {sorted(u.origin_tag for u in tagged)}")
    if tagged:
        return tagged[0]
    host = _host(api_base)
    return next((upstream for upstream in UPSTREAMS if upstream.host == host), None)


def _provider_address(params: Mapping[str, Any]) -> str | None:
    """The address LiteLLM itself knows for the row's provider (``custom_llm_provider``, else in front of the model)."""
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    model: Final = params.get("model")
    name: Final = params.get("custom_llm_provider") or (model.split("/", 1)[0] if isinstance(model, str) else None)
    known: Final = JSONProviderRegistry.get(name) if isinstance(name, str) else None
    return known.base_url if known is not None else None


def row_addresses(params: Mapping[str, Any]) -> tuple[object, ...]:
    """Every address the row's requests could go to: what it writes, else its provider's own."""
    given: Final = (params.get("api_base"), params.get("base_url"))
    return given if any(given) else (_provider_address(params),)


def row_upstream(params: Mapping[str, Any]) -> PublicUpstream | None:
    """The upstream a row is governed by: its origin tag, else the host any of its addresses names."""
    governed: Final = (upstream_for(params, address) for address in row_addresses(params))
    return next((upstream for upstream in governed if upstream is not None), None)


def _is_image_row(params: Mapping[str, Any]) -> bool:
    return (kubetee_chutes_image.is_image_model(params.get("model"))
            or params.get("custom_llm_provider") == kubetee_chutes_image.PROVIDER)


def _check_address_fields(error: str, params: Mapping[str, Any], *providers: str) -> None:
    """Refuse a second address (``base_url``) and a provider other than the one the row's model names."""
    if params.get("base_url") is not None or params.get("custom_llm_provider") not in (None, *providers):
        raise ValueError(f"{error}; a row gives its address in api_base only: no base_url, and no "
                         f"custom_llm_provider other than {providers[0]!r}, which its model names")


def resolve_upstream_api_base(upstream: PublicUpstream, params: object, api_base: object) -> str | None:
    required = {upstream.origin_tag, "tee"} if upstream.tee_suffix is None else {upstream.origin_tag}
    if not required.issubset(deployment_tags(params)):
        return None
    if not isinstance(api_base, str):
        raise ValueError(upstream.error)  # noqa: TRY004 — config validation is a ValueError API boundary
    url = urlsplit(api_base)
    try:
        permitted_port = url.port in (None, 443)
    except ValueError as error:
        raise ValueError(upstream.error) from error
    if (
        url.scheme != "https" or url.hostname != upstream.host
        or url.username is not None or url.password is not None
        or not permitted_port or url.path.rstrip("/") != "/v1"
        or url.query or url.fragment
    ):
        raise ValueError(upstream.error)
    return api_base


def resolve_redpill_api_base(params: object, api_base: object, **_: object) -> str | None:
    return resolve_upstream_api_base(REDPILL, params, api_base)


def _check_tee_label(upstream: PublicUpstream, tags: set[str], model: object) -> None:
    if upstream.tee_suffix is None or not isinstance(model, str):
        return
    if ("tee" in tags) != model.endswith(upstream.tee_suffix):
        raise ValueError(f"{upstream.error}; {model!r} is labelled {'tee' if 'tee' in tags else 'non-TEE'}")


def _check_model(upstream: PublicUpstream, model: object) -> None:
    if upstream.models is not None and model not in upstream.models:
        raise ValueError(
            f"{upstream.error}; the upstream model must be exactly one of {', '.join(upstream.models)}, not {model!r}: "
            f"{upstream.name} also lists models that do not run in its own TEE, and aliases that can come to mean another model"
        )


def _routed_model(litellm_params: object) -> str | None:
    """The row's upstream id, as the router notes it with a call (``deployment``: ``openai/<id>``); None without a
    router (a health probe, whose row is checked before it). LiteLLM does not pass the model to a client builder."""
    values: Final = effective_params(litellm_params)
    for bucket in ("litellm_metadata", "metadata"):
        metadata = values.get(bucket)
        noted = metadata.get("deployment") if isinstance(metadata, Mapping) else None
        if isinstance(noted, str):
            return noted.removeprefix("openai/")
    return None


# NEAR AI resolves a model id it holds as an alias to another model, unless the request carries this header.
NO_ALIASING: Final = "x-no-aliasing"
# The provider that served, where an answer of NEAR AI names it.
SERVING_PROVIDER: Final = "x-serving-provider"
_PROVIDER_NAME: Final = re.compile(r"[A-Za-z0-9._-]{1,64}")
# A search the provider runs itself, by the type of the ``tools`` entry; dated types (web_search_20250305) included.
_PROVIDER_SEARCH: Final = re.compile(r"web_search(?:_\w+)?|web_context_search", re.I)
NO_PROVIDER_SEARCH: Final = ("A web search run by the model's provider is not available for this model. "
                             "Send a search tool of your own as a function, or leave the search out.")


def asks_for_provider_search(fields: Mapping[str, Any]) -> bool:
    """Whether a call or a request body asks for a search the provider runs. A function tool, whatever its name, does not."""
    tools: Final = fields.get("tools")
    kinds: Final = [tool.get("type") for tool in tools if isinstance(tool, Mapping)] if isinstance(tools, (list, tuple)) else []
    more: Final = fields.get("extra_body")  # of a call: members LiteLLM adds to the body
    return (fields.get("web_search_options") is not None
            or any(isinstance(kind, str) and _PROVIDER_SEARCH.fullmatch(kind) for kind in kinds)
            or (isinstance(more, Mapping) and asks_for_provider_search(more)))


def pinned_refusal(request: httpx.Request, upstream: PublicUpstream, row_model: str | None) -> httpx.Response | None:
    """Prepare a request to an upstream with a list of models, at the last step before it leaves.

    Sets ``x-no-aliasing: true``, whatever the caller or the row put there. None when the body names the row's
    model, a listed one, and asks for no search the provider would run; else the answer the client library gets
    instead: the request is not sent.
    """
    request.headers[NO_ALIASING] = "true"
    try:
        body = json.loads(request.content)
    except (httpx.RequestNotRead, ValueError):  # a form or a file, or no JSON
        body = None
    model: Final = body.get("model") if isinstance(body, dict) else None
    if not (isinstance(model, str) and model in (upstream.models or ()) and row_model in (None, model)):
        message, code = "The request was not sent: it names no model, or another model than this one.", "model_not_pinned"
    elif asks_for_provider_search(body):
        message, code = NO_PROVIDER_SEARCH, "search_not_available"
    else:
        return None
    return httpx.Response(400, headers={"x-should-retry": "false"}, request=request, json={
        "error": {"message": message, "type": "invalid_request_error", "code": code}})


def other_provider(response: httpx.Response, upstream: PublicUpstream) -> str | None:
    """The serving provider an answer names when it is not the upstream; None when it is, or when none is named."""
    named: Final = (name.strip() for name in response.headers.get_list(SERVING_PROVIDER, split_commas=True))
    other: Final = next((name for name in named if name.lower() != upstream.origin), None)
    return other if other is None or _PROVIDER_NAME.fullmatch(other) else "unreadable"


def other_provider_refusal(request: httpx.Request, response: httpx.Response, upstream: PublicUpstream,
                           row_model: str | None) -> httpx.Response | None:
    """The failure the client library gets instead of an answer that names another serving provider, so that the
    order fallback asks the group's next provider; else None."""
    other: Final = other_provider(response, upstream)
    if other is None:
        return None
    logging.getLogger("LiteLLM Proxy").warning(
        "kubetee: an answer for a row of %s was not used: model=%s serving provider=%s", upstream.name, row_model or "-", other)
    message: Final = "The answer was not used: it does not come from this model's provider."
    return httpx.Response(502, headers={"x-should-retry": "false"}, request=request, json={
        "error": {"message": message, "type": "upstream_error", "code": "other_serving_provider"}})


CONNECT_SECONDS: Final = 10.0


def connect_in_time(request: httpx.Request) -> None:
    """At most ``CONNECT_SECONDS`` for the connection; every other limit stays the caller's. LiteLLM has one limit for all
    of them, as long as an answer may take: a host that lets connections time out would hold the request that long."""
    limits: Final = dict(request.extensions.get("timeout") or {})
    given: Final = limits.get("connect")
    limits["connect"] = CONNECT_SECONDS if given is None else min(given, CONNECT_SECONDS)
    request.extensions = {**request.extensions, "timeout": limits}


class PinnedModelTransport(httpx.AsyncHTTPTransport):
    """The transport of a row whose upstream has a list of models (``pinned_refusal``, ``other_provider_refusal``)."""

    def __init__(self, *, upstream: PublicUpstream, row_model: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pin: Final = (upstream, row_model)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        refused: Final = pinned_refusal(request, *self._pin)
        if refused is not None:
            return refused
        connect_in_time(request)
        response: Final = await super().handle_async_request(request)
        failed: Final = other_provider_refusal(request, response, *self._pin)
        if failed is None:
            return response
        await response.aclose()
        return failed


class PinnedModelSyncTransport(httpx.HTTPTransport):
    """``PinnedModelTransport`` for the sync client."""

    def __init__(self, *, upstream: PublicUpstream, row_model: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pin: Final = (upstream, row_model)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        refused: Final = pinned_refusal(request, *self._pin)
        if refused is not None:
            return refused
        response: Final = super().handle_request(request)
        failed: Final = other_provider_refusal(request, response, *self._pin)
        if failed is None:
            return response
        response.close()
        return failed


class NearTransport(PinnedModelTransport):
    """The transport of a NEAR AI row with ``KUBETEE_NEAR_EVIDENCE=record|enforce`` (``kubetee_near_evidence``). The
    server's own health checks carry no client's text: they are sent as with ``off``, and so are those a caller starts,
    except with ``enforce``."""

    def __init__(self, *, api_key: str | None, verify: ssl.SSLContext, **pin: Any) -> None:
        self._enforce: Final = kubetee_near_evidence.MODE == kubetee_near_evidence.ENFORCE
        if self._enforce:  # a connection for each request: the handshake compares the key for that request
            super().__init__(verify=kubetee_near_evidence.checked_tls(verify), limits=httpx.Limits(max_keepalive_connections=0), **pin)
        else:
            super().__init__(verify=verify, **pin)
        self._plain: Final = functools.partial(PinnedModelTransport, **pin)
        self._exchanges: Final = kubetee_near_evidence.Exchanges(api_key=api_key, note=kubetee_aci_evidence.note_exchange)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if kubetee_redpill_receipts._passes_as_probe(self._enforce):
            if not self._enforce:
                return await super().handle_async_request(request)
            plain: Final = self._plain(verify=ssl.create_default_context(cafile=certifi.where()))
            try:
                response: Final = await plain.handle_async_request(request)
            except BaseException:
                await plain.aclose()
                raise
            response.stream = _ThenClosed(response.stream, plain)  # type: ignore[arg-type]
            return response
        refused: Final = pinned_refusal(request, *self._pin)
        if refused is not None:
            self._exchanges.refused(request)
            return refused
        connect_in_time(request)
        return await self._exchanges.send(request, super(PinnedModelTransport, self).handle_async_request,
                                          lambda answer: other_provider_refusal(request, answer, *self._pin))


class _ThenClosed(httpx.AsyncByteStream):
    """A body whose transport is closed with it."""

    def __init__(self, inner: httpx.AsyncByteStream, transport: httpx.AsyncBaseTransport) -> None:
        self._inner: Final = inner
        self._transport: Final = transport

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            yield chunk

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            await self._transport.aclose()


class NearSyncTransport(PinnedModelSyncTransport):
    """The sync client has no check: with ``enforce`` it sends nothing but the server's own health checks."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if kubetee_near_evidence.MODE == kubetee_near_evidence.ENFORCE and not kubetee_redpill_receipts._passes_as_probe(True):
            return kubetee_near_evidence.not_sent(request)
        return super().handle_request(request)


AROUND_THE_CLIENT: Final = ("This endpoint is not available for this model: its requests are sent as chat completions "
                            "and completions only.")


def _goes_to_a_list(kwargs: Mapping[str, Any]) -> bool:
    """Whether a call goes to an upstream with a list of models."""
    host: Final = _host(kwargs.get("api_base"))
    return any(upstream.host == host for upstream in UPSTREAMS if upstream.models is not None)


def goes_around_the_client(kwargs: Mapping[str, Any], call_type: object) -> bool:
    """Whether LiteLLM would send this call to an upstream with a list of models without the client built here.

    The Responses API, where LiteLLM also sends ``/v1/messages``, and most other routes use an HTTP client of
    LiteLLM's own, which sets no ``x-no-aliasing``. A Responses call on a row with ``use_chat_completions_api``
    becomes a chat completion and comes through here again as one.
    """
    if not _goes_to_a_list(kwargs):
        return False
    name: Final = str(getattr(call_type, "value", call_type))
    return name not in kubetee_chutes_e2ee.CARRIED_CALL_TYPES and not (
        name == kubetee_chutes_e2ee.BRIDGED_CALL_TYPE and kwargs.get(kubetee_chutes_e2ee.BRIDGE_FIELD) is True)


def needs_public_client(api_base: object, litellm_params: object) -> bool:
    """Whether a client is built, or refused, here: the address is an outside provider's, or the row's own tags name one."""
    info: Final = litellm_params.get("model_info") if isinstance(litellm_params, Mapping) else None
    tags: Final = deployment_tags({"model_info": info})
    host: Final = _host(api_base)
    return any(upstream.host == host or upstream.origin_tag in tags for upstream in UPSTREAMS)


def build_public_upstream_client(*, is_async: bool, api_base: str, api_key: str | None = None,
                                 timeout: Any = 600, max_retries: int = 2,
                                 organization: str | None = None,
                                 litellm_params: Any = None, model: object = None, **_: Any):
    upstream = next((candidate for candidate in UPSTREAMS if candidate.host == _host(api_base)), None)
    upstream = upstream or upstream_for(litellm_params, api_base) or REDPILL
    if upstream_for(litellm_params, api_base) is not upstream or resolve_upstream_api_base(
        upstream, litellm_params, api_base,
    ) is None:
        raise ValueError(upstream.error)
    # LiteLLM names its text-completion route of the same provider "text-completion-openai".
    _check_address_fields(upstream.error, effective_params(litellm_params), "openai", "text-completion-openai")
    _check_tee_label(upstream, deployment_tags(litellm_params), model)
    row_model: Final = model if model is not None else _routed_model(litellm_params)
    if row_model is not None:
        _check_model(upstream, row_model)
    context = ssl.create_default_context(cafile=certifi.where())
    if upstream is REDPILL and kubetee_redpill_receipts.mode() != "off":
        # Captures the exact bytes and the x-receipt-id of each covered exchange and verifies its signed
        # receipt (kubetee_redpill_receipts, KUBETEE_REDPILL_RECEIPTS=off|observe|enforce, default observe).
        if is_async:
            http = httpx.AsyncClient(transport=kubetee_redpill_receipts.ReceiptCapturingTransport(
                verify=context, api_key=api_key, note=kubetee_aci_evidence.note_exchange))
        else:
            http = httpx.Client(transport=kubetee_redpill_receipts.UncoveredSyncTransport(verify=context))
    elif upstream is PHALA and is_async and kubetee_provider_evidence.MODE != kubetee_provider_evidence.OFF:
        # KUBETEE_PROVIDER_EVIDENCE=on: the same service signs the same receipts under Phala's name. They are
        # captured here and read only when a client asks for the evidence (kubetee_aci_evidence).
        http = httpx.AsyncClient(transport=kubetee_redpill_receipts.ReceiptCapturingTransport(
            verify=context, api_key=api_key, enforce=False, on_demand=True, note=kubetee_aci_evidence.note_exchange))
    elif upstream.models is not None:
        pin: Final = {"upstream": upstream, "row_model": row_model, "verify": context}
        if upstream is NEAR and kubetee_near_evidence.MODE != kubetee_near_evidence.OFF:
            http = (httpx.AsyncClient(transport=NearTransport(api_key=api_key, **pin)) if is_async
                    else httpx.Client(transport=NearSyncTransport(**pin)))
        else:
            http = (httpx.AsyncClient(transport=PinnedModelTransport(**pin)) if is_async
                    else httpx.Client(transport=PinnedModelSyncTransport(**pin)))
    elif is_async:
        transport = httpx.AsyncHTTPTransport(verify=context)
        http = httpx.AsyncClient(transport=transport)
    else:
        http = httpx.Client(transport=httpx.HTTPTransport(verify=context))
    if upstream is CHUTES:
        # KUBETEE_CHUTES_E2EE record/enforce: a TEE row's requests are encrypted to an instance key
        # (kubetee_chutes_e2ee). Off, the default, keeps the client built above.
        http = kubetee_chutes_e2ee.http_client(
            is_async=is_async, tags=deployment_tags(litellm_params), api_key=api_key) or http
    cls = openai.AsyncOpenAI if is_async else openai.OpenAI
    return cls(api_key=api_key or "missing-key", base_url=api_base,
               timeout=timeout, max_retries=max_retries, organization=organization,
               http_client=http)


build_redpill_tee_client = build_public_upstream_client


# Providers for which LiteLLM sends a call with its own Rust HTTP client, inside this process: native Messages
# (litellm/rust_bridge/catalog.py, RULES), Bedrock transcription, and every OCR provider
# (rust/crates/inference-ocr/src/provider_config.rs). ``LITELLM_RUST`` does not turn it off. That client builds its
# TLS from its own library, so a connection it opens never meets ``ssl.create_default_context``: no east-west client
# certificate, and no check of the backend's key against its verified evidence (kubetee_backend_pin).
RUST_CLIENT_PROVIDERS: Final = frozenset(
    {
        "anthropic", "azure_ai", "bedrock", "bedrock_mantle", "vertex_ai",
        "aws_textract", "cohere", "mistral", "nace", "reducto",
    }
)
OWN_BACKEND_SUFFIX: Final = ".inference.kubetee.ai"  # kubetee_attestation._KUBETEE_INFERENCE_SUFFIX


def _names_own_backend(address: object) -> bool:
    """Whether an address, or the variable an ``os.environ/`` pointer names, is one of KubeTEE's own backends."""
    if isinstance(address, str) and address.startswith("os.environ/"):
        address = os.environ.get(address.removeprefix("os.environ/"))
    host = _host(address)
    return host is not None and host.lower().rstrip(".").endswith(OWN_BACKEND_SUFFIX)


def refuse_rust_client_row(values: Mapping) -> None:
    """Refuse a row that points a provider of LiteLLM's Rust client at one of KubeTEE's own backends.

    A stored credential can hold the address, and can be edited after the row is checked, so a row of such a
    provider that names one writes its own ``api_base``: LiteLLM takes from a credential only what the row lacks,
    and ``api_base`` wins over every other address. The addresses LiteLLM reads from the pod's environment are
    not checked here: the measured policy pins that environment.
    """
    # Every field, not a list of names: Bedrock also takes its address from aws_bedrock_runtime_endpoint.
    own_backend = any(_names_own_backend(value) for value in values.values())
    address_in_credential = bool(values.get("litellm_credential_name")) and not values.get("api_base")
    if not own_backend and not address_in_credential:
        return
    model = values.get("model")
    named = {values.get("custom_llm_provider"), model.split("/", 1)[0] if isinstance(model, str) else None}
    if isinstance(model, str):
        from litellm import get_llm_provider

        try:
            named.add(get_llm_provider(model=model, custom_llm_provider=values.get("custom_llm_provider"))[1])
        except Exception:  # noqa: BLE001, S110  # a model name without a known provider: LiteLLM refuses it itself
            pass
    refused = sorted(name for name in named if isinstance(name, str) and name.lower() in RUST_CLIENT_PROVIDERS)
    if refused and not own_backend:
        raise ValueError(
            f"a deployment of the {refused[0]} provider that uses a stored credential must write its own api_base: "
            "the credential could name a KubeTEE backend, which LiteLLM's client for this provider must not call"
        )
    if refused:
        raise ValueError(
            f"a deployment on a KubeTEE backend cannot use the {refused[0]} provider: LiteLLM calls it with a client "
            "the gateway's connection checks do not cover. Use hosted_vllm/ or openai/."
        )


def refuse_mirror_row(values: Mapping) -> None:
    """Refuse ``silent_model``: LiteLLM sends a copy of every request to the groups it names, in the background.

    The copy runs under the other group's name, so a prompt for a "-tee" model could reach a row that is not TEE
    without ``kubetee_attestation.refuse_non_tee_row`` seeing a "-tee" group, and the caller would never know.
    """
    if values.get("silent_model") is not None:
        raise ValueError("silent_model is refused: it sends a copy of the request to another model group")


def validate_public_upstream_deployment(params: Mapping | Any, model_info: Mapping | Any = None) -> None:
    values = effective_params(params)
    refuse_rust_client_row(values)
    refuse_mirror_row(values)
    info = dict(values.get("model_info") or {})
    if model_info:
        info.update(effective_params(model_info))
    values["model_info"] = info
    tags = deployment_tags(values)
    upstream = row_upstream(values)
    model = values.get("model")
    if _is_image_row(values):
        # A Chutes image chute (kubetee_chutes_image): its own host and path, TEE chutes only. Never
        # a row of another upstream, and never a row without the Chutes origin tag.
        if upstream is not CHUTES:
            raise ValueError(kubetee_chutes_image.ROW_ERROR)
        kubetee_chutes_image.validate_row_endpoint(values, tags, CHUTES.origin_tag)
        _check_address_fields(kubetee_chutes_image.ROW_ERROR, values, kubetee_chutes_image.PROVIDER)
    else:
        if upstream is None:
            return
        if resolve_upstream_api_base(upstream, values, values.get("api_base")) is None:
            raise ValueError(upstream.error)
        if not isinstance(model, str) or not model.startswith("openai/") or not model.removeprefix("openai/").strip("/"):
            raise ValueError(f"{upstream.error}; internal provider must be native openai/<any-upstream-model>")
        _check_address_fields(upstream.error, values, "openai")
        _check_tee_label(upstream, tags, model.removeprefix("openai/"))
        _check_model(upstream, model.removeprefix("openai/"))
    # The management API persists only os.environ/<KEY_ENV>. LiteLLM's Router
    # resolves that same pointer from the validated environment before passing
    # its deployment to get_litellm_params. Do not treat it as raw admin input:
    # after the config/router trust boundary below, the only raw key accepted is
    # the one from that exact environment variable.
    pointer = f"os.environ/{upstream.key_env}"
    api_key = values.get("api_key")
    credential_source = values.pop("_redpill_credential_source", None)
    environment_key = os.environ.get(upstream.key_env)
    if not environment_key and credential_source == "runtime":
        raise ValueError(f"{upstream.error}; {upstream.key_env} must come from pod Secret env")
    if (api_key not in ((pointer, environment_key) if credential_source == "runtime" else (pointer,))
            or "default" in tags):
        raise ValueError(upstream.error)
    # The row asks for no retry of a failed call: the router's retry budget for it is 0 (the row's own
    # num_retries wins over router_settings.num_retries). Another provider of the same model is reached
    # only through LiteLLM's order fallback inside the row's own group (``litellm_params.order``, cheapest
    # provider first; decision 2026-12-20), and kubetee_attestation.refuse_non_tee_row keeps every row a
    # "-tee" group can reach TEE. A row's fallback lists, below, could name another group: refused.
    if values.get("num_retries") != 0:
        raise ValueError(f"{upstream.error}; num_retries must be 0: the row asks for no retry of a failed call")
    if upstream.access_group is not None and list(info.get("access_groups") or []) != [upstream.access_group]:
        raise ValueError(f"{upstream.error}; access_groups must be exactly ['{upstream.access_group}']")
    if info.get("upstream_tracking") != "receipt-forwarded-unverified":
        raise ValueError(f"{upstream.error}; upstream_tracking must be receipt-forwarded-unverified")
    if info.get("allow_fail_open") is not False:
        raise ValueError(f"{upstream.error}; allow_fail_open must be false")
    for forbidden in ("allow_fallbacks", "fallbacks", "context_window_fallbacks", "content_policy_fallbacks"):
        if values.get(forbidden):
            raise ValueError(f"{upstream.error}; no automatic fallback to another model group")


validate_redpill_deployment: Final = validate_public_upstream_deployment


def validate_redpill_config(config: Mapping, *, resolved: bool = False) -> None:
    for deployment in config.get("model_list") or []:
        params = effective_params(deployment.get("litellm_params") or {})
        if resolved:
            params["_redpill_credential_source"] = "runtime"
        validate_public_upstream_deployment(params, deployment.get("model_info"))


# The tags of the deployment a health probe is running for, read by the ahealth_check wrapper.
_PROBE_ROW_TAGS: Final[contextvars.ContextVar[tuple[str, ...] | None]] = contextvars.ContextVar(
    "kubetee_redpill_probe_row_tags", default=None,
)


def is_public_upstream_row(params: Mapping, info: Mapping) -> bool:
    """The rows ``validate_public_upstream_deployment`` governs: an upstream origin tag, an upstream host as any
    of its addresses, or a Chutes image row (``kubetee_chutes_image``)."""
    tags = deployment_tags({**params, "model_info": info})
    hosts = {_host(address) for address in row_addresses(params)}
    return _is_image_row(params) or any(
        upstream.origin_tag in tags or upstream.host in hosts for upstream in UPSTREAMS
    )


is_redpill_row: Final = is_public_upstream_row


def apply_redpill_probe_tags() -> bool:
    """Give health probes of RedPill rows the row's own tags, and refuse invalid rows before any request.

    Upstream ``_run_model_health_check`` replaces a row's ``model_info`` with ``{"mode": ...}`` (or drops
    it), so the transport guard saw no tags and every valid RedPill row was reported unhealthy. The
    probe now carries the row's ``model_info.tags``, the same source a routed request uses, and the
    guard in ``build_redpill_tee_client`` decides exactly as it does for that request. A RedPill row
    that fails the registration policy is reported unhealthy with the guard's error and is not sent.
    Rows that are not RedPill rows are probed unchanged.
    """
    import litellm
    from litellm.proxy import health_check

    original_run = health_check._run_model_health_check
    if not getattr(original_run, "_kubetee_probe_tags", False):
        async def guarded_run(model: Any, *args: Any, **kwargs: Any) -> Any:
            raw_params = model.get("litellm_params") if isinstance(model, Mapping) else None
            raw_info = model.get("model_info") if isinstance(model, Mapping) else None
            params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
            info = dict(raw_info) if isinstance(raw_info, Mapping) else {}
            if not is_redpill_row(params, info):
                return await original_run(model, *args, **kwargs)
            try:
                validate_redpill_deployment({**params, "_redpill_credential_source": "runtime"}, info)
            except ValueError as error:
                refused = litellm.InternalServerError(
                    message=str(error), model=str(params.get("model") or ""), llm_provider="openai",
                )
                return {"error": str(refused), "exception": refused}
            row_tags = info.get("tags")
            tags = tuple(tag for tag in row_tags if isinstance(tag, str)) if isinstance(row_tags, (list, tuple)) else ()
            token = _PROBE_ROW_TAGS.set(tags)
            # The server's own probe: its answer never reaches a client, so it fetches no receipt in any mode.
            probe = kubetee_redpill_receipts.PROBE.set(kubetee_redpill_receipts.SERVER_PROBE)
            try:
                return await original_run(model, *args, **kwargs)
            finally:
                kubetee_redpill_receipts.PROBE.reset(probe)
                _PROBE_ROW_TAGS.reset(token)
        guarded_run._kubetee_probe_tags = True
        health_check._run_model_health_check = guarded_run

    original_check = litellm.ahealth_check
    if not getattr(original_check, "_kubetee_probe_tags", False):
        async def guarded_check(model_params: dict, *args: Any, **kwargs: Any) -> Any:
            tags = _PROBE_ROW_TAGS.get()
            if tags is not None:
                info = model_params.get("model_info")
                model_params = {**model_params, "model_info": {**(info if isinstance(info, Mapping) else {}), "tags": list(tags)}}
            # Outside the background probe this is a caller's /health/test_connection: its answer goes back to the
            # caller, so it skips the receipt check in observe only (kubetee_redpill_receipts.CALLER_PROBE).
            kind = kubetee_redpill_receipts.PROBE.get() or kubetee_redpill_receipts.CALLER_PROBE
            probe = kubetee_redpill_receipts.PROBE.set(kind)
            try:
                return await original_check(model_params, *args, **kwargs)
            finally:
                kubetee_redpill_receipts.PROBE.reset(probe)
        guarded_check._kubetee_probe_tags = True
        litellm.ahealth_check = guarded_check
    return True


def is_row_delete(incoming_params: object, auth_kwargs: Mapping[str, Any]) -> bool:
    """Whether a ``can_user_make_model_call`` call is ``POST /model/delete`` removing a stored row.

    The registration policy governs what a row may say, so it applies to every write that creates
    or changes one. A delete writes nothing: ``delete_model`` submits only the row id, passes no
    incoming params, and removes the row from the DB and the router. Validating the stored row
    instead would always fail, because its ``litellm_params`` are encrypted at rest (the guard reads
    an encrypted ``api_base`` and ``api_key``), so a valid provider row could never be deleted.

    Only the exact shape upstream's delete call has is exempt: no incoming params, no incoming row,
    no member operation, and ``allow_missing_team`` set (the delete-only flag). Creates, ``/model/update``
    and ``PATCH /model/{id}/update`` always carry a member operation or an incoming row, so they keep
    every check. Upstream's own role checks still run on a delete: only a proxy admin, or the admin of
    the row's team, may delete. A provider row need not be blocked first: blocking is not an
    authorization barrier for the same admin, and a deleted row leaves the router at once.
    """
    return (
        incoming_params is None
        and auth_kwargs.get("allow_missing_team") is True
        and auth_kwargs.get("member_operation") is None
        and auth_kwargs.get("incoming_model_params") is None
    )


def refuse_router_row(litellm_params: Any, model_info: Any) -> None:
    """The registration policy for a deployment the router is about to serve.

    The router may hold the key as the ``os.environ/<KEY_ENV>`` pointer or, once the proxy or
    the router resolved it, as that variable's value: both are accepted, nothing else is.
    """
    values = dict(effective_params(litellm_params))
    values["_redpill_credential_source"] = "runtime"
    validate_redpill_deployment(values, model_info or {})


# Where LiteLLM's Rust router core validates each deployment it builds (upstream v1.115.1):
# ``HostRegistry._build_validate(self, build, index, step)``. Every registration reaches it:
# ``Router(model_list=...)`` and ``set_model_list`` (``build.path == "create"``, the entry from
# ``HostRegistry._build_entry``), and ``add_deployment`` and ``apply(ChangeSet(upsert=[...]))``
# (``build.path == "add"``, ``build.deployment``). The proxy loads its database rows through
# ``apply`` (``ProxyConfig._add_deployment``), which never calls ``Router.upsert_deployment``.
# A refusal raised there follows the router's own rule for an invalid deployment: skipped with
# ``ignore_invalid_deployments`` (as the proxy builds its router), raised otherwise.
REGISTRY_MODULE: Final = "litellm.router_rust.surface.registry"
_BUILD_VALIDATE_PARAMETERS: Final = ("self", "build", "index", "step")


def _unwrapped(cls: type, name: str) -> object:
    member = inspect.getattr_static(cls, name, None)
    return getattr(member, "_redpill_original", member)


def registry_seam() -> type:
    """Upstream's ``HostRegistry``, checked for every member the build-step guard uses.

    Raises ``RuntimeError`` when a base moved or renamed one of them: the guard is never
    silently left off a path the proxy registers rows through.
    """
    try:
        registry = importlib.import_module(REGISTRY_MODULE)
        host = registry.HostRegistry
        build_fields = {field.name for field in dataclasses.fields(registry._Build)}
        entry_fields = {field.name for field in dataclasses.fields(registry._BuildEntry)}
    except (ImportError, AttributeError, TypeError) as error:
        raise RuntimeError(
            f"redpill_tee: upstream {REGISTRY_MODULE} no longer has HostRegistry, _Build and _BuildEntry: {error}"
        ) from error
    step = _unwrapped(host, "_build_validate")
    if not inspect.isfunction(step) or tuple(inspect.signature(step).parameters) != _BUILD_VALIDATE_PARAMETERS:
        raise RuntimeError(
            "redpill_tee: upstream HostRegistry._build_validate(self, build, index, step) is missing or changed"
        )
    for name in ("_build_entry", "replace_model_list"):
        if not inspect.isfunction(_unwrapped(host, name)):
            raise RuntimeError(f"redpill_tee: upstream HostRegistry.{name} is missing")
    if not {"path", "deployment"} <= build_fields or not {"litellm_params", "model_info"} <= entry_fields:
        raise RuntimeError(
            "redpill_tee: upstream _Build (path, deployment) or _BuildEntry (litellm_params, model_info) changed"
        )
    return host


def apply_registry_row_guard() -> None:
    """Refuse a row that breaks the registration policy wherever the router builds deployments."""
    host = registry_seam()
    original_step = host._build_validate
    if not getattr(original_step, "_redpill_guard", False):
        def guarded_step(self: Any, build: Any, index: int, step: Mapping[str, object]) -> Mapping[str, object]:
            # Before upstream validates the row, so a refused row registers nothing (pricing included).
            if build.path == "add":
                if build.deployment is not None:
                    refuse_router_row(build.deployment.litellm_params, build.deployment.model_info)
            else:
                entry = self._build_entry(build, index)  # the entry upstream already took for this step
                refuse_router_row(entry.litellm_params, entry.model_info)
            return original_step(self, build, index, step)
        guarded_step._redpill_guard = True
        guarded_step._redpill_original = original_step
        host._build_validate = guarded_step

    original_replace = host.replace_model_list
    if not getattr(original_replace, "_redpill_guard", False):
        def guarded_replace(self: Any, model_list: Any) -> Any:
            # ``router.model_list = [...]`` swaps the list in without a build; check every entry first.
            for entry in model_list:
                if isinstance(entry, Mapping):
                    refuse_router_row(entry.get("litellm_params"), entry.get("model_info"))
                else:
                    refuse_router_row(getattr(entry, "litellm_params", None), getattr(entry, "model_info", None))
            return original_replace(self, model_list)
        guarded_replace._redpill_guard = True
        guarded_replace._redpill_original = original_replace
        host.replace_model_list = guarded_replace


def apply_text_completion_clients() -> None:
    """Text completions (``/v1/completions``) use the clients of chat completions, streamed or not.

    A row of an outside provider gets that provider's client, with its row checks and receipts; every other row
    gets the client factory chat completions use. ``kubetee_chutes_e2ee.install_guards`` wraps the same two
    names afterwards.
    """
    from litellm.llms.openai.common_utils import BaseOpenAILLM
    from litellm.llms.openai.completion import handler as text

    for name, is_async, http_client in (
        ("build_openai_client", False, BaseOpenAILLM.get_sync_http_client),
        ("build_async_openai_client", True, BaseOpenAILLM.get_async_http_client),
    ):
        original = getattr(text, name)
        inner = original
        while inner is not None and not getattr(inner, "_redpill_guard", False):
            inner = getattr(inner, "_kubetee_original", None)
        if inner is not None:
            continue  # in place, alone or under the encrypted transport's guard

        @functools.wraps(original)
        def guarded_builder(*, _original: Any = original, _is_async: bool = is_async,
                            _http_client: Any = http_client, **kwargs: Any) -> Any:
            if not needs_public_client(kwargs.get("api_base"), kwargs.get("litellm_params")):
                return _original(**{**kwargs, "static_key_http_client_factory": _http_client})
            given = {key: value for key, value in kwargs.items() if key != "static_key_http_client_factory"}
            if given.get("max_retries") is None:
                given.pop("max_retries", None)
            return build_redpill_tee_client(is_async=_is_async, **given)
        guarded_builder._redpill_guard = True
        setattr(text, name, guarded_builder)


def assert_text_completion_clients() -> None:
    """Raise unless text completions get their clients from the builders above."""
    from litellm.llms.openai.completion import handler as text

    source: Final = inspect.getsource(text.OpenAITextCompletion)

    def other_factory() -> None:
        raise RuntimeError("redpill_tee: text completions do not use the clients of chat completions")

    row: Final = {"model_info": {"tags": [PHALA.origin_tag, "tee"]}}
    for name, is_async in (("build_openai_client", False), ("build_async_openai_client", True)):
        if source.count(f"else {name}(") != 2:  # a whole answer and a stream
            raise RuntimeError(f"redpill_tee: LiteLLM's text-completion handler no longer builds its clients with {name}")
        for api_base, params in ((PHALA.api_base, row), ("https://probe.invalid/v1", {})):
            client = getattr(text, name)(api_key="assert-installed", api_base=api_base, timeout=5.0, max_retries=0,
                                         organization=None, litellm_params=params, static_key_http_client_factory=other_factory)
            asyncio.run(client.close()) if is_async else client.close()


def apply_redpill_tee_trust() -> bool:
    """Activate from the startup hook, before Router creation/import."""
    from litellm.litellm_core_utils import get_litellm_params
    original_get_params = get_litellm_params.get_litellm_params
    if not getattr(original_get_params, "_redpill_guard", False):
        def guarded_get_params(**kwargs: Any) -> dict:
            result = original_get_params(**kwargs)
            metadata = kwargs.get("litellm_metadata") or kwargs.get("metadata") or {}
            # Router helpers pass model_info directly, not inside metadata.
            info = kwargs.get("model_info") or metadata.get("model_info") or {}
            if info:
                result["model_info"] = info
            return result
        guarded_get_params._redpill_guard = True
        guarded_get_params._redpill_original = original_get_params
        get_litellm_params.get_litellm_params = guarded_get_params

    apply_text_completion_clients()

    original_get_client = OpenAIChatCompletion._get_openai_client
    if not getattr(original_get_client, "_redpill_guard", False):
        def guarded_get_client(self: Any, *args: Any, **kwargs: Any) -> Any:
            if needs_public_client(kwargs.get("api_base"), kwargs.get("litellm_params")):
                return build_redpill_tee_client(**kwargs)
            return original_get_client(self, *args, **kwargs)
        guarded_get_client._redpill_guard = True
        OpenAIChatCompletion._get_openai_client = guarded_get_client
    # KUBETEE_PROVIDER_EVIDENCE=on only: text completions on Phala's and RedPill's hosts get this client as well.
    kubetee_aci_evidence.install_text_client(lambda **kwargs: build_redpill_tee_client(**kwargs))
    # KUBETEE_CHUTES_E2EE record/enforce only: text completions on Chutes' host get this client as well, and
    # call types LiteLLM sends through other clients are refused on a Chutes TEE row. Off installs nothing.
    kubetee_chutes_e2ee.install_guards(lambda **kwargs: build_redpill_tee_client(**kwargs))

    import litellm.proxy.proxy_server as proxy
    from litellm.router import Router
    # The deprecated single-row writes refuse before the router is asked at all. They do not
    # cover the proxy's database rows, which arrive through Router.apply: the build-step guard
    # below does, and every other registration path with them.
    for method_name in ("upsert_deployment", "add_deployment"):
        original = getattr(Router, method_name)
        if not getattr(original, "_redpill_guard", False):
            def guarded(self: Any, deployment: Any, _original: Any = original) -> Any:
                refuse_router_row(deployment.litellm_params, deployment.model_info)
                return _original(self, deployment)
            guarded._redpill_guard = True
            setattr(Router, method_name, guarded)
    apply_registry_row_guard()

    original_get_config = proxy.ProxyConfig.get_config
    if not getattr(original_get_config, "_redpill_guard", False):
        async def guarded_config(self: Any, *args: Any, **kwargs: Any) -> Any:
            config = await original_get_config(self, *args, **kwargs)
            validate_redpill_config(config, resolved=True)
            return config
        guarded_config._redpill_guard = True
        proxy.ProxyConfig.get_config = guarded_config

    # v1.110.0 DB writes: wrap the upstream auth seam and persistence helpers,
    # never replace the core management endpoint implementation.
    from litellm.proxy.common_utils.credential_hydration import submitted_litellm_params
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
    from litellm.proxy.management_endpoints import model_management_endpoints as management
    from litellm.proxy.management_endpoints.model_management_endpoints import ModelManagementAuthChecks

    def decrypt(value: Any, key: str) -> Any:
        return decrypt_value_helper(value=value, key=key, exception_type="proxy", return_original_value=True) if isinstance(value, str) else value

    original_write_check = ModelManagementAuthChecks.can_user_make_model_call
    if not getattr(original_write_check, "_redpill_guard", False):
        async def checked_write(model_params: Any, *args: Any, incoming_params: Any = None, **kwargs: Any) -> Any:
            if is_row_delete(incoming_params, kwargs):
                return await original_write_check(model_params, *args, incoming_params=incoming_params, **kwargs)
            patch =submitted_litellm_params(incoming_params) if hasattr(incoming_params, "model_dump") else dict(incoming_params or {})
            stored = dict(effective_params(model_params.litellm_params))
            info = dict(effective_params(model_params.model_info))
            patch_row = kwargs.get("incoming_model_params")
            patch_info = dict(effective_params(getattr(patch_row, "model_info", None)))
            for field in ("access_groups", "allow_fail_open", "upstream_tracking"):
                value = getattr(model_params.litellm_params, field, None)
                if value is not None:
                    info[field] = value
            for values in (patch, stored):
                for field in ("model", "base_url", "custom_llm_provider"):
                    if field in values:
                        values[field] = decrypt(values[field], field)
            validate_redpill_deployment({**stored, **patch, "model_info": {**info, **patch_info}})
            return await original_write_check(model_params, *args, incoming_params=patch, **kwargs)
        checked_write._redpill_guard = True
        ModelManagementAuthChecks.can_user_make_model_call = checked_write

    original_add = management.add_model_to_db
    if not getattr(original_add, "_redpill_guard", False):
        async def checked_add(model_params: Any, *args: Any, **kwargs: Any) -> Any:
            validate_redpill_deployment(model_params.litellm_params, model_params.model_info)
            return await original_add(model_params, *args, **kwargs)
        checked_add._redpill_guard = True
        management.add_model_to_db = checked_add

    original_update = management.update_db_model
    if not getattr(original_update, "_redpill_guard", False):
        def checked_update(db_model: Any, updated_patch: Any, *args: Any, **kwargs: Any) -> Any:
            stored = {key: decrypt(value, key) for key, value in effective_params(db_model.litellm_params).items()}
            patch = {key: decrypt(value, key) for key, value in effective_params(updated_patch.litellm_params).items()}
            info = {**effective_params(db_model.model_info), **effective_params(updated_patch.model_info)}
            validate_redpill_deployment({**stored, **patch}, info)
            if updated_patch.litellm_params is not None:
                for key, value in updated_patch.litellm_params.model_dump(exclude_unset=True).items():
                    if isinstance(value, str) and (plain := decrypt_value_helper(value=value, key=key)) is not None:
                        setattr(updated_patch.litellm_params, key, plain)
            return original_update(db_model, updated_patch, *args, **kwargs)
        checked_update._redpill_guard = True
        management.update_db_model = checked_update
    apply_public_decisions()
    apply_redpill_probe_tags()
    return True


PROBE_ROW_ID: Final = "kubetee-redpill-guard-probe"


def _probe_row() -> dict:
    """A row aimed at RedPill with its tags and URL but none of the rest of the policy: never served."""
    return {
        "model_name": PROBE_ROW_ID,
        "litellm_params": {"model": f"openai/{PROBE_ROW_ID}", "api_base": REDPILL.api_base, "api_key": PROBE_ROW_ID},
        "model_info": {"id": PROBE_ROW_ID, "tags": [REDPILL.origin_tag, "tee"]},
    }


def _probe_build_paths() -> None:
    """The probe row must be refused by a real router, both where it builds and where it upserts."""
    from litellm.router import Router
    from litellm.router_api import ChangeSet
    from litellm.types.router import Deployment

    attempts = {
        "Router.set_model_list": lambda router: router.set_model_list([_probe_row()]),
        "Router.apply(ChangeSet(upsert=...))": lambda router: router.apply(ChangeSet(upsert=[Deployment(**_probe_row())])),
    }
    for path, register in attempts.items():
        router = Router(model_list=[])
        try:
            try:
                register(router)
            except ValueError as error:
                if REDPILL.error not in str(error):
                    raise RuntimeError(f"redpill_tee: {path} refused the probe row for another reason: {error}") from error
            else:
                raise RuntimeError(f"redpill_tee: {path} accepted a RedPill row that breaks the registration policy")
            if PROBE_ROW_ID in router.registry().names(kind="ids"):
                raise RuntimeError(f"redpill_tee: {path} kept a refused RedPill row")
        finally:
            retire = getattr(router, "retire", None)
            if callable(retire):
                retire()


def assert_models_pinned() -> None:
    """Fail unless a row of an upstream with a list of models, its client and its call types are held to that list."""
    for upstream in (candidate for candidate in UPSTREAMS if candidate.models is not None):
        params = {"model_info": {"tags": [upstream.origin_tag, "tee"]}}
        listed, other = upstream.models[0], f"{upstream.models[0]}-other"
        build = functools.partial(build_public_upstream_client, api_base=upstream.api_base, litellm_params=params)
        for is_async, transport in ((True, PinnedModelTransport), (False, PinnedModelSyncTransport)):
            client = build(is_async=is_async, model=listed)
            pinned = isinstance(client._client._transport, transport)
            asyncio.run(client.close()) if is_async else client.close()
            if not pinned:
                raise RuntimeError(f"redpill_tee: the client for {upstream.name} does not hold requests to its list of models")
            try:
                build(is_async=is_async, model=other)
            except ValueError:
                continue
            raise RuntimeError(f"redpill_tee: a client for a model {upstream.name} may not serve is not refused")
        requests = {model: httpx.Request("POST", f"{upstream.api_base}/chat/completions", json={"model": model},
                                         headers={NO_ALIASING: "false"}) for model in (listed, other)}
        refused = {model: pinned_refusal(request, upstream, None) is not None for model, request in requests.items()}
        if refused != {listed: False, other: True} or requests[listed].headers.get_list(NO_ALIASING) != ["true"]:
            raise RuntimeError(f"redpill_tee: requests to {upstream.name} are not held to its list of models")
        search = httpx.Request("POST", f"{upstream.api_base}/chat/completions",
                               json={"model": listed, "tools": [{"type": "web_search"}]})
        answers = {name: httpx.Response(200, headers={SERVING_PROVIDER: name}) for name in (upstream.origin, "assert-installed")}
        named = [other_provider(answer, upstream) for answer in answers.values()]
        if pinned_refusal(search, upstream, None) is None or named != [None, "assert-installed"]:
            raise RuntimeError(f"redpill_tee: a search or an answer of another provider is not refused for {upstream.name}")
        call = {"api_base": upstream.api_base, **params}
        if not goes_around_the_client(call, "aresponses") or goes_around_the_client(call, "acompletion"):
            raise RuntimeError(f"redpill_tee: the call-type rule does not hold for {upstream.name}")


def assert_installed() -> None:
    """Fail unless every guard is in place, and the router really refuses a row that breaks the policy.

    ``kubetee-entrypoint.sh`` runs this in a fresh interpreter before the gateway starts: a base
    that moved an upstream symbol, or stopped calling a guarded one, stops the start.
    """
    kubetee_chutes_e2ee.assert_installed(build_public_upstream_client)
    kubetee_aci_evidence.assert_installed(build_public_upstream_client)
    kubetee_near_evidence.assert_installed(build_public_upstream_client, NearTransport, NearSyncTransport, NEAR.models[0])
    import litellm
    from litellm.litellm_core_utils import get_litellm_params
    from litellm.proxy import health_check
    from litellm.proxy import proxy_server as proxy
    from litellm.proxy.management_endpoints import model_management_endpoints as management
    from litellm.router import Router

    host = registry_seam()
    guards = {
        "OpenAIChatCompletion._get_openai_client": (OpenAIChatCompletion._get_openai_client, "_redpill_guard"),
        "get_litellm_params": (get_litellm_params.get_litellm_params, "_redpill_guard"),
        "Router.upsert_deployment": (Router.upsert_deployment, "_redpill_guard"),
        "Router.add_deployment": (Router.add_deployment, "_redpill_guard"),
        "HostRegistry._build_validate": (host._build_validate, "_redpill_guard"),
        "HostRegistry.replace_model_list": (host.replace_model_list, "_redpill_guard"),
        "ProxyConfig.get_config": (proxy.ProxyConfig.get_config, "_redpill_guard"),
        "ModelManagementAuthChecks.can_user_make_model_call": (
            management.ModelManagementAuthChecks.can_user_make_model_call, "_redpill_guard",
        ),
        "add_model_to_db": (management.add_model_to_db, "_redpill_guard"),
        "update_db_model": (management.update_db_model, "_redpill_guard"),
        "health_check._run_model_health_check": (health_check._run_model_health_check, "_kubetee_probe_tags"),
        "litellm.ahealth_check": (litellm.ahealth_check, "_kubetee_probe_tags"),
    }
    missing = [name for name, (patched, marker) in guards.items() if not getattr(patched, marker, False)]
    if missing:
        raise RuntimeError(f"redpill_tee: guard not installed in pid {os.getpid()}: {', '.join(missing)}")
    _probe_build_paths()
    assert_text_completion_clients()
    assert_models_pinned()
    kubetee_redpill_receipts.assert_installed(build_public_upstream_client, {
        "model_info": {"tags": [REDPILL.origin_tag, "tee"]},
    })
    assert_decisions_installed()


def stamp_charged_usage_cost(response: object) -> None:
    """Replace an upstream's own ``usage.cost`` with what the gateway charged for the response.

    RedPill answers with its price to KubeTEE in ``usage.cost`` and LiteLLM's non-streaming path returns it
    unchanged, while the client was charged the gateway's price (``response_cost``). Streams already carry
    the charge. The upstream figure stays in the hidden params for LiteLLM's own pricing passes.
    """
    usage: Final = getattr(response, "usage", None)
    hidden: Final = getattr(response, "_hidden_params", None)
    charge: Final = hidden.get("response_cost") if isinstance(hidden, dict) else None
    if getattr(usage, "cost", None) is None or isinstance(charge, bool) or not isinstance(charge, (int, float)):
        return
    usage_config: Final = getattr(usage, "model_config", None)
    if isinstance(usage_config, Mapping) and usage_config.get("frozen"):
        # A decisions answer's usage block is frozen: writing to it raised and turned the answer into an HTTP 500.
        # Never fail a response over this stamp. PublicSystemOneConfig drops the upstream's cost before it gets here.
        return
    stamp_litellm_bill_on_usage(response, usage, float(charge))


def _foreign_costs(block: BaseModel) -> list[str]:
    """The ``cost*`` members of an answer's block that LiteLLM passed on unread; ``cost`` is the gateway's charge."""
    return [name for name in block.model_extra or {} if name.startswith("cost") and name != "cost"]


def without_upstream_cost_fields(response: object) -> object:
    """``response`` as the client gets it: ``usage.cost`` (the gateway's charge) and no other ``cost*`` member.

    An outside provider can put its own charge to KubeTEE into ``usage`` under another name, and LiteLLM's
    non-streaming chat and text completions return every member they do not know. The spend rows are written
    from this same object after the answer, so the client gets a copy and the logged object stays as it is.
    """
    usage: Final = getattr(response, "usage", None)
    if not isinstance(response, BaseModel) or not isinstance(usage, BaseModel):
        return response
    if not _foreign_costs(response) and not _foreign_costs(usage):
        return response
    shown_usage: Final = usage.model_copy()
    shown: Final = response.model_copy(update={"usage": shown_usage})
    for block in (shown, shown_usage):
        for name in _foreign_costs(block):
            block.model_extra.pop(name)  # not delattr: a decisions answer's usage block is frozen
    return shown


# Rows tagged ``origin=saygm`` are sent without Anthropic ``cache_control`` marks on
# /v1/chat/completions, because that upstream refuses them. LiteLLM keeps the marks for an
# ``openai`` row whose api_base is not on openai.com
# (``OpenAIGPTConfig._should_preserve_cache_control_for_endpoint``), and no row setting removes
# them. Removed: on each message, each content part, each tool call and tool (and its
# ``function``), and a top-level ``cache_control``. Nothing else is changed, and the caller's own
# objects are copied, never edited.
_CACHE_MARK: Final = "cache_control"
_CHAT_COMPLETIONS_PATH: Final = "/chat/completions"


def _row_tags(model_info: object) -> tuple[str, ...]:
    """The served row's own tags (``litellm_params.tags``), read from the router by row id."""
    row_id: Final = model_info.get("id") if isinstance(model_info, Mapping) else None
    if not isinstance(row_id, str) or not row_id:
        return ()
    from litellm.proxy import proxy_server

    router: Final = getattr(proxy_server, "llm_router", None)
    row: Final = router.registry().deployment_dict(row_id) if router is not None else None
    params: Final = row.get("litellm_params") if isinstance(row, Mapping) else None
    tags: Final = params.get("tags") if isinstance(params, Mapping) else None
    return tuple(tag for tag in tags if isinstance(tag, str)) if isinstance(tags, (list, tuple)) else ()


def _request_path(kwargs: Mapping[str, object]) -> str:
    server: Final = kwargs.get("proxy_server_request")
    url: Final = server.get("url") if isinstance(server, Mapping) else None
    return urlsplit(url).path if isinstance(url, str) else ""


def _unmarked(item: object) -> object:
    """``item`` without its own ``cache_control`` key (a shallow copy), or ``item`` itself."""
    if isinstance(item, Mapping) and _CACHE_MARK in item:
        return {key: value for key, value in item.items() if key != _CACHE_MARK}
    return item


def _tool_unmarked(tool: object) -> object:
    """A tool, or a tool call, without its own mark or its ``function``'s."""
    tool = _unmarked(tool)
    function: Final = tool.get("function") if isinstance(tool, Mapping) else None
    if isinstance(function, Mapping) and _CACHE_MARK in function:
        tool = {**tool, "function": _unmarked(function)}
    return tool


def _message_unmarked(message: object) -> object:
    message = _unmarked(message)
    if not isinstance(message, Mapping):
        return message
    content: Final = message.get("content")
    if isinstance(content, list) and any(isinstance(part, Mapping) and _CACHE_MARK in part for part in content):
        message = {**message, "content": [_unmarked(part) for part in content]}
    calls: Final = message.get("tool_calls")
    if isinstance(calls, list):
        sent_calls = [_tool_unmarked(call) for call in calls]
        if any(a is not b for a, b in zip(sent_calls, calls)):
            message = {**message, "tool_calls": sent_calls}
    return message


def saygm_chat_without_cache_marks(kwargs: Mapping[str, object], call_type: object) -> dict[str, object] | None:
    """The provider call's kwargs without cache marks, for a row tagged origin=saygm on chat completions; else None."""
    if getattr(call_type, "value", call_type) not in ("acompletion", "completion"):
        return None
    if not _request_path(kwargs).endswith(_CHAT_COMPLETIONS_PATH):
        return None
    if SAYGM.origin_tag not in _row_tags(kwargs.get("model_info")):
        return None
    messages: Final = kwargs.get("messages")
    tools: Final = kwargs.get("tools")
    changed: dict[str, object] = {}
    if isinstance(messages, list):
        sent = [_message_unmarked(message) for message in messages]
        if any(a is not b for a, b in zip(sent, messages)):
            changed["messages"] = sent
    if isinstance(tools, list):
        sent_tools = [_tool_unmarked(tool) for tool in tools]
        if any(a is not b for a, b in zip(sent_tools, tools)):
            changed["tools"] = sent_tools
    if not changed and _CACHE_MARK not in kwargs:
        return None
    out: Final = {key: value for key, value in kwargs.items() if key != _CACHE_MARK}
    out.update(changed)
    return out


# Phala answers every call with the id of its signed receipt and the ACI keyset and version it was signed under.
# LiteLLM hands upstream headers on only as ``llm_provider-<name>`` (``process_response_headers``), and
# kubetee_error_text drops that whole prefix from every response, so a client never saw them. They are forwarded
# under their own names, only for a response that a row of the Phala upstream served, and only in a safe form.
# Forwarded, not verified: the gateway does not fetch or check the receipt.
PHALA_RECEIPT_HEADERS: Final = ("x-receipt-id", "x-aci-keyset-digest", "x-aci-version")
_RECEIPT_HEADER_VALUE: Final = re.compile(r"[A-Za-z0-9._:/+=-]{1,256}")


def _served_row(model_id: object) -> Mapping[str, object] | None:
    """The router's own record of the deployment that served, by its id."""
    if not isinstance(model_id, str) or not model_id:
        return None
    from litellm.proxy import proxy_server

    router: Final = getattr(proxy_server, "llm_router", None)
    row: Final = router.registry().deployment_dict(model_id) if router is not None else None
    return row if isinstance(row, Mapping) else None


def _served_upstream(hidden: Mapping[str, object], litellm_call_info: Mapping[str, object] | None) -> PublicUpstream | None:
    """The governed upstream of the row that served: the served row's tags and api_base, else the reported api_base."""
    info: Final = litellm_call_info or {}
    model_id: Final = info.get("model_id") or hidden.get("model_id")  # never the row tried first (kubetee_served)
    row: Final = _served_row(model_id)
    params: Final = row.get("litellm_params") if row is not None and isinstance(row.get("litellm_params"), Mapping) else {}
    row_info: Final = row.get("model_info") if row is not None and isinstance(row.get("model_info"), Mapping) else {}
    api_base: Final = info.get("api_base") or hidden.get("api_base") or params.get("api_base")
    return upstream_for({**params, "model_info": dict(row_info)}, api_base)


def phala_receipt_headers(
    response: object, litellm_call_info: Mapping[str, object] | None = None, data: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """Phala's receipt headers, under their own names, for a response a Phala row served; else nothing."""
    received: Final = kubetee_served.upstream_headers(data, response)
    if not received:
        return {}
    hidden: Final = kubetee_served.hidden_params(response)
    try:
        if _served_upstream(hidden, litellm_call_info) is not PHALA:
            return {}
    except ValueError:  # a row naming two origins is no one provider's
        return {}
    forwarded: Final = {}
    for name in PHALA_RECEIPT_HEADERS:
        value = received.get(name)
        if isinstance(value, str) and _RECEIPT_HEADER_VALUE.fullmatch(value):
            forwarded[name] = value
    return forwarded


# --- Decisions (System One) on Phala ----------------------------------------------------------------------------------
# Phala serves its decision models (``output_modalities`` "decisions", e.g. jaredpalmer/kev-4b) at one route only:
# ``POST https://inference.phala.com/v1/systemone``, with the System One body (``model``, ``state`` and ``questions``
# keyed by id; other fields are not forwarded), never ``/v1/decisions`` and never streamed. It answers with
# ``usage.cost``, its charge to KubeTEE, and the receipt headers above (docs.phala.com, API reference "System One",
# read 2026-12-22).
#
# A Phala row keeps the contract every public upstream has (``openai/<Phala model id>``, checked above). For such a row
# LiteLLM prepares a decisions call with ``OpenAIDecisionsConfig`` (the OpenAI shape, at ``/v1/decisions``) and sends it
# through its shared HTTP client on the gateway's private trust anchor, which cannot verify Phala's certificate
# (staging, 2026-12-22: CERTIFICATE_VERIFY_FAILED). Instead, a decisions call to an allow-listed upstream (Phala only)
# is prepared with ``PublicSystemOneConfig`` (System One at ``/v1/systemone``, both request shapes) and sent through a
# public Web-PKI client, TLS 1.3 at least and no redirects, after its tags, ``api_base`` and key are checked as a chat
# row's are. A decisions call to any other governed upstream (RedPill, Chutes, sayGM) is refused before a request is
# built, and LiteLLM's own config never reaches a governed host. A call to a host no upstream governs keeps LiteLLM's
# config, client and trust.
DECISIONS_UPSTREAMS: Final = (PHALA,)
# Where PublicSystemOneConfig keeps an answer's receipt headers until the response object exists (_format_response).
UPSTREAM_HEADERS_KEY: Final = "kubetee_upstream_headers"
# The api_base and kwargs of the decisions call being prepared (prepare_call), for get_decisions_provider_config.
_DECISIONS_CALL: Final[contextvars.ContextVar[tuple[object, Mapping[str, object]] | None]] = contextvars.ContextVar(
    "kubetee_decisions_call", default=None,
)


class PublicSystemOneConfig(BaseDecisionsConfig):
    """System One at ``<api_base host>/v1/systemone`` (``BaseDecisionsConfig.path``) for an allow-listed outside provider.

    Only what Phala forwards is sent: no images, safety identifier, prompt cache or system messages (the base refuses
    them, or drops them with ``drop_params``). The bearer key is the row's. The upstream's ``usage.cost`` (its charge
    to KubeTEE) is dropped, so the client is billed and shown only the row's price; its receipt headers are kept.
    """

    def unwrap_response(self, payload: object) -> object:
        usage: Final = payload.get("usage") if isinstance(payload, Mapping) else None
        if not isinstance(usage, Mapping) or "cost" not in usage:
            return payload
        return {**payload, "usage": {key: value for key, value in usage.items() if key != "cost"}}

    def transform_decisions_response(self, model: str, custom_llm_provider: str, raw_response: httpx.Response,
                                     request: Any) -> Any:
        response: Final = super().transform_decisions_response(model, custom_llm_provider, raw_response, request)
        received: Final = {name: raw_response.headers[name] for name in PHALA_RECEIPT_HEADERS if name in raw_response.headers}
        if not received:
            return response
        return dataclasses.replace(response, extra=MappingProxyType({**response.extra, UPSTREAM_HEADERS_KEY: received}))


def decisions_upstream(api_base: object, call_params: object) -> PublicUpstream | None:
    """The governed upstream a decisions call goes to: its row's origin tag, else the host its api_base names."""
    params: Final = effective_params(call_params if isinstance(call_params, Mapping) else {}, tags_only=True)
    return upstream_for(params, api_base)


def decisions_refusal(upstream: PublicUpstream) -> str:
    allowed: Final = ", ".join(candidate.name for candidate in DECISIONS_UPSTREAMS)
    return f"{upstream.name} serves no decisions models through this gateway (decisions go only to {allowed})"


def select_decisions_config(config: Any, api_base: object, call_params: object) -> Any:
    """The config a decisions call is prepared with: PublicSystemOneConfig for an allow-listed upstream's row,
    LiteLLM's own for a host no upstream governs. Raises ValueError for any other governed upstream."""
    from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig

    upstream: Final = decisions_upstream(api_base, call_params)
    if upstream is None:
        return config
    if upstream not in DECISIONS_UPSTREAMS:
        raise ValueError(decisions_refusal(upstream))
    if type(config) is not OpenAIDecisionsConfig:
        raise ValueError(f"{upstream.error}; internal provider must be native openai/<any-upstream-model>")
    return PublicSystemOneConfig()


def check_decisions_send(provider_config: object, api_base: object, api_key: object,
                         call_params: object) -> PublicUpstream | None:
    """Before a decisions request leaves: None when it goes to no governed upstream (LiteLLM's own client), else
    the allow-listed upstream it may reach through the public client. Raises ValueError for anything else.

    The same checks as a chat row's client: the row names the upstream with its tags and its exact api_base, and the
    key sent is the pod's own ``os.environ/<KEY_ENV>`` (never one from the request).
    """
    upstream: Final = decisions_upstream(api_base, call_params)
    ours: Final = isinstance(provider_config, PublicSystemOneConfig)
    if upstream is None:
        if ours:
            raise ValueError("the public System One client goes only to an allow-listed outside provider")
        return None
    if upstream not in DECISIONS_UPSTREAMS:
        raise ValueError(decisions_refusal(upstream))
    if not ours:
        raise ValueError(f"{upstream.error}; a decisions call to {upstream.name} is sent only as System One")
    params: Final = effective_params(call_params if isinstance(call_params, Mapping) else {}, tags_only=True)
    if resolve_upstream_api_base(upstream, params, api_base) is None:
        raise ValueError(upstream.error)
    key: Final = os.environ.get(upstream.key_env)
    if not key or not isinstance(api_key, str) or not hmac.compare_digest(api_key.encode(), key.encode()):
        raise ValueError(f"{upstream.error}; the key sent must be {upstream.key_env} from pod Secret env")
    return upstream


def _public_tls_context() -> ssl.SSLContext:
    context: Final = ssl.create_default_context(cafile=certifi.where())
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    return context


def public_decisions_client(*, is_async: bool) -> Any:
    """A LiteLLM HTTP handler on public Web-PKI (certifi), TLS 1.3 at least, no client certificate, no redirects.

    Built for one decisions call and closed after it, like the chat clients of these rows.
    """
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

    if is_async:
        return AsyncHTTPHandler(client=httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(verify=_public_tls_context()), follow_redirects=False))
    return HTTPHandler(client=httpx.Client(
        transport=httpx.HTTPTransport(verify=_public_tls_context()), follow_redirects=False))


def decisions_seam() -> dict[str, Any]:
    """The upstream decisions functions the guards stand in, checked; raises RuntimeError when a base moved one."""
    try:
        # By module path: the litellm package binds the names decisions and systemone to its functions.
        call = importlib.import_module("litellm.decisions.call")
        decisions_main = importlib.import_module("litellm.decisions.main")
        systemone_main = importlib.import_module("litellm.systemone.main")
        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
    except ImportError as error:
        raise RuntimeError(f"redpill_tee: upstream decisions modules moved: {error}") from error

    def parameters(function: object) -> tuple[str, ...]:
        function = getattr(function, "_redpill_original", function)
        return tuple(inspect.signature(function).parameters) if callable(function) else ()

    expected: Final = {
        "prepare_call": (parameters(getattr(call, "prepare_call", None)), {"api_base", "kwargs"}),
        "get_decisions_provider_config": (parameters(getattr(call, "get_decisions_provider_config", None)),
                                          {"model", "custom_llm_provider"}),
        "_format_response": (parameters(getattr(call, "_format_response", None)), {"response", "call"}),
        "BaseLLMHTTPHandler.adecisions": (parameters(_unwrapped(BaseLLMHTTPHandler, "adecisions")),
                                          {"provider_config", "api_base", "api_key", "litellm_params", "client"}),
        "BaseLLMHTTPHandler.decisions": (parameters(_unwrapped(BaseLLMHTTPHandler, "decisions")),
                                         {"provider_config", "api_base", "api_key", "litellm_params", "client"}),
    }
    changed: Final = [name for name, (given, needed) in expected.items() if not needed <= set(given)]
    if changed:
        raise RuntimeError(f"redpill_tee: upstream decisions functions missing or changed: {', '.join(changed)}")
    if BaseDecisionsConfig.path != "/v1/systemone" or not isinstance(getattr(call, "_HANDLER", None), BaseLLMHTTPHandler):
        raise RuntimeError("redpill_tee: upstream BaseDecisionsConfig.path or decisions _HANDLER changed")
    return {"call": call, "decisions_main": decisions_main, "systemone_main": systemone_main,
            "handler": BaseLLMHTTPHandler}


def apply_public_decisions() -> bool:
    """Prepare and send decisions calls of allow-listed upstream rows as above; refuse the other governed upstreams."""
    import litellm

    seam: Final = decisions_seam()
    call: Final = seam["call"]

    original_prepare = call.prepare_call
    if not getattr(original_prepare, "_redpill_guard", False):
        def guarded_prepare(**arguments: Any) -> Any:
            api_base: Final = arguments.get("api_base")
            kwargs: Final = arguments.get("kwargs")
            alias: Final = kwargs.get("base_url") if isinstance(kwargs, Mapping) else None
            call_api_base: Final = alias if api_base is None and isinstance(alias, str) and alias else api_base
            token: Final = _DECISIONS_CALL.set((call_api_base, kwargs if isinstance(kwargs, Mapping) else {}))
            try:
                return original_prepare(**arguments)
            finally:
                _DECISIONS_CALL.reset(token)
        guarded_prepare._redpill_guard = True
        guarded_prepare._redpill_original = original_prepare
        call.prepare_call = guarded_prepare
    # decisions() and systemone() took the name at import: they call the guarded function too.
    for module in (seam["decisions_main"], seam["systemone_main"]):
        if getattr(module.prepare_call, "_redpill_original", module.prepare_call) is getattr(
            call.prepare_call, "_redpill_original", None,
        ):
            module.prepare_call = call.prepare_call

    original_config = call.get_decisions_provider_config
    if not getattr(original_config, "_redpill_guard", False):
        def guarded_config(*args: Any, **kwargs: Any) -> Any:
            config: Final = original_config(*args, **kwargs)
            route: Final = _DECISIONS_CALL.get()
            if route is None:  # not a call being prepared (a router capability check): LiteLLM's own
                return config
            try:
                return select_decisions_config(config, *route)
            except ValueError as error:
                model: Final = args[0] if args else kwargs.get("model")
                provider: Final = args[1] if len(args) > 1 else kwargs.get("custom_llm_provider")
                raise litellm.BadRequestError(message=str(error), model=str(model), llm_provider=str(provider)) from error
        guarded_config._redpill_guard = True
        guarded_config._redpill_original = original_config
        call.get_decisions_provider_config = guarded_config

    original_format = call._format_response
    if not getattr(original_format, "_redpill_guard", False):
        def guarded_format(response: Any, decisions_call: Any) -> Any:
            formatted: Final = original_format(response, decisions_call)
            if not isinstance(getattr(decisions_call, "provider_config", None), PublicSystemOneConfig):
                return formatted
            received: Final = response.extra.get(UPSTREAM_HEADERS_KEY)
            if isinstance(received, Mapping) and received:
                # Where LiteLLM keeps a chat answer's upstream headers: phala_receipt_headers forwards them.
                hidden: Final = formatted.hidden_params
                upstream_headers: Final = dict(hidden.get("additional_headers") or {})
                upstream_headers.update({f"llm_provider-{name}": value for name, value in received.items()})
                hidden["additional_headers"] = upstream_headers
            return formatted
        guarded_format._redpill_guard = True
        guarded_format._redpill_original = original_format
        call._format_response = guarded_format

    handler: Final = seam["handler"]
    original_async = handler.adecisions
    if not getattr(original_async, "_redpill_guard", False):
        async_signature: Final = inspect.signature(original_async)

        async def guarded_adecisions(self: Any, *args: Any, **kwargs: Any) -> Any:
            bound: Final = async_signature.bind(self, *args, **kwargs)
            given: Final = bound.arguments
            if check_decisions_send(given.get("provider_config"), given.get("api_base"), given.get("api_key"),
                                    given.get("litellm_params")) is None:
                return await original_async(self, *args, **kwargs)
            public: Final = public_decisions_client(is_async=True)
            bound.arguments["client"] = public
            try:
                return await original_async(*bound.args, **bound.kwargs)
            finally:
                await public.client.aclose()
        guarded_adecisions._redpill_guard = True
        guarded_adecisions._redpill_original = original_async
        handler.adecisions = guarded_adecisions

    original_sync = handler.decisions
    if not getattr(original_sync, "_redpill_guard", False):
        sync_signature: Final = inspect.signature(original_sync)

        def guarded_decisions(self: Any, *args: Any, **kwargs: Any) -> Any:
            bound: Final = sync_signature.bind(self, *args, **kwargs)
            given: Final = bound.arguments
            if check_decisions_send(given.get("provider_config"), given.get("api_base"), given.get("api_key"),
                                    given.get("litellm_params")) is None:
                return original_sync(self, *args, **kwargs)
            public: Final = public_decisions_client(is_async=False)
            bound.arguments["client"] = public
            try:
                return original_sync(*bound.args, **bound.kwargs)
            finally:
                public.client.close()
        guarded_decisions._redpill_guard = True
        guarded_decisions._redpill_original = original_sync
        handler.decisions = guarded_decisions
    return True


def assert_decisions_installed() -> None:
    """Fail unless every decisions guard is in place and decides as above (run by assert_installed at start)."""
    from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig

    seam: Final = decisions_seam()
    call: Final = seam["call"]
    guards: Final = {
        "decisions.call.prepare_call": call.prepare_call,
        "decisions.main.prepare_call": seam["decisions_main"].prepare_call,
        "systemone.main.prepare_call": seam["systemone_main"].prepare_call,
        "decisions.call.get_decisions_provider_config": call.get_decisions_provider_config,
        "decisions.call._format_response": call._format_response,
        "BaseLLMHTTPHandler.adecisions": seam["handler"].adecisions,
        "BaseLLMHTTPHandler.decisions": seam["handler"].decisions,
    }
    missing: Final = [name for name, patched in guards.items() if not getattr(patched, "_redpill_guard", False)]
    if missing:
        raise RuntimeError(f"redpill_tee: decisions guard not installed in pid {os.getpid()}: {', '.join(missing)}")
    probe_params: Final = {"model_info": {"tags": [PHALA.origin_tag, "tee"]}}
    config: Final = select_decisions_config(OpenAIDecisionsConfig(), PHALA.api_base, probe_params)
    if type(config) is not PublicSystemOneConfig or config.get_complete_url(PHALA.api_base, "probe") != (
        f"{PHALA.api_base}/systemone"
    ):
        raise RuntimeError("redpill_tee: a Phala decisions call is not prepared as System One at /v1/systemone")
    for upstream in UPSTREAMS:
        if upstream in DECISIONS_UPSTREAMS:
            continue
        try:
            select_decisions_config(OpenAIDecisionsConfig(), upstream.api_base, {"model_info": {"tags": [upstream.origin_tag]}})
        except ValueError:
            continue
        raise RuntimeError(f"redpill_tee: a decisions call to {upstream.name} is not refused")
    public: Final = public_decisions_client(is_async=False)
    try:
        if public.client._transport._pool._ssl_context.minimum_version != ssl.TLSVersion.TLSv1_3:
            raise RuntimeError("redpill_tee: the public decisions client allows TLS below 1.3")
    finally:
        public.client.close()


class RedPillTee(CustomLogger):
    """Applying the public-PKI transport at callback load, returning the charge as ``usage.cost`` and no cost an
    upstream reports, removing cache marks from chat completions calls of rows tagged origin=saygm, refusing calls
    that would reach NEAR AI without its client, leaving NEAR AI's rows out of the choice for a request they cannot take
    (``kubetee_near_evidence.rows_for``), and forwarding Phala's receipt headers."""

    def __init__(self) -> None:
        super().__init__()
        apply_redpill_tee_trust()

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict: Any, response: Any) -> Any:
        stamp_charged_usage_cost(response)
        return without_upstream_cost_fields(response)

    def filters_deployments_for(self, request_kwargs: Mapping[str, object]) -> bool:
        return kubetee_near_evidence.chooses(request_kwargs)

    async def async_filter_deployments(
        self, model: str, healthy_deployments: list, messages: Any, request_kwargs: dict | None = None, parent_otel_span: Any = None,
    ) -> list:
        """The rows of a group a request can go to: LiteLLM asks for them before it picks one, and again after a failure."""
        given: Final = request_kwargs or {}
        if not self.filters_deployments_for(given):
            return healthy_deployments
        return kubetee_near_evidence.rows_for(model, healthy_deployments, given)

    async def async_pre_call_deployment_hook(self, kwargs: dict, call_type: Any) -> dict | None:
        """Cache marks removed from a chat completions call of a row tagged origin=saygm; a call that would go around
        the client of an upstream with a list of models, or asks that upstream for a search of its own, is refused
        (LiteLLM goes on with the group's next order)."""
        kubetee_served.note_attempt(kwargs)
        kubetee_near_evidence.note_call(kwargs)
        around: Final = goes_around_the_client(kwargs, call_type)
        if around or (_goes_to_a_list(kwargs) and asks_for_provider_search(kwargs)):
            import litellm

            raise litellm.BadRequestError(message=AROUND_THE_CLIENT if around else NO_PROVIDER_SEARCH,
                                          model=str(kwargs.get("model") or ""), llm_provider="openai")
        try:
            return saygm_chat_without_cache_marks(kwargs, call_type)
        except Exception:  # noqa: BLE001  # never fail a call over this; it leaves as before
            import logging

            logging.getLogger("LiteLLM Proxy").exception("kubetee: cache-mark removal skipped (origin=saygm row)")
            return None

    async def async_post_call_response_headers_hook(
        self, data: dict, user_api_key_dict: Any, response: Any,
        request_headers: dict[str, str] | None = None, litellm_call_info: dict[str, Any] | None = None,
    ) -> dict[str, str] | None:
        """``X-KubeTEE-Upstream-E2EE`` on a response the Chutes encrypted route served (record or enforce), and
        Phala's receipt headers (``x-receipt-id``, ``x-aci-keyset-digest``, ``x-aci-version``) on one a Phala row
        served: forwarded, not verified."""
        headers: Final = dict(kubetee_chutes_e2ee.response_headers(response, data))
        try:
            headers.update(phala_receipt_headers(
                response, kubetee_served.call_info(data, response, litellm_call_info), data))
        except Exception:  # noqa: BLE001  # never fail a response over these headers; it leaves without them
            import logging

            logging.getLogger("LiteLLM Proxy").exception("kubetee: Phala receipt headers skipped")
        return headers or None


redpill_tee_logger = RedPillTee()
