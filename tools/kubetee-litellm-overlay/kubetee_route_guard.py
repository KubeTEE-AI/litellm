# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
# KubeTEE route guard for the LiteLLM gateway.
#
# Baked into ghcr.io/kubetee-ai/litellm-database:<tag> (NOT ConfigMap-mounted
# — see tools/kubetee-litellm-overlay/README.md). Registered as a custom
# callback in litellm_settings.callbacks:
#   callbacks: ["dynamic_rate_limiter_v3", "prometheus",
#               "kubetee_attestation.kubetee_attestation_logger",
#               "kubetee_route_guard.kubetee_route_guard_logger"]
#
# What it does
# ------------
# Blocks GET /v1/videos (video LIST) for every key, including admin.

#
# Why: the backend (vllm-omni) serves GET /v1/videos from a GLOBAL in-memory
# store with no per-key scoping — any authenticated key can enumerate every
# tenant's video jobs (IDs, statuses, prompts in metadata). Per-key
# allowed_routes cannot split GET from POST on the same path. Individual
# video retrieval by unguessable ID (returned only to the creator by
# POST /v1/videos) remains the supported access model:
#   POST   /v1/videos            create -> returns {id, status: queued}
#   GET    /v1/videos/{id}        poll status
#   GET    /v1/videos/{id}/content  download MP4 (1h TTL on the backend)
#   DELETE /v1/videos/{id}        already 405 at the proxy; TTL sweeps it
#
# kubetee.8 (2026-10-07): also 404s video STATUS/CONTENT polls whose
# video_id cannot resolve to a router deployment. Hit 2026-10-06 20:10-20:20
# UTC (Belarel): 148x 500 "OpenAIException - Cannot connect to host
# api.openai.com:443 ssl:True [SSLCertVerificationError ...]" — the client
# polled GET /v1/videos/{id} with raw/unresolvable IDs; the proxy's
# video_status endpoint defaults custom_llm_provider to "openai" when the
# id does not decode, route_llm_request bypasses the router when data has
# no model, and the direct litellm.avideo_status path then targets
# api.openai.com/v1/videos (openai transformation get_complete_url default).
# The TDX pod trusts only the east-west CA (/certs/ca.pem), so the TLS
# handshake fails cert verification -> InternalServerError 500. Returning a
# clean 404 "video not found" for unresolvable ids avoids the outbound call
# entirely (and the provider leak toward api.openai.com); resolvable ids
# (decode -> model_id -> resolve_model_name_from_model_id) still poll
# normally. avideo_content is covered by the same rule — content of an
# unresolvable id hits the same fallback path.
#
# Relays on the caller's own subscription (2026-12-24, LiteLLM 1.115.0):
# upstream mounts /antigravity/code-assist/* (Google), /backend-api/codex/*
# (ChatGPT, for the Codex CLI) and /cursor-cli/* (Cursor, for its CLI) on the
# first request that names them. Each sends the caller's prompt to that provider
# with the caller's own sign-in: no model row, no attestation and no "-tee" rule
# applies to it. None has a setting to turn it off. remove_relay_routes empties
# each module's router right after it is imported (sitecustomize registers it),
# so the paths answer 404 with or without a key. The Codex module's functions
# stay: user_api_key_auth imports them for the native Codex path, which it only
# reads as a dependency of a mounted route. LiteLLMRoutes' path lists only
# classify a path for a key's permissions; they mount nothing.
# hide_relay_descriptions keeps the relays out of /openapi.json, where LiteLLM
# lists the features it has not loaded. assert_installed checks the real app.
# Codex CLI users reach our models through POST /v1/responses.
#
# How: CustomLogger.async_pre_call_hook fires inside
# base_process_llm_request BEFORE provider routing, with a call_type unique
# to the list route ("avideo_list" — distinct from "avideo_generation" used
# by POST). Raising HTTPException there converts cleanly to a client-facing
# ProxyException (common_request_processing._handle_llm_api_exception ->
# proxy_exception_from_http_exception preserves the status code).
# Verified against litellm 1.103.2/1.103.3 AND 1.104.0 (the new
# skip_guardrails param defaults False and only skips guardrail pipelines,
# not plain CustomLogger callbacks).

#
# Decisions model on a chat route (2026-12-19): a decisions row
# (model_info.mode "decisions" or "evaluation", upstream's
# is_decisions_model_mode) is served only on POST /v1/systemone and
# /v1/decisions. A request naming it on /v1/chat/completions, /v1/messages or
# /v1/responses got a 400 whose text ("the gateway could not route the
# request") did not say why. It is now refused here, still with a 400, with a
# message that names the model kind, the route to use and the request shape.
# Keyed on the row's mode, never on the model name; a group with any row that
# is not a decisions row is left to the router.
#
# Any other model on a decision route (2026-12-22): the same rule in reverse.
# No provider in the base answers a decision through a chat model, so a chat
# model named on /v1/systemone or /v1/decisions was sent to its provider as a
# decision and came back as a 500 (staging: a TLS verification error). A group
# whose every row declares a mode, none of them a decisions mode, is refused
# with a 400. A row without a mode could be anything, so its group is left to
# the router.
#
# Every other kind of model on the wrong route (2026-12-28): the row the router
# has chosen is compared with the call (_ROUTE_KINDS) before each attempt, so a
# fallback, a list of models or an alias in the request is read the same way.
# The request is a client mistake: it ends with LiteLLM's own
# UnsupportedEndpointError, a 400 that names the right route.

import functools
import importlib
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, status
from litellm.integrations.custom_logger import CustomLogger

# call_types blocked for ALL keys (admin included). Blocklist, not
# allowlist — new endpoints stay reachable by default.
_BLOCKED_CALL_TYPES = frozenset({"avideo_list"})


# Video poll call_types that fall through to a provider-direct call when the
# id cannot resolve to a router deployment (route_llm_request: data has no
# "model" -> getattr(litellm, route_type) directly). On the direct path the
# provider defaults to openai (videos/main.py: "or 'openai'") and the openai
# transformation targets https://api.openai.com — unreachable from the TDX
# pod (east-west-only CA trust). 404 these before routing instead.
_VIDEO_POLL_CALL_TYPES = frozenset({"avideo_status", "avideo_content"})

LAZY_FEATURES_MODULE = "litellm.proxy._lazy_features"
RELAY_MODULES = (
    "litellm.proxy.pass_through_endpoints.antigravity_subscription",
    "litellm.proxy.pass_through_endpoints.codex_passthrough_endpoints",
    "litellm.proxy.pass_through_endpoints.cursor_cli_passthrough_endpoints",
)
_RELAY_PATHS = ("/antigravity", "/backend-api/codex", "/cursor-cli")


def remove_relay_routes(module: Any) -> None:
    """Leave the module's router empty: LiteLLM includes it in the app after this has run."""
    if not isinstance(module.router, APIRouter):
        raise RuntimeError(f"kubetee_route_guard: {module.__name__}.router is not an APIRouter")
    module.router = APIRouter()


def hide_relay_descriptions(module: Any) -> None:
    """Keep the relays out of the API description, where LiteLLM lists each feature it has not loaded."""
    inject = module.inject_lazy_stubs

    @functools.wraps(inject)
    def inject_lazy_stubs(schema: dict, loaded_modules: Any, *args: Any, **kwargs: Any) -> dict:
        return inject(schema, frozenset(loaded_modules) | frozenset(RELAY_MODULES), *args, **kwargs)

    module.inject_lazy_stubs = inject_lazy_stubs


def _relay_paths(paths: Any) -> list:
    return sorted({path for path in paths if any(relay in path for relay in _RELAY_PATHS)})


def assert_installed(app: Any) -> None:
    """Fail unless the app, with every lazily mounted route on it, serves and describes no subscription relay.

    Mounts the lazy routes on ``app`` (as kubetee_client_tls.assert_route_list does): call it in the process that
    runs the start checks, not in a serving one.
    """
    features = importlib.import_module(LAZY_FEATURES_MODULE)
    moved = [name for name in RELAY_MODULES if all(feature.module_path != name for feature in features.LAZY_FEATURES)]
    if moved:
        raise RuntimeError(f"kubetee_route_guard: LiteLLM no longer mounts {', '.join(moved)}; read its new place")
    features.register_all_features(app)
    served = _relay_paths(str(getattr(route, "path", "")) for route in app.routes)
    if served:
        raise RuntimeError(f"kubetee_route_guard: the app serves {served}")
    described = _relay_paths(features.inject_lazy_stubs({}, frozenset()).get("paths", {}))
    if described:
        raise RuntimeError(f"kubetee_route_guard: the API description lists {described}")


_RULES_LOCK = threading.Lock()

# Chat-shaped call types (chat completions, Anthropic messages, Responses).
_CHAT_SHAPED_CALL_TYPES = frozenset(
    {"acompletion", "completion", "anthropic_messages", "aresponses", "responses"}
)
DECISIONS_MODEL_CODE = "decisions_model_on_chat_route"
DECISIONS_MODEL_MESSAGE = (
    "This model is a decisions model and does not answer chat requests. "
    'Send it to POST /v1/systemone (or POST /v1/decisions) with a JSON body {"model", "state", "questions"}.'
)


# Decision call types (POST /v1/systemone, POST /v1/decisions).
_DECISION_CALL_TYPES = frozenset({"asystemone", "systemone", "adecisions", "decisions"})
NOT_A_DECISIONS_MODEL_CODE = "not_a_decisions_model"
NOT_A_DECISIONS_MODEL_MESSAGE = (
    "This model does not answer decision requests. Name a decisions model on POST /v1/systemone "
    "or POST /v1/decisions, or send a chat model to POST /v1/chat/completions."
)


def _group_modes(model: Any) -> list:
    """The mode each deployment of the named group declares (None where it declares none); empty when unknown."""
    if not isinstance(model, str) or not model:
        return []
    from litellm.proxy import proxy_server

    router = getattr(proxy_server, "llm_router", None)
    if router is None:
        return []
    modes = []
    for deployment in router.registry().deployments(model, source="all") or []:
        info = deployment.get("model_info") if isinstance(deployment, dict) else None
        modes.append(info.get("mode") if isinstance(info, dict) else None)
    return modes


def _is_decisions_group(model: Any) -> bool:
    """True when every deployment of the named group is a decisions row (by its mode)."""
    from litellm.types.utils import is_decisions_model_mode

    modes = _group_modes(model)
    return bool(modes) and all(is_decisions_model_mode(mode) for mode in modes)


def _is_other_mode_group(model: Any) -> bool:
    """True when every deployment of the named group declares a mode and none of them is a decisions mode."""
    from litellm.types.utils import is_decisions_model_mode

    modes = _group_modes(model)
    return bool(modes) and all(mode and not is_decisions_model_mode(mode) for mode in modes)


# The kinds of model (model_info.mode) each group of call types accepts, by the name of LiteLLM's function.
_ROUTE_KINDS = (
    (_CHAT_SHAPED_CALL_TYPES | {"atext_completion", "text_completion", "aanthropic_messages", "acompact_responses",
                                "agenerate_content", "agenerate_content_stream", "_aresponses_websocket"},
     frozenset({"chat", "completion", "responses"})),
    (frozenset({"aembedding", "embedding"}), frozenset({"embedding"})),
    (frozenset({"aimage_generation", "image_generation", "aimage_edit", "image_edit"}),
     frozenset({"image_generation", "image_edit"})),
    (frozenset({"avideo_generation", "avideo_remix", "avideo_edit", "avideo_extension"}),
     frozenset({"video_generation"})),
    (frozenset({"aspeech", "speech"}), frozenset({"audio_speech"})),
    (frozenset({"atranscription", "transcription"}), frozenset({"audio_transcription"})),
    (frozenset({"arerank", "rerank"}), frozenset({"rerank"})),
    (frozenset({"amoderation", "moderation"}), frozenset({"moderation"})),
    (frozenset({"aocr", "ocr"}), frozenset({"ocr"})),
)
_KIND_AND_ROUTE = {
    "chat": ("a chat model", "POST /v1/chat/completions"),
    "completion": ("a chat model", "POST /v1/chat/completions"),
    "responses": ("a chat model", "POST /v1/responses"),
    "embedding": ("an embedding model", "POST /v1/embeddings"),
    "image_generation": ("an image model", "POST /v1/images/generations or POST /v1/images/edits"),
    "image_edit": ("an image model", "POST /v1/images/edits"),
    "video_generation": ("a video model", "POST /v1/videos"),
    "audio_speech": ("a speech model", "POST /v1/audio/speech"),
    "audio_transcription": ("a transcription model", "POST /v1/audio/transcriptions"),
    "rerank": ("a rerank model", "POST /v1/rerank"),
    "decisions": ("a decisions model", "POST /v1/decisions"),
    "evaluation": ("a decisions model", "POST /v1/decisions"),
}


def is_wrong_kind(call_type: Any, mode: Any) -> bool:
    """Whether a row of this mode cannot answer this call. A row without a mode, or an unlisted call, is let through."""
    accepted = next((kinds for call_types, kinds in _ROUTE_KINDS if call_type in call_types), None)
    return bool(mode) and accepted is not None and mode not in accepted


def wrong_kind_message(mode: str) -> str:
    kind, route = _KIND_AND_ROUTE.get(mode, ("another kind of model", ""))
    return f"This model is {kind} and does not answer on this route." + (f" Send it to {route}." if route else "")


def _model_refusal(message: str, code: str) -> HTTPException:
    """A 400 in the OpenAI error shape that names the `model` parameter."""
    refusal = HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={"error": {"message": message, "type": "invalid_request_error", "param": "model", "code": code}},
    )
    refusal.param = "model"  # read into the OpenAI error's `param`
    return refusal


def _is_blocked(call_type: Any) -> bool:
    with _RULES_LOCK:
        return call_type in _BLOCKED_CALL_TYPES


def _video_id_is_resolvable(video_id: Any) -> bool:
    """True when the video_id decodes to a provider AND a model_id.

    Mirrors litellm.types.videos.utils.decode_video_id_with_provider:
    a gateway-issued id is "video_" + base64("litellm:custom_llm_provider:
    <p>;model_id:<m>;video_id:<raw>"). Anything else (raw backend id, id
    from another gateway) decodes with provider/model_id None and would
    take the openai-default fallback path.
    """
    if not isinstance(video_id, str) or not video_id:
        return False
    try:
        from litellm.types.videos.utils import (
            VIDEO_ID_PREFIX,
            decode_video_id_with_provider,
        )

        if video_id.startswith(VIDEO_ID_PREFIX):
            decoded = decode_video_id_with_provider(video_id)
            return bool(decoded.get("custom_llm_provider")) and bool(decoded.get("model_id"))
        return False
    except Exception:
        # Malformed base64 etc. — treat as unresolvable (404).
        return False


class KubeTEERouteGuard(CustomLogger):
    """Rejects, before routing: blocked call_types, unresolvable video polls, and a decisions model on a chat route or
    any other model on a decision route. Rejects, before each attempt on a row: a call that kind of model cannot answer."""

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: Any,
    ) -> None:

        if _is_blocked(call_type):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": {
                        "message": f"The requested route is not available: {call_type}",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "route_not_available",
                    }
                },
            )
        if call_type in _VIDEO_POLL_CALL_TYPES and not _video_id_is_resolvable(
            data.get("video_id") if isinstance(data, dict) else None
        ):
            # Router-unresolvable poll: without this the proxy defaults the
            # provider to openai and dials api.openai.com, which 500s with a
            # TLS verification error from the TDX pod. Clean 404 instead.
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": {
                        "message": f"Video not found: {data.get('video_id', '')}",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "video_not_found",
                    }
                },
            )
        if call_type in _CHAT_SHAPED_CALL_TYPES and isinstance(data, dict):
            try:
                decisions = _is_decisions_group(data.get("model"))
            except Exception:  # noqa: BLE001  # never break a chat request over this check
                decisions = False
            if decisions:
                raise _model_refusal(DECISIONS_MODEL_MESSAGE, DECISIONS_MODEL_CODE)
        if call_type in _DECISION_CALL_TYPES and isinstance(data, dict):
            try:
                other_mode = _is_other_mode_group(data.get("model"))
            except Exception:  # noqa: BLE001  # never break a decision request over this check
                other_mode = False
            if other_mode:
                raise _model_refusal(NOT_A_DECISIONS_MODEL_MESSAGE, NOT_A_DECISIONS_MODEL_CODE)

    async def async_pre_call_deployment_hook(self, kwargs: Any, call_type: Any) -> None:
        """Before each attempt on a row: refuse the call when the row holds another kind of model."""
        info = kwargs.get("model_info")
        mode = info.get("mode") if isinstance(info, dict) else None
        if is_wrong_kind(getattr(call_type, "value", call_type), mode):
            import litellm

            # The router neither retries this error nor counts it against the row.
            raise litellm.UnsupportedEndpointError(
                message=wrong_kind_message(mode), model=str(kwargs.get("model") or ""), llm_provider="")


kubetee_route_guard_logger = KubeTEERouteGuard()
