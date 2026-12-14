"""Privacy invariants of the confidential gateway, enforced by measured code.

The gateway's Postgres (spend logs) and Redis run outside the confidential
guest, and its stdout is readable by the host. Whether request content reaches
them is decided upstream by settings: ``store_prompts_in_spend_logs``,
``turn_off_message_logging`` and ``log_raw_request_response`` in the config,
but also database-stored general settings and environment variables, key and
team metadata, request headers and request body fields. A client cannot audit
any of those. This module makes the no-content guarantee a property of the
image instead, so it follows from the image measurement and this source.

What it does (``INVARIANTS`` below is the versioned list):

1. Spend-log rows never carry content. Both row builders are wrapped: the
   Rust ledger's row input (``rust_spend_log_rows.spend_log_row_input``,
   success and failure rows) and the legacy Python builder
   (``legacy_spend_log_rows.logging_payload``). ``messages``, ``response`` and
   ``proxy_server_request`` are written as ``"{}"``, and the metadata loses MCP
   tool arguments and results (the tool and server names, cost info and the
   MCP session id stay), error text and tracebacks, guardrail and eval text,
   vector-store queries and results, the requester IP, client headers and
   client metadata echoes. The client's User-Agent header stays, cut to 512
   characters, as the ``user_agent`` field and LiteLLM's automatic
   ``request_tags`` entry. The prompt
   storage gate (``should_store_prompts_and_responses_in_spend_logs``) always
   answers no, whatever the config, the database, the environment or a key or
   team says, so every upstream reader of it (guardrail, vector-store and
   error sanitizers, the Responses bridge) takes its content-free branch.
2. Message redaction is always on. ``should_redact_message_logging`` always
   answers yes, so the ``LiteLLM-Disable-Message-Redaction`` header, a request
   or key ``turn_off_message_logging: false`` and the key/team flag
   ``allow_client_message_redaction_opt_out`` (also forced off) cannot turn
   it off for any callback.
3. Every callback that exports what it receives (an integration named by a
   key, a team, the database or the config) gets a copy with no request or
   response content and the metadata scrub of 1 (the supported
   ``redact_standard_logging_payload_from_model_call_details`` seam). Metrics
   survive: tokens, cost, model, key and team ids, latency, status, error
   class and code. In-process consumers keep their copy unchanged: the
   proxy's own accounting and spend-log writer (its rows are scrubbed by 1),
   LiteLLM's Prometheus logger (its labels are unchanged), the proxy's alerting
   (its alerts carry no request text, see 4) and the measured overlay loggers.
   Legacy string-named integrations and bare function callbacks, which LiteLLM
   hands the live call details past that copy, never run, except the alerting
   slow-response check (it quotes no messages, see 4). Each callback that is
   not dispatched, or that receives the scrubbed copy, is reported once at
   WARNING by class or name and module. Every logger the pinned LiteLLM source
   can register is classified in this module, and a test fails on one that is
   not. The shared in-memory call details keep the MCP arguments,
   because measured billing (``kubetee_mcp_provider_costs``) reads a crawl
   job id from them before anything is logged.
   Keys, teams and requests cannot turn a logging integration on: an admin
   write that adds or changes one is refused with a 400 naming the field (a
   write may resend the stored setting unchanged, or clear it), request
   fields that name one are removed (reported once per field name), and
   existing keys and teams that carry one keep serving, with the integration
   never loaded (reported once per integration name), also not as an
   OpenTelemetry destination.
   Request parameters reach an exporter only as an allowlist of scalar
   sampling and size settings: tool definitions, response schemas, stop
   sequences, prediction content and request metadata are dropped.
4. A request's ``litellm_request_debug`` cannot make the gateway print the
   provider request (a curl command with the body) or the raw response.
   Alerts stay available (budget, spend reports, outages, slow and hanging
   requests) but carry no request or response text, whatever the settings:
   a failed call's alert names the exception class, status code, model group
   and call id instead of the provider's error text (which can quote the
   request), a failed database call's alert names the exception class and
   call type instead of the error text and traceback, the slow-response alert
   never quotes the messages, and a failed cost-tracking alert names the
   model only. Sentry is never initialised (it would export stack frames with
   their local variables), so ``sentry`` as an alerting destination is dropped.
5. LiteLLM's loggers never emit below INFO, whatever ``LITELLM_LOG``,
   ``--detailed_debug`` or a runtime ``setLevel`` says.
6. The gateway refuses to start unless its measured config pins the no-logging
   settings and enables no content exporter (``check_config``, run by
   kubetee-entrypoint.sh before LiteLLM starts). A key the config file sets is
   owned by the config and the database cannot change it, so the check
   requires an explicit literal safe value for each setting the database
   could otherwise turn on (a string such as ``os.environ/X`` is refused).

Nothing here touches billing, cost, Prometheus metrics, attestation or the
response stream: the scrubs run on logging copies after the call, add no
buffering and only copy small mappings.

The patches use the overlay's after-import finder (``kubetee_import_hooks``),
so each one is in place before any importer binds the patched name.
sitecustomize installs them in every process and kubetee-entrypoint.sh
asserts them on the real modules before LiteLLM starts.
"""

from __future__ import annotations

import contextvars
import copy
import functools
import importlib
import inspect
import json
import logging
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, NoReturn

PRIVACY_INVARIANTS_ID: Final = "kubetee.gateway.privacy-invariants"
PRIVACY_INVARIANTS_VERSION: Final = 3


@dataclass(frozen=True, slots=True)
class Invariant:
    id: str
    statement: str


INVARIANTS: Final[tuple[Invariant, ...]] = (
    Invariant(
        "spend-log-content",
        "LiteLLM_SpendLogs rows never hold request or response content: messages, response and "
        "proxy_server_request are written empty, whatever store_prompts_in_spend_logs says in the config, "
        "the database, the environment or key or team metadata.",
    ),
    Invariant(
        "spend-log-metadata",
        "Spend-log metadata holds no MCP tool arguments or results (an MCP call keeps its tool name, "
        "namespaced name, server name, cost info, logo, auth mode, server resource and MCP session id), no error message text or "
        "traceback, no guardrail or eval text, no vector-store query or results, and no requester IP, client "
        "headers or client metadata echo. The client's User-Agent header value is kept, cut to 512 characters, as "
        "the user_agent field and as LiteLLM's automatic request tag (request_tags).",
    ),
    Invariant(
        "message-redaction",
        "Every logging callback receives messages and responses redacted; no request header, request or key "
        "field, or key or team flag can turn redaction off.",
    ),
    Invariant(
        "callback-export",
        "Every exporting callback, key and team callbacks included, receives no request or response content "
        "and the spend-log metadata scrub in every logging event (pre-call, post-call, stream, success, failure "
        "and failed attempt); metrics fields stay. Request parameters reach it only as scalar sampling and size "
        "settings (no tool definitions, response schemas, stop sequences, prediction content or request metadata). Only in-process consumers named one by one (proxy accounting, "
        "limits and routing, Prometheus labels, measured overlay loggers) keep the unscrubbed copy. Legacy "
        "string-named integrations, bare function callbacks and V2 exporters, which would receive the live call "
        "details, never run, and an exporter's logging_hook (which receives the live details and replaces them "
        "with what it returns) is not called.",
    ),
    Invariant(
        "logging-integrations",
        "No key, team or request can turn on a logging integration. An admin write that adds or changes one (key "
        "or team metadata logging or callback_settings, the team callback endpoint, and default_team_settings, "
        "default_key_generate_params or default_team_params stored in the database) is refused with HTTP 400 "
        "naming the field; a write may resend a key's or team's stored setting unchanged, or clear it. A "
        "top-level logging field is dropped by LiteLLM's request models, and refused if one ever accepts it. "
        "Request fields that name or configure one (dynamic callback destinations and credentials, per-call "
        "callback lists) are removed before the call. Keys and teams that already carry such settings keep "
        "serving, and their integrations are never loaded, including as OpenTelemetry destinations.",
    ),
    Invariant(
        "request-debug",
        "A request cannot make the gateway print the provider request or the raw provider response.",
    ),
    Invariant(
        "alert-text",
        "Alerts carry no request or response text, whatever the settings: a failed call's alert names the "
        "exception class, status code, model group and call id, a failed database call's alert the exception "
        "class and call type, the slow-response alert never quotes the messages, a failed cost-tracking alert "
        "names the model only, Sentry is never initialised, and the config's alerting loads only the slack, "
        "ms_teams, email and webhook destinations (other names would load a logging integration).",
    ),
    Invariant(
        "stdout-floor",
        "LiteLLM's loggers never emit records below INFO.",
    ),
    Invariant(
        "guardrail-types",
        "Only guardrails that run inside the gateway (type tool_permission) can be created, whether from the "
        "config, the database or the admin API; a guardrail type that sends the request to an outside service is "
        "refused. The legacy path (litellm_settings.guardrails and litellm_settings.callbacks, from the config or "
        "the database) loads only prometheus and the measured overlay loggers.",
    ),
    Invariant(
        "startup-config",
        "The gateway does not start unless it runs the LiteLLM proxy on the one config file LiteLLM will load "
        "(read with LiteLLM's own command-line parser, no include, no config from the environment or a bucket), "
        "and that config pins, as literal values the database cannot override, store_prompts_in_spend_logs: false, "
        "turn_off_message_logging: true, log_raw_request_response: false, success_callback and failure_callback "
        "(allowed entries only), cache, set_verbose and json_logs_include_request: false, "
        "custom_prometheus_metadata_labels: [] and disable_requester_ip_address_logging: true, and enables no "
        "content exporter (callback or guardrail outside the allowlist, default team or key settings that name a "
        "logging integration, legacy guardrails, prompt storage mode, verbose or debug logging, tracing, or "
        "LITELLM_OTEL_V2, which turns key and team logging settings into trace destinations).",
    ),
)

# Guardrail types that run inside the gateway; others call an outside service with the request.
ALLOWED_GUARDRAILS: Final = frozenset({"tool_permission"})

WITHHELD: Final = "[withheld by kubetee_privacy]"
EMPTY_JSON: Final = "{}"
_MARKER: Final = "_kubetee_privacy"

SPEND_TRACKING_MODULE: Final = "litellm.proxy.spend_tracking.spend_tracking_utils"
RUST_ROWS_MODULE: Final = "litellm.proxy.spend_tracking.rust_spend_log_rows"
LEGACY_ROWS_MODULE: Final = "litellm.proxy.spend_tracking.legacy_spend_log_rows"
REDACT_MODULE: Final = "litellm.litellm_core_utils.redact_messages"
PRE_CALL_MODULE: Final = "litellm.proxy.litellm_pre_call_utils"
LOGGING_MODULE: Final = "litellm.litellm_core_utils.litellm_logging"
CUSTOM_LOGGER_MODULE: Final = "litellm.integrations.custom_logger"
GUARDRAIL_REGISTRY_MODULE: Final = "litellm.proxy.guardrails.guardrail_registry"
CALLBACK_UTILS_MODULE: Final = "litellm.proxy.common_utils.callback_utils"
PROXY_UTILS_MODULE: Final = "litellm.proxy.utils"
SLACK_ALERTING_MODULE: Final = "litellm.integrations.SlackAlerting.slack_alerting"
PROXY_SERVER_MODULE: Final = "litellm.proxy.proxy_server"
CUSTOM_LOGGER_V2_MODULE: Final = "litellm.integrations.custom_logger_v2.logger"
RUST_LOGGER_MODULE: Final = "litellm.integrations.custom_logger_v2.rust"
CALLBACK_VALIDATION_MODULE: Final = "litellm.proxy.common_utils.callback_config_validation"
MANAGEMENT_COMMON_MODULE: Final = "litellm.proxy.management_endpoints.common_utils"
AUTH_UTILS_MODULE: Final = "litellm.proxy.auth.auth_utils"
KEY_ENDPOINTS_MODULE: Final = "litellm.proxy.management_endpoints.key_management_endpoints"
TEAM_CALLBACK_MODULE: Final = "litellm.proxy.management_endpoints.team_callback_endpoints"
LITELLM_LOGGERS: Final = ("LiteLLM", "LiteLLM Proxy", "LiteLLM Router")
# The measured overlay modules whose loggers the config may name.
_OVERLAY_CALLBACK_MODULES: Final = frozenset(
    {
        "kubetee_attestation",
        "kubetee_route_guard",
        "kubetee_mcp_trust",
        "kubetee_health_latest",
        "redpill_tee",
        "kubetee_mcp_provider_costs",
    }
)

# ---------------------------------------------------------------------------
# Scrubbers: pure, return new objects and never mutate their input (the
# shared call details also feed billing and the response path).
# ---------------------------------------------------------------------------

_MCP_KEPT: Final = frozenset(
    {
        "name",
        "mcp_server_name",
        "namespaced_tool_name",
        "mcp_server_cost_info",
        "mcp_server_logo_url",
        "mcp_auth_mode",
        "mcp_server_resource",
        # The client's mcp-session-id: an identifier that groups one stateful session's calls.
        # LiteLLM binds the session to the creating key (another key gets 403), and the upstream
        # server issues its own session ids, so the value authorizes nothing on its own.
        "mcp_session_id",
    }
)
_ERROR_KEPT: Final = frozenset(
    {"error_code", "error_class", "llm_provider", "error_provider_request_id", "error_rate_limit_category"}
)
_GUARDRAIL_DROPPED: Final = frozenset(
    {"guardrail_request", "guardrail_response", "match_details", "classification", "reasoning"}
)
_EVAL_DROPPED: Final = frozenset({"reasoning"})
_VECTOR_STORE_KEPT: Final = frozenset({"vector_store_id", "custom_llm_provider", "start_time", "end_time"})
# Present-and-typed keys are nulled, so typed readers still find them.
# user_agent stays: the proxy sets it to the client's User-Agent header, the
# same value LiteLLM writes as the request tag. Both are cut to USER_AGENT_MAX_CHARS.
USER_AGENT_MAX_CHARS: Final = 512
_USER_AGENT_TAG_PREFIX: Final = "User-Agent: "
_NULLED_METADATA_KEYS: Final = frozenset(
    {"requester_ip_address", "requester_custom_headers", "requester_metadata", "proxy_server_request"}
)
_DROPPED_METADATA_KEYS: Final = frozenset({"headers", "raw_request_typed_dict"})
_GUARDRAIL_METADATA_KEYS: Final = frozenset({"guardrail_information", "standard_logging_guardrail_information"})


def scrub_mcp_tool_call(value: object) -> object:
    """Tool and server names, cost info and the MCP session id only: no arguments or result."""
    if not isinstance(value, Mapping):
        return None
    return {key: item for key, item in value.items() if key in _MCP_KEPT}


def scrub_error_information(value: object) -> object:
    """Error class, code and provider only; the message text is withheld and the traceback dropped."""
    if not isinstance(value, Mapping):
        return None
    kept: Final = {key: item for key, item in value.items() if key in _ERROR_KEPT}
    if "error_message" in value:
        kept["error_message"] = WITHHELD
    return kept


def _scrub_entries(value: object, dropped: frozenset[str]) -> object:
    if isinstance(value, Mapping):
        return {key: item for key, item in value.items() if key not in dropped}
    if isinstance(value, list | tuple):
        return [_scrub_entries(entry, dropped) if isinstance(entry, Mapping) else None for entry in value]
    return None


def scrub_guardrail_information(value: object) -> object:
    return _scrub_entries(value, _GUARDRAIL_DROPPED)


def scrub_vector_store_requests(value: object) -> object:
    if not isinstance(value, list | tuple):
        return None
    return [
        {key: item for key, item in entry.items() if key in _VECTOR_STORE_KEPT} if isinstance(entry, Mapping) else None
        for entry in value
    ]


def capped_user_agent(value: object) -> object:
    """A User-Agent value cut to ``USER_AGENT_MAX_CHARS``; anything else unchanged."""
    return value[:USER_AGENT_MAX_CHARS] if isinstance(value, str) else value


def capped_request_tags(tags: object) -> object:
    """Request tags with LiteLLM's ``User-Agent: <value>`` entries cut like the user_agent field."""
    if not isinstance(tags, list | tuple):
        return tags
    return [
        _USER_AGENT_TAG_PREFIX + capped_user_agent(tag[len(_USER_AGENT_TAG_PREFIX) :])
        if isinstance(tag, str) and tag.startswith(_USER_AGENT_TAG_PREFIX)
        else tag
        for tag in tags
    ]


def scrub_metadata(metadata: Mapping[str, object]) -> dict[str, object]:
    """A copy of a metadata mapping (request, logging payload or spend-log row) without content."""
    scrubbed: Final = {key: item for key, item in metadata.items() if key not in _DROPPED_METADATA_KEYS}
    if "user_agent" in scrubbed:
        scrubbed["user_agent"] = capped_user_agent(scrubbed["user_agent"])
    if "tags" in scrubbed:
        scrubbed["tags"] = capped_request_tags(scrubbed["tags"])
    for key in _NULLED_METADATA_KEYS & scrubbed.keys():
        scrubbed[key] = None
    if "mcp_tool_call_metadata" in scrubbed:
        scrubbed["mcp_tool_call_metadata"] = scrub_mcp_tool_call(scrubbed["mcp_tool_call_metadata"])
    if "error_information" in scrubbed:
        scrubbed["error_information"] = scrub_error_information(scrubbed["error_information"])
    for key in _GUARDRAIL_METADATA_KEYS & scrubbed.keys():
        scrubbed[key] = scrub_guardrail_information(scrubbed[key])
    if "eval_information" in scrubbed:
        scrubbed["eval_information"] = _scrub_entries(scrubbed["eval_information"], _EVAL_DROPPED)
    if "vector_store_request_metadata" in scrubbed:
        scrubbed["vector_store_request_metadata"] = scrub_vector_store_requests(
            scrubbed["vector_store_request_metadata"]
        )
    return scrubbed


def scrub_logging_payload(payload: Mapping[str, object]) -> dict[str, object]:
    """A StandardLoggingPayload copy with no content and the metadata scrub applied."""
    scrubbed: Final = dict(payload)
    if "messages" in scrubbed:
        scrubbed["messages"] = None
    if "response" in scrubbed:
        scrubbed["response"] = {}
    if scrubbed.get("error_str") is not None:
        scrubbed["error_str"] = WITHHELD
    if "error_information" in scrubbed:
        scrubbed["error_information"] = scrub_error_information(scrubbed["error_information"])
    if "requester_ip_address" in scrubbed:
        scrubbed["requester_ip_address"] = None
    if "request_tags" in scrubbed:
        scrubbed["request_tags"] = capped_request_tags(scrubbed["request_tags"])
    if "guardrail_information" in scrubbed:
        scrubbed["guardrail_information"] = scrub_guardrail_information(scrubbed["guardrail_information"])
    metadata: Final = scrubbed.get("metadata")
    if isinstance(metadata, Mapping):
        scrubbed["metadata"] = scrub_metadata(metadata)
    return scrubbed


def _scrub_litellm_params(params: Mapping[str, object]) -> dict[str, object]:
    scrubbed: Final = {key: item for key, item in params.items() if key != "proxy_server_request"}
    for key in ("metadata", "litellm_metadata"):
        value = scrubbed.get(key)
        if isinstance(value, Mapping):
            scrubbed[key] = scrub_metadata(value)
    return scrubbed


def scrub_logging_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:
    """A copy of logging kwargs (call details) for a row builder: payload, params and MCP metadata scrubbed.

    The response objects stay: the builders read usage and cost from them and
    write no content once the gate is closed and their output is scrubbed.
    """
    scrubbed: Final = dict(kwargs)
    payload: Final = scrubbed.get("standard_logging_object")
    if isinstance(payload, Mapping):
        scrubbed["standard_logging_object"] = scrub_logging_payload(payload)
    if "mcp_tool_call_metadata" in scrubbed:
        scrubbed["mcp_tool_call_metadata"] = scrub_mcp_tool_call(scrubbed["mcp_tool_call_metadata"])
    params: Final = scrubbed.get("litellm_params")
    if isinstance(params, Mapping):
        scrubbed["litellm_params"] = _scrub_litellm_params(params)
    scrubbed.pop("raw_request_typed_dict", None)
    dynamic: Final = scrubbed.get("standard_callback_dynamic_params")
    if isinstance(dynamic, Mapping):
        scrubbed["standard_callback_dynamic_params"] = {**dynamic, "turn_off_message_logging": True}
    return scrubbed


class WithheldError(Exception):
    """Stands in for a failed call's exception in an exporting callback's copy: class only, no text."""

    def __init__(self, error_class: str) -> None:
        super().__init__(f"{error_class}: {WITHHELD}")
        self.error_class = error_class


_CALLBACK_BLANKED: Final[tuple[tuple[str, object], ...]] = (
    ("traceback_exception", WITHHELD),
    ("messages", []),
    ("prompt", ""),
    ("input", ""),
    ("original_response", WITHHELD),
    ("additional_args", {}),
    ("complete_streaming_response", None),
    ("async_complete_streaming_response", None),
)


# Request parameters an exporter may see: scalar sampling and size settings.
# Everything else (tools and functions, response_format schemas, prediction,
# stop sequences, user, metadata, extra_body, ...) can carry request content.
_MODEL_PARAMETERS_KEPT: Final = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "max_new_tokens",
        "n",
        "stream",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "logprobs",
        "top_logprobs",
        "parallel_tool_calls",
        "reasoning_effort",
        "service_tier",
    }
)
# Call-detail keys LiteLLM sets itself; an optional parameter of the same name does not remove them.
_CALL_DETAIL_KEYS: Final = frozenset(
    {
        "model",
        "messages",
        "optional_params",
        "litellm_params",
        "start_time",
        "end_time",
        "stream",
        "user",
        "call_type",
        "litellm_call_id",
        "completion_start_time",
        "standard_callback_dynamic_params",
        "standard_logging_object",
        "custom_llm_provider",
        "response_cost",
    }
)


def _is_scalar(value: object) -> bool:
    return value is None or isinstance(value, bool | int | float | str)


def scrub_model_parameters(value: object) -> dict[str, object]:
    """Only the allowlisted scalar sampling and size parameters of a parameter mapping."""
    if not isinstance(value, Mapping):
        return {}
    return {key: item for key, item in value.items() if key in _MODEL_PARAMETERS_KEPT and _is_scalar(item)}


def scrub_callback_kwargs(kwargs: Mapping[str, object]) -> dict[str, object]:
    """The copy an exporting callback receives: the row-builder scrub, and no request or response content."""
    scrubbed: Final = scrub_logging_kwargs(kwargs)
    for key, blank in _CALLBACK_BLANKED:
        if scrubbed.get(key) is not None:
            scrubbed[key] = blank
    optional: Final = scrubbed.get("optional_params")
    if isinstance(optional, Mapping):
        kept = scrub_model_parameters(optional)
        # LiteLLM also spreads the optional parameters over the top level of the call details.
        for key in optional.keys() - kept.keys() - _CALL_DETAIL_KEYS:
            scrubbed.pop(key, None)
        scrubbed["optional_params"] = kept
    payload: Final = scrubbed.get("standard_logging_object")
    if isinstance(payload, Mapping):
        stripped = dict(payload)
        if "model_parameters" in stripped:
            stripped["model_parameters"] = scrub_model_parameters(stripped["model_parameters"])
        if stripped.get("standard_built_in_tools_params") is not None:
            stripped["standard_built_in_tools_params"] = None
        scrubbed["standard_logging_object"] = stripped
    exception: Final = scrubbed.get("exception")
    if isinstance(exception, BaseException) and not isinstance(exception, WithheldError):
        scrubbed["exception"] = WithheldError(type(exception).__name__)
    return scrubbed


_ROW_KWARGS_DROPPED: Final = frozenset({"realtime_tools", "realtime_tool_calls"})
_ROW_PAYLOAD_DROPPED: Final = frozenset({"response", "messages"})


def scrub_row_input(row: Mapping[str, object]) -> dict[str, object]:
    """The Rust spend-log row input with prompt storage off and no content left to write."""
    scrubbed: Final = dict(row)
    scrubbed["stores_prompts"] = False
    params: Final = scrubbed.get("litellm_params")
    if isinstance(params, Mapping):
        scrubbed["litellm_params"] = _scrub_litellm_params(params)
    metadata: Final = scrubbed.get("metadata")
    if isinstance(metadata, Mapping):
        scrubbed["metadata"] = scrub_metadata(metadata)
    kwargs: Final = scrubbed.get("kwargs")
    if isinstance(kwargs, Mapping):
        scrubbed["kwargs"] = {
            **{key: item for key, item in kwargs.items() if key not in _ROW_KWARGS_DROPPED},
            "turn_off_message_logging": True,
        }
    payload: Final = scrubbed.get("standard_logging_object")
    if isinstance(payload, Mapping):
        clean = {key: item for key, item in payload.items() if key not in _ROW_PAYLOAD_DROPPED}
        if "guardrail_information" in clean:
            clean["guardrail_information"] = scrub_guardrail_information(clean["guardrail_information"])
        payload_metadata = clean.get("metadata")
        if isinstance(payload_metadata, Mapping):
            clean["metadata"] = scrub_metadata(payload_metadata)
        scrubbed["standard_logging_object"] = clean
    return scrubbed


def _dumps(value: object) -> str:
    from litellm.litellm_core_utils.safe_json_dumps import safe_dumps

    return safe_dumps(value, non_finite_as_null=True)


def scrub_spend_log_payload(payload: Mapping[str, object]) -> dict[str, object]:
    """A built SpendLogsPayload with the content columns empty and the metadata scrubbed."""
    scrubbed: Final = dict(payload)
    for column in ("messages", "response", "proxy_server_request"):
        if column in scrubbed:
            scrubbed[column] = EMPTY_JSON
    if "requester_ip_address" in scrubbed:
        scrubbed["requester_ip_address"] = None
    metadata: Final = scrubbed.get("metadata")
    if isinstance(metadata, str):
        try:
            decoded = json.loads(metadata)
        except ValueError:
            decoded = None
        # Fail closed: metadata that cannot be read is not written.
        scrubbed["metadata"] = _dumps(scrub_metadata(decoded)) if isinstance(decoded, Mapping) else EMPTY_JSON
    elif isinstance(metadata, Mapping):
        scrubbed["metadata"] = scrub_metadata(metadata)
    return scrubbed


# ---------------------------------------------------------------------------
# Import-time patches.
# ---------------------------------------------------------------------------


def _marked(function: Callable[..., Any]) -> Callable[..., Any]:
    setattr(function, _MARKER, True)
    return function


def _is_marked(value: object) -> bool:
    return getattr(value, _MARKER, False) is True


def _replace(module: Any, name: str, replacement: Callable[..., Any]) -> None:
    """Set ``module.name`` and every already-imported alias of the original function.

    Installed from sitecustomize, the patch runs right after ``module`` executes,
    before anything imports the name, so there is no alias yet. Installed late
    (a process that imported LiteLLM first), the modules that already did
    ``from module import name`` are rebound too, so no caller keeps the original.
    """
    original: Final = getattr(module, name)
    patched: Final = _marked(replacement)
    setattr(module, name, patched)
    for importer in list(sys.modules.values()):
        if importer is not module and getattr(importer, name, None) is original:
            setattr(importer, name, patched)


def install_spend_tracking(module: Any) -> None:
    """The prompt storage gate always answers no."""
    if _is_marked(module.should_store_prompts_and_responses_in_spend_logs):
        return

    def should_store_prompts_and_responses_in_spend_logs(metadata: object = None) -> bool:
        return False

    def should_store_prompts_for_call(kwargs: object) -> bool:
        return False

    _replace(
        module, "should_store_prompts_and_responses_in_spend_logs", should_store_prompts_and_responses_in_spend_logs
    )
    _replace(module, "should_store_prompts_for_call", should_store_prompts_for_call)


def install_rust_rows(module: Any) -> None:
    original: Final = module.spend_log_row_input
    if _is_marked(original):
        return

    def spend_log_row_input(kwargs: Any, response_obj: Any, *args: Any, **kw: Any) -> Mapping[str, object]:
        return scrub_row_input(original(scrub_logging_kwargs(kwargs), response_obj, *args, **kw))

    _replace(module, "spend_log_row_input", spend_log_row_input)


def install_legacy_rows(module: Any) -> None:
    original: Final = module.logging_payload
    if _is_marked(original):
        return

    def logging_payload(kwargs: Any, response_obj: Any, *args: Any, **kw: Any) -> Any:
        return scrub_spend_log_payload(original(scrub_logging_kwargs(kwargs), response_obj, *args, **kw))

    _replace(module, "logging_payload", logging_payload)


def install_redaction(module: Any) -> None:
    if _is_marked(module.should_redact_message_logging):
        return

    def should_redact_message_logging(model_call_details: object) -> bool:
        return True

    _replace(module, "should_redact_message_logging", should_redact_message_logging)


def install_pre_call(module: Any) -> None:
    if _is_marked(module._key_or_team_allows_client_message_redaction_opt_out):
        return

    def _key_or_team_allows_client_message_redaction_opt_out(user_api_key_dict: object) -> bool:
        return False

    _replace(
        module,
        "_key_or_team_allows_client_message_redaction_opt_out",
        _key_or_team_allows_client_message_redaction_opt_out,
    )

    strip_credentials: Final = module._strip_client_callback_credentials
    containers: Final = module.iter_client_callback_metadata_dicts

    @functools.wraps(strip_credentials)
    def _strip_client_callback_credentials(data: dict[str, object]) -> None:
        for _, container in (("body", data), *containers(data)):
            for field in REQUEST_LOGGING_FIELDS & container.keys():
                del container[field]
                _warn_once(_REQUEST_FIELD_IGNORED, None, name=field)
        strip_credentials(data)

    _replace(module, "_strip_client_callback_credentials", _strip_client_callback_credentials)

    logging_fields: Final = module.key_and_team_logging_fields

    @functools.wraps(logging_fields)
    def key_and_team_logging_fields(user_api_key_dict: Any, proxy_config: Any) -> Mapping[str, object]:
        fields: Final = logging_fields(user_api_key_dict=user_api_key_dict, proxy_config=proxy_config)
        for key in ("success_callback", "failure_callback"):
            names = fields.get(key)
            for name in names if isinstance(names, list | tuple) else ():
                _warn_once(_KEY_TEAM_NOT_LOADED, name)
        return MappingProxyType({key: item for key, item in fields.items() if key == "litellm_disabled_callbacks"})

    _replace(module, "key_and_team_logging_fields", key_and_team_logging_fields)

    def resolve_tenant_otel_destinations(user_api_key_dict: Any, request_headers: Any = None) -> tuple[()]:
        """Key and team logging settings never become OpenTelemetry destinations (``LITELLM_OTEL_V2``)."""
        return ()

    _replace(module, "resolve_tenant_otel_destinations", _marked(resolve_tenant_otel_destinations))


# --- logging integrations on keys and teams --------------------------------
#
# LiteLLM lets a key or team name its own logging integration (metadata
# ``logging``, legacy team ``callback_settings``, the /team/{id}/callback
# endpoints, config ``default_team_settings``), and a request name one with
# dynamic callback parameters. This gateway exports no request data: the
# callback filter drops every such integration. A write that sets one is
# refused with a 400 naming the field, so nobody believes it is on. Keys and
# teams that already carry one keep serving; their callbacks stay dropped,
# reported once (``_NOT_DISPATCHED``). Request fields are removed and reported
# once per field name instead of refused: SDKs and wrappers send them by
# default, and a 400 would break inference that exports nothing anyway.
LOGGING_INTEGRATIONS_REFUSED: Final = "this gateway does not export request data to logging integrations"
_KEY_TEAM_LOGGING_FIELDS: Final = ("logging", "callback_settings")
# Request fields that configure or name a logging integration, in the body or
# a client metadata slot (``StandardCallbackDynamicParams`` destinations and
# credentials, and the per-call callback lists). Kept: turn_off_message_logging
# (redaction is always on), litellm_disabled_callbacks (LiteLLM strips it from
# requests) and langfuse_prompt_version (prompt management, not export).
REQUEST_LOGGING_FIELDS: Final = frozenset(
    {
        "arize_api_key",
        "arize_error_sampling_rate",
        "arize_otlp_protocol",
        "arize_space_id",
        "arize_space_key",
        "arize_success_sampling_rate",
        "dd_agent_host",
        "dd_agent_port",
        "dd_api_key",
        "dd_site",
        "gcs_bucket_name",
        "gcs_path_service_account",
        "humanloop_api_key",
        "langfuse_environment",
        "langfuse_host",
        "langfuse_public_key",
        "langfuse_secret",
        "langfuse_secret_key",
        "langfuse_span_scope",
        "langsmith_api_key",
        "langsmith_base_url",
        "langsmith_project",
        "langsmith_sampling_rate",
        "langsmith_tenant_id",
        "newrelic_api_key",
        "newrelic_region",
        "posthog_api_key",
        "posthog_api_url",
        "signoz_ingestion_endpoint",
        "signoz_ingestion_key",
        "wandb_api_key",
        "weave_project_id",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "callbacks",
        "service_callback",
        "logger_fn",
    }
)
REQUEST_FIELDS_KEPT: Final = frozenset(
    {"turn_off_message_logging", "litellm_disabled_callbacks", "langfuse_prompt_version"}
)


def _configured(value: object) -> bool:
    """A setting that names something: not None, False or empty, at any depth."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(_configured(item) for item in value.values())
    if isinstance(value, list | tuple | set | frozenset):
        return any(_configured(item) for item in value)
    return True


def _metadata_mapping(metadata: object) -> Mapping[str, object] | None:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return None
    return metadata if isinstance(metadata, Mapping) else None


def _decrypted(field: str, value: object) -> object:
    """``value`` with its callback variables decrypted, as LiteLLM reads it (plain text passes through)."""
    try:
        from litellm.proxy.common_utils.callback_utils import decrypted_callback_metadata

        decrypted: Final = decrypted_callback_metadata({field: copy.deepcopy(value)})
    except Exception:  # noqa: BLE001  # compare the stored form when decryption is unavailable
        return value
    return decrypted.get(field) if isinstance(decrypted, Mapping) else value


def _unchanged(field: str, requested: object, stored: object) -> bool:
    return requested == stored or _decrypted(field, requested) == _decrypted(field, stored)


def logging_settings_error(metadata: object, stored: object = None, *, where: str = "metadata") -> str | None:
    """The refusal for key or team metadata that adds or changes a logging integration, or None.

    ``stored`` is the row's metadata before the write (None for a new key or team). A write may
    resend a stored setting unchanged, as the admin UI does on every save and ``PATCH /team/{id}``
    does when it merges the stored metadata, or clear it; it may not add or change one.
    """
    requested: Final = _metadata_mapping(metadata)
    if requested is None:
        return None
    kept: Final = _metadata_mapping(stored) or {}
    for field in _KEY_TEAM_LOGGING_FIELDS:
        value = requested.get(field)
        if _configured(value) and not _unchanged(field, value, kept.get(field)):
            return f"{where}.{field} is refused: {LOGGING_INTEGRATIONS_REFUSED}"
    return None


def _refuse(message: str) -> NoReturn:
    from fastapi import HTTPException

    raise HTTPException(status_code=400, detail={"error": message})


# The stored metadata of the key a write updates, set around LiteLLM's own stored-logging check.
_STORED_KEY_METADATA: Final[contextvars.ContextVar[Mapping[str, object] | None]] = contextvars.ContextVar(
    "kubetee_privacy_stored_key_metadata", default=None
)


def install_key_logging_refusal(module: Any) -> None:
    """Every key write that sets metadata (generate, update, regenerate, /user/new, bulk users).

    LiteLLM passes the requested metadata and the key's stored ``logging`` entries, both decrypted.
    """
    original: Final = module.credential_reference_rejection
    if _is_marked(original):
        return
    rejection: Final = module.CredentialReferenceRejection

    @functools.wraps(original)
    def credential_reference_rejection(*args: Any, **kwargs: Any) -> Any:
        stored: Final = {
            **(_STORED_KEY_METADATA.get() or {}),
            "logging": _argument(args, kwargs, "stored_logging", 1),
        }
        error: Final = logging_settings_error(_argument(args, kwargs, "requested_metadata", 0), stored)
        if error is not None:
            return rejection(400, error)
        return original(*args, **kwargs)

    _replace(module, "credential_reference_rejection", credential_reference_rejection)


def install_key_stored_metadata(module: Any) -> None:
    """Gives the key logging refusal the stored metadata of the key being updated (for callback_settings)."""
    original: Final = module.raise_on_logging_credential_change
    if _is_marked(original):
        return

    @functools.wraps(original)
    def raise_on_logging_credential_change(*args: Any, **kwargs: Any) -> Any:
        row: Final = _argument(args, kwargs, "existing_key_row", 1)
        token: Final = _STORED_KEY_METADATA.set(_metadata_mapping(getattr(row, "metadata", None)))
        try:
            return original(*args, **kwargs)
        finally:
            _STORED_KEY_METADATA.reset(token)

    _replace(module, "raise_on_logging_credential_change", raise_on_logging_credential_change)


def install_metadata_field_refusal(module: Any) -> None:
    """A top-level ``logging`` field of a key, team, organization or project write.

    LiteLLM's request models on the pinned base declare no such field, so it is dropped before it
    gets here; this refuses it if a model ever accepts it. Project endpoints call the
    ``_set_object_metadata_field`` alias, so it is patched too.
    """
    original: Final = module.set_object_metadata_field
    if _is_marked(original):
        return

    @functools.wraps(original)
    def set_object_metadata_field(object_data: Any, field_name: str, value: object) -> None:
        if field_name in _KEY_TEAM_LOGGING_FIELDS and _configured(value):
            _refuse(f"{field_name} is refused: {LOGGING_INTEGRATIONS_REFUSED}")
        return original(object_data=object_data, field_name=field_name, value=value)

    _replace(module, "set_object_metadata_field", set_object_metadata_field)
    if getattr(module, "_set_object_metadata_field", None) is original:
        _replace(module, "_set_object_metadata_field", set_object_metadata_field)


def install_team_logging_refusal(module: Any) -> None:
    """Team metadata on /team/new, /team/update and PATCH /team/{id}, compared with the stored row.

    Both team write paths call ``enforce_output_token_estimates_are_admin_only`` with the request
    (``PATCH`` passes the stored metadata merged with the patch) and the stored metadata.
    """
    original: Final = module.enforce_output_token_estimates_are_admin_only
    if _is_marked(original):
        return
    signature: Final = inspect.signature(original)

    @functools.wraps(original)
    def enforce_output_token_estimates_are_admin_only(*args: Any, **kwargs: Any) -> Any:
        arguments: Final = signature.bind(*args, **kwargs).arguments
        if arguments.get("entity") == "team":
            error = logging_settings_error(
                getattr(arguments.get("data"), "metadata", None), arguments.get("existing_metadata")
            )
            if error is not None:
                _refuse(error)
        return original(*args, **kwargs)

    _replace(module, "enforce_output_token_estimates_are_admin_only", enforce_output_token_estimates_are_admin_only)


def install_team_callback_refusal(module: Any) -> None:
    """POST /team/{team_id}/callback adds a logging integration to a team: always refused."""
    if _is_marked(module._validate_team_callback):
        return

    def _validate_team_callback(data: object) -> None:
        _refuse(f"team callbacks are refused: {LOGGING_INTEGRATIONS_REFUSED}")

    _replace(module, "_validate_team_callback", _validate_team_callback)


def settings_logging_violations(settings: Mapping[str, object]) -> list[str]:
    """litellm_settings defaults that would hand keys or teams a logging integration."""
    violations: Final[list[str]] = []
    team_defaults: Final = settings.get("default_team_settings")
    if isinstance(team_defaults, list):
        for index, team in enumerate(team_defaults):
            if isinstance(team, Mapping):
                violations.extend(_callback_violations(f"litellm_settings.default_team_settings[{index}]", team))
    for section in ("default_key_generate_params", "default_team_params"):
        defaults = settings.get(section)
        if isinstance(defaults, Mapping):
            error = logging_settings_error(defaults.get("metadata"), where=f"litellm_settings.{section}.metadata")
            if error is None and _configured(defaults.get("logging")):
                error = f"litellm_settings.{section}.logging is refused: {LOGGING_INTEGRATIONS_REFUSED}"
            if error is not None:
                violations.append(error)
    return violations


def install_proxy_server(module: Any) -> None:
    """One installer per module: ``after_import`` keeps the first callback registered for a module."""
    install_alerting_loader(module)
    install_config_write_refusal(module)


def install_config_write_refusal(module: Any) -> None:
    """Database writes of litellm_settings (/config/update and the settings endpoints)."""
    proxy_config: Final = getattr(module, "ProxyConfig", None)
    if proxy_config is None:
        return
    original: Final = proxy_config.reject_config_owned_writes
    if _is_marked(original):
        return

    @functools.wraps(original)
    def reject_config_owned_writes(self: Any, *, section_name: str, changed_keys: Mapping[str, Any]) -> None:
        if section_name == "litellm_settings" and isinstance(changed_keys, Mapping):
            violations: Final = settings_logging_violations(changed_keys)
            if violations:
                first = violations[0]
                _refuse(first if LOGGING_INTEGRATIONS_REFUSED in first else f"{first} ({LOGGING_INTEGRATIONS_REFUSED})")
        return original(self, section_name=section_name, changed_keys=changed_keys)

    proxy_config.reject_config_owned_writes = _marked(reject_config_owned_writes)


def _request_debug_off(self: object) -> bool:
    return False


def _ignore_request_debug(self: object, value: object) -> None:
    return None


# Alerts stay available; what they say is limited to identifiers and numbers.
# The failed call (or database call) that an alert is about is passed to the
# alert builder through a context variable: ``asyncio.create_task`` copies the
# context, so the alert task sees the exception its failure hook was handling.
_FAILED_CALL: Final[contextvars.ContextVar[BaseException | None]] = contextvars.ContextVar(
    "kubetee_privacy_failed_call", default=None
)
_FAILED_DB_CALL: Final[contextvars.ContextVar[tuple[BaseException, str] | None]] = contextvars.ContextVar(
    "kubetee_privacy_failed_db_call", default=None
)
# Alert destinations that would export more than the alert text.
REFUSED_ALERT_DESTINATIONS: Final = frozenset({"sentry"})
# The destinations ProxyLogging sends to itself. Any other name in the config's
# general_settings.alerting is loaded by LiteLLM as a logging integration (a v1
# alerting logger, but also langfuse, datadog, s3_v2...), past the callback
# allowlist, so it is not loaded and the startup check refuses it.
ALERT_DESTINATIONS: Final = frozenset({"slack", "ms_teams", "email", "webhook"})


def _alert_type_name(alert_type: object) -> str:
    return str(getattr(alert_type, "value", alert_type))


def _identifier(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def llm_failure_alert(exception: BaseException | None, request_data: object) -> str:
    """The failed-call alert: exception class, status code, model group and call id, never the error text."""
    if exception is None:
        return "LLM exception alert: details withheld (a provider error can quote the request)."
    data: Final = request_data if isinstance(request_data, Mapping) else {}
    parts: Final = [f"exception `{type(exception).__name__}`"]
    status: Final = getattr(exception, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        parts.append(f"status `{status}`")
    model: Final = _identifier(data.get("model"))
    if model is not None:
        parts.append(f"model group `{model}`")
    call_id: Final = _identifier(data.get("litellm_call_id"))
    if call_id is not None:
        parts.append(f"call id `{call_id}`")
    return (
        "LLM API call failed: "
        + ", ".join(parts)
        + ". The provider's error text is withheld: it can quote the request."
    )


def db_failure_alert(failure: tuple[BaseException, str] | None) -> str:
    """The failed database call alert: exception class and call type, never the error text or traceback."""
    if failure is None:
        return "DB exception alert: details withheld (a database error can quote the request)."
    exception, call_type = failure
    return (
        f"DB read/write call failed: exception `{type(exception).__name__}`, call type `{call_type}`. "
        "The error text and traceback are withheld: they can quote the request."
    )


def failed_tracking_text(failing_model: object) -> str:
    """What follows ``Failed Tracking Cost for`` in the alert: the model, not the error text or traceback."""
    model: Final = _identifier(failing_model) or "unknown"
    return f"model `{model}`: the error text is withheld (it can quote the request); see the gateway log."


def _argument(args: tuple[object, ...], kwargs: Mapping[str, object], name: str, index: int) -> object:
    if name in kwargs:
        return kwargs[name]
    return args[index] if len(args) > index else None


def install_proxy_alerts(module: Any) -> None:
    """``ProxyLogging`` alerts carry no request text, and ``sentry`` is dropped as an alert destination."""
    proxy_logging: Final = module.ProxyLogging

    original_failure: Final = proxy_logging.post_call_failure_hook
    if not _is_marked(original_failure):

        @functools.wraps(original_failure)
        async def post_call_failure_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
            exception: Final = _argument(args, kwargs, "original_exception", 1)
            token: Final = _FAILED_CALL.set(exception if isinstance(exception, BaseException) else None)
            try:
                return await original_failure(self, *args, **kwargs)
            finally:
                _FAILED_CALL.reset(token)

        proxy_logging.post_call_failure_hook = _marked(post_call_failure_hook)

    original_db_failure: Final = proxy_logging.failure_handler
    if not _is_marked(original_db_failure):

        @functools.wraps(original_db_failure)
        async def failure_handler(self: Any, *args: Any, **kwargs: Any) -> Any:
            exception: Final = _argument(args, kwargs, "original_exception", 0)
            call_type: Final = _argument(args, kwargs, "call_type", 2)
            token: Final = _FAILED_DB_CALL.set(
                (exception, str(call_type)) if isinstance(exception, BaseException) else None
            )
            try:
                return await original_db_failure(self, *args, **kwargs)
            finally:
                _FAILED_DB_CALL.reset(token)

        proxy_logging.failure_handler = _marked(failure_handler)

    original_handler: Final = proxy_logging.alerting_handler
    if not _is_marked(original_handler):

        @functools.wraps(original_handler)
        async def alerting_handler(
            self: Any, message: str, level: Any, alert_type: Any, request_data: dict | None = None
        ) -> Any:
            kind: Final = _alert_type_name(alert_type)
            if kind == "llm_exceptions":
                message = llm_failure_alert(_FAILED_CALL.get(), request_data)
            elif kind == "db_exceptions":
                message = db_failure_alert(_FAILED_DB_CALL.get())
            return await original_handler(
                self, message=message, level=level, alert_type=alert_type, request_data=request_data
            )

        proxy_logging.alerting_handler = _marked(alerting_handler)

    original_update: Final = proxy_logging.update_values
    if not _is_marked(original_update):

        @functools.wraps(original_update)
        def update_values(self: Any, *args: Any, **kwargs: Any) -> Any:
            alerting: Final = _argument(args, kwargs, "alerting", 0)
            if isinstance(alerting, list) and any(entry in REFUSED_ALERT_DESTINATIONS for entry in alerting):
                logging.getLogger("LiteLLM Proxy").error(
                    "kubetee_privacy: alerting destination(s) %s dropped: they export more than the alert text",
                    sorted(str(entry) for entry in alerting if entry in REFUSED_ALERT_DESTINATIONS),
                )
                kept: Final = [entry for entry in alerting if entry not in REFUSED_ALERT_DESTINATIONS]
                if "alerting" in kwargs or not args:
                    kwargs["alerting"] = kept
                else:
                    args = (kept, *args[1:])
            return original_update(self, *args, **kwargs)

        proxy_logging.update_values = _marked(update_values)


def install_slack_alerts(module: Any) -> None:
    """``SlackAlerting``'s slow-response alert never quotes the messages; failed cost tracking names the model only."""
    slack_alerting: Final = module.SlackAlerting

    original_helper: Final = slack_alerting._response_taking_too_long_callback_helper
    if not _is_marked(original_helper):

        @functools.wraps(original_helper)
        def _response_taking_too_long_callback_helper(self: Any, *args: Any, **kwargs: Any) -> Any:
            time_difference, model, api_base, _messages = original_helper(self, *args, **kwargs)
            return time_difference, model, api_base, WITHHELD

        slack_alerting._response_taking_too_long_callback_helper = _marked(_response_taking_too_long_callback_helper)

    original_tracking: Final = slack_alerting.failed_tracking_alert
    if not _is_marked(original_tracking):

        @functools.wraps(original_tracking)
        async def failed_tracking_alert(self: Any, error_message: str, failing_model: str) -> Any:
            return await original_tracking(
                self, error_message=failed_tracking_text(failing_model), failing_model=failing_model
            )

        slack_alerting.failed_tracking_alert = _marked(failed_tracking_alert)


def install_alerting_loader(module: Any) -> None:
    """The config's ``general_settings.alerting`` loads only the destinations in ``ALERT_DESTINATIONS``."""
    proxy_config: Final = getattr(module, "ProxyConfig", None)
    if proxy_config is None:
        return
    original: Final = proxy_config._load_alerting_settings
    if _is_marked(original):
        return

    @functools.wraps(original)
    def _load_alerting_settings(self: Any, general_settings: Any) -> Any:
        alerting: Final = general_settings.get("alerting") if isinstance(general_settings, Mapping) else None
        if isinstance(alerting, list):
            refused: Final = [entry for entry in alerting if entry not in ALERT_DESTINATIONS]
            if refused:
                logging.getLogger("LiteLLM Proxy").error(
                    "kubetee_privacy: alerting %s not loaded (allowed: %s)",
                    sorted(str(entry) for entry in refused),
                    ", ".join(sorted(ALERT_DESTINATIONS)),
                )
                general_settings = {
                    **general_settings,
                    "alerting": [entry for entry in alerting if entry in ALERT_DESTINATIONS],
                }
        return original(self, general_settings)

    proxy_config._load_alerting_settings = _marked(_load_alerting_settings)


def _sentry_refused() -> None:
    """Sentry is never initialised: it exports exceptions with their stack frames' local variables."""
    if os.environ.get("SENTRY_DSN"):
        logging.getLogger("LiteLLM Proxy").error(
            "kubetee_privacy: Sentry is not initialised: it would export stack frames with request data"
        )


def _is_slow_response_check(callback: object) -> bool:
    """``SlackAlerting.response_taking_too_long_callback`` bound to an alerting instance (its alert quotes no messages)."""
    slack_alerting: Final = getattr(sys.modules.get(SLACK_ALERTING_MODULE), "SlackAlerting", None)
    return (
        isinstance(slack_alerting, type)
        and isinstance(getattr(callback, "__self__", None), slack_alerting)
        and getattr(callback, "__func__", None) is slack_alerting.response_taking_too_long_callback
    )


def install_logging(module: Any) -> None:
    """``Logging.litellm_request_debug`` reads False and ignores the request's value; exporters are filtered."""
    current: Final = module.Logging.__dict__.get("litellm_request_debug")
    if not (isinstance(current, property) and _is_marked(current.fget)):
        module.Logging.litellm_request_debug = property(_marked(_request_debug_off), _ignore_request_debug)
    if not _is_marked(module.initialize_sentry):
        _replace(module, "initialize_sentry", _sentry_refused)
    install_combined_callbacks(module)


# Callbacks that keep what they receive inside the gateway process, named one
# module at a time: the proxy's own accounting, limits, routing and spend-log
# writer (whose rows the row-builder wrappers scrub), LiteLLM's Prometheus
# metrics (labels only, unchanged), the proxy's alerting (whose outage check
# needs the real exception for its status code, and whose alert builders put no
# request text in an alert: see install_proxy_alerts and install_slack_alerts),
# and the measured overlay loggers. Every
# other callback exports what it receives: an integration a key, team or the
# database names, a config callback, a guardrail (which may call an outside
# service), and any module this list does not name yet.
_IN_PROCESS_MODULES: Final = (
    frozenset(
        {
            "litellm._service_logger",
            "litellm.integrations.SlackAlerting.slack_alerting",
            "litellm.integrations.prometheus",
            "litellm.proxy.hooks.autorouter_baseline_cache",
            "litellm.proxy.hooks.batch_rate_limiter",
            "litellm.proxy.hooks.batch_redis_get",
            "litellm.proxy.hooks.cache_control_check",
            "litellm.proxy.hooks.dynamic_rate_limiter",
            "litellm.proxy.hooks.litellm_skills.main",
            "litellm.proxy.hooks.max_budget_per_session_limiter",
            "litellm.proxy.hooks.max_iterations_limiter",
            "litellm.proxy.hooks.mcp_semantic_filter.hook",
            "litellm.proxy.hooks.message_thread_ownership",
            "litellm.proxy.hooks.model_max_budget_limiter",
            "litellm.proxy.hooks.parallel_request_limiter",
            "litellm.proxy.hooks.parallel_request_limiter_v3",
            "litellm.proxy.hooks.prompt_cache_prediction",
            "litellm.proxy.hooks.prompt_injection_detection",
            "litellm.proxy.hooks.proxy_track_cost_callback",
            "litellm.proxy.hooks.responses_id_security",
            "litellm.proxy.hooks.sensitive_data_routing",
            "litellm.proxy.policy_engine.pipeline_executor",
            "litellm.proxy.telemetry.attempt_logger",
            "litellm.router_strategy.adaptive_router.hooks",
            "litellm.router_strategy.auto_router.auto_router",
            "litellm.router_strategy.budget_limiter",
            "litellm.router_strategy.complexity_router.complexity_router",
            "litellm.router_strategy.least_busy",
            "litellm.router_strategy.lowest_cost",
            "litellm.router_strategy.lowest_latency",
            "litellm.router_strategy.lowest_tpm_rpm",
            "litellm.router_strategy.lowest_tpm_rpm_v2",
            "litellm.router_strategy.quality_router.quality_router",
            "litellm.router_utils.pre_call_checks.continuation_prefill_check",
            "litellm.router_utils.pre_call_checks.deployment_affinity_check",
            "litellm.router_utils.pre_call_checks.encrypted_content_affinity_check",
            "litellm.router_utils.pre_call_checks.model_rate_limit_check",
            "litellm.router_utils.pre_call_checks.prompt_caching_deployment_check",
            "litellm.router_utils.pre_call_checks.responses_api_deployment_check",
            "litellm_enterprise.proxy.hooks.managed_files",
            "litellm_enterprise.proxy.hooks.managed_vector_stores",
        }
    )
    | _OVERLAY_CALLBACK_MODULES
)

# V2 callbacks read the call through LiteLLM's field views, past every per-callback
# copy, so only the in-process ones are dispatched: the proxy's Rust spend-log
# writer and limiters, and the adapters that run a CustomLogger (whose hooks are
# wrapped below). V2 exporters (the S3 logger) are dropped.
_IN_PROCESS_V2_MODULES: Final = frozenset(
    {
        "litellm.integrations.custom_logger_v2.legacy",
        "litellm.proxy.hooks.model_capacity_native",
        "litellm.proxy.hooks.parallel_request_limiter_v3_native",
        "litellm.proxy.hooks.rust_spend_logger",
    }
)

# The rest of the classification, which the upgrade guard test checks against
# the pinned LiteLLM source: every logger class there with a logging hook is
# named in-process above, is an exporter here, or is not dispatched. Behavior
# needs no list for exporters (any CustomLogger not named in-process gets the
# scrubbed copy); naming them makes a new upstream logger fail the guard until
# someone decides which it is.
#
# Exporters, by module: integrations, alerting destinations and loggers that
# send what they receive somewhere else. The proxy registers ShadowEvalLogger
# itself; it replays sampled requests to other models and a judge, so it is
# one. ``litellm.enterprise.litellm_enterprise`` is the vendored copy the
# package also ships.
_EXPORTER_MODULES: Final = frozenset(
    {
        "litellm.enterprise.litellm_enterprise.enterprise_callbacks.pagerduty.pagerduty",
        "litellm.integrations.agentops.agentops",
        "litellm.integrations.argilla",
        "litellm.integrations.arize.arize",
        "litellm.integrations.arize.arize_phoenix",
        "litellm.integrations.azure_sentinel.azure_sentinel",
        "litellm.integrations.azure_storage.azure_storage",
        "litellm.integrations.braintrust_logging",
        "litellm.integrations.clickhouse.clickhouse_spend_logger",
        "litellm.integrations.custom_guardrail",
        "litellm.integrations.datadog.datadog",
        "litellm.integrations.datadog.datadog_cost_management",
        "litellm.integrations.datadog.datadog_llm_obs",
        "litellm.integrations.datadog.datadog_metrics",
        "litellm.integrations.deepeval.deepeval",
        "litellm.integrations.galileo",
        "litellm.integrations.gcs_bucket.gcs_bucket",
        "litellm.integrations.gcs_pubsub.pub_sub",
        "litellm.integrations.generic_api.generic_api_callback",
        "litellm.integrations.lago",
        "litellm.integrations.langfuse.langfuse_otel",
        "litellm.integrations.langfuse.langfuse_prompt_management",
        "litellm.integrations.langsmith",
        "litellm.integrations.lens.exporter",
        "litellm.integrations.levo.levo",
        "litellm.integrations.literal_ai",
        "litellm.integrations.mlflow",
        "litellm.integrations.newrelic.newrelic",
        "litellm.integrations.newrelic.newrelic_metrics",
        "litellm.integrations.openmeter",
        "litellm.integrations.opentelemetry",
        "litellm.integrations.opik.opik",
        "litellm.integrations.otel.langfuse_logger",
        "litellm.integrations.otel.logger",
        "litellm.integrations.pointfive.logger",
        "litellm.integrations.posthog",
        "litellm.integrations.prompt_cache_alerts.detector",
        "litellm.integrations.shadow_eval_logger",
        "litellm.integrations.sqs",
        "litellm.integrations.weave.weave_otel",
        "litellm.integrations.zerobus.logger",
        "litellm.llms.base_llm.files.azure_blob_storage_backend",
        "litellm.proxy.example_config_yaml.custom_callbacks",
        "litellm_enterprise.enterprise_callbacks.pagerduty.pagerduty",
    }
)
# Exporters by base class: a guardrail may send the request to an outside service.
_EXPORTER_BASES: Final = frozenset({"litellm.integrations.custom_guardrail.CustomGuardrail"})
# V2 callbacks that are not dispatched: the S3 logger and any logger built by
# rust_logger() over the bare RustLogger (see _v2_module).
_DROPPED_V2_MODULES: Final = frozenset({"litellm.integrations.s3_v2", RUST_LOGGER_MODULE})
# String callback names LiteLLM registers itself. No string-named callback is
# dispatched; "cache" (response caching) is pinned off by the start-up check.
_DROPPED_CALLBACK_NAMES: Final = frozenset({"cache"})
# Function and bound-method callbacks LiteLLM registers itself that still run.
_IN_PROCESS_FUNCTION_CALLBACKS: Final = frozenset(
    {"litellm.integrations.SlackAlerting.slack_alerting.SlackAlerting.response_taking_too_long_callback"}
)


def is_in_process_consumer(callback: object) -> bool:
    return type(callback).__module__ in _IN_PROCESS_MODULES


# One WARNING per callback and outcome, naming the callback's class (or its
# function or string name) and module, never anything from a call.
_NOT_DISPATCHED: Final = "not-dispatched"
_SCRUBBED: Final = "scrubbed"
_MASKING_SKIPPED: Final = "masking-skipped"
_REQUEST_FIELD_IGNORED: Final = "request-field-ignored"
_KEY_TEAM_NOT_LOADED: Final = "key-team-not-loaded"
_WARNINGS: Final[Mapping[str, str]] = {
    _NOT_DISPATCHED: (
        "kubetee_privacy: callback %s is not dispatched: LiteLLM would hand it the live call details "
        "(string-named integration, bare function or V2 exporter)"
    ),
    _SCRUBBED: "kubetee_privacy: callback %s receives a scrubbed copy of each logging event, with no request or response content",
    _MASKING_SKIPPED: (
        "kubetee_privacy: logging_hook of callback %s is not called: it would receive the live call details "
        "and replace them for every later callback"
    ),
    _KEY_TEAM_NOT_LOADED: (
        "kubetee_privacy: logging integration %s, set on a key or team, is not loaded: this gateway does not "
        "export request data to logging integrations"
    ),
    _REQUEST_FIELD_IGNORED: (
        "kubetee_privacy: request field %s is ignored: this gateway does not export request data to logging "
        "integrations"
    ),
}
# Callback names can come from key and team settings: the set is bounded, so
# names cannot grow it (or the log) without limit.
_WARNED_MAX: Final = 256
_warned: Final[set[tuple[str, str]]] = set()  # mutable-ok: once-per-callback record


def callback_name(callback: object) -> str:
    """The callback's class, function or string name with its module; nothing from a call."""
    if isinstance(callback, str):
        return f"named {callback[:80]!r}"
    function: Final = getattr(callback, "__func__", callback)
    if inspect.isfunction(function) or inspect.isbuiltin(function):
        return f"{getattr(function, '__module__', None)}.{getattr(function, '__qualname__', None)}"
    cls: Final = type(callback)
    return f"{cls.__module__}.{cls.__qualname__}"


def _warn_once(outcome: str, callback: object, *, name: str | None = None) -> None:
    key: Final = (outcome, name if name is not None else callback_name(callback))
    if key in _warned or len(_warned) > _WARNED_MAX:
        return
    _warned.add(key)
    log: Final = logging.getLogger("LiteLLM Proxy")
    if len(_warned) > _WARNED_MAX:
        log.warning(
            "kubetee_privacy: more than %d callbacks dropped or scrubbed; no further ones are named", _WARNED_MAX
        )
        return
    log.warning(_WARNINGS[outcome], key[1])


def _dispatched(callback: object) -> bool:
    if _is_scrubbable_callback(callback):
        return True
    _warn_once(_NOT_DISPATCHED, callback)
    return False


def _v2_module(callback: object) -> str:
    """The module that defines a V2 callback.

    ``rust_logger()`` builds each Rust logger's class with ``type()`` inside its
    own module, over the base class its caller passes: the proxy's spend-log
    writer is a generated subclass of ``rust_spend_logger._SpendLogRustLogger``.
    The generated class carries the factory's module name, so the base names the
    callback. A logger built over the bare ``RustLogger`` names the factory and
    stays out.
    """
    cls: Final = type(callback)
    rust_logger: Final = getattr(sys.modules.get(RUST_LOGGER_MODULE), "RustLogger", None)
    if cls.__module__ == RUST_LOGGER_MODULE and cls is not rust_logger and len(cls.__bases__) == 1:
        return cls.__bases__[0].__module__
    return cls.__module__


def _is_scrubbable_callback(callback: object) -> bool:
    """Whether LiteLLM may dispatch to ``callback``.

    CustomLogger instances get a scrubbed copy at every hook (the seam and the
    receiver wrappers). In-process V2 callbacks run. String names, bare
    functions and V2 exporters, which would read the live call details, do not.
    """
    if isinstance(callback, str):
        return False
    if _is_slow_response_check(callback):
        return True
    custom_logger: Final = getattr(sys.modules.get(CUSTOM_LOGGER_MODULE), "CustomLogger", None)
    if isinstance(custom_logger, type) and isinstance(callback, custom_logger):
        return True
    v2: Final = getattr(sys.modules.get(CUSTOM_LOGGER_V2_MODULE), "CustomLoggerV2", None)
    return isinstance(v2, type) and isinstance(callback, v2) and _v2_module(callback) in _IN_PROCESS_V2_MODULES


def install_combined_callbacks(module: Any) -> None:
    """Legacy string-named integrations and bare function callbacks never run.

    LiteLLM hands them the live call details directly, past the per-callback
    copy that ``install_custom_logger`` scrubs, so they cannot be given a
    content-free payload: a key, team or database setting that names one is
    dropped instead. Names LiteLLM knows as CustomLogger-compatible are turned
    into instances before this point and keep running, scrubbed.
    """
    original: Final = module.Logging.get_combined_callback_list
    if _is_marked(original):
        return

    def get_combined_callback_list(self: Any, dynamic_success_callbacks: Any, global_callbacks: Any) -> list:
        return [
            callback
            for callback in original(self, dynamic_success_callbacks, global_callbacks)
            if _dispatched(callback)
        ]

    module.Logging.get_combined_callback_list = _marked(get_combined_callback_list)

    original_input: Final = module.Logging._input_callbacks
    if _is_marked(original_input):
        return

    def _input_callbacks(self: Any) -> tuple:
        """The pre-call and post-call list (``input_callback``) gets the same filter."""
        return tuple(callback for callback in original_input(self) if _dispatched(callback))

    module.Logging._input_callbacks = _marked(_input_callbacks)


# Every CustomLogger hook LiteLLM hands call details to, with the position of
# ``kwargs`` and ``messages`` after ``self``. Some dispatch sites pass the live
# details (pre-call, post-call, sync stream, failed attempt), so the scrub is
# applied where the hook receives them, whatever path called it.
_RECEIVER_HOOKS: Final[Mapping[str, tuple[int, int | None]]] = {
    "log_pre_api_call": (2, 1),
    "async_log_pre_api_call": (2, 1),
    "log_post_api_call": (0, None),
    "log_stream_event": (0, None),
    "async_log_stream_event": (0, None),
    "log_success_event": (0, None),
    "async_log_success_event": (0, None),
    "log_failure_event": (0, None),
    "async_log_failure_event": (0, None),
    "async_log_failed_attempt": (0, None),
}


def _scrubbed_hook_arguments(
    args: tuple[object, ...], kw: dict[str, object], kwargs_index: int, messages_index: int | None
) -> tuple[list[object], dict[str, object]]:
    positional: Final = list(args)
    for name, index, scrub in (
        ("kwargs", kwargs_index, lambda value: scrub_callback_kwargs(value) if isinstance(value, Mapping) else value),
        ("messages", messages_index, lambda value: []),
    ):
        if name in kw:
            kw[name] = scrub(kw[name])
        elif index is not None and index < len(positional):
            positional[index] = scrub(positional[index])
    return positional, kw


def _receiver(function: Callable[..., Any], kwargs_index: int, messages_index: int | None) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(function):

        @functools.wraps(function)
        async def async_hook(self: Any, *args: Any, **kw: Any) -> Any:
            if is_in_process_consumer(self):
                return await function(self, *args, **kw)
            _warn_once(_SCRUBBED, self)
            positional, named = _scrubbed_hook_arguments(args, dict(kw), kwargs_index, messages_index)
            return await function(self, *positional, **named)

        return _marked(async_hook)

    @functools.wraps(function)
    def hook(self: Any, *args: Any, **kw: Any) -> Any:
        if is_in_process_consumer(self):
            return function(self, *args, **kw)
        _warn_once(_SCRUBBED, self)
        positional, named = _scrubbed_hook_arguments(args, dict(kw), kwargs_index, messages_index)
        return function(self, *positional, **named)

    return _marked(hook)


# Hooks that receive the live call details and the result and return the pair
# LiteLLM logs from then on (meant for masking). An exporter's override is not
# called: it would see the live details, and what it returns would replace them
# for every later callback. The details and result come back unchanged.
_MASKING_HOOKS: Final = ("logging_hook", "async_logging_hook")


def _skipped_for_exporters(function: Callable[..., Any]) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(function):

        @functools.wraps(function)
        async def async_hook(self: Any, kwargs: Any, result: Any, call_type: Any = None, **kw: Any) -> Any:
            if is_in_process_consumer(self):
                return await function(self, kwargs, result, call_type, **kw)
            _warn_once(_MASKING_SKIPPED, self)
            return kwargs, result

        return _marked(async_hook)

    @functools.wraps(function)
    def hook(self: Any, kwargs: Any, result: Any, call_type: Any = None, **kw: Any) -> Any:
        if is_in_process_consumer(self):
            return function(self, kwargs, result, call_type, **kw)
        _warn_once(_MASKING_SKIPPED, self)
        return kwargs, result

    return _marked(hook)


def _wrap_receivers(cls: type) -> None:
    for name, (kwargs_index, messages_index) in _RECEIVER_HOOKS.items():
        function = cls.__dict__.get(name)
        if inspect.isfunction(function) and not _is_marked(function):
            setattr(cls, name, _receiver(function, kwargs_index, messages_index))
    for name in _MASKING_HOOKS:
        function = cls.__dict__.get(name)
        if inspect.isfunction(function) and not _is_marked(function):
            setattr(cls, name, _skipped_for_exporters(function))


def _subclasses(cls: type) -> list[type]:
    found: Final[list[type]] = []
    pending: Final = list(cls.__subclasses__())
    while pending:
        subclass = pending.pop()
        if subclass not in found:
            found.append(subclass)
            pending.extend(subclass.__subclasses__())
    return found


def unwrapped_receivers(cls: type) -> list[str]:
    """``Class.hook`` names of CustomLogger subclasses whose logging hooks are not wrapped."""
    return [
        f"{subclass.__module__}.{subclass.__qualname__}.{name}"
        for subclass in _subclasses(cls)
        for name in (*_RECEIVER_HOOKS, *_MASKING_HOOKS)
        if inspect.isfunction(subclass.__dict__.get(name)) and not _is_marked(subclass.__dict__[name])
    ]


def install_custom_logger(module: Any) -> None:
    custom_logger: Final = module.CustomLogger
    original: Final = custom_logger.redact_standard_logging_payload_from_model_call_details
    if not _is_marked(original):

        def redact_standard_logging_payload_from_model_call_details(self: Any, model_call_details: dict) -> dict:
            redacted = original(self, model_call_details)
            if is_in_process_consumer(self):
                return redacted
            _warn_once(_SCRUBBED, self)
            return scrub_callback_kwargs(redacted)

        custom_logger.redact_standard_logging_payload_from_model_call_details = _marked(
            redact_standard_logging_payload_from_model_call_details
        )

    current: Final = custom_logger.__dict__.get("__init_subclass__")
    if not (isinstance(current, classmethod) and _is_marked(current.__func__)):
        previous: Final = current

        def __init_subclass__(cls: type, **kw: Any) -> None:
            if isinstance(previous, classmethod):
                previous.__func__(cls, **kw)
            else:
                super(custom_logger, cls).__init_subclass__(**kw)
            _wrap_receivers(cls)

        custom_logger.__init_subclass__ = classmethod(_marked(__init_subclass__))
    for subclass in _subclasses(custom_logger):
        _wrap_receivers(subclass)


def guardrail_type(guardrail: Mapping[str, object]) -> object:
    params: Final = guardrail.get("litellm_params")
    if isinstance(params, Mapping):
        return params.get("guardrail")
    return getattr(params, "guardrail", None)


def install_guardrail_registry(module: Any) -> None:
    """Every guardrail LiteLLM creates (config, database poll, admin API) must be an allowed type."""
    handler: Final = module.InMemoryGuardrailHandler
    original: Final = handler.initialize_guardrail
    if _is_marked(original):
        return

    def initialize_guardrail(self: Any, guardrail: Any, *args: Any, **kw: Any) -> Any:
        kind = guardrail_type(guardrail) if isinstance(guardrail, Mapping) else None
        if kind not in ALLOWED_GUARDRAILS:
            raise ValueError(
                f"kubetee_privacy: guardrail type {kind!r} is not allowed "
                f"(allowed: {', '.join(sorted(ALLOWED_GUARDRAILS))})"
            )
        return original(self, guardrail, *args, **kw)

    handler.initialize_guardrail = _marked(functools.wraps(original)(initialize_guardrail))


def split_callback_names(value: object) -> tuple[list[object], list[object]]:
    """``(allowed, refused)`` callback names from a ``callbacks`` value (a list or one name)."""
    names: Final = list(value) if isinstance(value, (list, tuple)) else [value]
    return [name for name in names if _is_allowed_callback(name)], [
        name for name in names if not _is_allowed_callback(name)
    ]


def install_callback_loader(module: Any) -> None:
    """``initialize_callbacks_on_proxy`` loads only allowed names.

    It loads ``litellm_settings.callbacks`` and the legacy
    ``litellm_settings.guardrails`` default-on callbacks (presidio, lakera, ...),
    from the config file and from settings stored in the database. A refused
    name is logged and not loaded.
    """
    original: Final = module.initialize_callbacks_on_proxy
    if _is_marked(original):
        return

    def initialize_callbacks_on_proxy(value: Any, *args: Any, **kw: Any) -> Any:
        allowed, refused = split_callback_names(value)
        if refused:
            logging.getLogger("LiteLLM Proxy").error(
                "kubetee_privacy: refusing to load callbacks %s (allowed: %s and the overlay loggers)",
                [name if isinstance(name, str) else type(name).__name__ for name in refused],
                ", ".join(sorted(ALLOWED_CALLBACKS)),
            )
        if not allowed:
            return None
        return original(allowed, *args, **kw)

    _replace(module, "initialize_callbacks_on_proxy", functools.wraps(original)(initialize_callbacks_on_proxy))


class _InfoFloor(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.INFO


_FLOOR: Final = _InfoFloor()


def install_stdout_floor() -> None:
    for name in LITELLM_LOGGERS:
        logger = logging.getLogger(name)
        if _FLOOR not in logger.filters:
            logger.addFilter(_FLOOR)


_INSTALLERS: Final[tuple[tuple[str, Callable[[Any], None]], ...]] = (
    (SPEND_TRACKING_MODULE, install_spend_tracking),
    (RUST_ROWS_MODULE, install_rust_rows),
    (LEGACY_ROWS_MODULE, install_legacy_rows),
    (REDACT_MODULE, install_redaction),
    (PRE_CALL_MODULE, install_pre_call),
    (LOGGING_MODULE, install_logging),
    (CUSTOM_LOGGER_MODULE, install_custom_logger),
    (GUARDRAIL_REGISTRY_MODULE, install_guardrail_registry),
    (CALLBACK_UTILS_MODULE, install_callback_loader),
    (PROXY_UTILS_MODULE, install_proxy_alerts),
    (SLACK_ALERTING_MODULE, install_slack_alerts),
    (PROXY_SERVER_MODULE, install_proxy_server),
    (CALLBACK_VALIDATION_MODULE, install_key_logging_refusal),
    (MANAGEMENT_COMMON_MODULE, install_metadata_field_refusal),
    (AUTH_UTILS_MODULE, install_team_logging_refusal),
    (KEY_ENDPOINTS_MODULE, install_key_stored_metadata),
    (TEAM_CALLBACK_MODULE, install_team_callback_refusal),
)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    install_stdout_floor()
    for module_name, install in _INSTALLERS:
        after_import(module_name, install)


def assert_installed() -> None:
    """Fail unless every patch is in place on the real modules of this process."""
    spend: Final = importlib.import_module(SPEND_TRACKING_MODULE)
    rust_rows: Final = importlib.import_module(RUST_ROWS_MODULE)
    rust_inputs: Final = importlib.import_module("litellm.proxy.spend_tracking.rust_spend_log_inputs")
    legacy: Final = importlib.import_module(LEGACY_ROWS_MODULE)
    redact: Final = importlib.import_module(REDACT_MODULE)
    logging_module: Final = importlib.import_module(LOGGING_MODULE)
    pre_call: Final = importlib.import_module(PRE_CALL_MODULE)
    custom_logger: Final = importlib.import_module(CUSTOM_LOGGER_MODULE)
    track_cost: Final = importlib.import_module("litellm.proxy.hooks.proxy_track_cost_callback")
    guardrail_registry: Final = importlib.import_module(GUARDRAIL_REGISTRY_MODULE)
    callback_utils: Final = importlib.import_module(CALLBACK_UTILS_MODULE)
    init_guardrails: Final = importlib.import_module("litellm.proxy.guardrails.init_guardrails")
    proxy_server: Final = importlib.import_module(PROXY_SERVER_MODULE)
    proxy_utils: Final = importlib.import_module(PROXY_UTILS_MODULE)
    slack_alerting: Final = importlib.import_module(SLACK_ALERTING_MODULE)
    callback_validation: Final = importlib.import_module(CALLBACK_VALIDATION_MODULE)
    management_common: Final = importlib.import_module(MANAGEMENT_COMMON_MODULE)
    auth_utils: Final = importlib.import_module(AUTH_UTILS_MODULE)
    team_callbacks: Final = importlib.import_module(TEAM_CALLBACK_MODULE)
    key_endpoints: Final = importlib.import_module("litellm.proxy.management_endpoints.key_management_endpoints")
    team_endpoints: Final = importlib.import_module("litellm.proxy.management_endpoints.team_endpoints")
    request_debug: Final = logging_module.Logging.__dict__.get("litellm_request_debug")
    checks: Final = (
        ("prompt storage gate", spend.should_store_prompts_and_responses_in_spend_logs),
        ("prompt storage gate (per call)", spend.should_store_prompts_for_call),
        ("prompt storage gate (cost callback)", track_cost.should_store_prompts_for_call),
        ("Rust spend-log row input", rust_rows.spend_log_row_input),
        ("Rust spend-log row input (inputs)", rust_inputs.spend_log_row_input),
        ("legacy spend-log row", legacy.logging_payload),
        ("message redaction", redact.should_redact_message_logging),
        ("message redaction (logging)", logging_module.should_redact_message_logging),
        ("client redaction opt-out", pre_call._key_or_team_allows_client_message_redaction_opt_out),
        ("request debug", request_debug.fget if isinstance(request_debug, property) else None),
        ("combined callback list", logging_module.Logging.get_combined_callback_list),
        ("input callback list", logging_module.Logging._input_callbacks),
        ("callback payload", custom_logger.CustomLogger.redact_standard_logging_payload_from_model_call_details),
        (
            "callback hook wrapper",
            getattr(custom_logger.CustomLogger.__dict__.get("__init_subclass__"), "__func__", None),
        ),
        ("guardrail type allowlist", guardrail_registry.InMemoryGuardrailHandler.initialize_guardrail),
        ("callback loader", callback_utils.initialize_callbacks_on_proxy),
        ("callback loader (legacy guardrails)", init_guardrails.initialize_callbacks_on_proxy),
        ("callback loader (proxy config)", proxy_server.initialize_callbacks_on_proxy),
        ("Sentry refused", logging_module.initialize_sentry),
        ("failed-call alert", proxy_utils.ProxyLogging.post_call_failure_hook),
        ("failed database call alert", proxy_utils.ProxyLogging.failure_handler),
        ("alert text", proxy_utils.ProxyLogging.alerting_handler),
        ("alert destinations", proxy_utils.ProxyLogging.update_values),
        ("alert destinations (config)", proxy_server.ProxyConfig._load_alerting_settings),
        ("slow-response alert", slack_alerting.SlackAlerting._response_taking_too_long_callback_helper),
        ("failed cost-tracking alert", slack_alerting.SlackAlerting.failed_tracking_alert),
        ("request logging fields", pre_call._strip_client_callback_credentials),
        ("key and team logging settings", pre_call.key_and_team_logging_fields),
        ("key logging refusal", callback_validation.credential_reference_rejection),
        ("key logging refusal (key endpoints)", key_endpoints.credential_reference_rejection),
        ("logging field refusal", management_common.set_object_metadata_field),
        ("logging field refusal (key endpoints)", key_endpoints.set_object_metadata_field),
        ("logging field refusal (team endpoints)", team_endpoints.set_object_metadata_field),
        ("logging field refusal (alias)", management_common._set_object_metadata_field),
        ("key stored metadata", key_endpoints.raise_on_logging_credential_change),
        ("team logging refusal", auth_utils.enforce_output_token_estimates_are_admin_only),
        ("team logging refusal (team endpoints)", team_endpoints.enforce_output_token_estimates_are_admin_only),
        ("tenant OTel destinations", pre_call.resolve_tenant_otel_destinations),
        ("team callback refusal", team_callbacks._validate_team_callback),
        ("settings logging refusal", proxy_server.ProxyConfig.reject_config_owned_writes),
    )
    for name, patched in checks:
        if not _is_marked(patched):
            raise RuntimeError(f"kubetee_privacy: {name} patch is not installed in pid {os.getpid()}")
    unwrapped: Final = unwrapped_receivers(custom_logger.CustomLogger)
    if unwrapped:
        raise RuntimeError(f"kubetee_privacy: logging hooks are not wrapped in pid {os.getpid()}: {unwrapped[:5]}")
    for name in LITELLM_LOGGERS:
        if _FLOOR not in logging.getLogger(name).filters:
            raise RuntimeError(f"kubetee_privacy: the INFO floor is not installed on logger {name!r}")


# ---------------------------------------------------------------------------
# Startup check of the measured config (kubetee-entrypoint.sh).
# ---------------------------------------------------------------------------

# Config callbacks the gateway may load: metrics, and measured overlay loggers.
ALLOWED_CALLBACKS: Final = frozenset({"prometheus"})
_CALLBACK_KEYS: Final = ("callbacks", "success_callback", "failure_callback", "service_callback", "input_callback")
_TRUTHY_STRINGS: Final = frozenset({"1", "true", "yes", "on"})
# Read by LiteLLM before (CONFIG_FILE_PATH wins over --config) or instead of the config file.
_CONFIG_SOURCE_VARIABLES: Final = ("CONFIG_FILE_PATH", "WORKER_CONFIG", "LITELLM_CONFIG_BUCKET_NAME")
# docker-entrypoint.sh: a first argument that names a component, or LITELLM_COMPONENT, picks what runs.
_ENTRYPOINT_COMPONENTS: Final = frozenset({"proxy", "gateway", "backend", "ui", "migrations", "metrics", "collector"})


def _is_allowed_callback(value: object) -> bool:
    if not isinstance(value, str):
        return False
    if value in ALLOWED_CALLBACKS:
        return True
    module, dot, attribute = value.partition(".")
    return bool(dot and attribute and "." not in attribute and module in _OVERLAY_CALLBACK_MODULES)


# Values pydantic reads as false (LiteLLM reads LITELLM_OTEL_V2 as a pydantic bool); unset is false too.
_FALSE_STRINGS: Final = frozenset({"", "0", "false", "f", "no", "n", "off"})


def _truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return bool(value)


def _callback_violations(section: str, settings: Mapping[str, object]) -> list[str]:
    violations: Final[list[str]] = []
    for key in _CALLBACK_KEYS:
        value = settings.get(key)
        if value is None:
            continue
        entries = [value] if isinstance(value, str) else value if isinstance(value, list) else None
        if entries is None:
            violations.append(f"{section}.{key} must be a list of allowed callbacks")
            continue
        refused = [str(entry) for entry in entries if not _is_allowed_callback(entry)]
        if refused:
            violations.append(f"{section}.{key} enables callbacks outside the allowlist: {', '.join(refused)}")
    return violations


# litellm_settings the config must pin to literal false: the database could turn each one on otherwise.
_REQUIRED_FALSE_SETTINGS: Final[tuple[tuple[str, str], ...]] = (
    ("cache", "a response cache stores prompts and responses outside the guest"),
    ("set_verbose", "verbose logging prints request content"),
    ("json_logs_include_request", "logs would carry request content"),
)


def required_pin_violations(general: Mapping[str, object], settings: Mapping[str, object]) -> list[str]:
    """Settings the config must set to a literal safe value, so the config owns them and the database cannot.

    A key the config file declares is config-owned (``SettingsStore.owned_by_config``):
    a value stored in the database for it is never applied. A string such as
    ``os.environ/X`` is refused, because LiteLLM resolves it at load time.
    """
    violations: Final[list[str]] = []
    for key, why in _REQUIRED_FALSE_SETTINGS:
        if settings.get(key) is not False:
            violations.append(f"litellm_settings.{key} must be set to false: {why}")
    for key in ("success_callback", "failure_callback"):
        if key not in settings:
            violations.append(f"litellm_settings.{key} must be set ([] or allowed callbacks only)")
    if settings.get("custom_prometheus_metadata_labels") != []:
        violations.append(
            "litellm_settings.custom_prometheus_metadata_labels must be set to []: metrics would carry request metadata"
        )
    if general.get("disable_requester_ip_address_logging") is not True:
        violations.append("general_settings.disable_requester_ip_address_logging must be set to true")
    # No spend_logs_metadata_fields pin: the row scrub keeps MCP tool and server
    # names and the session id and drops arguments and results on both row builders.
    return violations


def config_violations(config: Mapping[str, object]) -> list[str]:
    """Every privacy invariant the config breaks, each naming its setting."""
    general = config.get("general_settings") or {}
    settings = config.get("litellm_settings") or {}
    if not isinstance(general, Mapping) or not isinstance(settings, Mapping):
        return ["general_settings and litellm_settings must be mappings"]
    violations: Final[list[str]] = []
    if general.get("store_prompts_in_spend_logs") is not False:
        violations.append("general_settings.store_prompts_in_spend_logs must be false")
    if settings.get("turn_off_message_logging") is not True:
        violations.append("litellm_settings.turn_off_message_logging must be true")
    if settings.get("log_raw_request_response") is not False:
        violations.append("litellm_settings.log_raw_request_response must be false")
    if general.get("spend_logs_prompt_storage") is not None:
        violations.append("general_settings.spend_logs_prompt_storage must not be set")
    violations.extend(required_pin_violations(general, settings))
    alerting = general.get("alerting")
    if alerting is not None:
        if not isinstance(alerting, list):
            violations.append("general_settings.alerting must be a list of alert destinations")
        else:
            refused_destinations = [str(entry) for entry in alerting if entry not in ALERT_DESTINATIONS]
            if refused_destinations:
                violations.append(
                    f"general_settings.alerting entries {refused_destinations} are not allowed: other names load a "
                    f"logging integration (allowed: {', '.join(sorted(ALERT_DESTINATIONS))})"
                )
    violations.extend(_callback_violations("litellm_settings", settings))
    violations.extend(settings_logging_violations(settings))
    if settings.get("guardrails"):
        violations.append(
            "litellm_settings.guardrails must not be set: legacy guardrails load outside callbacks "
            "(use top-level guardrails with an allowed type)"
        )
    if "include" in config:
        violations.append("include must not be set: every setting must be in the one measured config file")
    guardrails = config.get("guardrails") or []
    if not isinstance(guardrails, list):
        violations.append("guardrails must be a list")
    else:
        for index, guardrail in enumerate(guardrails):
            kind = guardrail_type(guardrail) if isinstance(guardrail, Mapping) else None
            if kind not in ALLOWED_GUARDRAILS:
                violations.append(
                    f"guardrails[{index}] type {kind!r} is not allowed (allowed: {', '.join(sorted(ALLOWED_GUARDRAILS))})"
                )
    return violations


def environment_violations(environ: Mapping[str, str], argv: Sequence[str]) -> list[str]:
    """What the environment and the CLI options (as LiteLLM's own parser reads them) turn on."""
    violations: Final[list[str]] = []
    if _truthy(environ.get("STORE_PROMPTS_IN_SPEND_LOGS", "")):
        violations.append("STORE_PROMPTS_IN_SPEND_LOGS must not be true")
    if environ.get("LITELLM_LOG", "").strip().upper() == "DEBUG":
        violations.append("LITELLM_LOG must not be DEBUG")
    if environ.get("USE_DDTRACE", "").strip().lower() == "true":
        violations.append("USE_DDTRACE must not be true: traces would leave the gateway")
    if environ.get("LITELLM_OTEL_V2", "").strip().lower() not in _FALSE_STRINGS:
        violations.append(
            "LITELLM_OTEL_V2 must not be set: key and team logging settings would become trace destinations"
        )
    violations.extend(
        f"{name} must not be set: LiteLLM would read a config other than --config"
        for name in _CONFIG_SOURCE_VARIABLES
        if name in environ
    )
    params: Final = proxy_cli_params(argv, environ)
    violations.extend(
        f"the gateway must not start with --{flag} (or its environment variable)"
        for flag in ("debug", "detailed_debug")
        if params.get(flag)
    )
    return violations


def proxy_arguments(argv: Sequence[str], environ: Mapping[str, str]) -> tuple[list[str], str | None]:
    """The arguments ``docker-entrypoint.sh`` hands to the ``litellm`` CLI, or why it would run something else."""
    component = environ.get("LITELLM_COMPONENT") or "proxy"
    arguments: Final = list(argv)
    first: Final = arguments[0] if arguments else ""
    if first in _ENTRYPOINT_COMPONENTS:
        component = first
        del arguments[0]
    elif first and not first.startswith("-"):
        return arguments, f"the image must run the LiteLLM proxy, not {first!r}"
    elif first == "--admin-agent":
        return arguments, "the image must run the LiteLLM proxy, not --admin-agent"
    if component != "proxy":
        return arguments, f"the image must run the LiteLLM proxy component, not {component!r}"
    return arguments, None


def proxy_cli_params(argv: Sequence[str], environ: Mapping[str, str]) -> Mapping[str, object]:
    """``argv`` parsed by LiteLLM's own click command, with its option environment variables from ``environ``."""
    from litellm.proxy.proxy_cli import run_server

    saved: Final = dict(os.environ)
    try:
        if environ is not os.environ:
            os.environ.clear()
            os.environ.update(environ)
        context = run_server.make_context("litellm", list(argv), resilient_parsing=True)
    finally:
        if environ is not os.environ:
            os.environ.clear()
            os.environ.update(saved)
    return dict(context.params)


def check_config(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> list[str]:
    """Violations for the image arguments ``argv`` (what ``kubetee-entrypoint.sh`` passes on) and the environment.

    The config path is the one LiteLLM will load: the entrypoint's component
    dispatch is replayed, then the arguments go through LiteLLM's own click
    parser (``-c``, ``--config``, ``--config=``, ``-cPATH``, last one wins).
    """
    import yaml

    environment: Final = os.environ if environ is None else environ
    arguments, wrong_command = proxy_arguments(argv, environment)
    if wrong_command is not None:
        return [wrong_command]
    path: Final = proxy_cli_params(arguments, environment).get("config")
    if not isinstance(path, str) or not path:
        return ["the gateway must start with --config <measured config>"]
    try:
        with open(path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        return [f"cannot read the config {path}: {type(error).__name__}"]
    if not isinstance(config, Mapping):
        return [f"the config {path} is not a mapping"]
    return config_violations(config) + environment_violations(environment, arguments)


def main(argv: Iterable[str]) -> int:
    arguments: Final = list(argv)
    violations: Final = check_config(arguments)
    if violations:
        sys.stderr.write("".join(f"kubetee_privacy: refusing to start: {violation}\n" for violation in violations))
        sys.stderr.flush()
        return 1
    sys.stdout.write(
        f"kubetee_privacy: {PRIVACY_INVARIANTS_ID} v{PRIVACY_INVARIANTS_VERSION}: config holds every invariant\n"
    )
    sys.stdout.flush()
    return 0


__all__ = [
    "ALERT_DESTINATIONS",
    "ALLOWED_CALLBACKS",
    "ALLOWED_GUARDRAILS",
    "INVARIANTS",
    "PRIVACY_INVARIANTS_ID",
    "PRIVACY_INVARIANTS_VERSION",
    "WITHHELD",
    "Invariant",
    "WithheldError",
    "assert_installed",
    "check_config",
    "config_violations",
    "db_failure_alert",
    "environment_violations",
    "failed_tracking_text",
    "guardrail_type",
    "install_on_import",
    "is_in_process_consumer",
    "llm_failure_alert",
    "proxy_arguments",
    "proxy_cli_params",
    "required_pin_violations",
    "scrub_callback_kwargs",
    "scrub_logging_kwargs",
    "scrub_logging_payload",
    "scrub_metadata",
    "scrub_model_parameters",
    "scrub_row_input",
    "scrub_spend_log_payload",
    "split_callback_names",
    "unwrapped_receivers",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
