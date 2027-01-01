# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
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
   Once the gateway serves requests, stdout and stderr carry no exception
   text (a provider's error text quotes the request): every log record, with
   or without a traceback, and every exception Python, asyncio or Uvicorn
   prints on its own shows the exception class, status, provider, model group
   and call id instead, and a traceback keeps only its frames and class names.
6. The gateway refuses to start unless its measured config pins the no-logging
   settings and enables no content exporter (``check_config``, run by
   kubetee-entrypoint.sh before LiteLLM starts). A key the config file sets is
   owned by the config and the database cannot change it, so the check
   requires an explicit literal safe value for each setting the database
   could otherwise turn on (a string such as ``os.environ/X`` is refused).
   Two of those keep request content out of the database: LiteLLM's Chat with
   saved conversations (``enable_new_chat_ui``) and its artifacts
   (``artifacts_enabled``) are pinned off. The variables of
   ``refused_variable`` are refused in the environment and in the config, and
   dropped when the database stores one: they put LiteLLM's Rust gateway in
   front of the Python proxy, where requests it admits never reach the code
   measured here, or turn on the export to the Lens tracing service.
7. The gateway generates the id of every call. LiteLLM takes ``litellm_call_id``
   from the client's ``x-litellm-call-id`` header (up to 256 characters) and,
   on routes that hand the body on as it came, from the body. The id is stored
   in the spend-log row (its ``litellm_call_id`` column, and ``request_id``
   when the response has no id of its own), named on log lines and returned in
   the response header. The header function now answers as for a request
   without the header, and a ``litellm_call_id`` in request data (the field,
   and the one under ``litellm_params`` that the row falls back to) that is
   not this call's own is removed, or replaced by the gateway's id where a
   failed call is logged (the id of the call LiteLLM set up, else a new one).
   The generic pass-through, which makes its own id, no longer hands the
   body's id to its callbacks under ``litellm_params``. A client's value is
   ignored, not refused.
8. LiteLLM's relays on a caller's own subscription (Antigravity, Codex and
   Cursor CLI) are not served. ``kubetee_route_guard`` removes their routes and
   asserts it; the rule is listed here with the others.

Nothing here touches billing, cost, Prometheus metrics, attestation or the
response stream: the scrubs run on logging copies after the call, add no
buffering and only copy small mappings.

The patches use the overlay's after-import finder (``kubetee_import_hooks``),
so each one is in place before any importer binds the patched name.
sitecustomize installs them in every process and kubetee-entrypoint.sh
asserts them on the real modules before LiteLLM starts.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import importlib
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, NoReturn

PRIVACY_INVARIANTS_ID: Final = "kubetee.gateway.privacy-invariants"
PRIVACY_INVARIANTS_VERSION: Final = 9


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
        "the user_agent field and as LiteLLM's automatic request tag (request_tags). The metadata kept in the "
        "database to bill a provider's background job later is scrubbed the same way.",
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
        "naming the field; a write may resend a key's or team's stored setting unchanged, reorder or remove its "
        "entries, or clear it. User metadata is refused the same way. A "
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
        "stdout-exception-text",
        "Once the gateway serves requests (ASGI startup complete, or the first request), stdout and stderr carry "
        "no exception text: a provider's error text can quote the request. This holds for every log record of the "
        "process at any level (a record factory, and a filter on LiteLLM's loggers and handler), with or without "
        "exc_info, for a multi-line message, and for an exception that nothing caught (sys.excepthook, "
        "threading.excepthook, sys.unraisablehook, asyncio's and Uvicorn's reports) or that is printed with "
        "traceback.print_exc. A failure line shows fixed fields instead: the exception class, HTTP status and "
        "provider, the call's model group and litellm_call_id. A traceback keeps its frames (file, line, function) "
        "and class names. On a failure line of LiteLLM's own code every argument is gated: a number stays, a string "
        "stays only if it is a configured model group, deployment model, deployment id, provider, a litellm function "
        "name or a UUID. Before the gateway serves, records are unchanged, so a failed start keeps its error text.",
    ),
    Invariant(
        "call-id-generated",
        "The gateway generates the id of every call (litellm_call_id, a UUID). A value the client sends, in the "
        "x-litellm-call-id header or as litellm_call_id in the body or query (the field, or the one under "
        "litellm_params), is ignored, not refused. So a spend-log row (its litellm_call_id, and its request_id "
        "when the response has no id of its own), a log line and the x-litellm-call-id response header never "
        "carry a call id of the client's choice.",
    ),
    Invariant(
        "guardrail-types",
        "Only three guardrail types can be created, whether from the config, the database or the admin API: "
        "tool_permission and litellm_content_filter, which run inside the gateway, and decision_model, only as a "
        "check on MCP tool calls. Any other type, which would send the request to an outside service, is refused, "
        "and so is a guardrail class loaded from a file (custom_guardrail_classes). The decision model check is "
        "created only with mode pre_mcp_call and a decision_model whose name ends in -tee, and runs only on a tool "
        "call and only through this gateway's own row of that name, so no caller's chat request goes to it: that "
        "model, a decision model or a chat model, receives the tool name and the arguments of a call that is about "
        "to leave for the tool server. Its other settings are default_on, checks, unreachable_fallback, timeout, max_input_chars "
        "and max_concurrent_decision_calls; any other is refused. The content filter is created only with mode pre_call and these "
        "settings: default_on, patterns, blocked_words, severity_threshold, and categories (category, enabled, "
        "action, severity_threshold). Any other setting is refused, image_model, the rerouting settings and rule "
        "files among them, so the filter calls no model or service and reads no rule file named in a setting. The "
        "text it matches reaches no log line, spend-log row or exporting callback; the caller's own error can name "
        "the matched rule or keyword. The legacy path (litellm_settings.guardrails and litellm_settings.callbacks, from the config or "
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
        "logging integration, legacy guardrails, prompt storage mode, verbose or debug logging, tracing, new keys "
        "written to a secret manager (key_management_settings.store_virtual_keys, also refused as a database write), or "
        "LITELLM_OTEL_V2 in any letter case, which turns key and team logging settings into trace destinations).",
    ),
    Invariant(
        "stored-content-features",
        "LiteLLM's features that store what a user sends in the gateway's database are off: Chat with saved "
        "conversations (general_settings.enable_new_chat_ui) and artifacts (general_settings.artifacts_enabled) must "
        "be false in the config, or the gateway does not start, and a setting saved in the database or the admin "
        "interface cannot turn them on. Their endpoints answer 404.",
    ),
    Invariant(
        "python-request-path",
        "Every request is served by the Python proxy that carries these patches. LiteLLM's Rust gateway, which can "
        "answer a request without it, never runs in front: the gateway does not start with LITELLM_RUST_FIRST or "
        "_LITELLM_GATEWAY_SUPERVISED set. Those names, and LITELLM_LENS_* and LENS_GATEWAY_SECRET (the export of "
        "requests to a Lens tracing service), are refused in the environment and in the config's "
        "environment_variables, and ignored when stored in the database.",
    ),
    Invariant(
        "subscription-relays",
        "LiteLLM's routes that relay a caller's request to an outside provider on the caller's own subscription are "
        "not served: /antigravity/code-assist/* (Google), /backend-api/codex/* (ChatGPT) and /cursor-cli/* (Cursor) "
        "answer 404 with or without a key.",
    ),
)

# Guardrail types that run inside the gateway, and the one that asks a TEE model about an MCP tool call; others call
# an outside service with the request.
CONTENT_FILTER: Final = "litellm_content_filter"
DECISION_MODEL: Final = "decision_model"
ALLOWED_GUARDRAILS: Final = frozenset({"tool_permission", CONTENT_FILTER, DECISION_MODEL})
# The decision model check sees tool calls only, never a chat request, and only with these settings.
DECISION_MODEL_SETTINGS: Final = frozenset(
    {
        "guardrail",
        "mode",
        "default_on",
        "decision_model",
        "checks",
        "unreachable_fallback",
        "timeout",
        "max_input_chars",
        "max_concurrent_decision_calls",
    }
)
# The content filter stays inside the gateway only with these settings, so any other one is refused, a setting
# of a later LiteLLM release included. Refused today, among others: image_model (sends the request's images to a
# model), on_sensitive_data and sensitive_data_route_to_model (send the request to another model),
# blocked_words_file and a category's category_file (rules read from a file nobody measured).
CONTENT_FILTER_SETTINGS: Final = frozenset(
    {"guardrail", "mode", "default_on", "patterns", "blocked_words", "categories", "severity_threshold"}
)
CONTENT_FILTER_CATEGORY_SETTINGS: Final = frozenset({"category", "enabled", "action", "severity_threshold"})

WITHHELD: Final = "[withheld by kubetee_privacy]"
EMPTY_JSON: Final = "{}"
_MARKER: Final = "_kubetee_privacy"

SPEND_TRACKING_MODULE: Final = "litellm.proxy.spend_tracking.spend_tracking_utils"
BACKGROUND_JOBS_MODULE: Final = "litellm.interactions.background_cost_polling"
RUST_ROWS_MODULE: Final = "litellm.proxy.spend_tracking.rust_spend_log_rows"
LEGACY_ROWS_MODULE: Final = "litellm.proxy.spend_tracking.legacy_spend_log_rows"
REDACT_MODULE: Final = "litellm.litellm_core_utils.redact_messages"
PRE_CALL_MODULE: Final = "litellm.proxy.litellm_pre_call_utils"
COMMON_PROCESSING_MODULE: Final = "litellm.proxy.common_request_processing"
LOGGING_MODULE: Final = "litellm.litellm_core_utils.litellm_logging"
CUSTOM_LOGGER_MODULE: Final = "litellm.integrations.custom_logger"
GUARDRAIL_REGISTRY_MODULE: Final = "litellm.proxy.guardrails.guardrail_registry"
CONTENT_FILTER_MODULE: Final = "litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter"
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
# litellm_previous_response_ids: LiteLLM stores it on a turn whose history it replayed from the spend log. This
# gateway stores no history to replay, and a caller can send the field itself with any text in it.
_NULLED_METADATA_KEYS: Final = frozenset(
    {
        "requester_ip_address",
        "requester_custom_headers",
        "requester_metadata",
        "proxy_server_request",
        "litellm_previous_response_ids",
    }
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


def install_background_jobs(module: Any) -> None:
    """The metadata LiteLLM keeps to bill a background job later goes through the spend-row scrub.

    A pass-through call that starts a job at the provider (``background: true`` on /openai and /azure, a fal.ai
    queue submit) leaves a ``LiteLLM_BackgroundResponseCreator`` row in the database, with the request metadata
    the spend row is later built from: the caller's own metadata and IP address among them.
    """
    if _is_marked(module.spend_metadata):
        return
    collect: Final = module.spend_metadata

    @functools.wraps(collect)
    def spend_metadata(logging_obj: Any) -> Mapping[str, object]:
        return scrub_metadata(collect(logging_obj))

    _replace(module, "spend_metadata", spend_metadata)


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
        mark_serving()
        _KNOWN.refresh()
        _CALL.set(data)
        for _, container in (("body", data), *containers(data)):
            for field in REQUEST_LOGGING_FIELDS & container.keys():
                del container[field]
                _warn_once(_REQUEST_FIELD_IGNORED, None, name=field)
        strip_credentials(data)

    _replace(module, "_strip_client_callback_credentials", _strip_client_callback_credentials)

    add_data: Final = module.add_litellm_data_to_request

    @functools.wraps(add_data)
    async def add_litellm_data_to_request(*args: Any, **kwargs: Any) -> Any:
        ignore_client_call_id(_argument(args, kwargs, "data", 0))
        return await add_data(*args, **kwargs)

    _replace(module, "add_litellm_data_to_request", add_litellm_data_to_request)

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
        "mixpanel_project_token",
        "mixpanel_region",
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


def _canonical(value: object) -> str:
    """One JSON form per value: ``True`` and ``1``, or ``1`` and ``1.0``, differ as they do once stored."""
    return json.dumps(value, sort_keys=True, default=str)


def _sequence(value: object) -> bool:
    return isinstance(value, list | tuple)


def _items_kept(requested: Sequence[object], stored: object) -> bool:
    """Every configured requested item is one of the stored items, compared whole (order is free)."""
    kept: Final = {_canonical(item) for item in stored} if _sequence(stored) else set()
    return all(_canonical(item) in kept for item in requested if _configured(item))


def _within(field: str, requested: object, stored: object) -> bool:
    """``requested`` keeps, reorders or removes stored settings and adds or changes none.

    ``logging`` entries are compared whole, so an entry cannot lose a callback variable (that
    could move it to another host). In ``callback_settings``, each list may lose items; every other
    value (``callback_vars``) must stay as stored, and may be cleared only together with every list.
    """
    if field == "logging" or not (isinstance(requested, Mapping) and isinstance(stored, Mapping)):
        if _sequence(requested):
            return _items_kept(requested, stored)
        return _canonical(requested) == _canonical(stored)
    lists_kept: Final = any(_sequence(value) and _configured(value) for value in requested.values())
    for key in requested.keys() | stored.keys():
        value, kept = requested.get(key), stored.get(key)
        if _sequence(value) or _sequence(kept):
            if _configured(value) and not _items_kept(value if _sequence(value) else [value], kept):
                return False
        elif not _configured(value):
            if _configured(kept) and lists_kept:
                return False
        elif _canonical(value) != _canonical(kept):
            return False
    return True


def _unchanged(field: str, requested: object, stored: object) -> bool:
    return _within(field, requested, stored) or _within(field, _decrypted(field, requested), _decrypted(field, stored))


def logging_settings_error(metadata: object, stored: object = None, *, where: str = "metadata") -> str | None:
    """The refusal for key, team or user metadata that adds or changes a logging integration, or None.

    ``stored`` is the row's metadata before the write (None for a new row). A write may resend a
    stored setting unchanged, as the admin UI does on every save and ``PATCH /team/{id}`` does when
    it merges the stored metadata, reorder or remove stored entries, or clear it; it may not add
    or change one. Values are compared in their JSON form, so ``True`` does not stand for ``1``.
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


def install_key_endpoints(module: Any) -> None:
    install_key_stored_metadata(module)
    install_user_logging_refusal(module)


def install_user_logging_refusal(module: Any) -> None:
    """``prepare_metadata_fields`` validates the metadata of /user/update and /key/update with the stored metadata.

    LiteLLM never loads user metadata ``logging``; the write is refused like a key's or team's.
    """
    original: Final = module.prepare_metadata_fields
    if _is_marked(original):
        return

    @functools.wraps(original)
    def prepare_metadata_fields(*args: Any, **kwargs: Any) -> Any:
        requested: Final = _argument(args, kwargs, "non_default_values", 1)
        error: Final = logging_settings_error(
            requested.get("metadata") if isinstance(requested, Mapping) else None,
            _argument(args, kwargs, "existing_metadata", 2),
        )
        if error is not None:
            _refuse(error)
        return original(*args, **kwargs)

    _replace(module, "prepare_metadata_fields", prepare_metadata_fields)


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


_TEAM_HOOK_PARAMETERS: Final = ("data", "existing_metadata", "entity")


def team_hook_problems(function: Callable[..., Any]) -> list[str]:
    """Why the team logging refusal would not see team writes through ``function``: renamed parameters or entity."""
    parameters: Final = inspect.signature(function).parameters
    problems: Final = [f"parameter {name!r} is missing" for name in _TEAM_HOOK_PARAMETERS if name not in parameters]
    entity: Final = parameters.get("entity")
    if entity is not None and '"team"' not in str(entity.annotation) and "'team'" not in str(entity.annotation):
        problems.append(f"entity is no longer annotated with 'team': {entity.annotation}")
    return problems


def team_write_problems(team_endpoints: Any) -> list[str]:
    """Why /team/new or /team/update would not reach the team logging refusal."""
    problems: Final[list[str]] = []
    for name in ("new_team", "update_team"):
        source = inspect.getsource(inspect.unwrap(getattr(team_endpoints, name)))
        if "enforce_output_token_estimates_are_admin_only(" not in source or 'entity="team"' not in source:
            problems.append(f"{name} no longer calls enforce_output_token_estimates_are_admin_only with entity='team'")
    return problems


def install_team_logging_refusal(module: Any) -> None:
    """Team metadata on /team/new, /team/update and PATCH /team/{id}, compared with the stored row.

    Both team write paths call ``enforce_output_token_estimates_are_admin_only`` with the request
    (``PATCH`` passes the stored metadata merged with the patch) and the stored metadata.
    """
    original: Final = module.enforce_output_token_estimates_are_admin_only
    if _is_marked(original):
        return
    problems: Final = team_hook_problems(original)
    if problems:
        raise RuntimeError(f"kubetee_privacy: cannot install the team logging refusal: {'; '.join(problems)}")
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
    """The proxy module's patches of this file, installed together."""
    install_alerting_loader(module)
    install_config_write_refusal(module)
    install_variable_refusal(module)
    install_serving_signal(module)


_RUST_GATEWAY_REFUSED: Final = (
    "LiteLLM's Rust gateway would run in front of the proxy and answer requests without its checks"
)
_LENS_REFUSED: Final = "requests would be exported to a Lens tracing service"
_REFUSED_VARIABLES: Final[Mapping[str, str]] = {
    "LITELLM_RUST_FIRST": _RUST_GATEWAY_REFUSED,
    "_LITELLM_GATEWAY_SUPERVISED": _RUST_GATEWAY_REFUSED,
    "LENS_GATEWAY_SECRET": _LENS_REFUSED,
}
_REFUSED_VARIABLE_PREFIXES: Final[Mapping[str, str]] = {"LITELLM_LENS_": _LENS_REFUSED}


def refused_variable(name: object) -> str | None:
    """Why this environment variable may not be set, whatever its value, or None. The letter case is ignored."""
    if not isinstance(name, str):
        return None
    upper: Final = name.strip().upper()
    return _REFUSED_VARIABLES.get(upper) or next(
        (why for prefix, why in _REFUSED_VARIABLE_PREFIXES.items() if upper.startswith(prefix)), None
    )


_VARIABLES_REPORTED: Final[set[str]] = set()


def _without_refused_variables(variables: Any, origin: str) -> Any:
    """``variables`` without the refused names, each reported once by name."""
    if not isinstance(variables, Mapping):
        return variables
    refused: Final = [name for name in variables if refused_variable(name) is not None]
    for name in refused:
        if name not in _VARIABLES_REPORTED:
            _VARIABLES_REPORTED.add(name)
            logging.getLogger("LiteLLM Proxy").warning(
                "kubetee_privacy: environment variable %s from the %s is ignored: %s", name, origin, refused_variable(name)
            )
    return {name: value for name, value in variables.items() if name not in refused} if refused else variables


def install_variable_refusal(module: Any) -> None:
    """The proxy's two writers of stored environment variables skip the refused names.

    The startup check reads the environment and the config file. ``environment_variables`` can also be a row of
    the database, applied while the proxy starts and again on every poll.
    """
    proxy_config: Final = getattr(module, "ProxyConfig", None)
    if proxy_config is None:
        return
    load: Final = proxy_config._load_environment_variables
    decrypt: Final = proxy_config.decrypt_and_set_db_env_variables
    if _is_marked(load):
        return

    @functools.wraps(load)
    def _load_environment_variables(self: Any, config: Any) -> Any:
        variables: Final = config.get("environment_variables") if isinstance(config, Mapping) else None
        kept: Final = _without_refused_variables(variables, "config")
        return load(self, config if kept is variables else {**config, "environment_variables": kept})

    @functools.wraps(decrypt)
    def decrypt_and_set_db_env_variables(self: Any, environment_variables: Any, *args: Any, **kw: Any) -> Any:
        return decrypt(self, _without_refused_variables(environment_variables, "database"), *args, **kw)

    proxy_config._load_environment_variables = _marked(_load_environment_variables)
    proxy_config.decrypt_and_set_db_env_variables = _marked(decrypt_and_set_db_env_variables)
    # Upstream's second name for the same method.
    proxy_config._decrypt_and_set_db_env_variables = proxy_config.decrypt_and_set_db_env_variables


def install_config_write_refusal(module: Any) -> None:
    """Database writes of litellm_settings and general_settings (/config/update and the settings endpoints)."""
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
        if section_name == "general_settings" and isinstance(changed_keys, Mapping):
            if stored_key_violations(changed_keys):
                _refuse(STORED_KEYS_REFUSED)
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


CALL_ID_FIELD: Final = "litellm_call_id"
CALL_ID_HEADER: Final = "x-litellm-call-id"
# The ids the gateway generated while it handles the current request, newest last: by LiteLLM's
# call id function, by this module, or as the id of a call LiteLLM set up (its logging object). A
# request runs in its own context, so this starts empty for each one and usually holds one id.
# Bounded, because a task that outlives a request (a worker loop) would grow it without end.
_GENERATED_CALL_IDS: Final[contextvars.ContextVar[tuple[str, ...]]] = contextvars.ContextVar(
    "kubetee_generated_call_ids", default=()
)
_GENERATED_CALL_IDS_KEPT: Final = 8
# Set while the startup check tries the patches: what it sends is not a client's.
_CALL_ID_PROBE: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar("kubetee_call_id_probe", default=False)


def _call_id_reported(outcome: str, where: str) -> None:
    if not _CALL_ID_PROBE.get():
        _warn_once(outcome, None, name=where)


def generated_call_id(value: object) -> bool:
    """Whether ``value`` is a call id the gateway generated while it handles the current request."""
    return isinstance(value, str) and value in _GENERATED_CALL_IDS.get()


def _generated(call_id: str) -> str:
    """Record a call id the gateway just generated for the current request."""
    known: Final = _GENERATED_CALL_IDS.get()
    if call_id not in known:
        _GENERATED_CALL_IDS.set((*known[1 - _GENERATED_CALL_IDS_KEPT :], call_id))
    return call_id


def _id_of_the_call_set_up(data: Mapping[str, object]) -> str | None:
    """The id of the logging object LiteLLM set up for this request data, if the data carries one.

    A client cannot send that object (a body is JSON), and LiteLLM sets it up with an id of its
    own: the one the header function gave the route, or one the route made itself (the generic
    pass-through, an MCP operation). No route gives it a value from the request.
    """
    logging_module: Final = sys.modules.get(LOGGING_MODULE)
    logging_obj: Final = data.get("litellm_logging_obj")
    if logging_module is None or not isinstance(logging_obj, logging_module.Logging):
        return None
    call_id: Final = getattr(logging_obj, "litellm_call_id", None)
    return call_id if isinstance(call_id, str) and call_id else None


def _own_call_id(data: Mapping[str, object], value: object) -> bool:
    """Whether a call id in request data is the gateway's: generated for this request, or the id of its call.

    The second case covers a call whose id is no longer among the last ones generated in its
    context (sub-requests of one task generate more).
    """
    return generated_call_id(value) or (isinstance(value, str) and value == _id_of_the_call_set_up(data))


def ignore_client_call_id(data: object, *, replace: bool = False) -> None:
    """Take out of request data a call id that is not the gateway's own for this request.

    Request data starts as the client's body (on some routes with the query merged in), so a
    ``litellm_call_id`` in it is the client's unless a route put the generated one there.

    Two places hold one: the field itself, and ``litellm_params.litellm_call_id``, which the
    spend-log row falls back to when the field is missing (a call that failed before it got an id).

    Where request data comes in, the field is removed: LiteLLM gives a call without an id a new
    UUID, so that is the same as a body without one. Where a failed call is logged (``replace``),
    LiteLLM gives an id only to some failures, so the field gets the gateway's id there: the id of
    the call LiteLLM set up for this data (the one the response header answers with), or a new one
    when it set up none. The one under ``litellm_params`` is removed in both.

    An id that LiteLLM set itself, outside its call id function and before it set up the call,
    cannot be told from a client's and is treated the same.
    """
    if not isinstance(data, dict):
        return
    params: Final = data.get("litellm_params")
    for holder, where, replaced in (
        (data, CALL_ID_FIELD, replace),
        (params, f"litellm_params.{CALL_ID_FIELD}", False),
    ):
        if isinstance(holder, dict) and CALL_ID_FIELD in holder and not _own_call_id(data, holder[CALL_ID_FIELD]):
            if replaced:
                holder[CALL_ID_FIELD] = _id_of_the_call_set_up(data) or _generated(str(uuid.uuid4()))
            else:
                del holder[CALL_ID_FIELD]
            _call_id_reported(_CALL_ID_NOT_USED, where)


def install_call_id(module: Any) -> None:
    """The gateway generates every call id; what a client sends as one is ignored.

    LiteLLM takes the id of a call from the ``x-litellm-call-id`` request header when it is at most
    256 characters, on every route, through one function. The id is stored in the spend-log row,
    named on log lines and returned in the response header, so a client could put text of its choice
    in all three. That function now answers as it does for a request without the header. A route
    that already holds the id it generated and asks again gets the same id.

    The request body is the other way in (the field, and the same field under ``litellm_params``):
    see ``ignore_client_call_id``, applied where the common request processor takes the data, where
    LiteLLM adds its own fields to it, and where a failed call is logged.
    """
    if _is_marked(module.resolve_litellm_call_id):
        return
    resolve: Final = module.resolve_litellm_call_id

    @functools.wraps(resolve)
    def resolve_litellm_call_id(client_call_id: str | None) -> str:
        if generated_call_id(client_call_id):
            return client_call_id  # type: ignore[return-value]  # narrowed by generated_call_id
        if client_call_id is not None:
            _call_id_reported(_CALL_ID_IGNORED, f"request header {CALL_ID_HEADER}")
        return _generated(resolve(None))

    _replace(module, "resolve_litellm_call_id", resolve_litellm_call_id)

    processing: Final = module.ProxyBaseLLMRequestProcessing
    init: Final = processing.__init__

    @functools.wraps(init)
    def takes_request_data(self: Any, *args: Any, **kwargs: Any) -> None:
        ignore_client_call_id(_argument(args, kwargs, "data", 0))
        init(self, *args, **kwargs)

    processing.__init__ = _marked(takes_request_data)


PASS_THROUGH_MODULE: Final = "litellm.proxy.pass_through_endpoints.pass_through_endpoints"
_PASS_THROUGH_KWARGS: Final = ("init_kwargs_for_pass_through_endpoint", "_init_kwargs_for_pass_through_endpoint")


def install_pass_through(module: Any) -> None:
    """A pass-through call hands no call id of the client's to its callbacks.

    The generic pass-through makes its own id and never reads the header. But it moves every
    LiteLLM parameter of the body, ``litellm_call_id`` among them, under ``litellm_params`` of what
    its success and failure callbacks receive. The spend-log row reads that one only when the call
    has no id, which a pass-through call always has, so no row took it. It is removed all the same:
    it is text of the client's choice, of any length, and the gateway generates the id of every call.
    """
    helpers: Final = module.HttpPassThroughEndpointHelpers
    if _is_marked(vars(helpers)[_PASS_THROUGH_KWARGS[0]].__func__):
        return
    build: Final = helpers.init_kwargs_for_pass_through_endpoint

    @functools.wraps(build)
    def init_kwargs_for_pass_through_endpoint(*args: Any, **kwargs: Any) -> Any:
        built: Final = build(*args, **kwargs)
        params: Final = built.get("litellm_params") if isinstance(built, dict) else None
        if (
            isinstance(params, dict)
            and CALL_ID_FIELD in params
            and (params[CALL_ID_FIELD] is None or params[CALL_ID_FIELD] != built.get(CALL_ID_FIELD))
        ):
            del params[CALL_ID_FIELD]
            _call_id_reported(_CALL_ID_NOT_USED, f"litellm_params.{CALL_ID_FIELD} of a pass-through call")
        return built

    patched: Final = staticmethod(_marked(init_kwargs_for_pass_through_endpoint))
    for name in _PASS_THROUGH_KWARGS:
        setattr(helpers, name, patched)


def _call_id_problems(common: Any) -> Sequence[str]:
    """What is wrong with the generated call id in this process: empty when nothing is."""
    resolve: Final = common.resolve_litellm_call_id
    aliases: Final = [
        f"{name}.{attribute}"
        for name, importer in list(sys.modules.items())
        if importer is not None and name.startswith("litellm.")
        for attribute in ("resolve_litellm_call_id", "add_litellm_data_to_request")
        if callable(vars(importer).get(attribute)) and not _is_marked(vars(importer)[attribute])
    ]
    if aliases:
        return [f"not patched: {', '.join(sorted(aliases)[:5])}"]

    def probe() -> Sequence[str]:
        _CALL_ID_PROBE.set(True)
        sent: Final = "kubetee-probe"
        first, second = resolve(sent), resolve(sent)
        data: Final[dict[str, object]] = {CALL_ID_FIELD: sent}
        ignore_client_call_id(data)
        kept: Final[dict[str, object]] = {CALL_ID_FIELD: first}
        ignore_client_call_id(kept)
        nested: Final[dict[str, object]] = {"litellm_params": {CALL_ID_FIELD: sent}}
        ignore_client_call_id(nested)
        failed: Final[dict[str, object]] = {CALL_ID_FIELD: sent, "litellm_params": {CALL_ID_FIELD: sent}}
        ignore_client_call_id(failed, replace=True)
        failed_under: Final = failed.get(CALL_ID_FIELD)
        return [
            problem
            for problem, wrong in (
                ("a generated call id is not a UUID", not all(_CALL_ID.fullmatch(value) for value in (first, second))),
                ("two calls got the same id", first == second),
                ("an id that was generated is not given back", resolve(first) != first),
                ("a client's id stays in the request data", CALL_ID_FIELD in data),
                ("a client's id stays in litellm_params of the request data", nested != {"litellm_params": {}}),
                (
                    "a failed call keeps a client's id",
                    not (isinstance(failed_under, str) and _CALL_ID.fullmatch(failed_under))
                    or failed != {CALL_ID_FIELD: failed_under, "litellm_params": {}},
                ),
                ("the generated id is removed from the request data", kept.get(CALL_ID_FIELD) != first),
            )
            if wrong
        ]

    # In a context of its own: the probe's ids are not ids of a request.
    return contextvars.copy_context().run(probe)


def install_proxy_alerts(module: Any) -> None:
    """``ProxyLogging`` alerts carry no request text, and ``sentry`` is dropped as an alert destination."""
    proxy_logging: Final = module.ProxyLogging

    original_failure: Final = proxy_logging.post_call_failure_hook
    if not _is_marked(original_failure):

        @functools.wraps(original_failure)
        async def post_call_failure_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
            exception: Final = _argument(args, kwargs, "original_exception", 1)
            # Before LiteLLM logs the failure: a call that failed early still holds the body's id. It gets a
            # generated one, because LiteLLM gives an id only to some of the failures that have none.
            ignore_client_call_id(_argument(args, kwargs, "request_data", 0), replace=True)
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
    init: Final = module.Logging.__init__
    if not _is_marked(init):

        @functools.wraps(init)
        def sets_up_a_call(self: Any, *args: Any, **kwargs: Any) -> None:
            """The id of a call LiteLLM sets up is the gateway's: see ``generated_call_id``.

            A route that makes the id itself (the generic pass-through, an MCP operation) does not
            ask the call id function for it, so it is recorded here, where every call gets its id.
            """
            init(self, *args, **kwargs)
            call_id: Final = getattr(self, "litellm_call_id", None)
            if isinstance(call_id, str) and call_id:
                _generated(call_id)

        module.Logging.__init__ = _marked(sets_up_a_call)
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
        "litellm.integrations.lens.sdk_callback",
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
        "litellm.integrations.prefix_block_hashes",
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
_CALL_ID_IGNORED: Final = "call-id-ignored"
_CALL_ID_NOT_USED: Final = "call-id-not-used"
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
    _CALL_ID_IGNORED: "kubetee_privacy: %s sent by a client is ignored: this gateway generates the id of every call",
    _CALL_ID_NOT_USED: (
        "kubetee_privacy: %s in request data is not used: it is not this call's id as the gateway generated it "
        "(a client sent it, or LiteLLM set it before it set up the call). The gateway generates the id of every call"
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


def _as_fields(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    dump: Final = getattr(value, "model_dump", None)
    return dump() if callable(dump) else None


def _set_fields(params: Mapping[str, object]) -> set[str]:
    """The settings that differ from LiteLLM's own default: a stored guardrail carries every field."""
    from litellm.types.guardrails import LitellmParams

    defaults: Final = LitellmParams.model_fields
    return {
        str(name)
        for name, value in params.items()
        if value is not None and not (name in defaults and value == defaults[name].default)
    }


def content_filter_violations(params: object) -> list[str]:
    """Why these content filter settings are refused. Settings are named, their values never quoted."""
    fields: Final = _as_fields(params)
    if fields is None:
        return ["its litellm_params must be a mapping"]
    violations: Final = [
        f"setting {name} is not allowed" for name in sorted(_set_fields(fields) - CONTENT_FILTER_SETTINGS)
    ]
    mode: Final = fields.get("mode")
    if (list(mode) if isinstance(mode, (list, tuple)) else [mode]) != ["pre_call"]:
        violations.append("mode must be pre_call")
    categories: Final = fields.get("categories")
    if categories is not None:
        entries: Final = (
            [_as_fields(entry) for entry in categories] if isinstance(categories, (list, tuple)) else [None]
        )
        if any(entry is None for entry in entries):
            violations.append("categories must be a list of mappings")
        refused: Final = {
            str(name)
            for entry in entries
            if entry is not None
            for name, value in entry.items()
            if value is not None and name not in CONTENT_FILTER_CATEGORY_SETTINGS
        }
        violations.extend(f"category setting {name} is not allowed" for name in sorted(refused))
    return violations


def decision_model_violations(params: object) -> list[str]:
    """Why these decision model settings are refused. Settings are named, their values never quoted."""
    fields: Final = _as_fields(params)
    if fields is None:
        return ["its litellm_params must be a mapping"]
    violations: Final = [
        f"setting {name} is not allowed" for name in sorted(_set_fields(fields) - DECISION_MODEL_SETTINGS)
    ]
    mode: Final = fields.get("mode")
    if (list(mode) if isinstance(mode, (list, tuple)) else [mode]) != ["pre_mcp_call"]:
        violations.append("mode must be pre_mcp_call")
    model: Final = fields.get("decision_model")
    if not isinstance(model, str) or not model.endswith("-tee"):
        violations.append("decision_model must be a -tee model")
    return violations


def guardrail_violation(guardrail: object) -> str | None:
    """Why this guardrail may not run in the gateway, or None."""
    kind: Final = guardrail_type(guardrail) if isinstance(guardrail, Mapping) else None
    if not isinstance(kind, str) or kind not in ALLOWED_GUARDRAILS:
        return f"type {kind!r} is not allowed (allowed: {', '.join(sorted(ALLOWED_GUARDRAILS))})"
    settings: Final = _SETTINGS_CHECKS.get(kind)
    violations: Final = settings(guardrail.get("litellm_params")) if settings is not None else []
    return f"type {kind!r}: {'; '.join(violations)}" if violations else None


_SETTINGS_CHECKS: Final[Mapping[str, Callable[[object], list[str]]]] = MappingProxyType(
    {CONTENT_FILTER: content_filter_violations, DECISION_MODEL: decision_model_violations}
)


def _refuse_guardrail(guardrail: object) -> None:
    violation: Final = guardrail_violation(guardrail)
    if violation is not None:
        raise ValueError(f"kubetee_privacy: guardrail {violation}")


def _install_mounted_guardrail_refusal(handler: Any) -> None:
    """The second way to create a guardrail: a class the config mounts, activated by a database row or the admin API.

    It builds and registers the callback without ``initialize_guardrail``, so the same allowlist is applied to its
    two steps, and no class can be mounted at all.
    """
    prepare: Final = handler.prepare_mounted_guardrail
    install: Final = handler.install_mounted_guardrail
    register: Final = handler.register_mounted_classes

    @functools.wraps(prepare)
    def prepare_mounted_guardrail(self: Any, guardrail: Any, *args: Any, **kw: Any) -> Any:
        _refuse_guardrail(guardrail)
        return prepare(self, guardrail, *args, **kw)

    @functools.wraps(install)
    def install_mounted_guardrail(self: Any, guardrail_id: Any, guardrail: Any, *args: Any, **kw: Any) -> Any:
        _refuse_guardrail(guardrail)
        return install(self, guardrail_id, guardrail, *args, **kw)

    @functools.wraps(register)
    def register_mounted_classes(self: Any, classes: Any, *args: Any, **kw: Any) -> Any:
        if classes:
            raise ValueError(f"kubetee_privacy: {CUSTOM_GUARDRAIL_CLASSES_REFUSED}")
        return register(self, classes, *args, **kw)

    handler.prepare_mounted_guardrail = _marked(prepare_mounted_guardrail)
    handler.install_mounted_guardrail = _marked(install_mounted_guardrail)
    handler.register_mounted_classes = _marked(register_mounted_classes)


CUSTOM_GUARDRAIL_CLASSES_REFUSED: Final = (
    "custom_guardrail_classes must not be set: a guardrail class loaded from a file runs code outside the image"
)


def install_guardrail_registry(module: Any) -> None:
    """Every guardrail LiteLLM creates (config, database poll, admin API) must be an allowed type and settings."""
    handler: Final = module.InMemoryGuardrailHandler
    original: Final = handler.initialize_guardrail
    if _is_marked(original):
        return
    _install_mounted_guardrail_refusal(handler)

    def initialize_guardrail(self: Any, guardrail: Any, *args: Any, **kw: Any) -> Any:
        _refuse_guardrail(guardrail)
        building: Final = _BUILDING_GUARDRAIL.set(True)
        try:
            return original(self, guardrail, *args, **kw)
        finally:
            _BUILDING_GUARDRAIL.reset(building)

    handler.initialize_guardrail = _marked(functools.wraps(original)(initialize_guardrail))


# Set while a guardrail is created: the content filter's log lines are then about its settings, not a request.
_BUILDING_GUARDRAIL: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar(
    "kubetee_building_guardrail", default=False
)
FILTER_LINE_WITHHELD: Final = "kubetee_privacy: litellm_content_filter log line withheld (it can quote the request)"


class _ContentFilterLog:
    """The content filter's logger. Its lines on a request quote the matched text, so each keeps its level only."""

    def __init__(self, target: logging.Logger) -> None:
        self._target = target

    def log(self, level: int, msg: object, *args: object, **kw: Any) -> None:
        if _BUILDING_GUARDRAIL.get():
            self._target.log(level, msg, *args, **{"stacklevel": 3, **kw})
        else:
            self._target.log(level, FILTER_LINE_WITHHELD, stacklevel=3)

    def debug(self, msg: object, *args: object, **kw: Any) -> None:
        self.log(logging.DEBUG, msg, *args, **kw)

    def info(self, msg: object, *args: object, **kw: Any) -> None:
        self.log(logging.INFO, msg, *args, **kw)

    def warning(self, msg: object, *args: object, **kw: Any) -> None:
        self.log(logging.WARNING, msg, *args, **kw)

    def error(self, msg: object, *args: object, **kw: Any) -> None:
        self.log(logging.ERROR, msg, *args, **kw)

    def critical(self, msg: object, *args: object, **kw: Any) -> None:
        self.log(logging.CRITICAL, msg, *args, **kw)

    def exception(self, msg: object, *args: object, **kw: Any) -> None:
        self.log(logging.ERROR, msg, *args, **{"exc_info": True, **kw})

    def isEnabledFor(self, level: int) -> bool:  # logging.Logger's name
        return self._target.isEnabledFor(level)


def install_content_filter_log(module: Any) -> None:
    if not isinstance(module.verbose_proxy_logger, _ContentFilterLog):
        module.verbose_proxy_logger = _ContentFilterLog(module.verbose_proxy_logger)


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


# ---------------------------------------------------------------------------
# stdout and stderr: no exception text once the gateway serves requests.
#
# The guest's stdout and stderr are readable by the host and are collected
# outside the guest. When a call fails, the provider's error text quotes the
# request (the rejected role, the rejected schema, a validation dump with the
# input value), and LiteLLM writes that text several times: the router's
# attempt and fallback lines, the proxy's failure line, and the traceback.
#
# The scrub runs on every log record of the process (a record factory), again
# as a filter on LiteLLM's loggers and handler, and on the three ways Python
# prints an exception without logging (sys.excepthook, threading.excepthook,
# sys.unraisablehook, traceback.print_exception). What it writes instead of an
# exception's text is fixed fields: the exception class, HTTP status and
# provider, and the call's model group and litellm_call_id, each only when it is
# a name the gateway configured or generated itself. A traceback keeps its
# frames (file, line, function) and class names and loses the messages and the
# source lines.
#
# Two kinds of record:
# - LiteLLM's own (logger name LiteLLM* or litellm*, not written by an overlay
#   module). Its log calls pass their values as %-arguments, so the template is
#   upstream source text and the arguments are the data. A record that is about
#   a failure (it carries an exception, is at ERROR or above, has a template
#   that names a failure, or an argument that reads as exception text) keeps
#   its template and has every argument gated: numbers stay, a string stays
#   only if it is a configured model group, deployment model, deployment id,
#   provider, a litellm function name or a UUID, everything else is withheld.
# - every other record (uvicorn, asyncio, httpx, the measured overlay
#   modules). It keeps its own text; exception arguments, and arguments that
#   repeat the text of an exception the scrub has seen, are withheld.
#
# Until the gateway serves (ASGI startup complete, or the first request), no
# record is changed: nothing can quote a request that has not arrived, and a
# failed start keeps its full error text.
# ---------------------------------------------------------------------------

LOG_WITHHELD: Final = "[withheld]"
LOG_TEXT_WITHHELD: Final = "log text withheld"
LITELLM_LOGGING_MODULE: Final = "litellm._logging"
# What the scrub already did to a record, kept beside it: an attribute would be printed by a JSON formatter.
_STAMPS: Final[weakref.WeakKeyDictionary[logging.LogRecord, int]] = weakref.WeakKeyDictionary()
_STAMP_CLEAN: Final = 1
_STAMP_FLAGGED: Final = 2
_STAMP_DONE: Final = 3
_OVERLAY_DIR: Final = os.path.dirname(os.path.abspath(__file__))
_OVERLAY_FILES: Final = frozenset({"redpill_tee.py", "sitecustomize.py"})
_STANDARD_RECORD_KEYS: Final = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
}
_SERVING: Final = threading.Event()
# The request the current task is serving (the proxy's own request dict), for the model group and call id.
_CALL: Final[contextvars.ContextVar[Mapping[str, object] | None]] = contextvars.ContextVar(
    "kubetee_privacy_call", default=None
)
_CALL_ID: Final = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
# A template that names a failure: its arguments are gated on a LiteLLM record.
_FAILURE_WORDS: Final = re.compile(
    r"exception|error|fail|traceback|invalid|refus|reject|denied|unable|cannot|could not|timed out|timeout",
    re.IGNORECASE,
)
# Text that reads as an exception: a traceback, a word ending in Error or Exception, a provider status line.
_FAILURE_SHAPE: Final = re.compile(r"Traceback \(most recent call last\)|(?:Error|Exception)\b|Error code: \d{3}")
_LEADING_CLASS: Final = re.compile(
    r"(?:\b(litellm|openai|httpx)\.(?:exceptions\.)?)?\b([A-Z][A-Za-z]{0,80}(?:Error|Exception)|Timeout)\b"
)
_STATUS_LINE: Final = re.compile(r"Error code: (\d{3})\b")
_SHAPE_SCAN_MAX: Final = 4096
_MAX_FRAMES: Final = 40
_MAX_CHAIN: Final = 16
# The status LiteLLM's exception classes set themselves, for a line that carries only the class name.
_LITELLM_STATUS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "BadRequestError": 400,
        "ContextWindowExceededError": 400,
        "ContentPolicyViolationError": 400,
        "UnsupportedParamsError": 400,
        "AuthenticationError": 401,
        "PaymentRequiredError": 402,
        "PermissionDeniedError": 403,
        "NotFoundError": 404,
        "Timeout": 408,
        "UnprocessableEntityError": 422,
        "RateLimitError": 429,
        "InternalServerError": 500,
        "APIConnectionError": 500,
        "BadGatewayError": 502,
        "ServiceUnavailableError": 503,
    }
)


def mark_serving() -> None:
    """From here on stdout and stderr carry no exception text (the ASGI startup hook and the first request call it)."""
    _SERVING.set()


def is_serving() -> bool:
    return _SERVING.is_set()


def _safe_str(value: object) -> str:
    try:
        return str(value)
    except Exception:  # noqa: BLE001 - an object's own __str__; its text is not needed
        return ""


def _class_name(exception_type: type) -> str:
    module: Final = getattr(exception_type, "__module__", "")
    name: Final = getattr(exception_type, "__qualname__", "Exception")
    return name if module in ("builtins", "__main__", "") else f"{module}.{name}"


def _group_members(exception: BaseException) -> tuple[BaseException, ...]:
    """The exceptions an exception group holds; nothing for any other exception."""
    members: Final = getattr(exception, "exceptions", None)
    if not isinstance(members, (tuple, list)):
        return ()
    return tuple(member for member in members if isinstance(member, BaseException))


def _exception_chain(exception: BaseException) -> list[BaseException]:
    """The exception, its causes and contexts, the exception LiteLLM mapped it from and a group's members."""
    seen: Final[dict[int, BaseException]] = {}
    queue: Final = [exception]
    while queue and len(seen) < _MAX_CHAIN:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen[id(current)] = current
        members = _group_members(current)
        for linked in (current.__cause__, current.__context__, getattr(current, "original_exception", None), *members):
            if isinstance(linked, BaseException):
                queue.append(linked)
    return list(seen.values())


def _exception_texts(exception: BaseException) -> Iterator[str]:
    """What an exception can print: its text, LiteLLM's message, its arguments and the provider's error body."""
    yield _safe_str(exception)
    for value in (getattr(exception, "message", None), *(getattr(exception, "args", None) or ())):
        if isinstance(value, str):
            yield value
    body: Final = getattr(exception, "body", None)
    if isinstance(body, str | Mapping | list):
        yield _safe_str(body)
    try:
        text: Final = getattr(getattr(exception, "response", None), "text", None)
    except Exception:  # noqa: BLE001 - an unread streamed response
        return
    if isinstance(text, str):
        yield text


_SEEN_WINDOW: Final = 24
_SEEN_MIN: Final = 8
_SEEN_TEXT_MAX: Final = 4096
_SEEN_SCAN_MAX: Final = 16384
_SEEN_PIECES_MAX: Final = 16384
_SEEN_SHORT_MAX: Final = 256
_SEEN_SECONDS: Final = 120.0
_NEVER: Final = float("-inf")


class _SeenExceptionText:
    """Pieces of the text of exceptions the scrub saw in the last two minutes, in guest memory only.

    A log line can repeat an exception's text after the exception itself is gone (a deferred
    router line, a callback). Each text is cut into 24-character pieces; a later string that
    holds one of them repeats at least 24, and any shared run of 47 or more characters is found
    wherever it sits. Texts shorter than a piece are matched whole.

    It takes no lock that can be waited on. A log record can be created while this code runs,
    on the same thread: the garbage collector runs between two bytecodes, and a finalizer it
    calls can log an exception (asyncio reports a task whose exception nobody read that way)
    or raise one (``sys.unraisablehook``). With a lock held here that record waits for its own
    thread. A re-entrant lock does not help across threads either: a record is also created
    inside a handler's ``emit``, under logging's handler lock, so one thread would hold this
    lock and wait for the handler while another holds the handler and waits for this lock.
    So every step is a single dict operation, which the interpreter lock makes atomic, and a
    nested or concurrent call sees a complete state at each of them.

    Two generations bound the memory. A piece carries the time it was last seen and matches
    for two minutes. A new generation starts when the current one is two minutes old or full;
    the one before it is kept, so a piece is still found after the turn, and only the
    generation before that is dropped. The turn itself is guarded by a lock that is only ever
    tried, never waited on: a second caller skips the turn.
    """

    __slots__ = ("_old_pieces", "_old_short", "_pieces", "_short", "_turn_at", "_turning")

    def __init__(self) -> None:
        self._pieces: dict[str, float] = {}
        self._short: dict[str, float] = {}
        self._old_pieces: dict[str, float] = {}
        self._old_short: dict[str, float] = {}
        self._turn_at = 0.0
        self._turning: Final = threading.Lock()

    def clear(self) -> None:
        self._pieces, self._short, self._old_pieces, self._old_short = {}, {}, {}, {}

    def _due(self, now: float) -> bool:
        return now >= self._turn_at or len(self._pieces) > _SEEN_PIECES_MAX or len(self._short) > _SEEN_SHORT_MAX

    def _turn(self, now: float) -> None:
        if not self._due(now) or not self._turning.acquire(blocking=False):
            # Not due, or a turn is under way in another thread or in a frame below this one.
            return
        try:
            if self._due(now):
                self._old_pieces, self._old_short = self._pieces, self._short
                self._pieces, self._short = {}, {}
                self._turn_at = now + _SEEN_SECONDS
        finally:
            self._turning.release()

    def add(self, text: str) -> None:
        cut: Final = text[:_SEEN_TEXT_MAX].strip()
        if len(cut) < _SEEN_MIN:
            return
        now: Final = time.monotonic()
        self._turn(now)
        if len(cut) < _SEEN_WINDOW:
            self._short[cut] = now
            return
        for start in range(0, len(cut) - _SEEN_WINDOW + 1, _SEEN_WINDOW):
            # Through the attribute each time: a nested call may have started a new generation.
            self._pieces[cut[start : start + _SEEN_WINDOW]] = now

    def add_exception(self, exception: BaseException) -> None:
        for linked in _exception_chain(exception):
            for text in _exception_texts(linked):
                self.add(text)

    def hit(self, text: str) -> bool:
        if not (self._pieces or self._old_pieces or self._short or self._old_short):
            return False
        now: Final = time.monotonic()
        self._turn(now)
        since: Final = now - _SEEN_SECONDS
        scan: Final = text[:_SEEN_SCAN_MAX]
        starts: Final = range(len(scan) - _SEEN_WINDOW + 1)
        lookups: Final = [pieces.get for pieces in (self._pieces, self._old_pieces) if pieces]
        if len(lookups) == 1:
            lookup: Final = lookups[0]
            if any(lookup(scan[start : start + _SEEN_WINDOW], _NEVER) >= since for start in starts):
                return True
        elif lookups:
            newer, older = lookups
            if any(
                newer(piece := scan[start : start + _SEEN_WINDOW], _NEVER) >= since or older(piece, _NEVER) >= since
                for start in starts
            ):
                return True
        # A copy of each: a nested call may add to the dict while this loop runs.
        return any(
            seen >= since and short in scan
            for shorts in (self._short, self._old_short)
            for short, seen in tuple(shorts.items())
        )


_SEEN: Final = _SeenExceptionText()
_KNOWN_SECONDS: Final = 15.0


class _KnownNames:
    """Names the gateway configured itself: model groups, deployment models and ids, providers.

    A string a client can choose is never printed next to a withheld text unless it equals one
    of these, so what a line shows is a choice among configured names, not the client's text.

    Read from the proxy's router when a request arrives and when the app's startup completes,
    at most every 15 seconds, and never while a log record is written: the router's registry
    has a lock of its own, and a record can be written by a thread that holds logging's handler
    lock while another thread holds the registry and logs. A record only reads the last
    snapshot. Empty until the first read and when there is no router: strings are then withheld.
    """

    __slots__ = ("_groups", "_names", "_until")

    def __init__(self) -> None:
        self._groups: frozenset[str] = frozenset()
        self._names: frozenset[str] = frozenset()
        self._until = 0.0

    def reset(self) -> None:
        self._groups = self._names = frozenset()
        self._until = 0.0

    def refresh(self, *, force: bool = False) -> None:
        """Read the configured names again if the last read is older than 15 seconds. Never raises."""
        now: Final = time.monotonic()
        if not force and now < self._until:
            return
        self._until = now + _KNOWN_SECONDS
        groups: Final[set[str]] = set()
        names: Final[set[str]] = set()
        try:
            router: Final = getattr(sys.modules.get(PROXY_SERVER_MODULE), "llm_router", None)
            if router is not None:
                registry = getattr(router, "registry", None)
                view = registry() if callable(registry) else None
                listed = view.names() if view is not None else router.get_model_names()
                groups.update(name for name in listed if isinstance(name, str))
                for deployment in (view.deployments() if view is not None else router.get_model_list()) or ():
                    if not isinstance(deployment, Mapping):
                        continue
                    params = deployment.get("litellm_params")
                    info = deployment.get("model_info")
                    for value in (
                        deployment.get("model_name"),
                        params.get("model") if isinstance(params, Mapping) else None,
                        info.get("id") if isinstance(info, Mapping) else None,
                    ):
                        if isinstance(value, str):
                            names.add(value)
            for provider in getattr(sys.modules.get("litellm"), "provider_list", None) or ():
                names.add(_safe_str(getattr(provider, "value", provider)))
        except Exception:  # noqa: BLE001 - the router could not be read: the last snapshot stays
            return
        # One assignment each: a record written meanwhile sees the old snapshot or the new one.
        self._groups = frozenset(groups)
        self._names = frozenset(names | groups)

    def model_group(self, value: object) -> bool:
        return isinstance(value, str) and value in self._groups

    def name(self, value: str) -> bool:
        if value in self._names or _CALL_ID.fullmatch(value) is not None:
            return True
        # A litellm function name, as the router's attempt line names the endpoint. Read from the
        # module's own namespace: getattr would import a lazy attribute while a record is written.
        function: Final = value[len("litellm.") :] if value.startswith("litellm.") else ""
        module: Final = sys.modules.get("litellm")
        return function.isidentifier() and module is not None and callable(vars(module).get(function))


_KNOWN: Final = _KnownNames()


def refresh_known_names(*, force: bool = False) -> None:
    """Read the configured names from the proxy's router (a request and the app's startup call it)."""
    _KNOWN.refresh(force=force)


def _status_of(exception: BaseException) -> int | None:
    status: Final = getattr(exception, "status_code", None)
    if isinstance(status, bool):
        return None
    if isinstance(status, int) and 100 <= status <= 599:
        return status
    if isinstance(status, str) and len(status) == 3 and status.isdigit():
        return int(status)
    return None


def _class_in_text(text: str) -> tuple[str, int | None] | None:
    """The first exception class a text names, if it is a real class of LiteLLM, openai, httpx or Python."""
    match: Final = _LEADING_CLASS.search(text[:512])
    if match is None:
        return None
    package, name = match.groups()
    for owner in (package,) if package else ("litellm", "openai", "httpx", "builtins"):
        module = sys.modules.get("litellm.exceptions" if owner == "litellm" else owner)
        candidate = vars(module).get(name) if module is not None else None
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            status = _LITELLM_STATUS.get(name) if owner == "litellm" else None
            return (name if owner == "builtins" else f"{owner}.{name}"), status
    return None


def _call_fields() -> list[str]:
    data: Final = _CALL.get()
    if not isinstance(data, Mapping):
        return []
    fields: Final[list[str]] = []
    model: Final = data.get("model")
    if _KNOWN.model_group(model):
        fields.append(f"model_group={model}")
    call_id: Final = data.get("litellm_call_id")
    if isinstance(call_id, str) and _CALL_ID.fullmatch(call_id) is not None:
        fields.append(f"litellm_call_id={call_id}")
    return fields


def failure_fields(exception: BaseException | None = None, text: str | None = None) -> str:
    """The fixed fields a log line shows for a failure: class, status, provider, model group and call id."""
    fields: Final[list[str]] = []
    status: int | None = None
    if exception is not None:
        fields.append(f"class={_class_name(type(exception))}")
        chain: Final = _exception_chain(exception)
        status = next((found for found in map(_status_of, chain) if found is not None), None)
        if status is not None:
            fields.append(f"status={status}")
        for linked in chain:
            provider = getattr(linked, "llm_provider", None)
            if isinstance(provider, str) and provider and _KNOWN.name(provider):
                fields.append(f"provider={provider}")
                break
    elif text is not None:
        named: Final = _class_in_text(text)
        status_line: Final = _STATUS_LINE.search(text[:512])
        if named is not None:
            fields.append(f"class={named[0]}")
            status = named[1]
        if status_line is not None:
            status = int(status_line.group(1))
        if status is not None:
            fields.append(f"status={status}")
    return " ".join((*fields, *_call_fields()))


def format_exception_frames(exception: BaseException) -> str:
    """A traceback with its frames and class names and no exception text, source line or note."""
    lines: Final[list[str]] = []
    seen: Final[set[int]] = set()

    def walk(current: BaseException, depth: int) -> None:
        seen.add(id(current))
        cause: Final = current.__cause__
        context: Final = None if current.__suppress_context__ else current.__context__
        if depth < _MAX_CHAIN and cause is not None and id(cause) not in seen:
            walk(cause, depth + 1)
            lines.append("The above exception was the direct cause of the following exception:")
        elif depth < _MAX_CHAIN and context is not None and id(context) not in seen:
            walk(context, depth + 1)
            lines.append("During handling of the above exception, another exception occurred:")
        lines.append("Traceback (most recent call last):")
        frames: Final = traceback.StackSummary.extract(
            traceback.walk_tb(current.__traceback__), limit=-_MAX_FRAMES, lookup_lines=False
        )
        lines.extend(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}' for frame in frames)
        status: Final = _status_of(current)
        members: Final = _group_members(current)
        lines.append(
            f"{_class_name(type(current))}: {LOG_WITHHELD}"
            + (f" status={status}" if status is not None else "")
            + (f" members={','.join(_class_name(type(member)) for member in members[:8])}" if members else "")
        )

    walk(exception, 0)
    return "\n".join(lines)


def _is_litellm_record(record: logging.LogRecord) -> bool:
    """A record LiteLLM's own code wrote: its template is upstream source text, its arguments are data."""
    if not record.name.startswith(("LiteLLM", "litellm")):
        return False
    directory, base = os.path.split(record.pathname)
    return not (directory == _OVERLAY_DIR and (base.startswith("kubetee_") or base in _OVERLAY_FILES))


_TEMPLATE_VERDICTS: Final[dict[str, bool]] = {}
_TEMPLATE_VERDICTS_MAX: Final = 4096


def _names_failure(template: str) -> bool:
    verdict = _TEMPLATE_VERDICTS.get(template)
    if verdict is None:
        if len(_TEMPLATE_VERDICTS) >= _TEMPLATE_VERDICTS_MAX:
            _TEMPLATE_VERDICTS.clear()
        verdict = _FAILURE_WORDS.search(template[:_SHAPE_SCAN_MAX]) is not None
        _TEMPLATE_VERDICTS[template] = verdict
    return verdict


def _reads_as_exception_text(text: str, strict: bool) -> bool:
    return _SEEN.hit(text) or (strict and _FAILURE_SHAPE.search(text[:_SHAPE_SCAN_MAX]) is not None)


def _gated(value: object) -> object:
    """An argument of a LiteLLM failure line: numbers and configured names stay, everything else is withheld."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str) and _KNOWN.name(value):
        return value
    return LOG_WITHHELD


def _rendered(template: str, arguments: object) -> str:
    try:
        return template % arguments
    except Exception:  # noqa: BLE001 - a %d given a withheld value: the template is dropped with it
        return LOG_TEXT_WITHHELD


def _own_texts(exceptions: Iterable[BaseException]) -> tuple[str, ...]:
    """The texts of the exceptions a record carries or is logged while handling, matched exactly."""
    return tuple(
        dict.fromkeys(
            text.strip()
            for exception in exceptions
            for linked in _exception_chain(exception)
            for text in _exception_texts(linked)
            if len(text.strip()) >= 3
        )
    )


def _scrub_record(record: logging.LogRecord) -> bool:
    """Scrub the message, arguments and traceback of one record in place; True when it is a failure line."""
    exc_info: Final = record.exc_info
    raised: Final = (
        exc_info[1]
        if isinstance(exc_info, tuple) and len(exc_info) > 1 and isinstance(exc_info[1], BaseException)
        else None
    )
    arguments: Final = record.args
    values: Final[tuple[object, ...]] = (
        tuple(arguments.values())
        if isinstance(arguments, Mapping)
        else arguments
        if isinstance(arguments, tuple)
        else ()
    )
    message_exception: Final = record.msg if isinstance(record.msg, BaseException) else None
    passed: Final = [value for value in values if isinstance(value, BaseException)]
    handled: Final = sys.exc_info()[1]
    carried: Final = [exception for exception in (raised, message_exception, handled, *passed) if exception is not None]
    for exception in carried:
        _SEEN.add_exception(exception)
    own: Final = _own_texts(carried)
    primary: Final = raised or message_exception or (passed[0] if passed else None)
    strict: Final = _is_litellm_record(record)
    quoted: Final[list[bool]] = []

    def repeats(text: str) -> bool:
        if any(piece in text for piece in own):
            quoted.append(True)
            return True
        return _reads_as_exception_text(text, strict)

    withheld = False
    if exc_info:
        record.exc_text = format_exception_frames(raised) if raised is not None else None
        record.exc_info = None
        withheld = raised is not None
    elif record.exc_text:
        record.exc_text = None
        withheld = True

    if message_exception is not None:
        record.msg = LOG_WITHHELD
        record.args = None
        withheld = True
    elif not isinstance(record.msg, str):
        record.msg = _safe_str(record.msg)
    if record.name == "asyncio":
        # asyncio's report of an unhandled exception appends repr(task) and repr(future), which quote it.
        record.msg = record.msg.partition("\n")[0]
    template: Final = record.msg
    parsed_from: str | None = None
    flagged = primary is not None

    if message_exception is not None:
        pass
    elif not values:
        if repeats(template):
            parsed_from = template
            record.msg = LOG_TEXT_WITHHELD
            record.args = None
            withheld = flagged = True
    else:
        # On a line LiteLLM did not write, an argument that is a configured name stays: it is one of the
        # gateway's own names (a deployment's model, a model group), whatever exception text also holds it.
        reads: Final = [
            isinstance(value, str) and (strict or not _KNOWN.name(value)) and repeats(value) for value in values
        ]
        parsed_from = next((value for value, read in zip(values, reads) if read and isinstance(value, str)), None)
        if strict and (flagged or any(reads) or record.levelno >= logging.ERROR or _names_failure(template)):
            flagged = True
            gated: Final = [_gated(value) for value in values]
            if any(after is not before for after, before in zip(gated, values)):
                record.msg = _rendered(
                    template, dict(zip(arguments, gated)) if isinstance(arguments, Mapping) else tuple(gated)
                )
                record.args = None
                withheld = True
        elif passed or any(reads):
            flagged = True
            kept: Final = [
                LOG_WITHHELD if read or isinstance(value, BaseException) else value
                for value, read in zip(values, reads)
            ]
            record.args = dict(zip(arguments, kept)) if isinstance(arguments, Mapping) else tuple(kept)
            withheld = True

    if withheld:
        # A line that quotes the exception being handled is about that exception.
        fields: Final = failure_fields(primary or (handled if quoted else None), parsed_from)
        if fields:
            suffix: Final = f" [kubetee_privacy: {fields}]"
            record.msg = record.msg + (suffix.replace("%", "%%") if record.args else suffix)
    return flagged


def _scrub_extras(record: logging.LogRecord, flagged: bool) -> None:
    """The record's extra fields (a JSON formatter prints them; LiteLLM's plain one prints ``rust_fields``)."""
    strict: Final = _is_litellm_record(record)

    def kept(value: object) -> object:
        if isinstance(value, BaseException):
            return LOG_WITHHELD
        if isinstance(value, str):
            return LOG_WITHHELD if _reads_as_exception_text(value, strict) else value
        return value

    choose: Final = _gated if strict and flagged else kept
    for key, value in list(record.__dict__.items()):
        if key in _STANDARD_RECORD_KEYS:
            continue
        if isinstance(value, Mapping):
            record.__dict__[key] = {name: choose(item) for name, item in value.items()}
        elif isinstance(value, str | BaseException):
            record.__dict__[key] = choose(value)


def scrub_log_record(record: logging.LogRecord, *, extras: bool = False) -> None:
    """Remove exception text from a log record in place, once; a record the scrub cannot read is withheld whole."""
    if not _SERVING.is_set():
        return
    try:
        stamp = _STAMPS.get(record)
        if stamp is None:
            stamp = _STAMP_FLAGGED if _scrub_record(record) else _STAMP_CLEAN
        if extras and stamp != _STAMP_DONE:
            _scrub_extras(record, stamp == _STAMP_FLAGGED)
            stamp = _STAMP_DONE
    except Exception as error:  # noqa: BLE001 - fail closed: never print what could not be scrubbed
        record.msg = f"log record withheld: kubetee_privacy could not scrub it ({type(error).__name__})"
        record.args = None
        record.exc_info = None
        record.exc_text = None
        stamp = _STAMP_DONE
    with contextlib.suppress(Exception):  # a record class that cannot be referenced weakly is scrubbed again
        _STAMPS[record] = stamp


class _ExceptionTextScrub(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        scrub_log_record(record, extras=True)
        return True


_SCRUB: Final = _ExceptionTextScrub()


def _write_exception(exception: BaseException | None, stream: Any, lead: str = "") -> None:
    """Print an exception's frames and class names. Never raises: Python would then print the original itself."""
    try:
        if exception is not None:
            _SEEN.add_exception(exception)
        text = format_exception_frames(exception) if exception is not None else "NoneType: None"
    except Exception:  # noqa: BLE001 - fail closed: the class name only
        text = f"{type(exception).__name__}: {LOG_WITHHELD}"
    with contextlib.suppress(Exception):  # a closed stream at exit
        (stream if stream is not None else sys.stderr).write(f"{lead}{text}\n")


def install_exception_hooks(*, force: bool = False) -> None:
    """Uncaught exceptions (main thread, other threads, finalizers) and traceback.print_exception print no text."""
    previous_hook: Final = sys.excepthook
    if force or not _is_marked(previous_hook):
        original_hook: Final = sys.__excepthook__ if _is_marked(previous_hook) else previous_hook

        def excepthook(exception_type: Any, exception: Any, trace: Any) -> None:
            if not _SERVING.is_set():
                original_hook(exception_type, exception, trace)
                return
            _write_exception(exception if isinstance(exception, BaseException) else None, sys.stderr)

        sys.excepthook = _marked(excepthook)

    previous_thread_hook: Final = threading.excepthook
    if not _is_marked(previous_thread_hook):

        def thread_excepthook(arguments: Any) -> None:
            if not _SERVING.is_set():
                previous_thread_hook(arguments)
                return
            if arguments.exc_type is SystemExit:
                return
            thread: Final = getattr(arguments, "thread", None)
            _write_exception(
                arguments.exc_value, sys.stderr, f"Exception in thread {getattr(thread, 'ident', None)}:\n"
            )

        threading.excepthook = _marked(thread_excepthook)

    previous_unraisable: Final = sys.unraisablehook
    if not _is_marked(previous_unraisable):

        def unraisablehook(unraisable: Any) -> None:
            if not _SERVING.is_set():
                previous_unraisable(unraisable)
                return
            owner: Final = type(unraisable.object).__name__ if unraisable.object is not None else "None"
            _write_exception(unraisable.exc_value, sys.stderr, f"Exception ignored in an object of type {owner}:\n")

        sys.unraisablehook = _marked(unraisablehook)

    original_print: Final = traceback.print_exception
    if not _is_marked(original_print):
        unset: Final = object()

        @functools.wraps(original_print)
        def print_exception(
            exc: Any,
            /,
            value: Any = unset,
            tb: Any = unset,
            limit: Any = None,
            file: Any = None,
            chain: bool = True,
            **kw: Any,
        ) -> None:
            if not _SERVING.is_set():
                positional: Final = (exc,) if value is unset else (exc, value) if tb is unset else (exc, value, tb)
                original_print(*positional, limit=limit, file=file, chain=chain, **kw)
                return
            exception: Final = (
                value if isinstance(value, BaseException) else exc if isinstance(exc, BaseException) else None
            )
            _write_exception(exception, file)

        # traceback.print_exc and print_last call it by its module name, and so does logging.Formatter.
        traceback.print_exception = _marked(print_exception)


def install_log_scrub() -> None:
    """The record factory (every logger of the process), the filter on LiteLLM's loggers and the exception hooks."""
    factory: Final = logging.getLogRecordFactory()
    if not _is_marked(factory):

        def record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record: Final = factory(*args, **kwargs)
            # A LiteLLM record below INFO is dropped by the floor; the logger's filter scrubs it if it is not.
            if record.levelno >= logging.INFO or record.name not in LITELLM_LOGGERS:
                scrub_log_record(record)
            return record

        logging.setLogRecordFactory(_marked(record_factory))
    for name in (*LITELLM_LOGGERS, "LiteLLM Proxy.stdout"):
        logger = logging.getLogger(name)
        if _SCRUB not in logger.filters:
            logger.addFilter(_SCRUB)
    for handler in (*logging.getLogger().handlers, logging.lastResort):
        if handler is not None and _SCRUB not in handler.filters:
            handler.addFilter(_SCRUB)
    # A handler that fails to format a record prints the record's message and arguments to stderr.
    logging.raiseExceptions = False
    install_exception_hooks()


def install_litellm_logging(module: Any) -> None:
    """LiteLLM's handler gets the filter; its JSON mode's own exception printers (which log ``str(exception)``) do not run."""
    handler: Final = getattr(module, "handler", None)
    if isinstance(handler, logging.Handler) and _SCRUB not in handler.filters:
        handler.addFilter(_SCRUB)
    install_log_scrub()
    original: Final = getattr(module, "_setup_json_exception_handlers", None)
    if callable(original) and not _is_marked(original):

        def _setup_json_exception_handlers(formatter: object) -> None:
            install_exception_hooks(force=True)

        _replace(module, "_setup_json_exception_handlers", _setup_json_exception_handlers)
    if getattr(module, "json_logs", False) is True:
        # The import already ran the original: take the hooks back and drop its event-loop handler.
        install_exception_hooks(force=True)
        with contextlib.suppress(Exception):  # no loop yet: nothing was set
            import asyncio

            asyncio.get_event_loop_policy().get_event_loop().set_exception_handler(None)


async def _close_redpill_receipts() -> None:
    """Shutdown: stop the RedPill receipt checks and close their fetch client, if that module is loaded."""
    receipts = sys.modules.get("kubetee_redpill_receipts")
    if receipts is not None:
        with contextlib.suppress(Exception):
            await receipts.shutdown()


def install_serving_signal(module: Any) -> None:
    """The proxy app marks the process as serving when its ASGI startup completes."""
    router: Final = getattr(getattr(module, "app", None), "router", None)
    original: Final = getattr(router, "lifespan_context", None)
    if original is None:
        # No startup hook to wrap: scrub from the import on.
        mark_serving()
        return
    if _is_marked(original):
        return

    @contextlib.asynccontextmanager
    async def lifespan_context(app: Any) -> Any:
        async with original(app) as state:
            _KNOWN.refresh(force=True)
            mark_serving()
            try:
                yield state
            finally:
                await _close_redpill_receipts()

    router.lifespan_context = _marked(lifespan_context)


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
    (BACKGROUND_JOBS_MODULE, install_background_jobs),
    (RUST_ROWS_MODULE, install_rust_rows),
    (LEGACY_ROWS_MODULE, install_legacy_rows),
    (REDACT_MODULE, install_redaction),
    (PRE_CALL_MODULE, install_pre_call),
    (COMMON_PROCESSING_MODULE, install_call_id),
    (PASS_THROUGH_MODULE, install_pass_through),
    (LOGGING_MODULE, install_logging),
    (CUSTOM_LOGGER_MODULE, install_custom_logger),
    (GUARDRAIL_REGISTRY_MODULE, install_guardrail_registry),
    (CONTENT_FILTER_MODULE, install_content_filter_log),
    (CALLBACK_UTILS_MODULE, install_callback_loader),
    (PROXY_UTILS_MODULE, install_proxy_alerts),
    (SLACK_ALERTING_MODULE, install_slack_alerts),
    (PROXY_SERVER_MODULE, install_proxy_server),
    (CALLBACK_VALIDATION_MODULE, install_key_logging_refusal),
    (MANAGEMENT_COMMON_MODULE, install_metadata_field_refusal),
    (AUTH_UTILS_MODULE, install_team_logging_refusal),
    (KEY_ENDPOINTS_MODULE, install_key_endpoints),
    (TEAM_CALLBACK_MODULE, install_team_callback_refusal),
    (LITELLM_LOGGING_MODULE, install_litellm_logging),
)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    install_stdout_floor()
    install_log_scrub()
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
    common: Final = importlib.import_module(COMMON_PROCESSING_MODULE)
    pass_through: Final = importlib.import_module(PASS_THROUGH_MODULE).HttpPassThroughEndpointHelpers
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
    user_endpoints: Final = importlib.import_module("litellm.proxy.management_endpoints.internal_user_endpoints")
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
        ("background job metadata", importlib.import_module(BACKGROUND_JOBS_MODULE).spend_metadata),
        (
            "background job metadata (pass-through)",
            importlib.import_module("litellm.proxy.pass_through_endpoints.background_response_creator").spend_metadata,
        ),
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
        ("mounted guardrail refusal", guardrail_registry.InMemoryGuardrailHandler.prepare_mounted_guardrail),
        ("mounted guardrail refusal (install)", guardrail_registry.InMemoryGuardrailHandler.install_mounted_guardrail),
        ("mounted guardrail refusal (classes)", guardrail_registry.InMemoryGuardrailHandler.register_mounted_classes),
        ("refused variables (config)", proxy_server.ProxyConfig._load_environment_variables),
        ("refused variables (database)", proxy_server.ProxyConfig.decrypt_and_set_db_env_variables),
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
        ("generated call id", common.resolve_litellm_call_id),
        ("generated call id (request data)", pre_call.add_litellm_data_to_request),
        ("generated call id (request processor)", common.ProxyBaseLLMRequestProcessing.__init__),
        ("generated call id (call set up)", logging_module.Logging.__init__),
        *((f"generated call id (pass-through, {name})", getattr(pass_through, name)) for name in _PASS_THROUGH_KWARGS),
        ("key and team logging settings", pre_call.key_and_team_logging_fields),
        ("key logging refusal", callback_validation.credential_reference_rejection),
        ("key logging refusal (key endpoints)", key_endpoints.credential_reference_rejection),
        ("logging field refusal", management_common.set_object_metadata_field),
        ("logging field refusal (key endpoints)", key_endpoints.set_object_metadata_field),
        ("logging field refusal (team endpoints)", team_endpoints.set_object_metadata_field),
        ("logging field refusal (alias)", management_common._set_object_metadata_field),
        ("key stored metadata", key_endpoints.raise_on_logging_credential_change),
        ("user logging refusal", key_endpoints.prepare_metadata_fields),
        ("user logging refusal (user endpoints)", user_endpoints.prepare_metadata_fields),
        ("team logging refusal", auth_utils.enforce_output_token_estimates_are_admin_only),
        ("team logging refusal (team endpoints)", team_endpoints.enforce_output_token_estimates_are_admin_only),
        ("tenant OTel destinations", pre_call.resolve_tenant_otel_destinations),
        ("team callback refusal", team_callbacks._validate_team_callback),
        ("settings logging refusal", proxy_server.ProxyConfig.reject_config_owned_writes),
    )
    for name, patched in checks:
        if not _is_marked(patched):
            raise RuntimeError(f"kubetee_privacy: {name} patch is not installed in pid {os.getpid()}")
    team_problems: Final = team_hook_problems(
        inspect.unwrap(auth_utils.enforce_output_token_estimates_are_admin_only)
    ) + team_write_problems(team_endpoints)
    if team_problems:
        raise RuntimeError(f"kubetee_privacy: the team logging refusal would miss team writes: {team_problems}")
    call_id_problems: Final = _call_id_problems(common)
    if call_id_problems:
        raise RuntimeError(f"kubetee_privacy: the call id is not the gateway's own: {call_id_problems}")
    unwrapped: Final = unwrapped_receivers(custom_logger.CustomLogger)
    if unwrapped:
        raise RuntimeError(f"kubetee_privacy: logging hooks are not wrapped in pid {os.getpid()}: {unwrapped[:5]}")
    content_filter: Final = importlib.import_module(CONTENT_FILTER_MODULE)
    if not isinstance(content_filter.verbose_proxy_logger, _ContentFilterLog):
        raise RuntimeError("kubetee_privacy: the content filter's log lines are not withheld")
    for name in LITELLM_LOGGERS:
        if _FLOOR not in logging.getLogger(name).filters:
            raise RuntimeError(f"kubetee_privacy: the INFO floor is not installed on logger {name!r}")
        if _SCRUB not in logging.getLogger(name).filters:
            raise RuntimeError(f"kubetee_privacy: the exception-text scrub is not installed on logger {name!r}")
    litellm_logging: Final = importlib.import_module(LITELLM_LOGGING_MODULE)
    scrub_checks: Final = (
        ("log record factory", logging.getLogRecordFactory()),
        ("sys.excepthook", sys.excepthook),
        ("threading.excepthook", threading.excepthook),
        ("sys.unraisablehook", sys.unraisablehook),
        ("traceback.print_exception", traceback.print_exception),
        ("LiteLLM JSON exception handlers", litellm_logging._setup_json_exception_handlers),
        ("serving signal (ASGI startup)", proxy_server.app.router.lifespan_context),
    )
    for name, patched in scrub_checks:
        if not _is_marked(patched):
            raise RuntimeError(
                f"kubetee_privacy: the exception-text scrub ({name}) is not installed in pid {os.getpid()}"
            )
    if _SCRUB not in litellm_logging.handler.filters:
        raise RuntimeError("kubetee_privacy: the exception-text scrub is not installed on LiteLLM's log handler")
    if logging.raiseExceptions:
        raise RuntimeError("kubetee_privacy: logging.raiseExceptions is on (a formatting error would print the record)")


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


# general_settings the config must pin to literal false: a UI setting saved in the database turns each one on otherwise.
_REQUIRED_FALSE_GENERAL_SETTINGS: Final[tuple[tuple[str, str], ...]] = (
    ("enable_new_chat_ui", "Chat with saved conversations stores prompts and responses in the database"),
    ("artifacts_enabled", "artifacts store the content of generated files in the database"),
)


STORED_KEYS_REFUSED: Final = (
    "general_settings.key_management_settings.store_virtual_keys must not be set: LiteLLM would write the value of "
    "each new key to a secret manager"
)


def stored_key_violations(general: Mapping[str, object]) -> list[str]:
    """``store_virtual_keys`` in the config or in a database write; only a literal false passes."""
    management: Final = general.get("key_management_settings")
    if management is None or (
        isinstance(management, Mapping) and management.get("store_virtual_keys") in (None, False)
    ):
        return []
    return [STORED_KEYS_REFUSED]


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
    for key, why in _REQUIRED_FALSE_GENERAL_SETTINGS:
        if general.get(key) is not False:
            violations.append(f"general_settings.{key} must be set to false: {why}")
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
    violations.extend(stored_key_violations(general))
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
    if config.get("custom_guardrail_classes"):
        violations.append(CUSTOM_GUARDRAIL_CLASSES_REFUSED)
    variables = config.get("environment_variables")
    if isinstance(variables, Mapping):
        violations.extend(
            f"environment_variables.{name} must not be set: {why}"
            for name in variables
            if (why := refused_variable(name)) is not None
        )
    elif variables:
        violations.append("environment_variables must be a mapping")
    guardrails = config.get("guardrails") or []
    if not isinstance(guardrails, list):
        violations.append("guardrails must be a list")
    else:
        for index, guardrail in enumerate(guardrails):
            violation = guardrail_violation(guardrail)
            if violation is not None:
                violations.append(f"guardrails[{index}] {violation}")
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
    # LiteLLM reads LITELLM_OTEL_V2 through pydantic-settings, which matches the name in any case.
    violations.extend(
        f"{name} must not be set: key and team logging settings would become trace destinations"
        for name, value in environ.items()
        if name.upper() == "LITELLM_OTEL_V2" and value.strip().lower() not in _FALSE_STRINGS
    )
    violations.extend(
        f"{name} must not be set: LiteLLM would read a config other than --config"
        for name in _CONFIG_SOURCE_VARIABLES
        if name in environ
    )
    violations.extend(
        f"{name} must not be set: {why}" for name in environ if (why := refused_variable(name)) is not None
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
    "failure_fields",
    "format_exception_frames",
    "guardrail_type",
    "install_on_import",
    "is_in_process_consumer",
    "is_serving",
    "llm_failure_alert",
    "mark_serving",
    "proxy_arguments",
    "proxy_cli_params",
    "refresh_known_names",
    "refused_variable",
    "required_pin_violations",
    "scrub_callback_kwargs",
    "scrub_log_record",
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
