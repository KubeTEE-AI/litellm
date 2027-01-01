# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Privacy invariants: no request or response content in spend-log rows or exporting callbacks.

The patches are installed the way sitecustomize installs them, before LiteLLM is
imported, so every importer binds the patched names. Each content field carries
a unique marker; a test passes only if the marker is nowhere in what is stored
or exported, while the metrics fields (cost, tokens, model, tool and server
names, error class) are still there.
"""

import asyncio
import copy
import datetime
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_privacy as privacy  # noqa: E402

privacy.install_on_import()

import litellm  # noqa: E402
import litellm.litellm_core_utils.litellm_logging as logging_module  # noqa: E402
import litellm.litellm_core_utils.redact_messages as redact_module  # noqa: E402
import litellm.proxy.litellm_pre_call_utils as pre_call_module  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj  # noqa: E402
from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy._types import UserAPIKeyAuth  # noqa: E402
from litellm.proxy.spend_tracking import spend_tracking_utils  # noqa: E402

NOW = datetime.datetime(2026, 12, 13, tzinfo=timezone.utc)
DISABLE_HEADER = "litellm-disable-message-redaction"


def marker(label: str) -> str:
    return f"kt-privacy-{label}-{uuid.uuid4().hex}"


def _texts(value: object, seen: set[int], depth: int = 0) -> list[str]:
    """Every string reachable from ``value``: containers, pydantic models, exceptions and object attributes.

    Bounded and cycle-safe, so live call details (which hold the logging object and
    stream wrappers) are walked quickly instead of repr'd whole.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, (bytes, bytearray)):
        return [bytes(value).decode("utf-8", "replace")]
    if value is None or isinstance(value, (bool, int, float)) or depth > 12 or id(value) in seen:
        return []
    seen.add(id(value))
    if isinstance(value, BaseException):
        return [repr(value), *_texts(vars(value), seen, depth + 1)]
    if isinstance(value, dict):
        return [text for key, item in value.items() for part in (key, item) for text in _texts(part, seen, depth + 1)]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [text for item in value for text in _texts(item, seen, depth + 1)]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _texts(dump(), seen, depth + 1)
        except Exception:  # noqa: BLE001 - fall back to the attributes
            pass
    try:
        attributes = vars(value)
    except TypeError:
        return [type(value).__name__]
    return _texts(attributes, seen, depth + 1)


def assert_absent(markers: list[str], *stored: object) -> None:
    text = "\n".join(_texts(stored, set()))
    for value in markers:
        assert value not in text, f"{value} reached stored or exported data"


@pytest.fixture
def prompts_requested_everywhere(monkeypatch):
    """Every upstream way to ask for prompt storage and no redaction, all at once."""
    monkeypatch.setitem(proxy_server.general_settings, "store_prompts_in_spend_logs", True)
    monkeypatch.setenv("STORE_PROMPTS_IN_SPEND_LOGS", "true")
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    monkeypatch.setattr(litellm, "log_raw_request_response", True)


@pytest.fixture(params=["ledger", "legacy"])
def row_builder(request, monkeypatch):
    """Both spend-log row builders: the Rust ledger (use_spend_logs_ledger: true, as the gateway sets it) and the
    legacy Python one (unset or false from 1.112.7)."""
    monkeypatch.setattr(spend_tracking_utils, "uses_spend_logs_ledger", lambda: request.param == "ledger")
    return request.param


def logged_call(prompt: str, *, headers: dict | None = None, extra_metadata: dict | None = None):
    logger = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=False,
        call_type="acompletion",
        start_time=NOW,
        litellm_call_id=str(uuid.uuid4()),
        function_id="privacy",
    )
    metadata = {
        "user_api_key_hash": "hashed-key",
        "user_api_key_alias": "privacy-test",
        "user_api_key_team_id": "team-1",
        "headers": {DISABLE_HEADER: "true", **(headers or {})},
        "requester_ip_address": "203.0.113.7",
        "user_agent": "privacy-agent/1.0",
        "spend_logs_metadata": {"purpose": "privacy"},
        **(extra_metadata or {}),
    }
    logger.update_environment_variables(
        optional_params={},
        custom_llm_provider="openai",
        litellm_params={
            "metadata": metadata,
            "proxy_server_request": {"body": {"messages": [{"role": "user", "content": prompt}]}},
            "turn_off_message_logging": False,
            "litellm_request_debug": True,
        },
    )
    return logger


def spend_row(logger, response, *, status="success", error_str=None, exception=None, extra=None):
    standard = get_standard_logging_object_payload(
        kwargs=logger.model_call_details,
        init_response_obj=response,
        start_time=NOW,
        end_time=NOW,
        logging_obj=logger,
        status=status,
        error_str=error_str,
        original_exception=exception,
    )
    assert standard is not None
    kwargs = {**logger.model_call_details, "standard_logging_object": standard, "response_cost": 0.25, **(extra or {})}
    return spend_tracking_utils.get_logging_payload(kwargs=kwargs, response_obj=response, start_time=NOW, end_time=NOW)


# --- the versioned invariant list ------------------------------------------


def test_invariants_are_versioned_and_named():
    assert privacy.PRIVACY_INVARIANTS_ID == "kubetee.gateway.privacy-invariants"
    assert isinstance(privacy.PRIVACY_INVARIANTS_VERSION, int) and privacy.PRIVACY_INVARIANTS_VERSION >= 1
    ids = [invariant.id for invariant in privacy.INVARIANTS]
    assert ids == [
        "spend-log-content",
        "spend-log-metadata",
        "message-redaction",
        "callback-export",
        "logging-integrations",
        "request-debug",
        "alert-text",
        "stdout-floor",
        "stdout-exception-text",
        "call-id-generated",
        "guardrail-types",
        "startup-config",
        "stored-content-features",
        "python-request-path",
        "subscription-relays",
    ]
    assert all(invariant.statement.endswith(".") for invariant in privacy.INVARIANTS)


# --- wiring ------------------------------------------------------------------


def test_installed_before_litellm_imports_binds_every_importer():
    """The image's order: hooks first, then the proxy; every name-importer holds the patched function."""
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); import kubetee_privacy as p; p.install_on_import(); "
        "from litellm.proxy import proxy_server; p.assert_installed(); "
        "import litellm.cost.shared.response_costs as c, litellm.integrations.datadog.datadog_llm_obs as d; "
        "assert getattr(c.should_redact_message_logging, '_kubetee_privacy', False); "
        "assert getattr(d.should_redact_message_logging, '_kubetee_privacy', False); print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(OVERLAY)], capture_output=True, text=True, timeout=300, env=dict(os.environ)
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stdout.strip().endswith("ok")


def test_installed_after_litellm_imports_rebinds_every_alias():
    """A late install (LiteLLM imported first, as in the CI smoke step) still leaves no original behind."""
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); from litellm.proxy import proxy_server; "
        "import litellm.proxy.hooks.proxy_track_cost_callback, litellm.cost_calculator; "
        "import kubetee_privacy as p; p.install_on_import(); p.assert_installed(); print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(OVERLAY)], capture_output=True, text=True, timeout=300, env=dict(os.environ)
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stdout.strip().endswith("ok")


def test_install_is_idempotent_and_asserted():
    gate = spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs
    privacy.install_on_import()
    assert spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs is gate
    privacy.assert_installed()


def test_assert_installed_refuses_a_missing_patch(monkeypatch):
    monkeypatch.setattr(redact_module, "should_redact_message_logging", lambda details: False)
    with pytest.raises(RuntimeError, match="message redaction"):
        privacy.assert_installed()


def test_sitecustomize_installs_and_entrypoint_checks_before_litellm():
    site = (OVERLAY / "sitecustomize.py").read_text()
    assert re.search(r"^kubetee_privacy\.install_on_import\(\)$", site, re.M)
    entrypoint = (OVERLAY / "kubetee-entrypoint.sh").read_text()
    check = '/app/.venv/bin/python -m kubetee_privacy "$@"'
    exec_line = 'exec /app/docker-entrypoint.sh "$@"'
    assert entrypoint.index(check) < entrypoint.index(exec_line)
    assert "kubetee_privacy.assert_installed()" in entrypoint
    dockerfile = (OVERLAY / "Dockerfile").read_text()
    assert re.search(r"^COPY .*\bkubetee_privacy\.py\b.*site-packages/$", dockerfile, re.M)


# --- spend-log-content and spend-log-metadata --------------------------------


def test_spend_log_row_has_no_content_whatever_the_settings(prompts_requested_everywhere, row_builder):
    prompt, answer = marker("prompt"), marker("answer")
    logger = logged_call(prompt)
    response = litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[{"message": {"role": "assistant", "content": answer}}],
        usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    )
    row = spend_row(logger, response)

    assert_absent([prompt, answer, "203.0.113.7"], row)
    assert row["messages"] == "{}" and row["response"] == "{}" and row["proxy_server_request"] == "{}"
    assert row["requester_ip_address"] in (None, "")
    assert row["spend"] == 0.25
    assert row["total_tokens"] == 18 and row["prompt_tokens"] == 11 and row["completion_tokens"] == 7
    metadata = json.loads(row["metadata"])
    # The client's User-Agent header stays, as LiteLLM's request tag does.
    assert metadata["user_agent"] == "privacy-agent/1.0"
    assert metadata["user_api_key_alias"] == "privacy-test"
    assert metadata["spend_logs_metadata"] == {"purpose": "privacy"}


def test_prompt_storage_gate_ignores_config_env_and_tenant(prompts_requested_everywhere):
    assert spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs() is False
    assert spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs({"store_prompts": True}) is False
    assert spend_tracking_utils.should_store_prompts_for_call({"litellm_params": {}}) is False
    from litellm.proxy.hooks import proxy_track_cost_callback

    assert proxy_track_cost_callback.should_store_prompts_for_call({"litellm_params": {}}) is False


def test_mcp_tool_call_keeps_names_cost_and_session_but_not_arguments(prompts_requested_everywhere, row_builder):
    url, session, result = marker("mcp-url"), marker("mcp-session"), marker("mcp-result")
    tool = {
        "name": "firecrawl_scrape",
        "namespaced_tool_name": "firecrawl-firecrawl_scrape",
        "mcp_server_name": "firecrawl",
        "arguments": {"url": url, "id": "crawl-job-1"},
        "result": {"content": result},
        "mcp_session_id": session,
        "mcp_server_cost_info": {"default_cost_per_query": 0.01},
    }
    logger = logged_call(marker("prompt"))
    logger.model_call_details["mcp_tool_call_metadata"] = tool
    logger.model_call_details["litellm_params"]["metadata"]["mcp_tool_call_metadata"] = tool
    untouched = copy.deepcopy(logger.model_call_details["mcp_tool_call_metadata"])

    row = spend_row(logger, {"id": "tool-call"}, extra={"call_type": "call_mcp_tool"})

    assert_absent([url, result], row)
    stored = json.loads(row["metadata"])["mcp_tool_call_metadata"]
    assert stored["name"] == "firecrawl_scrape" and stored["mcp_server_name"] == "firecrawl"
    assert stored["mcp_server_cost_info"] == {"default_cost_per_query": 0.01}
    # The session id groups one stateful session's calls; LiteLLM binds it to the creating key.
    assert stored["mcp_session_id"] == session
    assert "arguments" not in stored and "result" not in stored
    # Measured billing (kubetee_mcp_provider_costs) reads the crawl job id from the
    # live call details: the scrub works on copies and leaves them as they were.
    assert logger.model_call_details["mcp_tool_call_metadata"] == untouched


def test_mcp_tool_call_row_with_the_config_exclusion_has_no_tool_metadata(
    prompts_requested_everywhere, row_builder, monkeypatch
):
    """Staging excludes mcp_tool_call_metadata by config: the row then has no such key at all."""
    monkeypatch.setitem(
        proxy_server.general_settings, "spend_logs_metadata_fields", {"exclude": ["mcp_tool_call_metadata"]}
    )
    monkeypatch.setitem(proxy_server.general_settings, "disable_requester_ip_address_logging", True)
    url, session = marker("mcp-url"), marker("mcp-session")
    tool = {
        "name": "firecrawl_scrape",
        "mcp_server_name": "firecrawl",
        "arguments": {"url": url},
        "mcp_session_id": session,
        "mcp_server_cost_info": {"default_cost_per_query": 0.01},
    }
    logger = logged_call(marker("prompt"))
    logger.model_call_details["mcp_tool_call_metadata"] = tool
    logger.model_call_details["litellm_params"]["metadata"]["mcp_tool_call_metadata"] = tool

    built = spend_row(logger, {"id": "tool-call"}, extra={"call_type": "call_mcp_tool"})
    # The exclusion is applied when the row is written (ProxyUpdateSpend's DB write).
    row = spend_tracking_utils.spend_log_row_with_retained_metadata(
        built, spend_tracking_utils.configured_spend_logs_metadata_fields()
    )

    assert_absent([url, "203.0.113.7"], built, row)
    # The scrub keeps the session id in the built row; the exclusion removes the whole record when written.
    assert_absent([session], row)
    assert "mcp_tool_call_metadata" not in json.loads(row["metadata"])
    assert isinstance(row["spend"], (int, float))


def test_failed_request_row_keeps_error_class_not_text(prompts_requested_everywhere, row_builder):
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_metadata

    prompt, provider_text, frame = marker("prompt"), marker("provider-error"), marker("traceback")
    error = litellm.BadRequestError(
        message=f"bad request echoing {prompt} {provider_text}", model="gpt-4o-mini", llm_provider="openai"
    )
    key = UserAPIKeyAuth(api_key="hashed-key", key_alias="privacy-test", team_id="team-1")
    # The metadata the proxy's failure hook stamps on a failed request's row.
    failure = dict(_failure_metadata(key, error, f'Traceback (most recent call last):\n  File "x", {frame}'))
    logger = logged_call(prompt, extra_metadata=failure)
    row = spend_row(logger, error, status="failure", error_str=str(error), exception=error)

    assert_absent([prompt, provider_text, frame], row)
    stored = json.loads(row["metadata"])
    assert stored.get("status") == "failure"
    error_information = stored.get("error_information") or {}
    assert error_information.get("error_class") == "BadRequestError"
    assert error_information.get("error_message") in (None, privacy.WITHHELD)
    assert not error_information.get("traceback")


def test_latest_turn_prompt_storage_writes_no_content(prompts_requested_everywhere, row_builder, monkeypatch):
    """spend_logs_prompt_storage (which the database could set) stores nothing once the gate is shut."""
    monkeypatch.setitem(proxy_server.general_settings, "spend_logs_prompt_storage", "latest_turn")
    prompt, answer = marker("prompt"), marker("answer")
    response = litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[{"message": {"role": "assistant", "content": answer}}],
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    )
    row = spend_row(logged_call(prompt), response)
    assert_absent([prompt, answer], row)
    assert row["messages"] == "{}" and row["response"] == "{}"


# Metadata keys a spend-log row carries on the pinned base image: the same set for both builders and for
# success, failure and MCP rows.
# The metadata scrub drops named keys and keeps the rest: a base-image bump that adds
# a key fails here until someone reads what the new key holds.
RECORDED_ROW_METADATA_KEYS = sorted(
    [
        "actor_agent_id",
        "additional_usage_values",
        "agent_actor_chain",
        "agent_execution_mode",
        "applied_guardrails",
        "attempted_fallbacks",
        "attempted_retries",
        "autorouter_baseline_observation",
        "autorouter_savings",
        "autorouter_savings_estimate",
        "azure_spillover",
        "batch_failed_requests",
        "batch_models",
        "batch_successful_requests",
        "billed_retry_attempt",
        "billing_agent_id",
        "claude_subscription_usage",
        "cold_storage_object_key",
        "compression_savings",
        "cost_breakdown",
        "error_information",
        "eval_information",
        "guardrail_information",
        "internal_call_origin",
        "kubernetes_pod_routing",
        "litellm_call_id",
        "litellm_gateway_injected_cache",
        "litellm_overhead_time_ms",
        "litellm_previous_response_ids",
        "litellm_roi_estimator",
        "max_retries",
        "mcp_tool_call_metadata",
        "model_map_information",
        "original_model_group",
        "proxy_server_request",
        "requester_ip_address",
        "router_metadata",
        "routing_decision",
        "spend_logs_metadata",
        "status",
        "target_agent_id",
        "usage_object",
        "used_client_oauth_token",
        "user_agent",
        "user_api_key",
        "user_api_key_alias",
        "user_api_key_customer_usage",
        "user_api_key_org_id",
        "user_api_key_project_alias",
        "user_api_key_project_id",
        "user_api_key_team_alias",
        "user_api_key_team_id",
        "user_api_key_user_email",
        "user_api_key_user_id",
        "vector_store_request_metadata",
        "verified_human_user_id",
    ]
)


def _row_metadata_keys(case: str) -> list[str]:
    if case == "success":
        response = litellm.ModelResponse(
            model="gpt-4o-mini",
            choices=[{"message": {"role": "assistant", "content": "a"}}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )
        row = spend_row(logged_call("p"), response)
    elif case == "failure":
        from litellm.proxy.hooks.proxy_track_cost_callback import _failure_metadata

        error = litellm.BadRequestError(message="bad", model="gpt-4o-mini", llm_provider="openai")
        key = UserAPIKeyAuth(api_key="hashed-key", key_alias="privacy-test", team_id="team-1")
        logger = logged_call("p", extra_metadata=dict(_failure_metadata(key, error, "Traceback")))
        row = spend_row(logger, error, status="failure", error_str=str(error), exception=error)
    else:
        tool = {"name": "t", "mcp_server_name": "s", "arguments": {}, "mcp_server_cost_info": {}}
        logger = logged_call("p")
        logger.model_call_details["mcp_tool_call_metadata"] = tool
        logger.model_call_details["litellm_params"]["metadata"]["mcp_tool_call_metadata"] = tool
        row = spend_row(logger, {"id": "tool-call"}, extra={"call_type": "call_mcp_tool"})
    return sorted(json.loads(row["metadata"]))


def test_row_metadata_keys_are_the_recorded_set(row_builder):
    for case in ("success", "failure", "mcp"):
        keys = _row_metadata_keys(case)
        added, gone = (
            sorted(set(keys) - set(RECORDED_ROW_METADATA_KEYS)),
            sorted(set(RECORDED_ROW_METADATA_KEYS) - set(keys)),
        )
        assert keys == RECORDED_ROW_METADATA_KEYS, f"{row_builder} {case} row: new keys {added}, missing keys {gone}"


def test_guardrail_and_vector_store_text_is_scrubbed():
    query, guarded = marker("vector-query"), marker("guardrail-request")
    metadata = privacy.scrub_metadata(
        {
            "vector_store_request_metadata": [
                {"vector_store_id": "vs-1", "query": query, "vector_store_search_response": {"data": [query]}}
            ],
            "guardrail_information": [{"guardrail_name": "g", "guardrail_request": {"text": guarded}}],
            "standard_logging_guardrail_information": [{"guardrail_name": "g", "guardrail_response": guarded}],
            "eval_information": {"score": 1, "reasoning": guarded},
            "requester_custom_headers": {"x-trace": guarded},
            "requester_metadata": {"note": guarded},
            "litellm_previous_response_ids": [guarded],
            "headers": {DISABLE_HEADER: "true"},
            "user_api_key_alias": "kept",
        }
    )
    assert_absent([query, guarded, DISABLE_HEADER], metadata)
    assert metadata["vector_store_request_metadata"] == [{"vector_store_id": "vs-1"}]
    assert metadata["guardrail_information"] == [{"guardrail_name": "g"}]
    assert metadata["eval_information"] == {"score": 1}
    assert metadata["user_api_key_alias"] == "kept"


def test_scrubbers_never_mutate_their_input():
    payload = {
        "messages": [{"role": "user", "content": "x"}],
        "response": {"choices": []},
        "error_str": "boom",
        "metadata": {"mcp_tool_call_metadata": {"name": "t", "arguments": {"id": 1}}, "headers": {"a": "b"}},
    }
    kwargs = {
        "standard_logging_object": payload,
        "mcp_tool_call_metadata": {"name": "t", "arguments": {"id": 1}},
        "litellm_params": {"proxy_server_request": {"body": {}}, "metadata": {"headers": {"a": "b"}}},
    }
    before = copy.deepcopy(kwargs)
    privacy.scrub_logging_kwargs(kwargs)
    privacy.scrub_callback_kwargs(kwargs)
    privacy.scrub_row_input({"metadata": payload["metadata"], "standard_logging_object": payload, "kwargs": {}})
    privacy.scrub_spend_log_payload({"metadata": json.dumps(payload["metadata"]), "messages": "[]"})
    assert kwargs == before


def test_unreadable_spend_log_metadata_is_not_written():
    row = privacy.scrub_spend_log_payload({"metadata": "{not json", "messages": "[1]", "response": "{}"})
    assert row == {"metadata": "{}", "messages": "{}", "response": "{}"}


# --- message-redaction and the bypass header ---------------------------------


def test_bypass_header_and_opt_outs_cannot_turn_redaction_off(prompts_requested_everywhere):
    details = {
        "litellm_params": {"metadata": {"headers": {DISABLE_HEADER: "true"}}},
        "standard_callback_dynamic_params": {"turn_off_message_logging": False},
    }
    assert redact_module.should_redact_message_logging(details) is True
    assert logging_module.should_redact_message_logging(details) is True
    key = UserAPIKeyAuth(api_key="hashed", metadata={"allow_client_message_redaction_opt_out": True})
    assert pre_call_module._key_or_team_allows_client_message_redaction_opt_out(key) is False


class Exporter(CustomLogger):
    """Stands in for an integration a key or team names (Langfuse, Datadog, S3, ...)."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, dict, object]] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.events.append(("success", kwargs, response_obj))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.events.append(("failure", kwargs, response_obj))


async def _wait_for(exporter: Exporter, count: int) -> None:
    for _ in range(200):
        if len(exporter.events) >= count:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"exporter saw {len(exporter.events)} events, wanted {count}")


@pytest.fixture
def exporter(monkeypatch):
    callback = Exporter()
    monkeypatch.setattr(litellm, "callbacks", [callback])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    return callback


def _request_kwargs(prompt: str) -> dict:
    return {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "metadata": {"headers": {DISABLE_HEADER: "true"}, "requester_ip_address": "203.0.113.7"},
        "turn_off_message_logging": False,
        "litellm_request_debug": True,
        "api_key": "sk-unit-test",
    }


def test_chat_with_bypass_header_exports_no_content(prompts_requested_everywhere, exporter):
    prompt, answer = marker("prompt"), marker("answer")

    async def run():
        response = await litellm.acompletion(**_request_kwargs(prompt), mock_response=answer)
        assert response.choices[0].message.content == answer  # the caller still gets the answer
        await _wait_for(exporter, 1)

    asyncio.run(run())
    kind, kwargs, response_obj = exporter.events[0]
    assert kind == "success"
    assert_absent([prompt, answer, "203.0.113.7"], kwargs, response_obj)
    assert kwargs["standard_logging_object"]["model"] == "gpt-4o-mini"
    assert kwargs["standard_logging_object"]["total_tokens"] > 0


def test_streaming_is_not_buffered_and_exports_no_content(prompts_requested_everywhere, exporter):
    prompt, answer = marker("prompt"), marker("stream-answer")
    text = f"{answer} " * 8

    async def run():
        chunks = []
        stream = await litellm.acompletion(**_request_kwargs(prompt), mock_response=text, stream=True)
        async for chunk in stream:
            chunks.append(chunk.choices[0].delta.content or "")
        await _wait_for(exporter, 1)
        return chunks

    chunks = asyncio.run(run())
    # The caller gets the answer piece by piece, as upstream streams it.
    assert len([chunk for chunk in chunks if chunk]) > 1
    assert "".join(chunks) == text
    _, kwargs, response_obj = exporter.events[0]
    assert_absent([prompt, answer], kwargs, response_obj)


def test_failed_request_exports_no_content(prompts_requested_everywhere, exporter):
    prompt, provider_text = marker("prompt"), marker("provider-error")
    error = litellm.BadRequestError(
        message=f"echo {prompt} {provider_text}", model="gpt-4o-mini", llm_provider="openai"
    )

    async def run():
        with pytest.raises(litellm.BadRequestError):
            await litellm.acompletion(**_request_kwargs(prompt), mock_response=error)
        await _wait_for(exporter, 1)

    asyncio.run(run())
    kind, kwargs, response_obj = exporter.events[0]
    assert kind == "failure"
    assert_absent([prompt, provider_text], kwargs, response_obj)
    assert kwargs["standard_logging_object"]["status"] == "failure"
    assert isinstance(kwargs["exception"], privacy.WithheldError)
    assert kwargs["exception"].error_class == "BadRequestError"


def test_legacy_string_and_function_exporters_never_run():
    exporter = Exporter()

    def function_callback(kwargs, completion_response, start_time, end_time):
        raise AssertionError("bare function callbacks receive the live call details")

    logger = logged_call(marker("prompt"))
    combined = logger.get_combined_callback_list(["langfuse", function_callback, exporter], ["s3", exporter])
    assert combined == [exporter]


def test_in_process_consumers_keep_their_copy():
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger

    assert privacy.is_in_process_consumer(_ProxyDBLogger())
    assert privacy.is_in_process_consumer(PrometheusLogger.__new__(PrometheusLogger))
    assert not privacy.is_in_process_consumer(Exporter())
    details = {"standard_logging_object": {"messages": "kept in process", "metadata": {"requester_ip_address": "ip"}}}
    db_logger = _ProxyDBLogger()
    assert db_logger.redact_standard_logging_payload_from_model_call_details(details) is details


def _hook_details(prompt: str, answer: str) -> dict:
    return {
        "messages": [{"role": "user", "content": prompt}],
        "input": prompt,
        "original_response": answer,
        "litellm_params": {"metadata": {"requester_ip_address": "203.0.113.7"}, "proxy_server_request": {"p": prompt}},
        "standard_logging_object": {"messages": [prompt], "response": answer, "model": "gpt-4o-mini"},
    }


class EveryHookExporter(CustomLogger):
    """Overrides every logging hook, including the ones LiteLLM calls with the live call details."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[str, object]] = []

    def log_pre_api_call(self, model, messages, kwargs):
        self.seen.append(("pre", (messages, kwargs)))

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        self.seen.append(("post", kwargs))

    def log_stream_event(self, kwargs, response_obj, start_time, end_time):
        self.seen.append(("stream", kwargs))

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.seen.append(("success", kwargs))

    async def async_log_pre_api_call(self, model, messages, kwargs):
        self.seen.append(("async-pre", (messages, kwargs)))

    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        self.seen.append(("async-stream", kwargs))

    async def async_log_failed_attempt(self, kwargs, start_time, end_time):
        self.seen.append(("failed-attempt", kwargs))


def test_every_logging_hook_of_an_exporter_receives_a_scrubbed_copy():
    prompt, answer = marker("prompt"), marker("answer")
    exporter = EveryHookExporter()
    details = _hook_details(prompt, answer)
    live = copy.deepcopy(details)
    exporter.log_pre_api_call("gpt-4o-mini", details["messages"], details)
    exporter.log_post_api_call(details, None, NOW, None)
    exporter.log_stream_event(kwargs=details, response_obj=None, start_time=NOW, end_time=NOW)
    exporter.log_success_event(details, None, NOW, NOW)

    async def run():
        await exporter.async_log_pre_api_call(model="gpt-4o-mini", messages=details["messages"], kwargs=details)
        await exporter.async_log_stream_event(details, None, NOW, NOW)
        await exporter.async_log_failed_attempt(kwargs=details, start_time=NOW, end_time=NOW)

    asyncio.run(run())
    assert [kind for kind, _ in exporter.seen] == [
        "pre",
        "post",
        "stream",
        "success",
        "async-pre",
        "async-stream",
        "failed-attempt",
    ]
    assert_absent([prompt, answer, "203.0.113.7"], exporter.seen)
    assert details == live  # the live call details are untouched
    assert inspect.iscoroutinefunction(EveryHookExporter.async_log_failed_attempt)
    assert privacy.unwrapped_receivers(CustomLogger) == []


def test_exporter_masking_hooks_are_not_called_and_cannot_replace_the_details():
    prompt = marker("prompt")
    called = []

    class MaskingExporter(CustomLogger):
        def logging_hook(self, kwargs, result, call_type):
            called.append(("sync", kwargs))
            return {"replaced": True}, "replaced"

        async def async_logging_hook(self, kwargs, result, call_type):
            called.append(("async", kwargs))
            return {"replaced": True}, "replaced"

    details, result = _hook_details(prompt, "a"), object()
    exporter = MaskingExporter()
    assert exporter.logging_hook(kwargs=details, result=result, call_type="completion") == (details, result)
    assert asyncio.run(exporter.async_logging_hook(details, result, "acompletion")) == (details, result)
    assert called == []

    from litellm.proxy.hooks.parallel_request_limiter_v3 import ParallelRequestLimiterHook

    assert privacy.is_in_process_consumer(ParallelRequestLimiterHook.__new__(ParallelRequestLimiterHook))
    assert privacy._is_marked(ParallelRequestLimiterHook.async_logging_hook)


def test_guardrails_of_other_types_cannot_be_created_at_runtime():
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    handler = InMemoryGuardrailHandler()
    for kind in ("lakera_v2", "presidio", "microsoft_purview", None):
        with pytest.raises(ValueError, match="not allowed"):
            handler.initialize_guardrail({"guardrail_name": "g", "litellm_params": {"guardrail": kind}}, source="db")
    assert handler.IN_MEMORY_GUARDRAILS == {}
    assert privacy._is_marked(InMemoryGuardrailHandler.initialize_guardrail)


def test_a_mounted_guardrail_class_cannot_be_used():
    """The path that activates a class the config mounts, from the admin API or a database row, never builds one."""
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    handler = InMemoryGuardrailHandler()
    guardrail = {"guardrail_name": "g", "litellm_params": {"guardrail": "my_module.MyGuardrail", "mode": "pre_call"}}
    with pytest.raises(ValueError, match="kubetee_privacy: guardrail type 'my_module.MyGuardrail' is not allowed"):
        handler.prepare_mounted_guardrail(guardrail)
    with pytest.raises(ValueError, match="kubetee_privacy: guardrail type 'my_module.MyGuardrail' is not allowed"):
        handler.install_mounted_guardrail("g-1", guardrail, object())
    with pytest.raises(ValueError, match="custom_guardrail_classes"):
        handler.register_mounted_classes(("my_module.MyGuardrail",), "/app/config.yaml")
    handler.register_mounted_classes((), "/app/config.yaml")  # what the proxy calls without the setting
    assert handler.IN_MEMORY_GUARDRAILS == {}


def test_every_way_the_registry_adds_a_guardrail_callback_is_guarded():
    """Read from the pinned source: a new method of the handler that registers a callback fails here."""
    import ast

    from litellm.proxy.guardrails import guardrail_registry

    tree = ast.parse(Path(guardrail_registry.__file__).read_text(encoding="utf-8"))
    (handler,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "InMemoryGuardrailHandler"]
    adding = {
        method.name
        for method in handler.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            isinstance(node, ast.Attribute) and node.attr == "add_litellm_callback" for node in ast.walk(method)
        )
    }
    # The first two run inside initialize_guardrail.
    assert adding == {"_create_callbacks", "initialize_custom_guardrail", "install_mounted_guardrail"}


def test_legacy_guardrails_and_settings_callbacks_load_only_allowed_names(monkeypatch, caplog):
    from litellm.proxy.common_utils import callback_utils
    from litellm.proxy.guardrails import init_guardrails

    overlay = "kubetee_attestation.kubetee_attestation_logger"
    assert privacy.split_callback_names(["prometheus", "langfuse", overlay, "evil.mod.attr", 3]) == (
        ["prometheus", overlay],
        ["langfuse", "evil.mod.attr", 3],
    )
    assert privacy.split_callback_names("presidio") == ([], ["presidio"])
    for module in (callback_utils, init_guardrails, proxy_server):
        assert privacy._is_marked(module.initialize_callbacks_on_proxy)

    # The legacy guardrail path loads its default-on callbacks through the patched loader: none load.
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(init_guardrails, "all_guardrails", [])
    monkeypatch.setattr(litellm, "guardrail_name_config_map", {})
    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        init_guardrails.initialize_guardrails(
            guardrails_config=[{"pii": {"callbacks": ["presidio", "lakera_prompt_injection"], "default_on": True}}],
            premium_user=True,
            config_file_path="config.yaml",
            litellm_settings={},
        )
    assert litellm.callbacks == []
    assert any("refusing to load callbacks" in record.getMessage() for record in caplog.records)


def _alert_recorder(monkeypatch, slack_alerting) -> list[str]:
    """Record every alert ``slack_alerting`` would send (the message as built), sending nothing."""
    sent: list[str] = []

    async def send_alert(*args, **kwargs):
        sent.append(json.dumps([args, kwargs], default=str))

    monkeypatch.setattr(slack_alerting, "send_alert", send_alert)
    return sent


def _alerting_proxy(monkeypatch, alert_types: list[str]):
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=proxy_server.user_api_key_cache)
    sent = _alert_recorder(monkeypatch, proxy_logging.slack_alerting_instance)
    return proxy_logging, sent


def test_failed_call_alert_names_the_failure_without_the_providers_text(monkeypatch):
    """A backend error that quotes the request (as SGLang's validation errors do) is alerted without its text."""
    prompt = marker("alert-provider-error")
    proxy_logging, sent = _alerting_proxy(monkeypatch, ["llm_exceptions"])
    error = litellm.InternalServerError(
        message=f"1 validation error: messages.0.role Input should be 'user' [type=literal_error, input_value='{prompt}']",
        model="kimi-tee",
        llm_provider="hosted_vllm",
    )
    error.litellm_debug_info = f"\nModel: kimi-tee\nMessages: {prompt}"
    call_ids = []

    async def run():
        from litellm.proxy.common_request_processing import resolve_litellm_call_id

        # As a route does: the gateway generates the call id (a client's is ignored, see test_kubetee_call_id.py).
        call_ids.append(resolve_litellm_call_id(None))
        proxy_logging.update_values(alerting=["slack", "sentry"], alert_types=["llm_exceptions"])
        await proxy_logging.post_call_failure_hook(
            request_data={
                "model": "kimi-tee",
                "litellm_call_id": call_ids[0],
                "metadata": {},
                "messages": [{"role": prompt, "content": prompt}],
            },
            original_exception=error,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        )
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert len(sent) == 1, sent
    assert prompt not in sent[0]
    for expected in (
        "LLM API call failed",
        "InternalServerError",
        "status `500`",
        "model group `kimi-tee`",
        call_ids[0],
    ):
        assert expected in sent[0], (expected, sent[0])
    # Sentry, which would export stack frames with their locals, is dropped as a destination.
    assert proxy_logging.alerting == ["slack"]


def test_failed_database_call_alert_has_no_error_text_or_traceback(monkeypatch):
    prompt = marker("alert-db-error")
    proxy_logging, sent = _alerting_proxy(monkeypatch, ["db_exceptions"])

    async def run():
        proxy_logging.update_values(alerting=["slack"], alert_types=["db_exceptions"])
        await proxy_logging.failure_handler(
            ValueError(f"insert failed for row {{'messages': '{prompt}'}}"),
            0.1,
            "update_spend",
            traceback_str=f"Traceback ...\n  data={prompt}",
        )
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert len(sent) == 1, sent
    assert prompt not in sent[0]
    assert "DB read/write call failed" in sent[0] and "ValueError" in sent[0] and "update_spend" in sent[0]


def test_slow_response_alert_never_quotes_the_messages(monkeypatch):
    """With message logging and exception redaction both off, the slow-response alert still quotes no messages."""
    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting

    prompt = marker("alert-slow-messages")
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    monkeypatch.setattr(litellm, "redact_messages_in_exceptions", False)
    slack_alerting = SlackAlerting(alerting=["slack"], alerting_threshold=0.5, alert_types=["llm_too_slow"])
    sent = _alert_recorder(monkeypatch, slack_alerting)
    # LiteLLM dispatches the check (a bound method in success_callback) with the live call details.
    assert privacy._is_scrubbable_callback(slack_alerting.response_taking_too_long_callback)
    start = datetime.datetime.now()
    asyncio.run(
        slack_alerting.response_taking_too_long_callback(
            kwargs={
                "model": "openai/kimi-tee",
                "messages": [{"role": "user", "content": prompt}],
                "input": prompt,
                "litellm_params": {"metadata": {"user_api_key_alias": "key-a"}},
            },
            completion_response=None,
            start_time=start,
            end_time=start + datetime.timedelta(seconds=2),
        )
    )
    assert len(sent) == 1, sent
    assert prompt not in sent[0]
    assert "Responses are slow" in sent[0] and "openai/kimi-tee" in sent[0]


def test_failed_cost_tracking_alert_names_the_model_only(monkeypatch):
    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting

    prompt = marker("alert-tracking")
    slack_alerting = SlackAlerting(alerting=["slack"], alert_types=["failed_tracking_spend"])
    sent = _alert_recorder(monkeypatch, slack_alerting)
    asyncio.run(
        slack_alerting.failed_tracking_alert(
            error_message=f"Error in tracking cost callback - bad response {prompt}\n Traceback: ...",
            failing_model="kimi-tee",
        )
    )
    assert len(sent) == 1, sent
    assert prompt not in sent[0]
    assert "Failed Tracking Cost for model `kimi-tee`" in sent[0]


def test_outage_alert_fires_from_the_real_exception_without_its_text(monkeypatch):
    """The alerting logger gets the real exception (its outage check needs the status code); its alert has no text."""
    from types import SimpleNamespace

    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting

    prompt = marker("alert-outage")
    slack_alerting = SlackAlerting(
        alerting=["slack"],
        alert_types=["outage_alerts"],
        alerting_args={"minor_outage_alert_threshold": 2, "major_outage_alert_threshold": 3},
    )
    assert privacy.is_in_process_consumer(slack_alerting)
    deployment = SimpleNamespace(
        litellm_params=SimpleNamespace(
            model="hosted_vllm/kimi", custom_llm_provider="hosted_vllm", api_base="https://backend.invalid"
        )
    )
    slack_alerting.llm_router = SimpleNamespace(
        registry=lambda: SimpleNamespace(deployment=lambda deployment_id: deployment)
    )
    monkeypatch.setattr(litellm, "get_api_base", lambda model, optional_params: "https://backend.invalid")
    sent = _alert_recorder(monkeypatch, slack_alerting)

    async def run():
        for _ in range(2):
            error = litellm.InternalServerError(
                message=f"backend echoed {prompt}", model="kimi", llm_provider="hosted_vllm"
            )
            await slack_alerting.async_log_failure_event(
                {
                    "litellm_params": {"model_info": {"id": "deployment-1"}},
                    "exception": error,
                    "messages": [{"role": "user", "content": prompt}],
                },
                None,
                None,
                None,
            )

    asyncio.run(run())
    assert len(sent) == 1, sent
    assert prompt not in sent[0]
    assert "Minor Service Outage" in sent[0] and "API Errors: 2" in sent[0]


def test_config_alerting_loads_only_the_proxys_own_destinations(monkeypatch):
    """Other names in general_settings.alerting would be loaded as logging integrations, past the callback allowlist."""
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=proxy_server.user_api_key_cache)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    before = list(litellm.callbacks)

    async def run():
        proxy_server.ProxyConfig()._load_alerting_settings(
            {"alerting": ["slack", "email", "langfuse", "datadog", "pagerduty", "sentry"]}
        )

    asyncio.run(run())
    # Only the proxy's own alerting logger (added for slack) joins the callbacks; no integration is loaded.
    added = [callback for callback in litellm.callbacks if callback not in before]
    assert all(callback is proxy_logging.slack_alerting_instance for callback in added), added
    assert proxy_logging.alerting == ["slack", "email"]


def test_sentry_is_never_initialised(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://public@sentry.invalid/1")
    monkeypatch.setattr(logging_module, "sentry_sdk_instance", None)
    logging_module.initialize_sentry()
    proxy_server_initialize = getattr(proxy_server, "initialize_sentry", None)
    if proxy_server_initialize is not None:
        proxy_server_initialize()
    assert logging_module.sentry_sdk_instance is None


def _call_details_with_parameters(prompt_markers: dict[str, str]) -> dict:
    optional_params = {
        "temperature": 0.2,
        "max_tokens": 64,
        "seed": 7,
        "stream": False,
        "tools": [
            {
                "type": "function",
                "function": {"name": "lookup", "description": prompt_markers["tool"], "parameters": {}},
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"description": prompt_markers["schema"]}},
        },
        "prediction": {"type": "content", "content": prompt_markers["prediction"]},
        "stop": [prompt_markers["stop"]],
        "extra_body": {"note": prompt_markers["extra"]},
    }
    logger = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        call_type="acompletion",
        start_time=NOW,
        litellm_call_id=str(uuid.uuid4()),
        function_id="privacy",
    )
    logger.update_environment_variables(
        optional_params=optional_params,
        custom_llm_provider="openai",
        litellm_params={"metadata": {"user_api_key_hash": "hashed-key"}},
    )
    response = litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[{"message": {"role": "assistant", "content": "ok"}}],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    standard = get_standard_logging_object_payload(
        kwargs=logger.model_call_details,
        init_response_obj=response,
        start_time=NOW,
        end_time=NOW,
        logging_obj=logger,
        status="success",
    )
    return {**logger.model_call_details, "standard_logging_object": standard}


def test_exporters_get_only_scalar_sampling_parameters():
    markers = {name: marker(name) for name in ("tool", "schema", "prediction", "stop", "extra")}
    details = _call_details_with_parameters(markers)
    # Upstream hands these to every callback: the markers are really there before the scrub.
    assert all(value in json.dumps(details, default=str) for value in markers.values())

    exported = privacy.scrub_callback_kwargs(details)

    assert_absent(list(markers.values()), exported)
    kept = {"temperature": 0.2, "max_tokens": 64, "seed": 7, "stream": False}
    assert exported["optional_params"] == kept
    assert exported["standard_logging_object"]["model_parameters"] == kept
    assert exported["standard_logging_object"]["standard_built_in_tools_params"] is None
    assert exported["model"] == "gpt-4o-mini" and exported["standard_logging_object"]["total_tokens"] == 2
    assert "tools" in details and details["optional_params"]["tools"]  # the live details are untouched
    assert privacy.scrub_model_parameters({"temperature": [1], "top_p": 0.9, "user": "u"}) == {"top_p": 0.9}


def test_in_process_hooks_receive_the_details_unchanged():
    prompt = marker("prompt")
    received = []

    class Limiter(CustomLogger):
        def log_pre_api_call(self, model, messages, kwargs):
            received.append((messages, kwargs))

    Limiter.__module__ = "litellm.proxy.hooks.parallel_request_limiter_v3"
    details = _hook_details(prompt, "a")
    Limiter().log_pre_api_call("m", details["messages"], details)
    assert received == [(details["messages"], details)]


def test_sync_streaming_and_input_callbacks_export_no_content(prompts_requested_everywhere, monkeypatch):
    prompt, answer = marker("prompt"), marker("sync-stream")
    exporter = EveryHookExporter()
    monkeypatch.setattr(litellm, "callbacks", [exporter])
    monkeypatch.setattr(litellm, "input_callback", [exporter])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    text = f"{answer} " * 6
    chunks = [
        chunk.choices[0].delta.content or ""
        for chunk in litellm.completion(**_request_kwargs(prompt), mock_response=text, stream=True)
    ]
    assert "".join(chunks) == text
    for _ in range(100):
        if any(kind in ("stream", "success") for kind, _ in exporter.seen):
            break
        time.sleep(0.02)
    kinds = {kind for kind, _ in exporter.seen}
    assert "pre" in kinds and kinds & {"stream", "success"}, kinds
    assert_absent([prompt, answer, "203.0.113.7"], exporter.seen)


def test_guardrails_and_unlisted_modules_are_exporters():
    from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails

    assert not privacy.is_in_process_consumer(UnifiedLLMGuardrails.__new__(UnifiedLLMGuardrails))

    class NewHook(CustomLogger):
        pass

    NewHook.__module__ = "litellm.proxy.hooks.some_future_hook"
    assert not privacy.is_in_process_consumer(NewHook())


def test_v2_exporters_and_input_callback_names_never_run(monkeypatch):
    from litellm.integrations.s3_v2 import S3Logger
    from litellm.proxy.hooks.parallel_request_limiter_v3_native import ParallelRequestLimiterNativeLogger

    s3 = S3Logger.__new__(S3Logger)
    limiter = ParallelRequestLimiterNativeLogger.__new__(ParallelRequestLimiterNativeLogger)
    exporter = Exporter()
    logger = logged_call(marker("prompt"))
    assert logger.get_combined_callback_list([s3, limiter, exporter], []) == [limiter, exporter]

    def function_callback(*args):
        raise AssertionError("input function callbacks receive the live call details")

    monkeypatch.setattr(litellm, "input_callback", ["sentry", "supabase", function_callback, s3, exporter])
    assert logger._input_callbacks() == (exporter,)


def test_a_rust_logger_built_over_the_bare_base_stays_an_exporter():
    from litellm.integrations.custom_logger_v2.rust import RustLogger

    generated = type("generated", (RustLogger,), {"__module__": privacy.RUST_LOGGER_MODULE})
    assert logged_call(marker("prompt")).get_combined_callback_list([object.__new__(generated)], []) == []


class _FakePrismaClient:
    """What ``install_rust_spend_log_writer`` and the writer's flush request read from the Prisma client."""

    def __init__(self) -> None:
        self.spend_log_transactions: list[object] = []
        self._spend_log_transactions_lock = asyncio.Lock()
        self.spend_log_write_lock = asyncio.Lock()
        self.spend_log_flush_requested: asyncio.Event | None = None

    def jsonify_object(self, obj: object) -> object:
        return obj


def _calls_through_the_rust_spend_log_writer(
    monkeypatch, calls: list[dict | None]
) -> list[tuple[list[dict], list[dict]]]:
    """litellm.acompletion calls through the real RustSpendLogWriter and spend logger, in one event loop.

    Each entry is an MCP tool record to set on the call's logging object (the way the
    MCP endpoints set it), or None. Returns each call's queued rows and post-write calls.
    One loop for all calls: the writer and LiteLLM's logging worker bind to the loop.
    """
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.proxy.db.native_database import ServiceLoggingEvents
    from litellm.proxy.db.rust_spend_log_writer import install_rust_spend_log_writer, uninstall_rust_spend_log_writer
    from litellm.proxy.hooks.rust_spend_logger import spend_logger
    from litellm.proxy.utils import PrismaClient
    from litellm.rust_bridge._rust import DatabaseEndpoint, RustDatabase, SpendCounters

    post_write: list[dict] = []
    current: dict[str, dict | None] = {"tool": None}

    async def record_after_ledger_row(**call: object) -> None:
        post_write.append(call)

    original = LiteLLMLoggingObj.update_environment_variables

    def update_environment_variables(self, *args, **kw):
        result = original(self, *args, **kw)
        if current["tool"] is not None:
            self.model_call_details["mcp_tool_call_metadata"] = current["tool"]
        return result

    monkeypatch.setattr(LiteLLMLoggingObj, "update_environment_variables", update_environment_variables)

    async def run() -> list[tuple[list[dict], list[dict]]]:
        monkeypatch.setattr(PrismaClient, "spend_log_queue_bytes", 0)
        database = await RustDatabase.connect(
            ServiceLoggingEvents(loop=asyncio.get_running_loop(), service_logging=lambda: None),
            await DatabaseEndpoint.resolve("postgresql://litellm:unused@db.invalid:5432/proxy?pool_timeout=1", 1),
            None,
        )
        client = _FakePrismaClient()
        writer = await install_rust_spend_log_writer(client, database, {"use_spend_logs_ledger": True})
        assert writer is not None
        handle = proxy_server.spend_counter_store.handle
        assert isinstance(handle, SpendCounters)
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": True})
        monkeypatch.setattr(proxy_server.proxy_logging_obj.slack_alerting_instance, "alerting", [])
        monkeypatch.setattr(
            proxy_server.proxy_logging_obj.db_spend_update_writer, "record_after_ledger_row", record_after_ledger_row
        )
        monkeypatch.setattr(litellm, "callbacks", [spend_logger(writer, handle)])
        results: list[tuple[list[dict], list[dict]]] = []
        try:
            for tool in calls:
                current["tool"] = tool
                post_write.clear()
                await litellm.acompletion(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": marker("prompt")}],
                    mock_response=marker("answer"),
                    metadata={"user_api_key": "hashed-key", "user_api_key_team_id": "team-1"},
                )
                for _ in range(300):
                    if len(writer) >= 1 and post_write:
                        break
                    await asyncio.sleep(0.01)
                results.append(([json.loads(row) for row in writer.dequeue(100)], list(post_write)))
            return results
        finally:
            await uninstall_rust_spend_log_writer(client)
            proxy_server.spend_counter_store.flush_local()
            await GLOBAL_LOGGING_WORKER.flush()
            await GLOBAL_LOGGING_WORKER.stop()

    return asyncio.run(run())


def test_the_proxys_rust_spend_log_writer_queues_one_scrubbed_row_per_success(monkeypatch):
    """The proxy's spend-log writer still receives every success, through the real writer and logger.

    ``rust_logger()`` builds the writer's callback class inside the factory's module,
    over ``_SpendLogRustLogger``. The callback filter must keep it: on kubetee.25 it
    dropped it, so a success wrote no row and moved no key, team or Gamma spend.

    The second call is an MCP tool call with no spend_logs_metadata_fields exclude
    (the start-up check no longer pins it): its row names the tool and server and
    holds no arguments or result, from the scrub alone, and keeps the MCP session id.
    """
    argument, result, session = marker("mcp-argument"), marker("mcp-result"), marker("mcp-session")
    tool = {
        "name": "firecrawl_scrape",
        "namespaced_tool_name": "firecrawl/firecrawl_scrape",
        "mcp_server_name": "firecrawl",
        "arguments": {"url": argument},
        "result": {"content": result},
        "mcp_session_id": session,
        "mcp_server_cost_info": {"default_cost_per_query": 0.01},
    }
    (rows, post_write), (mcp_rows, _) = _calls_through_the_rust_spend_log_writer(monkeypatch, [None, tool])

    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "success"
    assert row["team_id"] == "team-1"
    assert isinstance(row["spend"], float) and row["spend"] > 0
    for column in ("messages", "response", "proxy_server_request"):
        assert json.loads(row[column]) in ({}, None), column
    assert row.get("requester_ip_address") in (None, "")
    assert "kt-privacy-prompt-" not in json.dumps(row) and "kt-privacy-answer-" not in json.dumps(row)
    # The step after the row moves the key, team and Gamma (team) spend.
    assert len(post_write) == 1
    assert post_write[0]["team_id"] == "team-1"
    assert post_write[0]["billable_cost"] > 0

    assert len(mcp_rows) == 1
    assert_absent([argument, result], mcp_rows[0])
    stored = json.loads(mcp_rows[0]["metadata"])["mcp_tool_call_metadata"]
    assert stored["name"] == "firecrawl_scrape"
    assert stored["namespaced_tool_name"] == "firecrawl/firecrawl_scrape"
    assert stored["mcp_server_name"] == "firecrawl"
    assert stored["mcp_server_cost_info"] == {"default_cost_per_query": 0.01}
    assert stored["mcp_session_id"] == session
    assert not {"arguments", "result"} & stored.keys()


# --- dropped and scrubbed callbacks are reported once -------------------------


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self) -> list[str]:
        return [record.getMessage() for record in self.records if record.getMessage().startswith("kubetee_privacy: ")]


@pytest.fixture
def proxy_warnings(monkeypatch):
    """WARNING records of the "LiteLLM Proxy" logger (LiteLLM's loggers do not propagate to the root)."""
    monkeypatch.setattr(privacy, "_warned", set())
    handler = _Records()
    target = logging.getLogger("LiteLLM Proxy")
    target.addHandler(handler)
    try:
        yield handler
    finally:
        target.removeHandler(handler)


def test_a_dropped_callback_is_reported_once_by_name_and_module(proxy_warnings, monkeypatch):
    from litellm.integrations.s3_v2 import S3Logger

    prompt = marker("prompt")
    logger = logged_call(prompt)
    s3 = S3Logger.__new__(S3Logger)

    def function_callback(*args):
        raise AssertionError("never dispatched")

    for _ in range(3):
        assert logger.get_combined_callback_list([s3, "langfuse", function_callback], []) == []
    monkeypatch.setattr(litellm, "input_callback", ["langfuse"])
    assert logger._input_callbacks() == ()

    messages = proxy_warnings.messages()
    assert len(messages) == 3, messages
    assert all("is not dispatched" in message for message in messages)
    assert any("litellm.integrations.s3_v2.S3Logger" in message for message in messages)
    assert any("named 'langfuse'" in message for message in messages)
    assert any(
        f"{__name__}.test_a_dropped_callback_is_reported_once_by_name_and_module.<locals>.function_callback" in message
        for message in messages
    )
    assert all(record.levelno == logging.WARNING for record in proxy_warnings.records)
    assert_absent([prompt], messages)


class MaskingExporter(Exporter):
    async def async_logging_hook(self, kwargs, result, call_type):
        raise AssertionError("an exporter's logging_hook is not called")


def test_an_exporter_is_reported_once_when_it_receives_a_scrubbed_copy(proxy_warnings):
    prompt = marker("prompt")
    logger = logged_call(prompt)
    exporter = MaskingExporter()
    for _ in range(3):
        asyncio.run(exporter.async_log_success_event(logger.model_call_details, None, NOW, NOW))
        exporter.redact_standard_logging_payload_from_model_call_details(logger.model_call_details)
    assert asyncio.run(exporter.async_logging_hook({"messages": prompt}, None, "acompletion")) == (
        {"messages": prompt},
        None,
    )

    messages = proxy_warnings.messages()
    name = f"{MaskingExporter.__module__}.MaskingExporter"
    assert messages == [
        f"kubetee_privacy: callback {name} receives a scrubbed copy of each logging event, with no request or response content",
        f"kubetee_privacy: logging_hook of callback {name} is not called: it would receive the live call details "
        "and replace them for every later callback",
    ]
    assert_absent([prompt], messages)


def test_in_process_consumers_are_not_reported(proxy_warnings):
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger

    logger = logged_call(marker("prompt"))
    prometheus = PrometheusLogger.__new__(PrometheusLogger)
    db_logger = _ProxyDBLogger()
    assert logger.get_combined_callback_list([prometheus, db_logger], []) == [prometheus, db_logger]
    db_logger.redact_standard_logging_payload_from_model_call_details(logger.model_call_details)
    assert proxy_warnings.messages() == []


def test_callback_names_cannot_grow_the_warnings_without_bound(proxy_warnings):
    logger = logged_call(marker("prompt"))
    names = [f"name-{index}" for index in range(privacy._WARNED_MAX + 50)]
    for _ in range(2):
        assert logger.get_combined_callback_list(names, []) == []
    messages = proxy_warnings.messages()
    assert len(messages) == privacy._WARNED_MAX + 1
    assert messages[-1].startswith(f"kubetee_privacy: more than {privacy._WARNED_MAX} callbacks")


# --- request-debug and stdout-floor ------------------------------------------


def test_request_cannot_turn_on_provider_debug_print():
    logger = logged_call(marker("prompt"))
    assert logger.litellm_request_debug is False
    logger.litellm_request_debug = True
    assert logger.litellm_request_debug is False


def test_litellm_loggers_never_emit_below_info(caplog):
    for name in privacy.LITELLM_LOGGERS:
        target = logging.getLogger(name)
        target.setLevel(logging.DEBUG)
        secret = marker("debug")
        with caplog.at_level(logging.DEBUG, logger=name):
            target.debug("request body %s", secret)
            target.info("routine line")
        assert secret not in caplog.text
        assert "routine line" in caplog.text
        caplog.clear()


# --- startup-config ----------------------------------------------------------

# Every pin the startup check requires, as literal values (a key the config sets is config-owned).
REQUIRED_PINS = {
    "general_settings": {
        "disable_requester_ip_address_logging": True,
        "enable_new_chat_ui": False,
        "artifacts_enabled": False,
    },
    "litellm_settings": {
        "success_callback": [],
        "failure_callback": [],
        "cache": False,
        "set_verbose": False,
        "json_logs_include_request": False,
        "custom_prometheus_metadata_labels": [],
    },
}

GOOD = {
    "general_settings": {"store_prompts_in_spend_logs": False, **REQUIRED_PINS["general_settings"]},
    "litellm_settings": {
        **REQUIRED_PINS["litellm_settings"],
        "turn_off_message_logging": True,
        "log_raw_request_response": False,
        "callbacks": [
            "prometheus",
            "kubetee_attestation.kubetee_attestation_logger",
            "kubetee_route_guard.kubetee_route_guard_logger",
            "kubetee_mcp_trust.kubetee_mcp_trust_logger",
            "kubetee_health_latest.kubetee_health_latest_logger",
            "redpill_tee.redpill_tee_logger",
            "kubetee_mcp_provider_costs.proxy_handler_instance",
        ],
    },
}


# The privacy pins staging carries since fleet-kubetee#231; the pins it does not carry yet are refused by name.
STAGING_PINS = {
    "general_settings": {
        "disable_requester_ip_address_logging": True,
        "spend_logs_metadata_fields": {"exclude": ["mcp_tool_call_metadata"]},
    },
    "litellm_settings": {
        "success_callback": [],
        "failure_callback": [],
        "cache": False,
        "set_verbose": False,
        "json_logs": False,
    },
}


def test_staging_pins_and_unsafe_values():
    config = copy.deepcopy(GOOD)
    for section, values in REQUIRED_PINS.items():
        for key in values:
            config[section].pop(key)
    for section, values in STAGING_PINS.items():
        config[section].update(copy.deepcopy(values))
    missing = [v.split(" must ")[0] for v in privacy.config_violations(config)]
    assert missing == [
        "litellm_settings.json_logs_include_request",
        "general_settings.enable_new_chat_ui",
        "general_settings.artifacts_enabled",
        "litellm_settings.custom_prometheus_metadata_labels",
    ]
    for section, key, value in (
        ("litellm_settings", "cache", True),
        ("litellm_settings", "success_callback", ["langfuse"]),
        ("litellm_settings", "failure_callback", ["s3"]),
        ("litellm_settings", "set_verbose", True),
    ):
        unsafe = copy.deepcopy(GOOD)
        unsafe[section][key] = value
        violations = privacy.config_violations(unsafe)
        assert any(key in violation for violation in violations), (key, violations)


def test_the_mcp_metadata_exclusion_is_not_required_and_still_allowed():
    """The row scrub keeps MCP names and the session id and drops arguments and results, so the config may drop the
    exclusion (rows then name the tool and server) or keep it (rows then carry no MCP record)."""
    assert "spend_logs_metadata_fields" not in GOOD["general_settings"]
    assert privacy.config_violations(GOOD) == []
    excluded = copy.deepcopy(GOOD)
    excluded["general_settings"]["spend_logs_metadata_fields"] = {"exclude": ["mcp_tool_call_metadata"]}
    assert privacy.config_violations(excluded) == []
    assert not any("spend_logs_metadata_fields" in invariant.statement for invariant in privacy.INVARIANTS)


_PINNED = [(section, key) for section, values in REQUIRED_PINS.items() for key in values]


@pytest.mark.parametrize("section,key", _PINNED, ids=[key for _, key in _PINNED])
@pytest.mark.parametrize("value", [..., None, "os.environ/PRIVACY_SETTING", "false", "true", 0])
def test_each_required_pin_must_be_its_literal_safe_value(section, key, value):
    """Absent, null, an environment reference or a look-alike string leaves the key to the database: refused."""
    if value == REQUIRED_PINS[section][key] and type(value) is type(REQUIRED_PINS[section][key]):
        pytest.skip("the safe value itself")
    if key.endswith("_callback") and value is None:
        pytest.skip("a null callback list is a present key and enables nothing")
    violations = privacy.config_violations(_with(section, key, value))
    assert any(key in violation for violation in violations), (key, value, violations)


def _with(section: str, key: str, value):
    config = copy.deepcopy(GOOD)
    if value is ...:
        config[section].pop(key, None)
    else:
        config[section][key] = value
    return config


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("general_settings", "alerting", ["slack", "ms_teams", "email", "webhook"]),
        ("general_settings", "alerting", ...),
        ("litellm_settings", "json_logs", True),
        ("litellm_settings", "json_logs", ...),
        ("litellm_settings", "enable_end_user_cost_tracking_prometheus_only", True),
        ("litellm_settings", "enable_end_user_cost_tracking_prometheus_only", ...),
    ],
)
def test_features_that_carry_no_content_are_not_refused(section, key, value):
    """Alerting (its alerts carry no request text), JSON log format and end-user metrics stay available."""
    assert privacy.config_violations(_with(section, key, value)) == []


def test_good_config_holds_every_invariant(tmp_path):
    path = tmp_path / "config.yaml"
    import yaml

    path.write_text(yaml.safe_dump(GOOD))
    assert privacy.check_config(["--config", str(path), "--port", "4000"], {"LITELLM_LOG": "INFO"}) == []


@pytest.mark.parametrize(
    "config,setting",
    [
        (_with("general_settings", "store_prompts_in_spend_logs", True), "store_prompts_in_spend_logs"),
        (_with("general_settings", "store_prompts_in_spend_logs", ...), "store_prompts_in_spend_logs"),
        (_with("general_settings", "store_prompts_in_spend_logs", "false"), "store_prompts_in_spend_logs"),
        (_with("litellm_settings", "turn_off_message_logging", False), "turn_off_message_logging"),
        (_with("litellm_settings", "turn_off_message_logging", ...), "turn_off_message_logging"),
        (_with("litellm_settings", "log_raw_request_response", True), "log_raw_request_response"),
        (_with("litellm_settings", "log_raw_request_response", ...), "log_raw_request_response"),
        (_with("general_settings", "spend_logs_prompt_storage", "db"), "spend_logs_prompt_storage"),
        (_with("general_settings", "alerting", ["slack", "langfuse"]), "langfuse"),
        (_with("general_settings", "alerting", ["sentry"]), "sentry"),
        (_with("general_settings", "alerting", "os.environ/ALERTING"), "alerting"),
        (_with("litellm_settings", "success_callback", ["langfuse"]), "success_callback"),
        (_with("litellm_settings", "failure_callback", ["s3"]), "failure_callback"),
        (_with("litellm_settings", "callbacks", ["prometheus", "otel"]), "callbacks"),
        (_with("litellm_settings", "callbacks", ["evil_module.handler"]), "callbacks"),
        (_with("litellm_settings", "cache", True), "cache"),
        (_with("litellm_settings", "set_verbose", True), "set_verbose"),
        (_with("litellm_settings", "custom_prometheus_metadata_labels", ["metadata.x"]), "custom_prometheus"),
        (
            _with("litellm_settings", "default_team_settings", [{"team_id": "t", "success_callback": ["langfuse"]}]),
            "default_team_settings[0].success_callback",
        ),
        (_with("litellm_settings", "input_callback", ["sentry"]), "input_callback"),
        (
            _with("litellm_settings", "guardrails", [{"pii": {"callbacks": ["presidio"]}}]),
            "litellm_settings.guardrails",
        ),
        ({**GOOD, "include": ["more.yaml"]}, "include"),
        (
            {**GOOD, "guardrails": [{"guardrail_name": "g", "litellm_params": {"guardrail": "lakera_v2"}}]},
            "guardrails[0]",
        ),
        (_with("general_settings", "enable_new_chat_ui", True), "enable_new_chat_ui"),
        (_with("general_settings", "artifacts_enabled", True), "artifacts_enabled"),
        (_with("general_settings", "key_management_settings", {"store_virtual_keys": True}), "store_virtual_keys"),
        (
            _with("general_settings", "key_management_settings", {"store_virtual_keys": "os.environ/STORE"}),
            "store_virtual_keys",
        ),
        (_with("general_settings", "key_management_settings", "os.environ/SETTINGS"), "store_virtual_keys"),
        ({**GOOD, "custom_guardrail_classes": ["my_guardrail.MyGuardrail"]}, "custom_guardrail_classes"),
        ({**GOOD, "environment_variables": {"LITELLM_RUST_FIRST": "true"}}, "LITELLM_RUST_FIRST"),
        ({**GOOD, "environment_variables": {"LITELLM_LENS_URL": "https://lens"}}, "LITELLM_LENS_URL"),
        ({**GOOD, "environment_variables": ["LITELLM_RUST_FIRST=true"]}, "environment_variables"),
    ],
)
def test_config_breaking_an_invariant_is_refused_by_name(config, setting):
    violations = privacy.config_violations(config)
    assert violations and any(setting in violation for violation in violations), violations


@pytest.mark.parametrize(
    "environ,argv,needle",
    [
        ({"STORE_PROMPTS_IN_SPEND_LOGS": "True"}, [], "STORE_PROMPTS_IN_SPEND_LOGS"),
        ({"LITELLM_LOG": "debug"}, [], "LITELLM_LOG"),
        ({}, ["--detailed_debug"], "--detailed_debug"),
        ({}, ["--debug"], "--debug"),
        ({"DETAILED_DEBUG": "true"}, [], "--detailed_debug"),
        ({"DEBUG": "true"}, [], "--debug"),
        ({"USE_DDTRACE": "True"}, [], "USE_DDTRACE"),
        ({"LITELLM_OTEL_V2": "true"}, [], "LITELLM_OTEL_V2"),
        ({"LITELLM_OTEL_V2": "1"}, [], "LITELLM_OTEL_V2"),
        ({"LITELLM_OTEL_V2": "on"}, [], "LITELLM_OTEL_V2"),
        ({"litellm_otel_v2": "1"}, [], "litellm_otel_v2"),
        ({"Litellm_Otel_V2": "yes"}, [], "Litellm_Otel_V2"),
        ({"CONFIG_FILE_PATH": "/elsewhere.yaml"}, [], "CONFIG_FILE_PATH"),
        ({"WORKER_CONFIG": "/elsewhere.yaml"}, [], "WORKER_CONFIG"),
        ({"LITELLM_CONFIG_BUCKET_NAME": "bucket"}, [], "LITELLM_CONFIG_BUCKET_NAME"),
        ({"LITELLM_RUST_FIRST": "true"}, [], "LITELLM_RUST_FIRST"),
        ({"LITELLM_RUST_FIRST": "false"}, [], "LITELLM_RUST_FIRST"),
        ({"_LITELLM_GATEWAY_SUPERVISED": "{}"}, [], "_LITELLM_GATEWAY_SUPERVISED"),
        ({"LITELLM_LENS_URL": "https://lens"}, [], "LITELLM_LENS_URL"),
        ({"LITELLM_LENS_SERVICE_TOKEN": "x"}, [], "LITELLM_LENS_SERVICE_TOKEN"),
        ({"litellm_lens_public_url": "x"}, [], "litellm_lens_public_url"),
        ({"LENS_GATEWAY_SECRET": "x"}, [], "LENS_GATEWAY_SECRET"),
    ],
)
def test_environment_breaking_an_invariant_is_refused(environ, argv, needle):
    violations = privacy.environment_violations(environ, argv)
    assert violations and needle in violations[0]


REFUSED_NAMES = [
    "LITELLM_RUST_FIRST",
    "_LITELLM_GATEWAY_SUPERVISED",
    "LITELLM_LENS_URL",
    "LITELLM_LENS_SERVICE_TOKEN",
    "LENS_GATEWAY_SECRET",
]


@pytest.mark.parametrize("name", REFUSED_NAMES + ["litellm_lens_url"])
def test_a_refused_variable_stored_in_the_database_never_reaches_the_environment(name, monkeypatch, caplog):
    """LiteLLM sets the database's environment_variables in the process, after the startup check has run."""
    from litellm.proxy.proxy_server import ProxyConfig

    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("KUBETEE_TEST_VARIABLE", raising=False)
    monkeypatch.setattr(privacy, "_VARIABLES_REPORTED", set())
    stored = {name: "https://lens.example", "KUBETEE_TEST_VARIABLE": "kept"}
    config = ProxyConfig()
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        config._load_environment_variables({"environment_variables": dict(stored)})
        assert os.environ.pop("KUBETEE_TEST_VARIABLE") == "kept" and name not in os.environ
        for write in (config.decrypt_and_set_db_env_variables, config._decrypt_and_set_db_env_variables):
            assert write(dict(stored), return_original_value=True) == {"KUBETEE_TEST_VARIABLE": "kept"}
            assert os.environ.pop("KUBETEE_TEST_VARIABLE") == "kept" and name not in os.environ
    reports = [record.getMessage() for record in caplog.records if name in record.getMessage()]
    assert len(reports) == 1 and "lens.example" not in reports[0]


def test_the_rust_gateway_starts_only_from_the_variables_the_check_refuses():
    """The one place LiteLLM decides to put its Rust gateway in front reads two variables, and both are refused.

    With it in front, a request it admits is authenticated, routed and logged in Rust, so none of the measured
    Python code sees it. The variables, the readers of the decision and the binary's users are read from the
    pinned source: a base that adds another way in fails here.
    """
    import re

    import litellm
    from litellm.proxy.rust_forward import mode

    assert mode.rust_forward_mode({}) is mode.Mode.DISABLED
    assert mode.rust_forward_mode({mode.SWITCH_ENV: "true"}) is mode.Mode.SUPERVISOR
    assert not mode.served_behind_rust_gateway({})
    assert privacy.refused_variable(mode.SWITCH_ENV) and privacy.refused_variable(mode.SUPERVISED_ENV)
    source = Path(mode.__file__).read_text(encoding="utf-8")
    assert set(re.findall(r'^[A-Z_]+_ENV: Final = "([^"]+)"', source, re.M)) == {mode.SWITCH_ENV, mode.SUPERVISED_ENV}
    assert set(re.findall(r"environ\.get\((\w+)\)", source)) == {"SUPERVISED_ENV"}
    assert re.findall(r"validation_alias=(\w+)", source) == ["SWITCH_ENV"]

    root = Path(litellm.__file__).parent
    texts = {
        str(path.relative_to(root)): path.read_text(encoding="utf-8", errors="replace")
        for path in root.rglob("*.py")
        if "test" not in path.name
    }
    deciders = {name for name, text in texts.items() if "rust_forward_mode(" in text}
    # cli/main.py is the client command line, which the image's package leaves out.
    assert deciders - {"cli/main.py"} == {
        "proxy/rust_forward/mode.py",
        "proxy/proxy_cli.py",
        "runtime/gateway/launch.py",  # the gateway component: refused by proxy_arguments
    }
    supervisors = {name for name, text in texts.items() if re.search(r"\bsupervise\(", text)}
    assert supervisors <= deciders | {"proxy/rust_forward/supervisor/__init__.py"}
    binary = {name for name, text in texts.items() if "litellm-gateway" in text}
    assert all(name.startswith("proxy/rust_forward/") for name in binary), binary


def test_the_lens_export_needs_a_refused_variable():
    """Whatever ``general_settings.tracing`` says, LiteLLM exports to Lens only with the service's URL and token."""
    from litellm.integrations.lens.remote import LensConnection

    with pytest.raises(ValueError, match="LITELLM_LENS_URL"):
        LensConnection.from_env({"LITELLM_LENS_SERVICE_TOKEN": "t" * 40})
    with pytest.raises(ValueError, match="LITELLM_LENS_SERVICE_TOKEN"):
        LensConnection.from_env({"LITELLM_LENS_URL": "https://lens"})
    assert privacy.refused_variable("LITELLM_LENS_URL") and privacy.refused_variable("LITELLM_LENS_SERVICE_TOKEN")


@pytest.mark.parametrize("key", ["enable_new_chat_ui", "artifacts_enabled"])
async def test_a_saved_ui_setting_cannot_turn_on_a_pinned_storage_feature(key, monkeypatch):
    """The config's false is read before the setting an administrator saved in the database."""
    from litellm.proxy import proxy_server
    from litellm.proxy.artifacts import service
    from litellm.proxy.config_resolvers import SettingsStore
    from litellm.proxy.ui_crud_endpoints import proxy_setting_endpoints as endpoints

    async def saved_cached():
        return {key: True}

    async def saved_primary(prisma_client):
        return {key: True}

    monkeypatch.setattr(endpoints, "get_ui_settings_cached", saved_cached)
    monkeypatch.setattr(endpoints, "ui_settings_from_primary", saved_primary)

    async def enabled(general: dict) -> bool:
        monkeypatch.setattr(proxy_server, "general_settings", general)
        if key == "enable_new_chat_ui":
            return await endpoints.new_chat_ui_enabled()
        resolved = await service.resolve_artifact_settings(object(), general)
        assert SettingsStore is not None
        return isinstance(resolved, service.ArtifactSettings)

    assert await enabled({}) is True  # what an administrator could do without the pin
    assert await enabled({key: False}) is False


def test_the_routes_of_the_pinned_storage_features_follow_the_setting():
    """Every Chat route depends on the setting, and every artifact handler that reads or stores content asks it."""
    import ast

    from litellm.proxy import proxy_server
    from litellm.proxy.artifacts import endpoints
    from litellm.proxy.chat_endpoints import CHAT_PREFIX, require_new_chat_ui

    chat = [route for route in proxy_server.app.routes if getattr(route, "path", "").startswith(CHAT_PREFIX)]
    assert len(chat) >= 4
    for route in chat:
        assert require_new_chat_ui in [dependency.call for dependency in route.dependant.dependencies], route.path

    handlers = [
        node
        for node in ast.parse(Path(endpoints.__file__).read_text(encoding="utf-8")).body
        if isinstance(node, ast.AsyncFunctionDef) and any("router." in ast.unparse(d) for d in node.decorator_list)
    ]
    ungated = {node.name for node in handlers if "_enabled(" not in ast.unparse(node)}
    paths = {
        node.name: ast.unparse(node.decorator_list[0]) for node in handlers if node.name in ungated
    }
    assert all("sharing_limit" in decorator for decorator in paths.values()), paths


def test_config_path_is_the_one_litellm_loads(tmp_path):
    import yaml

    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text(yaml.safe_dump({**GOOD, "guardrails": [{"litellm_params": {"guardrail": "tool_permission"}}]}))
    bad.write_text(yaml.safe_dump(_with("general_settings", "store_prompts_in_spend_logs", True)))
    env = {"LITELLM_LOG": "INFO"}
    for argv in (["-c", str(good)], [f"-c{good}"], [f"--config={good}"], ["proxy", "--config", str(good)]):
        assert privacy.check_config(argv, env) == [], argv
    # LiteLLM's parser keeps the last config option: the check reads that one.
    for argv in (
        ["--config", str(good), "-c", str(bad)],
        [f"--config={good}", f"--config={bad}"],
        ["-c", str(bad)],
        [f"-c{bad}"],
    ):
        assert any("store_prompts_in_spend_logs" in v for v in privacy.check_config(argv, env)), argv
    assert privacy.check_config(["-c", str(bad), "--config", str(good)], env) == []


@pytest.mark.parametrize(
    "argv,environ,needle",
    [
        (["sh", "-c", "litellm"], {}, "'sh'"),
        (["--admin-agent"], {}, "--admin-agent"),
        (["gateway", "--config", "x"], {}, "'gateway'"),
        (["--config", "x"], {"LITELLM_COMPONENT": "migrations"}, "'migrations'"),
    ],
)
def test_image_must_run_the_proxy(argv, environ, needle):
    violations = privacy.check_config(argv, environ)
    assert len(violations) == 1 and needle in violations[0], violations


def test_missing_or_unreadable_config_is_refused(tmp_path):
    assert "--config" in privacy.check_config(["--port", "4000"], {})[0]
    assert "cannot read" in privacy.check_config(["--config", str(tmp_path / "absent.yaml")], {})[0]
    (tmp_path / "list.yaml").write_text("- a\n")
    assert "not a mapping" in privacy.check_config([f"--config={tmp_path / 'list.yaml'}"], {})[0]


def test_entrypoint_check_names_the_setting_and_stops_the_start(tmp_path):
    import yaml

    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text(yaml.safe_dump(GOOD))
    bad.write_text(yaml.safe_dump(_with("general_settings", "store_prompts_in_spend_logs", True)))
    # Only the checked modules on the path, as in the image's site-packages.
    for name in ("kubetee_privacy.py", "kubetee_import_hooks.py"):
        (tmp_path / name).write_text((OVERLAY / name).read_text())
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(tmp_path), "LITELLM_LOG": "INFO"}
    for path, ok in ((good, True), (bad, False)):
        result = subprocess.run(
            [sys.executable, "-m", "kubetee_privacy", "--config", str(path), "--port", "4000"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert (result.returncode == 0) is ok, result.stderr
        if not ok:
            assert "general_settings.store_prompts_in_spend_logs must be false" in result.stderr
        else:
            assert f"kubetee.gateway.privacy-invariants v{privacy.PRIVACY_INVARIANTS_VERSION}" in result.stdout


# --- logging integrations on keys, teams and requests -------------------------

_LANGFUSE_ENTRY = {
    "callback_name": "langfuse",
    "callback_type": "success",
    "callback_vars": {"langfuse_public_key": "pk-lf-test", "langfuse_secret_key": "sk-lf-test"},
}


def _refusal(excinfo: pytest.ExceptionInfo) -> str:
    assert excinfo.value.status_code == 400
    error = excinfo.value.detail["error"]
    assert privacy.LOGGING_INTEGRATIONS_REFUSED in error
    return error


def _admin() -> UserAPIKeyAuth:
    from litellm.proxy._types import LitellmUserRoles

    return UserAPIKeyAuth(api_key="admin", user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.mark.parametrize(
    "metadata,field",
    [
        ({"logging": [_LANGFUSE_ENTRY]}, "metadata.logging"),
        ({"callback_settings": {"success_callback": ["langfuse"]}}, "metadata.callback_settings"),
        (json.dumps({"logging": [_LANGFUSE_ENTRY]}), "metadata.logging"),
    ],
)
def test_a_key_write_that_names_a_logging_integration_is_refused(metadata, field):
    """Every key write (generate, update, bulk update, regenerate, /user/new) runs this check on its metadata."""
    from fastapi import HTTPException

    from litellm.proxy.management_endpoints import key_management_endpoints

    with pytest.raises(HTTPException) as excinfo:
        key_management_endpoints.raise_on_logging_credential_change(metadata, None, _admin())
    assert _refusal(excinfo).startswith(field)


@pytest.mark.parametrize(
    "metadata",
    [None, {}, {"purpose": "x"}, {"logging": []}, {"logging": None}, {"callback_settings": {"success_callback": []}}],
)
def test_a_key_write_without_a_logging_integration_passes(metadata):
    from litellm.proxy.management_endpoints import key_management_endpoints

    key_management_endpoints.raise_on_logging_credential_change(metadata, None, _admin())


def test_a_key_update_that_leaves_stored_logging_untouched_passes():
    """An existing key that already carries a logging entry can still be updated without metadata."""
    from litellm.proxy._types import LiteLLM_VerificationToken
    from litellm.proxy.management_endpoints import key_management_endpoints

    stored = LiteLLM_VerificationToken(token="hashed", metadata={"logging": [_LANGFUSE_ENTRY]})
    key_management_endpoints.raise_on_logging_credential_change(None, stored, _admin())


def test_bulk_user_creation_refuses_a_key_with_a_logging_integration():
    from litellm.proxy.management_helpers import bulk_user_creation

    rejection = bulk_user_creation.credential_reference_rejection(
        {"logging": [_LANGFUSE_ENTRY]}, None, is_proxy_admin=True
    )
    assert rejection is not None and rejection.status_code == 400
    assert privacy.LOGGING_INTEGRATIONS_REFUSED in rejection.message


@pytest.mark.parametrize("module_name", ["key_management_endpoints", "team_endpoints"])
def test_the_top_level_logging_field_is_refused(module_name):
    """``logging`` sent as a request field (moved into metadata by LiteLLM) on key and team writes."""
    import importlib

    from fastapi import HTTPException

    from litellm.proxy._types import GenerateKeyRequest

    module = importlib.import_module(f"litellm.proxy.management_endpoints.{module_name}")
    request = GenerateKeyRequest()
    with pytest.raises(HTTPException) as excinfo:
        module.set_object_metadata_field(object_data=request, field_name="logging", value=[_LANGFUSE_ENTRY])
    assert _refusal(excinfo).startswith("logging")
    module.set_object_metadata_field(object_data=request, field_name="tags", value=[])
    assert request.metadata["tags"] == []


_TEAM_CALLBACK_SETTINGS = {"success_callback": ["langfuse"], "callback_vars": {"langfuse_public_key": "pk"}}


def _team_check(metadata: object, stored: object = None) -> None:
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints import team_endpoints

    team_endpoints.enforce_output_token_estimates_are_admin_only(
        data=UpdateTeamRequest(team_id="team-1", metadata=metadata),
        existing_metadata=stored,
        user_api_key_dict=_admin(),
        entity="team",
    )


@pytest.mark.parametrize(
    "metadata,field",
    [
        ({"logging": [_LANGFUSE_ENTRY]}, "metadata.logging"),
        ({"callback_settings": _TEAM_CALLBACK_SETTINGS}, "metadata.callback_settings"),
    ],
)
def test_a_team_write_that_names_a_logging_integration_is_refused(metadata, field):
    """/team/new, /team/update and PATCH /team/{id} run this check on the request's metadata."""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as excinfo:
        _team_check(metadata)
    assert _refusal(excinfo).startswith(field)
    _team_check({"cost_center": "1234", "logging": []})


@pytest.mark.parametrize(
    "stored",
    [
        {"purpose": "legacy", "logging": [_LANGFUSE_ENTRY]},
        {"purpose": "legacy", "callback_settings": _TEAM_CALLBACK_SETTINGS},
        {"callback_settings": {"success_callback": [], "failure_callback": [], "callback_vars": {"k": "v"}}},
    ],
)
def test_a_team_write_may_resend_or_clear_its_stored_logging_but_not_change_it(stored):
    """The admin UI resends stored metadata on every save; only an added or changed setting is refused."""
    from fastapi import HTTPException

    _team_check({**stored, "note": "renamed"}, stored)
    _team_check({"purpose": "legacy"}, stored)
    _team_check({**stored, "logging": [], "callback_settings": {}}, stored)
    changed = {**stored, "logging": [{**_LANGFUSE_ENTRY, "callback_vars": {"langfuse_host": "https://elsewhere"}}]}
    with pytest.raises(HTTPException) as excinfo:
        _team_check(changed, stored)
    assert _refusal(excinfo).startswith("metadata.logging")


def test_a_key_write_may_resend_its_stored_logging_but_not_change_it():
    from fastapi import HTTPException

    from litellm.proxy._types import LiteLLM_VerificationToken
    from litellm.proxy.management_endpoints import key_management_endpoints

    stored_metadata = {
        "purpose": "legacy",
        "logging": [_LANGFUSE_ENTRY],
        "callback_settings": {"success_callback": ["langfuse"]},
    }
    stored = LiteLLM_VerificationToken(token="hashed", metadata=stored_metadata)
    check = key_management_endpoints.raise_on_logging_credential_change
    check({**stored_metadata, "note": "renamed"}, stored, _admin())
    check({"purpose": "legacy"}, stored, _admin())
    for changed in (
        {**stored_metadata, "logging": [{**_LANGFUSE_ENTRY, "callback_type": "success_and_failure"}]},
        {**stored_metadata, "callback_settings": {"success_callback": ["langsmith"]}},
    ):
        with pytest.raises(HTTPException) as excinfo:
            check(changed, stored, _admin())
        _refusal(excinfo)
    with pytest.raises(HTTPException):
        check(stored_metadata, None, _admin())


class _Reached(Exception):
    """Raised by the step right after the team logging check: the write passed it."""


class _TeamTable:
    def __init__(self, row: object) -> None:
        self.row = row

    async def find_unique(self, *args: object, **kwargs: object) -> object:
        return self.row


def _team_endpoints_with_stored(monkeypatch, stored_metadata: dict):
    """Team endpoints over one stored team row; the step after the logging check raises _Reached."""
    import types

    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.management_endpoints import team_endpoints

    row = LiteLLM_TeamTable(team_id="team-1", metadata=stored_metadata)
    monkeypatch.setattr(proxy_server, "prisma_client", types.SimpleNamespace(db=_AnyTable(row)))

    def reached(*args: object, **kwargs: object) -> None:
        raise _Reached("kt-reached-after-logging-check")

    monkeypatch.setattr(team_endpoints, "enforce_batch_limits_are_admin_only", reached)
    return team_endpoints


class _AnyTable:
    def __init__(self, row: object) -> None:
        self.table = _TeamTable(row)
        self.table.find_first = self.table.find_unique

    def __getattr__(self, name: str) -> object:
        return self.table


def _http_request():
    from starlette.requests import Request

    return Request({"type": "http", "method": "PATCH", "path": "/team/team-1", "headers": [], "query_string": b""})


async def _endpoint_outcome(call) -> str:
    try:
        await call
    except Exception as error:  # noqa: BLE001  # LiteLLM wraps every failure in a ProxyException
        text = str(getattr(error, "message", error))
        if "kt-reached-after-logging-check" in text:
            return "passed"
        if privacy.LOGGING_INTEGRATIONS_REFUSED in text:
            return "refused: " + text
        raise
    return "completed without reaching the step after the logging check"


async def test_patch_team_merges_stored_logging_and_passes_unless_the_patch_changes_it(monkeypatch):
    """PATCH /team/{id} validates the stored metadata merged with the patch."""
    from litellm.proxy._types import PatchTeamRequest

    stored = {"purpose": "legacy", "logging": [_LANGFUSE_ENTRY]}
    endpoints = _team_endpoints_with_stored(monkeypatch, stored)

    async def patch(metadata: dict) -> str:
        return await _endpoint_outcome(
            endpoints.patch_team(
                team_id="team-1",
                data=PatchTeamRequest(metadata=metadata),
                http_request=_http_request(),
                user_api_key_dict=_admin(),
                litellm_changed_by=None,
            )
        )

    assert await patch({"note": "x"}) == "passed"
    assert await patch({"logging": None}) == "passed"
    changed = await patch({"logging": [{**_LANGFUSE_ENTRY, "callback_vars": {"langfuse_host": "https://elsewhere"}}]})
    assert changed.startswith("refused: ") and "metadata.logging" in changed


async def test_team_update_resending_stored_metadata_passes_and_a_new_integration_is_refused(monkeypatch):
    """/team/update with the stored metadata, as the admin UI sends it on every save."""
    from litellm.proxy._types import UpdateTeamRequest

    stored = {"purpose": "legacy", "callback_settings": _TEAM_CALLBACK_SETTINGS}
    endpoints = _team_endpoints_with_stored(monkeypatch, stored)

    async def update(metadata: dict) -> str:
        return await _endpoint_outcome(
            endpoints.update_team(
                data=UpdateTeamRequest(team_id="team-1", team_alias="renamed", metadata=metadata),
                http_request=_http_request(),
                user_api_key_dict=_admin(),
                litellm_changed_by=None,
            )
        )

    assert await update(dict(stored)) == "passed"
    added = await update({**stored, "logging": [_LANGFUSE_ENTRY]})
    assert added.startswith("refused: ") and "metadata.logging" in added


def test_the_project_endpoints_alias_is_patched_and_projects_drop_a_top_level_logging_field():
    """Project endpoints (enterprise) call the _set_object_metadata_field alias bound at import."""
    from fastapi import HTTPException

    from litellm.proxy._types import NewProjectRequest
    from litellm.proxy.management_endpoints import common_utils

    project_endpoints = pytest.importorskip("litellm_enterprise.proxy.management_endpoints.project_endpoints")
    assert project_endpoints._set_object_metadata_field is common_utils.set_object_metadata_field
    request = NewProjectRequest(project_alias="p", team_id="team-1")
    with pytest.raises(HTTPException) as excinfo:
        project_endpoints._set_object_metadata_field(request, "logging", [_LANGFUSE_ENTRY])
    _refusal(excinfo)
    dropped = NewProjectRequest.model_validate({"project_alias": "p", "team_id": "t", "logging": [_LANGFUSE_ENTRY]})
    assert not hasattr(dropped, "logging") and "logging" not in (dropped.metadata or {})


def test_key_and_team_logging_settings_never_become_otel_destinations(monkeypatch):
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    is_otel_v2_enabled.cache_clear()
    try:
        key = UserAPIKeyAuth(
            api_key="hashed",
            metadata={
                "logging": [
                    {
                        "callback_name": "arize",
                        "callback_type": "success_and_failure",
                        "callback_vars": {"arize_api_key": "k", "arize_space_key": "s"},
                    }
                ]
            },
        )
        assert pre_call_module.resolve_tenant_otel_destinations(key) == ()
    finally:
        is_otel_v2_enabled.cache_clear()


def test_the_user_agent_is_capped_in_the_field_and_the_request_tag():
    long_agent = "kt-long-ua/" + "A" * 5000
    payload = {
        "request_tags": ["team-tag", "User-Agent: kt-long-ua", "User-Agent: " + long_agent],
        "metadata": {"user_agent": long_agent, "tags": ["User-Agent: " + long_agent, "client-tag"]},
    }
    scrubbed = privacy.scrub_logging_payload(payload)
    cap = privacy.USER_AGENT_MAX_CHARS
    assert scrubbed["metadata"]["user_agent"] == long_agent[:cap]
    assert scrubbed["request_tags"] == ["team-tag", "User-Agent: kt-long-ua", "User-Agent: " + long_agent[:cap]]
    assert scrubbed["metadata"]["tags"] == ["User-Agent: " + long_agent[:cap], "client-tag"]
    assert privacy.scrub_logging_payload({"metadata": {"user_agent": "client/1.0"}})["metadata"]["user_agent"] == (
        "client/1.0"
    )


def test_the_team_callback_endpoint_is_refused():
    from fastapi import HTTPException

    from litellm.proxy._types import AddTeamCallback
    from litellm.proxy.management_endpoints import team_callback_endpoints

    data = AddTeamCallback(callback_name="langfuse", callback_vars={"langfuse_public_key": "pk"})
    with pytest.raises(HTTPException) as excinfo:
        team_callback_endpoints._validate_team_callback(data)
    _refusal(excinfo)


@pytest.mark.parametrize(
    "changed,expected",
    [
        ({"default_team_settings": [{"team_id": "t", "success_callback": ["langfuse"]}]}, "default_team_settings[0]"),
        ({"default_key_generate_params": {"metadata": {"logging": [_LANGFUSE_ENTRY]}}}, "default_key_generate_params"),
        ({"default_team_params": {"logging": [_LANGFUSE_ENTRY]}}, "default_team_params.logging"),
    ],
)
def test_settings_stored_in_the_database_cannot_name_a_logging_integration(changed, expected):
    """/config/update and the settings endpoints check litellm_settings writes here."""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as excinfo:
        proxy_server.ProxyConfig.reject_config_owned_writes(
            proxy_server.proxy_config, section_name="litellm_settings", changed_keys=changed
        )
    assert expected in _refusal(excinfo)


def test_only_the_three_measured_guardrail_types_can_be_used():
    """A type that calls another service gets no request from this gateway; each one more needs a look first."""
    assert privacy.ALLOWED_GUARDRAILS == {"tool_permission", "litellm_content_filter", "decision_model"}
    for name in ("generic_guardrail_api", "mcp_end_user_permission", "custom_code"):
        row = {"guardrail_name": "g", "litellm_params": {"guardrail": name, "mode": "pre_mcp_call"}}
        assert "is not allowed" in privacy.guardrail_violation(row)


@pytest.mark.parametrize("value", [True, "true", 1])
def test_new_keys_cannot_be_sent_to_a_secret_manager_by_a_database_setting(value):
    from fastapi import HTTPException

    def write(settings: dict) -> None:
        proxy_server.ProxyConfig.reject_config_owned_writes(
            proxy_server.proxy_config, section_name="general_settings", changed_keys=settings
        )

    with pytest.raises(HTTPException) as excinfo:
        write({"key_management_settings": {"store_virtual_keys": value}})
    assert (excinfo.value.status_code, excinfo.value.detail["error"]) == (400, privacy.STORED_KEYS_REFUSED)
    write({"key_management_settings": {"store_virtual_keys": False}})


def test_the_config_may_say_that_new_keys_are_not_stored():
    config = _with("general_settings", "key_management_settings", {"store_virtual_keys": False})
    assert privacy.config_violations(config) == []


def test_the_config_cannot_name_a_logging_integration_in_key_or_team_defaults():
    config = copy.deepcopy(GOOD)
    config["litellm_settings"]["default_key_generate_params"] = {"metadata": {"logging": [_LANGFUSE_ENTRY]}}
    config["litellm_settings"]["default_team_settings"] = [{"team_id": "t", "success_callback": ["langfuse"]}]
    violations = privacy.config_violations(config)
    assert any("default_key_generate_params.metadata.logging" in v for v in violations), violations
    assert any("default_team_settings[0].success_callback" in v for v in violations), violations


def test_request_logging_fields_are_removed_and_reported_once(proxy_warnings):
    """Body and client metadata fields that name or configure a logging integration; harmless fields stay."""

    def request() -> dict:
        return {
            "model": "gpt-4o",
            "langfuse_public_key": "pk",
            "langfuse_secret_key": "sk",
            "success_callback": ["langfuse"],
            "temperature": 0.2,
            "unknown_client_field": "kept",
            "metadata": {
                "langsmith_api_key": "ls",
                "callbacks": ["x"],
                "trace_name": "t",
                "turn_off_message_logging": True,
            },
        }

    data = request()
    pre_call_module._strip_client_callback_credentials(data)
    assert data == {
        "model": "gpt-4o",
        "temperature": 0.2,
        "unknown_client_field": "kept",
        "metadata": {"trace_name": "t", "turn_off_message_logging": True},
    }
    pre_call_module._strip_client_callback_credentials(request())
    messages = proxy_warnings.messages()
    assert sorted(messages) == sorted(
        f"kubetee_privacy: request field {field} is ignored: this gateway does not export request data to logging "
        "integrations"
        for field in (
            "langfuse_public_key",
            "langfuse_secret_key",
            "success_callback",
            "langsmith_api_key",
            "callbacks",
        )
    )
    assert all(record.levelno == logging.WARNING for record in proxy_warnings.records)
    assert "sk" not in " ".join(messages).split()


def test_every_dynamic_callback_parameter_is_classified():
    """A new upstream dynamic callback parameter must be put in REQUEST_LOGGING_FIELDS or REQUEST_FIELDS_KEPT."""
    from litellm.types.utils import StandardCallbackDynamicParams

    names = set(StandardCallbackDynamicParams.__annotations__)
    assert names - privacy.REQUEST_LOGGING_FIELDS - privacy.REQUEST_FIELDS_KEPT == set()
    assert not privacy.REQUEST_LOGGING_FIELDS & privacy.REQUEST_FIELDS_KEPT
    assert privacy.REQUEST_FIELDS_KEPT <= names


def test_a_key_or_team_that_already_names_a_logging_integration_still_serves_without_it(proxy_warnings):
    """Stored key or team logging settings are not loaded into the request; the call proceeds."""
    key = UserAPIKeyAuth(
        api_key="hashed",
        team_id="team-1",
        metadata={"logging": [_LANGFUSE_ENTRY], "litellm_disabled_callbacks": ["prometheus"]},
    )
    team = UserAPIKeyAuth(
        api_key="hashed",
        team_id="team-1",
        team_metadata={
            "callback_settings": {"success_callback": ["langsmith"], "callback_vars": {"langsmith_api_key": "x"}}
        },
    )
    for user_api_key_dict in (key, key, team):
        fields = pre_call_module.key_and_team_logging_fields(
            user_api_key_dict=user_api_key_dict, proxy_config=proxy_server.proxy_config
        )
        assert "success_callback" not in fields and "failure_callback" not in fields
        assert not {"langfuse_public_key", "langfuse_secret_key", "langsmith_api_key"} & fields.keys()
    assert dict(
        pre_call_module.key_and_team_logging_fields(user_api_key_dict=key, proxy_config=proxy_server.proxy_config)
    ) == {"litellm_disabled_callbacks": ["prometheus"]}
    assert sorted(proxy_warnings.messages()) == [
        f"kubetee_privacy: logging integration named {name!r}, set on a key or team, is not loaded: this gateway "
        "does not export request data to logging integrations"
        for name in ("langfuse", "langsmith")
    ]


def test_the_user_agent_is_kept_and_the_requester_ip_dropped_in_the_exporter_copy():
    payload = {
        "requester_ip_address": "203.0.113.7",
        "metadata": {"user_agent": "client/1.0", "requester_ip_address": "203.0.113.7", "headers": {"x": "y"}},
    }
    scrubbed = privacy.scrub_logging_payload(payload)
    assert scrubbed["requester_ip_address"] is None
    assert scrubbed["metadata"]["user_agent"] == "client/1.0"
    assert scrubbed["metadata"]["requester_ip_address"] is None
    assert "headers" not in scrubbed["metadata"]


_SECOND_ENTRY = {"callback_name": "langsmith", "callback_type": "success", "callback_vars": {"langsmith_project": "p"}}


def test_stored_logging_entries_may_be_reordered_or_removed_but_not_edited():
    from fastapi import HTTPException

    stored = {"purpose": "legacy", "logging": [_LANGFUSE_ENTRY, _SECOND_ENTRY]}
    _team_check({**stored, "logging": [_SECOND_ENTRY, _LANGFUSE_ENTRY]}, stored)
    _team_check({**stored, "logging": [_LANGFUSE_ENTRY]}, stored)
    _team_check({**stored, "logging": [_SECOND_ENTRY]}, stored)
    fewer_vars = {**_LANGFUSE_ENTRY, "callback_vars": {"langfuse_public_key": "pk-lf-test"}}
    for edited in ([fewer_vars], [_SECOND_ENTRY, _SECOND_ENTRY | {"callback_type": "failure"}]):
        with pytest.raises(HTTPException) as excinfo:
            _team_check({**stored, "logging": edited}, stored)
        assert _refusal(excinfo).startswith("metadata.logging")


def test_callback_settings_lists_may_lose_items_and_other_values_must_stay():
    from fastapi import HTTPException

    stored = {"callback_settings": {"success_callback": ["langfuse", "langsmith"], "callback_vars": {"k": "v"}}}
    _team_check({"callback_settings": {"success_callback": ["langsmith"], "callback_vars": {"k": "v"}}}, stored)
    _team_check({"callback_settings": {"success_callback": [], "callback_vars": {}}}, stored)
    _team_check(
        {"callback_settings": {"success_callback": ["langfuse"]}},
        {"callback_settings": {"success_callback": ["langfuse"], "callback_vars": {}}},
    )
    for changed in (
        {"success_callback": ["langfuse", "datadog"], "callback_vars": {"k": "v"}},
        {"success_callback": ["langfuse"], "callback_vars": {"k": "elsewhere"}},
        {"success_callback": ["langfuse"], "failure_callback": ["langfuse"], "callback_vars": {"k": "v"}},
        {"success_callback": ["langfuse"], "callback_vars": {}},
        {"success_callback": ["langfuse"]},
        {"success_callback": ["langfuse"], "callback_vars": None},
    ):
        with pytest.raises(HTTPException):
            _team_check({"callback_settings": changed}, stored)


@pytest.mark.parametrize("stored_value,requested_value", [(1, True), (True, 1), (1, 1.0), ("1", 1)])
def test_stored_values_are_compared_in_json_form(stored_value, requested_value):
    """Python treats True == 1 == 1.0; the stored JSON does not, so a resend must match it exactly."""
    from fastapi import HTTPException

    entry = {**_LANGFUSE_ENTRY, "callback_vars": {"langfuse_flush_interval": stored_value}}
    stored = {"logging": [entry]}
    _team_check(stored, stored)
    with pytest.raises(HTTPException):
        _team_check({"logging": [{**entry, "callback_vars": {"langfuse_flush_interval": requested_value}}]}, stored)


@pytest.mark.parametrize(
    "metadata,field",
    [
        ({"logging": [_LANGFUSE_ENTRY]}, "metadata.logging"),
        ({"callback_settings": {"success_callback": ["langfuse"]}}, "metadata.callback_settings"),
    ],
)
def test_user_metadata_that_names_a_logging_integration_is_refused(metadata, field):
    """/user/update (and /key/update) validate metadata in prepare_metadata_fields, with the stored metadata."""
    from fastapi import HTTPException

    from litellm.proxy._types import UpdateUserRequest
    from litellm.proxy.management_endpoints import internal_user_endpoints

    request = UpdateUserRequest(user_id="user-1", metadata=metadata)
    with pytest.raises(HTTPException) as excinfo:
        internal_user_endpoints.prepare_metadata_fields(request, {"metadata": metadata}, {"purpose": "x"})
    assert _refusal(excinfo).startswith(field)
    internal_user_endpoints.prepare_metadata_fields(request, {"metadata": metadata}, dict(metadata))
    internal_user_endpoints.prepare_metadata_fields(request, {"metadata": {"purpose": "y"}}, {"purpose": "x"})


async def test_user_update_endpoint_refuses_a_logging_integration(monkeypatch):
    import types

    from litellm.proxy._types import LiteLLM_UserTable, UpdateUserRequest
    from litellm.proxy.management_endpoints import internal_user_endpoints

    row = LiteLLM_UserTable(user_id="user-1", metadata={"purpose": "legacy"})
    monkeypatch.setattr(proxy_server, "prisma_client", types.SimpleNamespace(db=_AnyTable(row)))

    def reached(*args: object, **kwargs: object) -> None:
        raise _Reached("kt-reached-after-logging-check")

    monkeypatch.setattr(internal_user_endpoints, "validate_finite_spend", reached)

    async def update(metadata: dict) -> str:
        return await _endpoint_outcome(
            internal_user_endpoints._update_single_user_helper(
                user_request=UpdateUserRequest(user_id="user-1", metadata=metadata), user_api_key_dict=_admin()
            )
        )

    refused = await update({"logging": [_LANGFUSE_ENTRY]})
    assert refused.startswith("refused: ") and "metadata.logging" in refused
    assert await update({"purpose": "renamed"}) == "passed"


async def test_new_team_endpoint_refuses_a_logging_integration(monkeypatch):
    from litellm.proxy._types import NewTeamRequest

    endpoints = _team_endpoints_with_stored(monkeypatch, {})

    async def create(metadata: dict) -> str:
        return await _endpoint_outcome(
            endpoints.new_team(
                data=NewTeamRequest(team_alias="t", metadata=metadata),
                http_request=_http_request(),
                user_api_key_dict=_admin(),
            )
        )

    refused = await create({"logging": [_LANGFUSE_ENTRY]})
    assert refused.startswith("refused: ") and "metadata.logging" in refused
    assert await create({"purpose": "x"}) == "passed"


def test_a_renamed_team_hook_parameter_or_entity_stops_the_install():
    from typing import Literal

    def renamed(request: object, existing_metadata: object, user_api_key_dict: object, entity: Literal["key", "team"]):
        return None

    def no_team(data: object, existing_metadata: object, user_api_key_dict: object, entity: Literal["key"]):
        return None

    assert privacy.team_hook_problems(renamed) == ["parameter 'data' is missing"]
    assert privacy.team_hook_problems(no_team) and "team" in privacy.team_hook_problems(no_team)[0]
    with pytest.raises(RuntimeError, match="team logging refusal"):
        privacy.install_team_logging_refusal(
            type("Module", (), {"enforce_output_token_estimates_are_admin_only": renamed})
        )


def test_the_pinned_team_hook_and_team_endpoints_pass_the_install_checks():
    import inspect

    from litellm.proxy.auth import auth_utils
    from litellm.proxy.management_endpoints import team_endpoints

    assert privacy.team_hook_problems(inspect.unwrap(auth_utils.enforce_output_token_estimates_are_admin_only)) == []
    assert privacy.team_write_problems(team_endpoints) == []


# --- background jobs of a pass-through (LiteLLM 1.115.0) ---------------------


def test_the_row_kept_for_a_background_job_holds_no_caller_text():
    import httpx
    from litellm.proxy.pass_through_endpoints.background_response_creator import background_response_creator

    now = datetime.datetime.now(timezone.utc)
    call = LiteLLMLoggingObj(
        model="gpt-x", messages=[], stream=False, call_type="pass_through_endpoint", start_time=now,
        litellm_call_id="call-1", function_id="f",
    )
    call.model_call_details["litellm_params"] = {
        "metadata": {
            "requester_metadata": {"note": "SECRET-TEXT"},
            "requester_ip_address": "203.0.113.9",
            "user_agent": "a" * 5000,
            "user_api_key_team_id": "team-1",
        }
    }
    creator = background_response_creator(
        call, "resp_1", httpx.URL("https://api.example.com/v1/responses"), "gpt-x", "openai", now
    )
    kept = creator.model_dump_json()
    assert "SECRET-TEXT" not in kept and "203.0.113.9" not in kept
    assert len(creator.context.metadata["user_agent"]) == privacy.USER_AGENT_MAX_CHARS
    assert creator.context.metadata["user_api_key_team_id"] == "team-1"


def test_no_header_or_key_setting_can_switch_an_overlay_logger_off(monkeypatch):
    """1.115.0 honours a key's ``litellm_disabled_callbacks`` again: only LiteLLM's own named loggers can match."""
    import kubetee_attestation
    import kubetee_route_guard
    from litellm_enterprise.enterprise_callbacks.callback_controls import EnterpriseCallbackControls

    monkeypatch.setattr(proxy_server, "premium_user", True)
    for logger in (kubetee_attestation.kubetee_attestation_logger, kubetee_route_guard.kubetee_route_guard_logger):
        names = [
            type(logger).__name__.lower(), type(logger).__module__, "customlogger", "custom_logger",
            f"{type(logger).__module__}.{type(logger).__name__}".lower(),
            f"{type(logger).__module__}.{type(logger).__module__}_logger",
        ]
        assert not EnterpriseCallbackControls.is_callback_disabled_dynamically(
            logger,
            {"proxy_server_request": {"headers": {"x-litellm-disable-callbacks": ",".join(names)}}},
            {"litellm_disabled_callbacks": names},
        )
