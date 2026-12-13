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
    """Both spend-log row builders: the Rust ledger (default) and the legacy Python one."""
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
        "request-debug",
        "stdout-floor",
        "guardrail-types",
        "startup-config",
    ]
    assert all(invariant.statement.endswith(".") for invariant in privacy.INVARIANTS)


# --- wiring ------------------------------------------------------------------


def test_installed_before_litellm_imports_binds_every_importer():
    """The image's order: hooks first, then the proxy; every name-importer holds the patched function."""
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); import kubetee_privacy as p; p.install_on_import(); "
        "from litellm.proxy import proxy_server; p.assert_installed(); "
        "import litellm.cost_calculator as c, litellm.integrations.datadog.datadog_llm_obs as d; "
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

    assert_absent([prompt, answer, "203.0.113.7", "privacy-agent/1.0"], row)
    assert row["messages"] == "{}" and row["response"] == "{}" and row["proxy_server_request"] == "{}"
    assert row["requester_ip_address"] in (None, "")
    assert row["spend"] == 0.25
    assert row["total_tokens"] == 18 and row["prompt_tokens"] == 11 and row["completion_tokens"] == 7
    metadata = json.loads(row["metadata"])
    assert metadata["user_api_key_alias"] == "privacy-test"
    assert metadata["spend_logs_metadata"] == {"purpose": "privacy"}


def test_prompt_storage_gate_ignores_config_env_and_tenant(prompts_requested_everywhere):
    assert spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs() is False
    assert spend_tracking_utils.should_store_prompts_and_responses_in_spend_logs({"store_prompts": True}) is False
    assert spend_tracking_utils.should_store_prompts_for_call({"litellm_params": {}}) is False
    from litellm.proxy.hooks import proxy_track_cost_callback

    assert proxy_track_cost_callback.should_store_prompts_for_call({"litellm_params": {}}) is False


def test_mcp_tool_call_keeps_names_and_cost_but_not_arguments(prompts_requested_everywhere, row_builder):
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

    assert_absent([url, session, result], row)
    stored = json.loads(row["metadata"])["mcp_tool_call_metadata"]
    assert stored["name"] == "firecrawl_scrape" and stored["mcp_server_name"] == "firecrawl"
    assert stored["mcp_server_cost_info"] == {"default_cost_per_query": 0.01}
    assert "arguments" not in stored and "mcp_session_id" not in stored and "result" not in stored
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

    assert_absent([url, session, "203.0.113.7"], built, row)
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

GOOD = {
    "general_settings": {"store_prompts_in_spend_logs": False},
    "litellm_settings": {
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


# The privacy pins staging carries in its measured config (fleet-kubetee#231).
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


def _pinned() -> dict:
    config = copy.deepcopy(GOOD)
    for section, values in STAGING_PINS.items():
        config[section].update(copy.deepcopy(values))
    return config


def test_staging_privacy_pins_are_accepted_and_unsafe_values_refused():
    assert privacy.config_violations(_pinned()) == []
    for section, key, value in (
        ("litellm_settings", "cache", True),
        ("litellm_settings", "success_callback", ["langfuse"]),
        ("litellm_settings", "failure_callback", ["s3"]),
        ("litellm_settings", "set_verbose", True),
    ):
        config = _pinned()
        config[section][key] = value
        violations = privacy.config_violations(config)
        assert any(key in violation for violation in violations), (key, violations)


def _with(section: str, key: str, value):
    config = copy.deepcopy(GOOD)
    if value is ...:
        config[section].pop(key, None)
    else:
        config[section][key] = value
    return config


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
        (_with("general_settings", "alerting", ["slack"]), "alerting"),
        (_with("litellm_settings", "success_callback", ["langfuse"]), "success_callback"),
        (_with("litellm_settings", "failure_callback", ["s3"]), "failure_callback"),
        (_with("litellm_settings", "callbacks", ["prometheus", "otel"]), "callbacks"),
        (_with("litellm_settings", "callbacks", ["evil_module.handler"]), "callbacks"),
        (_with("litellm_settings", "cache", True), "cache"),
        (_with("litellm_settings", "set_verbose", True), "set_verbose"),
        (_with("litellm_settings", "enable_end_user_cost_tracking_prometheus_only", True), "end_user"),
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
        ({"CONFIG_FILE_PATH": "/elsewhere.yaml"}, [], "CONFIG_FILE_PATH"),
        ({"WORKER_CONFIG": "/elsewhere.yaml"}, [], "WORKER_CONFIG"),
        ({"LITELLM_CONFIG_BUCKET_NAME": "bucket"}, [], "LITELLM_CONFIG_BUCKET_NAME"),
    ],
)
def test_environment_breaking_an_invariant_is_refused(environ, argv, needle):
    violations = privacy.environment_violations(environ, argv)
    assert violations and needle in violations[0]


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
            assert "kubetee.gateway.privacy-invariants v1" in result.stdout
