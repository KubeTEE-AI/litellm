# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Client-facing errors lose backend internals and keep the reason (kubetee_error_text).

The fixture holds real error bodies the staging gateway returned on 2026-12-13,
with internal row names and fallback-group lists replaced by placeholders.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_error_text as et  # noqa: E402

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "kubetee" / "error_text_2026-12-13.json").read_text())
CASES = {case["case"]: case for case in FIXTURE}

# Internal patterns seen in the collected errors; none may reach a client.
FORBIDDEN = (
    "litellm.",
    "OpenAIException",
    "BadRequestError",
    'File "',
    ", line 19",
    "sgl-workspace",
    "http_server.py",
    "/project/cpp",
    ".cc:",
    "[17:",
    "LiteLLM:",
    "model group '",
    "allback",
    "redpill",
    "example-fallback-row",
    "example/group-a",
    "{'type'",
    "'loc'",
    "'ctx'",
    "ChatCompletionMessage",
    "function-after",
    "metaschema",
    "Failed validating",
    "Error code:",
    "'detail'",
    '"detail"',
    "custom_llm_provider",
    "example_provider",
    "backend-x",
    "Provider failed for model",
    "POST /v1",
    "REDACTED",
    "Invalid request: Invalid request",
)

# What the client still needs, per collected case: (substrings, param or None).
ROLE = (
    ("messages[0].role", "'role' must be one of 'system'", "Input should be 'user'", "(got 'wizard')"),
    "messages[0].role",
)
MAX_COMPLETION = (("max_completion_tokens is too large: 99999999. This model supports at most 1048576",), None)
EXPECTED = {
    "invalid_role": ROLE,
    "stream_invalid_role": ROLE,
    "invalid_role[qwen/qwen4-35b-a3b-tee]": ROLE,
    "invalid_role[google/gemma-4-31b-turbo-tee]": ROLE,
    "invalid_response_format": (('Failed to compile json grammar: Unsupported type "notatype"',), None),
    "invalid_tool_schema": (
        ("Tool 0 function has invalid 'parameters' schema: 12 is not valid", "(at schema['properties']['a']['type'])"),
        None,
    ),
    "max_tokens_too_large": MAX_COMPLETION,
    "stream_max_tokens": MAX_COMPLETION,
    "responses_max_tokens": MAX_COMPLETION,
    "unknown_model": (("Invalid model name passed in model=nope/not-a-model-tee", "/v1/models"), None),
    "wrong_content_type": (("Invalid JSON payload", "line 1 column 1"), None),
    "bad_json": (("Invalid JSON payload", "line 1 column 2"), None),
    "image_bad_n": (("n: Input should be less than or equal to 10 (got '500')",), "n"),
    "max_tokens[z-ai/glm-5.3-flash-tee]": (("max_tokens=99999999 cannot be greater than max_model_len=1048576",), None),
    "max_tokens[qwen/qwen4-35b-a3b-tee]": (
        ("maximum context length of 1048576 tokens", "99999999 tokens for the completion"),
        None,
    ),
    "max_tokens[google/gemma-4-31b-turbo-tee]": (("maximum context length of 262144 tokens",), None),
    "invalid_role[decisionmodels/reax-1.4-tee]": ((et.CONFIG_ERROR_MESSAGE,), None),
    "max_tokens[decisionmodels/reax-1.4-tee]": ((et.CONFIG_ERROR_MESSAGE,), None),
    "invalid_role[amazon/ergo-1.0-tee]": (("Ergo chat does not support role 'wizard'",), None),
    "max_tokens[amazon/ergo-1.0-tee]": (("max_tokens=99999999 cannot be greater than max_model_len=1048576",), None),
    "embeddings_bad_input": (("The request was rejected as invalid",), None),
    "messages_invalid_role": (("Messages cannot be empty.",), None),
}


def test_every_collected_case_has_an_expectation():
    assert set(CASES) == set(EXPECTED)


def _error(body: dict) -> dict:
    return body["error"]


# --- the cleaned message ------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_internals_are_gone_and_the_reason_stays(name):
    case = CASES[name]
    original = _error(json.loads(case["body"]))["message"]
    cleaned, param = et.clean_message(original, backend_model=case["backend_model"])
    for pattern in FORBIDDEN:
        assert pattern not in cleaned, (name, pattern, cleaned)
    needed, expected_param = EXPECTED[name]
    for text in needed:
        assert text in cleaned, (name, text, cleaned)
    assert param == expected_param
    # Each reason once: the fallback narration repeated the whole error.
    for text in needed:
        assert cleaned.count(text) == 1, (name, cleaned)


def test_echoed_client_value_is_kept_short():
    long_value = "x" * 500
    message = (
        "1 validation error:\n  {'type': 'string_type', 'loc': ('body', 'messages', 0, 'content'), "
        f"'msg': 'Input should be a valid string', 'input': '{long_value}'}}"
    )
    cleaned, param = et.clean_message(message)
    assert param == "messages[0].content"
    assert "Input should be a valid string" in cleaned
    echoed = cleaned.split("(got ", 1)[1]
    assert len(echoed) <= et.ECHO_MAX + 1 and echoed.endswith("…)")


@pytest.mark.parametrize(
    ("message", "absent", "present"),
    [
        (
            "litellm.Timeout: APITimeoutError - Request timed out. api_base=https://kimi.cluster-a.inference.kubetee.ai:443/v1 "
            "LiteLLM Retried: 2 times, LiteLLM Max Retries: 2",
            ("inference.kubetee.ai", "Retried", "APITimeoutError"),
            ("Request timed out.",),
        ),
        (
            "litellm.APIConnectionError: OpenAIException - Cannot connect to host 10.42.3.17:30000 ssl:default",
            ("10.42.3.17", "30000"),
            ("Cannot connect to host the model backend",),
        ),
        (
            "litellm.InternalServerError: OpenAIException - upstream https://tee.redpill.ai/v1/chat/completions returned 502",
            ("redpill",),
            ("returned 502",),
        ),
        (
            "No deployments available for selected model, Try again in 5 seconds. Passed model=moonshotai/kimi-k3.1-pro-tee. "
            "pre-call-checks=False, cooldown_list=['3d6d3700-786d-4e7a-a3bc-7450d4c09209']",
            ("cooldown_list", "3d6d3700", "pre-call-checks"),
            ("No deployments available for selected model, Try again in 5 seconds.",),
        ),
        (
            "litellm.BadRequestError: OpenAIException - Traceback (most recent call last):\n"
            '  File "/usr/lib/python3/site-packages/vllm/entrypoints/openai/serving_chat.py", line 212, in create\n'
            "    raise ValueError(msg)\nValueError: temperature must be in [0, 2]",
            ("Traceback", "serving_chat.py", "/usr/lib", "raise ValueError"),
            ("temperature must be in [0, 2]",),
        ),
        (
            "litellm.AuthenticationError: Authentication Error, Invalid proxy server token passed. Received API Key = sk-...abcd",
            ("litellm.",),
            ("Authentication Error, Invalid proxy server token passed.",),
        ),
    ],
)
def test_other_internal_patterns(message, absent, present):
    cleaned, _ = et.clean_message(message)
    for text in absent:
        assert text not in cleaned, (text, cleaned)
    for text in present:
        assert text in cleaned, (text, cleaned)


def test_backend_model_string_becomes_the_model_group():
    cleaned, _ = et.clean_message(
        "OpenAIException - The model `moonshotai/Kimi-K3.1-Pro` does not support tools",
        backend_model="openai/moonshotai/Kimi-K3.1-Pro",
        model_group="moonshotai/kimi-k3.1-pro-tee",
    )
    assert cleaned == "The model `moonshotai/kimi-k3.1-pro-tee` does not support tools"


def test_model_group_name_is_not_rewritten_when_it_extends_the_backend_name():
    cleaned, _ = et.clean_message(
        "Invalid model name passed in model=moonshotai/kimi-k3.1-pro-tee",
        backend_model="openai/moonshotai/kimi-k3.1-pro",
    )
    assert "model=moonshotai/kimi-k3.1-pro-tee" in cleaned


def test_budget_and_rate_limit_text_used_by_client_skills_is_kept():
    for message in (
        "Budget has been exceeded! Current cost: 10.5, Max budget: 10.0",
        "litellm.RateLimitError: Rate limit reached for requests. Limit: 60 RPM",
    ):
        cleaned, _ = et.clean_message(message)
        assert ("Budget has been exceeded" in cleaned) or ("Rate limit reached" in cleaned)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_operator_log_line_carries_no_error_text(name, caplog):
    """kubetee_privacy: stdout gets no request content, and error text can quote the request."""
    import hashlib
    import logging

    case = CASES[name]
    original = _error(json.loads(case["body"]))["message"]
    ctx = et._Context("/v1/chat/completions", case["status"], "call-77", case["backend_model"], None, "row-1")
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        et.clean_payload(json.loads(case["body"]), ctx)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("kubetee_error_text ")]
    cleaned, _ = et.clean_message(original, backend_model=case["backend_model"])
    if cleaned == original:
        assert lines == []  # already clean: nothing rewritten, nothing logged
        return
    assert len(lines) == 1, lines
    line = lines[0]
    assert caplog.records[-1].levelno >= logging.INFO
    assert "request_id=call-77" in line and f"status={case['status']}" in line and "model_id=row-1" in line
    assert hashlib.sha256(original.encode()).hexdigest()[:16] in line
    # Nothing a client sent, and no error sentence, reaches the log line.
    for echoed in ("wizard", "notatype", "99999999", "nope/not-a-model-tee", "'parameters'", "'500'"):
        assert echoed not in line, (name, echoed, line)
    assert cleaned not in line


def test_log_line_names_the_removed_classes():
    original = _error(json.loads(CASES["invalid_role"]["body"]))["message"]
    assert et.removed_categories(original) == ["exception_chain", "router_narration", "traceback", "validation_dicts"]


# --- the ASGI middleware ---------------------------------------------------------

LEAKY_HEADERS = {
    "x-litellm-call-id": "call-123",
    "x-litellm-model-id": "row-uuid",
    "x-litellm-model-name": "openai/moonshotai/kimi-k3.1-pro",
    "x-litellm-model-api-base": "https://backend.cluster-a.inference.kubetee.ai:443/v1",
    "x-kubetee-proof": "kept",
}


def _app(routes: list[Route]) -> Starlette:
    return Starlette(routes=routes, middleware=[Middleware(et.ErrorTextMiddleware)])


def _fixture_route(path: str, name: str, headers: dict[str, str] | None = None) -> Route:
    case = CASES[name]

    async def endpoint(request: Request):
        return JSONResponse(json.loads(case["body"]), status_code=case["status"], headers=headers or {})

    return Route(path, endpoint, methods=["POST"])


async def _post(app, path: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
        return await client.post(path, **kwargs)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_status_type_and_code_are_unchanged(name):
    case = CASES[name]
    path = "/v1/messages" if name == "messages_invalid_role" else "/v1/chat/completions"
    app = _app([_fixture_route(path, name, LEAKY_HEADERS)])
    response = asyncio.run(_post(app, path, json={}))
    original = json.loads(case["body"])
    body = response.json()
    assert response.status_code == case["status"]
    assert _error(body).get("type") == _error(original).get("type")
    original_code = _error(original).get("code")
    token = et.provider_code(_error(original).get("message", ""), case["status"])
    if token and et._status_echo(original_code, case["status"]):
        assert _error(body).get("code") == token  # the provider's code replaces the HTTP status echo
    else:
        assert _error(body).get("code") == original_code
    if "type" in original:
        assert body["type"] == original["type"]  # Anthropic shape stays Anthropic
    assert "provider_specific_fields" not in _error(body)
    assert _error(body)["request_id"] == response.headers["x-litellm-call-id"] == "call-123"
    assert int(response.headers["content-length"]) == len(response.content)
    for pattern in FORBIDDEN:
        assert pattern not in _error(body)["message"], (name, pattern)


def test_headers_dropped_on_success_and_failure_affinity_and_proof_headers_kept():
    async def ok(request: Request):
        return JSONResponse({"ok": True}, headers=LEAKY_HEADERS)

    app = _app(
        [
            Route("/v1/chat/completions", ok, methods=["POST"]),
            _fixture_route("/v1/embeddings", "embeddings_bad_input", LEAKY_HEADERS),
        ]
    )
    for path in ("/v1/chat/completions", "/v1/embeddings"):
        response = asyncio.run(_post(app, path, json={}))
        assert "x-litellm-model-api-base" not in response.headers
        assert "x-litellm-model-name" not in response.headers
        assert response.headers["x-litellm-model-id"] == "row-uuid"
        assert response.headers["x-kubetee-proof"] == "kept"


def test_a_request_id_is_added_when_litellm_set_none():
    app = _app([_fixture_route("/chat/completions", "bad_json")])
    response = asyncio.run(_post(app, "/chat/completions", json={}))
    request_id = response.headers["x-litellm-call-id"]
    assert len(request_id) == 36 and response.json()["error"]["request_id"] == request_id


def test_admin_routes_keep_their_full_error_text():
    message = "litellm.BadRequestError: RedPill rows need api_base https://tee.redpill.ai/v1"

    async def refuse(request: Request):
        return JSONResponse({"error": {"message": message, "type": "bad_request", "param": None, "code": "400"}}, 400)

    app = _app([Route("/model/{id}/update", refuse, methods=["POST"])])
    response = asyncio.run(_post(app, "/model/abc/update", json={}))
    assert response.json()["error"]["message"] == message


def test_success_bodies_are_not_touched():
    payload = {"choices": [{"message": {"content": 'An "error" at /usr/lib/x.py, line 3 in litellm.BadRequestError'}}]}

    async def ok(request: Request):
        return JSONResponse(payload)

    app = _app([Route("/v1/chat/completions", ok, methods=["POST"])])
    assert asyncio.run(_post(app, "/v1/chat/completions", json={})).json() == payload


# --- streaming ---------------------------------------------------------------------

NORMAL_FRAMES = [
    b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"say \\"error\\" twice"}}]}\n\n',
    b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":" ok"}}]}\n\n',
]


def _stream_error_frame() -> bytes:
    error = _error(json.loads(CASES["invalid_role"]["body"]))
    return b"data: " + json.dumps({"error": error}).encode() + b"\n\n"


async def _run_raw(app, path: str) -> tuple[dict, list[dict]]:
    sent: list[dict] = []
    request = {"type": "http.request", "body": b"{}", "more_body": False}
    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return request
        await asyncio.sleep(3600)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "server": ("gateway", 80),
        "client": ("client", 1),
        "root_path": "",
    }
    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    bodies = [m for m in sent if m["type"] == "http.response.body"]
    return start, bodies


def test_mid_stream_error_frame_is_cleaned_and_other_frames_pass_unchanged():
    frames = [*NORMAL_FRAMES, _stream_error_frame(), b"data: [DONE]\n\n"]

    async def stream(request: Request):
        async def gen():
            for frame in frames:
                yield frame

        return StreamingResponse(gen(), media_type="text/event-stream", headers=LEAKY_HEADERS)

    app = _app([Route("/v1/chat/completions", stream, methods=["POST"])])
    start, bodies = asyncio.run(_run_raw(app, "/v1/chat/completions"))
    names = {k.lower() for k, _ in start["headers"]}
    assert b"x-litellm-model-api-base" not in names and b"x-litellm-model-name" not in names
    chunks = [m["body"] for m in bodies if m["body"]]
    assert chunks[:2] == NORMAL_FRAMES
    assert chunks[-1] == b"data: [DONE]\n\n"
    error = json.loads(chunks[2].removeprefix(b"data: ").strip())["error"]
    assert error["param"] == "messages[0].role" and error["request_id"] == "call-123"
    assert "(got 'wizard')" in error["message"]
    for pattern in FORBIDDEN:
        assert pattern not in error["message"], pattern


def test_stream_is_not_buffered():
    """Each frame leaves the middleware before the next one is produced."""
    release = asyncio.Event
    seen: list[bytes] = []

    async def scenario():
        gate = release()

        async def stream(request: Request):
            async def gen():
                yield NORMAL_FRAMES[0]
                await asyncio.wait_for(gate.wait(), timeout=5)
                yield NORMAL_FRAMES[1]

            return StreamingResponse(gen(), media_type="text/event-stream")

        app = _app([Route("/v1/chat/completions", stream, methods=["POST"])])

        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": b"{}", "more_body": False}
            await asyncio.sleep(3600)

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                seen.append(message["body"])
                gate.set()  # only a frame that already left lets the producer continue

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [],
            "server": ("gateway", 80),
            "client": ("client", 1),
            "root_path": "",
        }
        await app(scope, receive, send)

    asyncio.run(scenario())
    assert seen == NORMAL_FRAMES


def test_an_error_frame_split_across_chunks_is_still_cleaned():
    frame = _stream_error_frame()
    cut = frame.index(b'"error"') + 3

    async def stream(request: Request):
        async def gen():
            yield frame[:cut]
            yield frame[cut:]

        return StreamingResponse(gen(), media_type="text/event-stream")

    app = _app([Route("/v1/chat/completions", stream, methods=["POST"])])
    _, bodies = asyncio.run(_run_raw(app, "/v1/chat/completions"))
    joined = b"".join(m["body"] for m in bodies)
    error = json.loads(joined.removeprefix(b"data: ").strip())["error"]
    assert "sgl-workspace" not in error["message"] and "(got 'wizard')" in error["message"]


def test_responses_api_failed_event_is_cleaned():
    original = _error(json.loads(CASES["max_tokens_too_large"]["body"]))["message"]
    event = {
        "type": "response.failed",
        "response": {"id": "r1", "status": "failed", "error": {"code": "400", "message": original}},
    }
    ctx = et._Context("/v1/responses", 200, "call-9", None, None)
    block = b"event: response.failed\ndata: " + json.dumps(event).encode() + b"\n\n"
    out = et.clean_sse_lines(block, ctx)
    data = json.loads(out.split(b"data: ", 1)[1].strip())
    assert data["response"]["error"]["message"].startswith("max_completion_tokens is too large")
    assert "allback" not in data["response"]["error"]["message"]


# --- installation ------------------------------------------------------------------


def test_install_is_outermost_idempotent_and_refused_after_start():
    from fastapi import FastAPI

    app = FastAPI()
    et.install(app)
    et.install(app)
    assert [m.cls for m in app.user_middleware].count(et.ErrorTextMiddleware) == 1
    assert app.user_middleware[0].cls is et.ErrorTextMiddleware
    et.assert_installed(app)
    started = FastAPI()
    started.middleware_stack = object()
    with pytest.raises(RuntimeError):
        et.install(started)
    with pytest.raises(RuntimeError):
        et.assert_installed(FastAPI())


_REAL_PROXY_PROBE = textwrap.dedent(
    """
    import asyncio, json
    import httpx
    import litellm.proxy.proxy_server as proxy_server
    import kubetee_error_text
    kubetee_error_text.assert_installed()

    async def main():
        transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            r = await client.post("/v1/chat/completions", json={"model": "m", "messages": []})
            return r.status_code, dict(r.headers), r.json()

    status, headers, body = asyncio.run(main())
    print("ERRTEXT " + json.dumps({"status": status, "headers": headers, "body": body,
          "classes": [m.cls.__name__ for m in proxy_server.app.user_middleware]}))
    """
)


def test_real_litellm_proxy_import_installs_the_middleware(tmp_path):
    """sitecustomize + the real proxy_server, in a fresh interpreter."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(OVERLAY), env.get("PYTHONPATH", "")])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _REAL_PROXY_PROBE],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("ERRTEXT "))
    report = json.loads(line.removeprefix("ERRTEXT "))
    assert report["classes"][0] == "ErrorTextMiddleware"
    assert report["status"] >= 400
    error = report["body"]["error"]
    assert error["request_id"] == report["headers"]["x-litellm-call-id"]
    assert "litellm." not in error["message"]


@pytest.mark.parametrize(
    "hostile",
    [
        "/" + "a." * 200_000,
        "/a" * 200_000 + "x",
        "x\n\nFailed validating " + "y" * 300_000,
        "a-" * 300_000,
        "{'type': '" * 50_000,
        "1." * 300_000,
        "z" * 16_000 + " " + "w" * 400_000,
        "z" * (16_384 - 1) + " ",
        " " * 16_000 + "x",
        "\n" * 16_000 + "x",
        "7" * 16_000,
        "x\nFailed validating " + " " * 16_000,
        "Passed model=" * 1_200,
        "LiteLLM Retried: " + "1" * 16_000,
        "'loc': " * 2_000,
    ],
)
def test_cleaning_stays_bounded_on_hostile_input(hostile):
    """Client-echoed text reaches the patterns: no input may block the event loop."""
    import time

    started = time.perf_counter()
    cleaned, _ = et.clean_message(hostile)
    assert time.perf_counter() - started < 0.25
    assert len(cleaned) <= et.CLEAN_MAX


@pytest.mark.parametrize(
    "path",
    [
        "vllm/entrypoints/openai/serving_chat.py:212",
        "sglang/srt/entrypoints/http_server.py",
        "/sgl-workspace/sglang/python/sglang/srt/entrypoints/http_server.py:1914:",
        "C:\\build\\project\\cpp\\json_schema_converter.cc:4175",
        "./src/main.rs:10",
    ],
)
def test_relative_and_absolute_source_paths_are_removed(path):
    cleaned, _ = et.clean_message(f"engine failed at {path} while parsing")
    assert cleaned == "engine failed at while parsing", cleaned


def test_url_paths_without_a_source_extension_stay():
    cleaned, _ = et.clean_message("Call `/v1/models` or see docs/providers for the list.")
    assert "`/v1/models`" in cleaned and "docs/providers" in cleaned


def test_a_host_cut_by_the_length_cap_is_not_left_half_visible():
    host = "backend-1.cluster-a.inference.kubetee.ai"
    for shift in range(0, len(host) + 1, 4):
        message = "x " * ((et.CLEAN_MAX - shift) // 2) + host + " tail"
        cleaned, _ = et.clean_message(message)
        assert "cluster-a" not in cleaned and "backend-1" not in cleaned, shift


# --- review findings (2026-12-14) ----------------------------------------------------


def _ctx(status: int = 400) -> et._Context:
    return et._Context("/v1/chat/completions", status, "call-1", None, None)


def test_a_malformed_literal_never_raises():
    message = "tool name {'type': 'a', 'loc': {[1]: 2}, 'msg': 'b'} is invalid"
    text, param = et.clean_message(message)  # raised TypeError before
    assert text == "b" and param is None  # the item's reason; its malformed loc names no field


def _boom(*args, **kwargs):
    raise TypeError("cleaner bug")


def test_a_cleaning_failure_keeps_the_status_and_sends_a_generic_error(monkeypatch):
    monkeypatch.setattr(et, "clean_message", _boom)
    app = _app([_fixture_route("/v1/chat/completions", "invalid_role", LEAKY_HEADERS)])
    response = asyncio.run(_post(app, "/v1/chat/completions", json={}))
    original = _error(json.loads(CASES["invalid_role"]["body"]))
    error = response.json()["error"]
    assert response.status_code == CASES["invalid_role"]["status"]
    assert error["message"] == et.FAILED_MESSAGE
    assert error["type"] == original["type"] and error["code"] == original["code"]
    assert error["request_id"] == response.headers["x-litellm-call-id"]
    assert int(response.headers["content-length"]) == len(response.content)


def test_a_cleaning_failure_mid_stream_sends_a_safe_frame_and_the_stream_goes_on(monkeypatch):
    monkeypatch.setattr(et, "clean_message", _boom)

    async def stream(request: Request):
        async def frames():
            yield NORMAL_FRAMES[0]
            yield _stream_error_frame()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(frames(), media_type="text/event-stream")

    app = _app([Route("/v1/chat/completions", stream, methods=["POST"])])
    text = asyncio.run(_post(app, "/v1/chat/completions", json={})).text
    assert text.startswith(NORMAL_FRAMES[0].decode())
    assert et.FAILED_MESSAGE in text and "wizard" not in text
    assert text.rstrip().endswith("data: [DONE]")


def test_a_guardrail_refusal_keeps_the_rule_that_refused():
    payload = {
        "error": {
            "message": "Violated guardrail policy",
            "type": "invalid_request_error",
            "param": None,
            "code": "400",
            "provider_specific_fields": {
                "error": "Violated guardrail policy",
                "detection_message": "Tool 'shell' denied by rule 'deny-shell'",
                "guardrail_name": "tool-permission-guardrail",
                "guardrail_mode": "pre_call",
                "raw": "http://kimi.kimi.svc.cluster.local:30000",
            },
        }
    }
    assert et.clean_payload(payload, _ctx())
    error = payload["error"]
    assert error["message"] == "Violated guardrail policy: Tool 'shell' denied by rule 'deny-shell'"
    assert error["provider_specific_fields"] == {
        "detection_message": "Tool 'shell' denied by rule 'deny-shell'",
        "guardrail_name": "tool-permission-guardrail",
        "guardrail_mode": "pre_call",
    }


def test_the_provider_code_token_replaces_the_status_echo():
    message = (
        "Error code: 400 - {'error': {'message': 'Too many tokens.', 'type': 'invalid_request_error', "
        "'code': 'context_length_exceeded'}}"
    )
    payload = {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": "400"}}
    et.clean_payload(payload, _ctx())
    assert payload["error"]["code"] == "context_length_exceeded"
    assert payload["error"]["message"] == "Too many tokens."
    named = {"error": {"message": message, "type": "invalid_request_error", "code": "custom_code"}}
    et.clean_payload(named, _ctx())
    assert named["error"]["code"] == "custom_code"  # a real code is never overwritten


def test_backend_headers_are_dropped_counts_stay():
    async def ok(request: Request):
        return JSONResponse(
            {"ok": True},
            headers={
                "llm_provider-server": "sglang",
                "llm_provider-x-request-id": "pod-7",
                "x-litellm-fallback-errors": '[{"message": "kimi.svc down"}]',
                "x-litellm-attempted-fallbacks": "1",
                "x-litellm-attempted-retries": "0",
            },
        )

    response = asyncio.run(_post(_app([Route("/v1/chat/completions", ok, methods=["POST"])]), "/v1/chat/completions"))
    assert not [name for name in response.headers if name.startswith("llm_provider-")]
    assert "x-litellm-fallback-errors" not in response.headers
    assert response.headers["x-litellm-attempted-fallbacks"] == "1"
    assert response.headers["x-litellm-attempted-retries"] == "0"


LEAK = "Error: httpx.ConnectError: All connection attempts failed for http://firecrawl-api.firecrawl.svc:3002/v1/scrape"


@pytest.mark.parametrize(
    "path",
    [
        "/v1/search/firecrawl-search",
        "/v1/batches",
        "/batches/b1",
        "/v1/files/f1",
        "/v1/vector_stores/vs1/search",
        "/anthropic/v1/messages",
        "/mcp-rest/tools/call",
    ],
)
def test_client_routes_beyond_inference_are_cleaned(path):
    async def fail(request: Request):
        return JSONResponse({"error": {"message": LEAK, "type": "api_error", "code": "500"}}, 500)

    response = asyncio.run(_post(_app([Route(path, fail, methods=["POST"])]), path))
    assert "firecrawl.svc" not in response.text and "the model backend" in response.text


def test_admin_mcp_routes_keep_their_text():
    assert not et.is_inference_path("/v1/mcp/server")
    assert et.is_inference_path("/mcp/") and et.is_inference_path("/firecrawl/mcp")


def test_mcp_jsonrpc_errors_and_failed_tool_results_are_cleaned_in_200_bodies():
    rpc_error = {"jsonrpc": "2.0", "id": 3, "error": {"code": -32603, "message": LEAK}}
    tool_error = {"jsonrpc": "2.0", "id": 4, "result": {"isError": True, "content": [{"type": "text", "text": LEAK}]}}
    ok = {"jsonrpc": "2.0", "id": 5, "result": {"content": [{"type": "text", "text": "see http://x.svc:1"}]}}
    bodies = iter([rpc_error, tool_error, ok])

    async def rpc(request: Request):
        return JSONResponse(next(bodies))

    app = _app([Route("/mcp/", rpc, methods=["POST"])])
    first = asyncio.run(_post(app, "/mcp/")).json()
    assert first["error"] == {"code": -32603, "message": first["error"]["message"]}  # JSON-RPC members only
    assert "firecrawl.svc" not in first["error"]["message"]
    second = asyncio.run(_post(app, "/mcp/")).json()
    assert "firecrawl.svc" not in second["result"]["content"][0]["text"]
    assert asyncio.run(_post(app, "/mcp/")).json() == ok  # a successful tool result is not touched


def test_detail_error_and_failed_responses_object_are_cleaned():
    detail = {"detail": {"error": {"message": LEAK, "type": "api_error"}}}
    assert et.clean_payload(detail, _ctx(500))
    assert "firecrawl.svc" not in detail["detail"]["error"]["message"]

    failed = {
        "id": "resp_1",
        "object": "response",
        "status": "failed",
        "error": {"code": "server_error", "message": LEAK},
    }

    async def responses(request: Request):
        return JSONResponse(failed)

    body = asyncio.run(_post(_app([Route("/v1/responses", responses, methods=["POST"])]), "/v1/responses")).json()
    assert body["status"] == "failed" and body["error"]["code"] == "server_error"
    assert "firecrawl.svc" not in body["error"]["message"] and body["error"]["request_id"]


def test_a_string_error_keeps_its_shape():
    payload = {"error": "litellm.BadRequestError: OpenAIException - bad input at http://10.0.0.7:8000"}
    assert et.clean_payload(payload, _ctx())
    assert payload == {"error": "bad input at the model backend"}


@pytest.mark.parametrize(
    "message, kept",
    [
        ("Pick a model_group=fast before retrying.", "model_group=fast before retrying"),
        ("Requires transformers 4.51.3.1 or later.", "4.51.3.1"),
        ("Could not read /home/user/notes.txt as an image.", "/home/user/notes.txt"),
        ("Original exception: ValueError: temperature must be at most 2", "temperature must be at most 2"),
    ],
)
def test_client_text_is_not_over_removed(message, kept):
    assert kept in et.clean_message(message)[0]


@pytest.mark.parametrize("path", ["/etc/kubetee/key.pem", "/var/run/secrets/token", "/opt/kata/x", "/root/.cache/m"])
def test_system_paths_are_still_removed(path):
    assert path not in et.clean_message(f"cannot open {path}: denied")[0]


def test_a_short_backend_name_does_not_rewrite_common_words():
    text, _ = et.clean_message("The default value is invalid.", backend_model="openai/default", model_group="g")
    assert text == "The default value is invalid."


def test_private_and_ported_addresses_are_hosts():
    text, _ = et.clean_message("failed at 10.42.3.7 and 8.8.8.8:443 and 100.64.1.2")
    assert "10.42" not in text and "8.8.8.8" not in text and "100.64" not in text


def test_underscore_provider_prefix_and_context_window_narration_are_removed():
    message = (
        "Hosted_vllmException - This model's maximum context length is 8192 tokens.\n"
        "model=g-ctx. context_window_fallbacks=None. fallbacks=[{'g-fb': ['g-ok']}].\n\n"
        "Set 'context_window_fallback' - https://docs.litellm.ai/docs/routing#fallbacks"
    )
    assert et.clean_message(message)[0] == "This model's maximum context length is 8192 tokens."


def test_installed_middleware_stays_outermost_when_another_is_added_later():
    from fastapi import FastAPI

    class Later:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            await self.app(scope, receive, send)

    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def fail():
        return JSONResponse({"error": {"message": LEAK, "type": "api_error", "code": "500"}}, 500)

    et.install(app)
    app.add_middleware(Later)  # btauth/1 is added like this, at the front
    assert app.user_middleware[0].cls is Later
    response = asyncio.run(_post(app, "/v1/chat/completions"))
    assert app.user_middleware[0].cls is et.ErrorTextMiddleware
    assert "firecrawl.svc" not in response.text
    et.assert_installed(app)


# --- the real proxy against a local backend -------------------------------------------

_REAL_BACKEND_PROBE = textwrap.dedent(
    r"""
    import asyncio, json, os, socket, threading, time
    import httpx, uvicorn
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
    from starlette.routing import Route

    VLLM_400 = {"object": "error", "type": "BadRequestError", "param": None, "code": 400,
                "message": "[{'type': 'literal_error', 'loc': ('body', 'messages', 0, 'role'), "
                           "'msg': \"Input should be 'user'\", 'input': 'wizard'}]"}
    CTX = {"error": {"message": "This model's maximum context length is 8192 tokens. However, you requested 9000 tokens.",
                     "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}
    RL = {"error": {"message": "Rate limit reached on backend-pod-7 at http://10.42.3.7:30000",
                    "type": "rate_limit_error", "code": "rate_limit_exceeded"}}
    DOWN = ("upstream connect error at http://kimi-0.kimi.svc.cluster.local:30000/v1\nTraceback (most recent call last):\n"
            "  File \"/sgl-workspace/sglang/python/sglang/srt/x.py\", line 9, in f\n    boom()\nRuntimeError: boom")
    OK = {"id": "c2", "object": "chat.completion", "created": 1, "model": "m",
          "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    async def chat(request):
        kind = request.path_params["kind"]
        if kind == "bad":
            return JSONResponse(VLLM_400, status_code=400)
        if kind == "ctx":
            return JSONResponse(CTX, status_code=400)
        if kind == "rl":
            return JSONResponse(RL, status_code=429)
        if kind == "down":
            return PlainTextResponse(DOWN, status_code=500)
        if kind == "okstream":
            async def normal():
                for piece in ("Hel", "lo", " \\\"error\\\" word"):
                    yield ('data: {"id":"c3","object":"chat.completion.chunk","created":1,"model":"m","choices":'
                           '[{"index":0,"delta":{"content":"' + piece + '"},"finish_reason":null}]}\n\n').encode()
                yield (b'data: {"id":"c3","object":"chat.completion.chunk","created":1,"model":"m","choices":'
                       b'[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
                yield b"data: [DONE]\n\n"
            return StreamingResponse(normal(), media_type="text/event-stream")
        if kind == "stream":
            async def frames():
                yield (b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":'
                       b'[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n')
                yield (b'data: {"error":{"message":"Error code: 500 - {\'detail\': \'engine died at '
                       b'/sgl-workspace/sglang/srt/x.py:9 on kimi-0.kimi.svc.cluster.local\'}","type":"InternalServerError","code":500}}\n\n')
            return StreamingResponse(frames(), media_type="text/event-stream")
        return JSONResponse(OK)

    RESPONSE = {"id": "resp_backend_1", "object": "response", "created_at": 1, "status": "completed", "model": "m",
                "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}

    async def responses(request):
        if request.path_params["kind"] == "down":
            return PlainTextResponse(DOWN, status_code=500)
        return JSONResponse(RESPONSE)

    backend = Starlette(routes=[
        Route("/{kind}/v1/chat/completions", chat, methods=["POST"]),
        Route("/{kind}/v1/responses", responses, methods=["POST"]),
        Route("/{kind}/v1/responses/{rid:path}", responses, methods=["GET"]),
    ])
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    server = uvicorn.Server(uvicorn.Config(backend, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)

    import litellm
    from litellm import Router
    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails.guardrail_hooks.tool_permission import ToolPermissionGuardrail
    from litellm.types.guardrails import GuardrailEventHooks
    import kubetee_error_text
    kubetee_error_text.assert_installed()

    MASTER = "sk-unit-error-text"
    def row(group, kind):
        return {"model_name": group, "model_info": {"id": f"row-{kind}"},
                "litellm_params": {"model": "hosted_vllm/org/backend-model-x",
                                   "api_base": f"http://127.0.0.1:{port}/{kind}/v1", "api_key": "x",
                                   "tags": ["tee"]}}
    proxy_server.llm_router = Router(
        model_list=[row("g-bad", "bad"), row("g-ctx", "ctx"), row("g-rl", "rl"), row("g-down", "down"),
                    row("g-stream", "stream"), row("g-ok", "ok"), row("g-fb", "down"), row("g-okstream", "okstream")],
        fallbacks=[{"g-fb": ["g-ok"]}], num_retries=0)
    proxy_server.master_key = MASTER
    litellm.callbacks = [ToolPermissionGuardrail(
        rules=[{"id": "deny-shell", "tool_name": "^shell$", "decision": "deny"}], default_action="allow",
        guardrail_name="tool-permission-guardrail", event_hook=GuardrailEventHooks.pre_call, default_on=True)]

    seen = {}

    def record_inner():
        # Tee what reaches the error middleware from inside, to compare with what the client gets.
        node = proxy_server.app.middleware_stack
        while node is not None and type(node).__name__ != "ErrorTextMiddleware":
            node = getattr(node, "app", None)
        inner = node.app

        async def recorder(scope, receive, send):
            chunks = []

            async def tee(message):
                if message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))
                await send(message)

            await inner(scope, receive, tee)
            seen[scope.get("kubetee_case", scope["path"])] = b"".join(chunks).decode("utf-8", "replace")

        node.app = recorder

    async def main():
        report = {}
        transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
        headers = {"Authorization": f"Bearer {MASTER}"}
        hi = [{"role": "user", "content": "hi"}]
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway", timeout=120) as client:
            async def call(name, body):
                r = await client.post("/v1/chat/completions", json=body, headers=headers)
                report[name] = {"status": r.status_code, "headers": dict(r.headers), "text": r.text}
            for group in ("g-bad", "g-ctx", "g-rl", "g-down"):
                await call(group, {"model": group, "messages": hi})
            await call("fallback", {"model": "g-fb", "messages": hi, "include_fallback_errors": True})
            await call("guardrail", {"model": "g-ok", "messages": hi, "tools": [
                {"type": "function", "function": {"name": "shell", "parameters": {"type": "object", "properties": {}}}}]})
            async with client.stream("POST", "/v1/chat/completions", headers=headers,
                                     json={"model": "g-stream", "stream": True, "messages": hi}) as r:
                text = (await r.aread()).decode()
                report["stream"] = {"status": r.status_code, "headers": dict(r.headers), "text": text}
            record_inner()
            async with client.stream("POST", "/v1/chat/completions", headers=headers,
                                     json={"model": "g-okstream", "stream": True, "messages": hi}) as r:
                text = (await r.aread()).decode()
                report["normal_stream"] = {"status": r.status_code, "headers": dict(r.headers), "text": text,
                                           "inner": seen.get("/v1/chat/completions")}
            r = await client.post("/v1/responses", json={"model": "g-ok", "input": "hi"}, headers=headers)
            report["responses"] = {"status": r.status_code, "headers": dict(r.headers), "text": r.text,
                                   "inner": seen.get("/v1/responses")}
            r = await client.get("/v1/responses/" + (r.json().get("id") or "none"), headers=headers)
            report["responses_get"] = {"status": r.status_code, "headers": dict(r.headers), "text": r.text,
                                       "inner": seen.get(r.request.url.path)}
            r = await client.post("/v1/responses", json={"model": "g-down", "input": "hi"}, headers=headers)
            report["responses_error"] = {"status": r.status_code, "headers": dict(r.headers), "text": r.text,
                                         "inner": seen.get("/v1/responses")}
            r = await client.post("/mcp/", headers={**headers, "accept": "application/json, text/event-stream"},
                                  json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                                      "protocolVersion": "2025-06-18", "capabilities": {},
                                      "clientInfo": {"name": "t", "version": "1"}}})
            report["mcp"] = {"status": r.status_code, "headers": dict(r.headers), "text": r.text,
                             "inner": seen.get("/mcp/")}
        report["first_middleware"] = proxy_server.app.user_middleware[0].cls.__name__
        report["middleware"] = [m.cls.__name__ for m in proxy_server.app.user_middleware]
        import kubetee_privacy

        report["privacy_serving"] = kubetee_privacy.is_serving()
        return report

    print("ERRTEXT " + json.dumps(asyncio.run(main())))
    """
)

_LEAKS = (
    "litellm.",
    "Hosted_vllm",
    "svc.cluster.local",
    "10.42.",
    "127.0.0.1",
    "sgl-workspace",
    "Traceback",
    "backend-model-x",
    "context_window_fallbacks",
    "fallbacks=",
    "LiteLLM:",
)
# "REDACTED" may appear: kubetee_privacy's own marker for a host it already removed.


def _run_real_proxy(tmp_path, extra_env: dict[str, str] | None = None) -> dict:
    (tmp_path / "entrypoint_test_factory.py").write_text(
        textwrap.dedent(
            """
            import httpx

            async def _verify(method, target, headers, body):
                raise RuntimeError("not used")

            def build():
                return {
                    "verify_identity": _verify,
                    "key_for_hotkey": lambda hotkey: "sk-unused",
                    "receiver_hotkey": "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE",
                    "netuid": 90,
                    "reconciler_url": "https://reconciler.gamma.svc:8443",
                    "reconciler_client": lambda: httpx.AsyncClient(),
                    "public_base_url": "https://llm.kubetee.ai",
                }
            """
        )
    )
    env = {k: v for k, v in os.environ.items() if k != "KUBETEE_GAMMA_AUTH_FACTORY"}
    env.update(extra_env or {})
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(OVERLAY), os.environ.get("PYTHONPATH", "")])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _REAL_BACKEND_PROBE],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("ERRTEXT "))
    report = json.loads(line.removeprefix("ERRTEXT "))
    report["process_output"] = (
        "\n".join(out for out in result.stdout.splitlines() if not out.startswith("ERRTEXT ")) + "\n" + result.stderr
    )
    return report


@pytest.fixture(scope="module")
def real_proxy(tmp_path_factory):
    return _run_real_proxy(tmp_path_factory.mktemp("real-proxy"))


def _no_leaks(case: dict) -> None:
    for pattern in _LEAKS:
        assert pattern not in case["text"], pattern
    assert not [name for name in case["headers"] if name.startswith("llm_provider-")]
    assert "x-litellm-model-api-base" not in case["headers"]
    assert "x-litellm-model-name" not in case["headers"]


def test_real_proxy_backend_validation_error(real_proxy):
    case = real_proxy["g-bad"]
    error = json.loads(case["text"])["error"]
    assert case["status"] == 400 and error["code"] == "400" and error["type"] == "invalid_request_error"
    assert error["message"] == "messages[0].role: Input should be 'user' (got 'wizard')"
    assert error["param"] == "messages[0].role"
    assert error["request_id"] == case["headers"]["x-litellm-call-id"]
    _no_leaks(case)


def test_real_proxy_backend_crash(real_proxy):
    case = real_proxy["g-down"]
    error = json.loads(case["text"])["error"]
    assert case["status"] == 500 and error["type"] == "internal_server_error"
    assert error["message"].startswith("upstream connect error at the model backend")
    _no_leaks(case)


def test_real_proxy_context_length_error_keeps_the_code(real_proxy):
    case = real_proxy["g-ctx"]
    error = json.loads(case["text"])["error"]
    assert case["status"] == 400 and error["code"] == "context_length_exceeded"
    assert error["message"].startswith("This model's maximum context length is 8192 tokens.")
    _no_leaks(case)


def test_real_proxy_rate_limit(real_proxy):
    case = real_proxy["g-rl"]
    error = json.loads(case["text"])["error"]
    assert case["status"] == 429 and error["type"] == "throttling_error"
    assert error["message"] == "Rate limit reached on backend-pod-7 at the model backend"
    _no_leaks(case)


def test_real_proxy_guardrail_refusal_names_the_rule(real_proxy):
    case = real_proxy["guardrail"]
    error = json.loads(case["text"])["error"]
    assert case["status"] == 400
    assert error["message"] == "Violated guardrail policy: Tool 'shell' denied by rule 'deny-shell'"
    assert error["provider_specific_fields"]["detection_message"] == "Tool 'shell' denied by rule 'deny-shell'"
    _no_leaks(case)


def test_real_proxy_fallback_success_drops_the_failed_hop_text(real_proxy):
    case = real_proxy["fallback"]
    assert case["status"] == 200 and json.loads(case["text"])["choices"][0]["message"]["content"] == "ok"
    assert "x-litellm-fallback-errors" not in case["headers"]
    assert case["headers"]["x-litellm-attempted-fallbacks"] == "1"
    _no_leaks(case)


def test_real_proxy_streaming_error_frame(real_proxy):
    case = real_proxy["stream"]
    frames = [line[6:] for line in case["text"].splitlines() if line.startswith("data: {")]
    error = json.loads(frames[-1])["error"]
    assert json.loads(frames[0])["choices"][0]["delta"]["content"] == "hi"
    assert error["request_id"] == case["headers"]["x-litellm-call-id"]
    assert "engine died" in error["message"]
    assert case["text"].rstrip().endswith("data: [DONE]")
    _no_leaks(case)


def test_real_proxy_with_btauth_keeps_the_error_middleware_outermost(tmp_path):
    report = _run_real_proxy(tmp_path, {"KUBETEE_GAMMA_AUTH_FACTORY": "entrypoint_test_factory:build"})
    assert "GammaHotkeyMiddleware" in report["middleware"]
    assert report["first_middleware"] == "ErrorTextMiddleware"
    _no_leaks(report["g-bad"])


def test_real_proxy_normal_stream_is_byte_for_byte_unchanged(real_proxy):
    case = real_proxy["normal_stream"]
    assert case["status"] == 200 and "Hello" in "".join(
        json.loads(line[6:])["choices"][0]["delta"].get("content", "")
        for line in case["text"].splitlines()
        if line.startswith("data: {")
    )
    assert case["text"] == case["inner"]


def test_real_proxy_responses_success_is_byte_for_byte_unchanged(real_proxy):
    for name in ("responses", "responses_get"):
        case = real_proxy[name]
        assert case["text"] == case["inner"], name
    assert real_proxy["responses"]["status"] == 200


def test_real_proxy_responses_error_is_cleaned(real_proxy):
    case = real_proxy["responses_error"]
    assert case["status"] == 500
    error = json.loads(case["text"])["error"]
    assert error["message"].startswith("upstream connect error at the model backend")
    _no_leaks(case)


def test_real_proxy_mcp_call(real_proxy):
    """The MCP gateway on the real proxy: the test key has no MCP servers, so the
    gateway's own 403 ``{"detail": {"error": "..."}}`` comes back with its
    actionable text intact (no MCP tool server runs in this test)."""
    case = real_proxy["mcp"]
    assert case["status"] == 403
    assert json.loads(case["text"])["detail"]["error"].startswith("The key has no MCP servers granted")
    assert case["text"] == case["inner"]  # nothing internal in it, so nothing was rewritten
    _no_leaks(case)


# --- second review (2026-12-14) ----------------------------------------------------------


async def _asgi(app, scope_extra: dict | None = None, method: str = "POST", path: str = "/v1/chat/completions"):
    """Run an ASGI app directly and return the messages it sent, in order."""
    scope = {"type": "http", "method": method, "path": path, "root_path": "", "headers": [], "query_string": b""}
    scope.update(scope_extra or {})
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    return sent


def _json_start(status: int, extra: list | None = None) -> dict:
    return {
        "type": "http.response.start",
        "status": status,
        "headers": [(b"content-type", b"application/json")] + (extra or []),
    }


def test_a_large_successful_responses_body_passes_through_untouched():
    big = json.dumps(
        {"id": "resp_1", "object": "response", "status": "completed", "output_text": "x" * (et.BUFFER_MAX + 10)}
    )
    chunks = [big[i : i + 65536].encode() for i in range(0, len(big), 65536)]

    async def app(scope, receive, send):
        await send(_json_start(200, [(b"content-length", str(len(big)).encode())]))
        for index, chunk in enumerate(chunks):
            await send({"type": "http.response.body", "body": chunk, "more_body": index < len(chunks) - 1})

    sent = asyncio.run(_asgi(et.ErrorTextMiddleware(app), path="/v1/responses"))
    assert sent[0]["type"] == "http.response.start"
    assert b"".join(m.get("body", b"") for m in sent[1:]) == big.encode()
    assert dict(sent[0]["headers"])[b"content-length"] == str(len(big)).encode()


def test_a_successful_body_without_a_failure_marker_is_not_parsed(monkeypatch):
    monkeypatch.setattr(et.json, "loads", _boom)
    body = b'{"id": "resp_1", "object": "response", "status": "completed"}'

    async def responses(request: Request):
        from starlette.responses import Response

        return Response(body, media_type="application/json")

    response = asyncio.run(_post(_app([Route("/v1/responses", responses, methods=["POST"])]), "/v1/responses"))
    assert response.content == body


def test_a_cleaner_failure_on_a_failed_200_object_keeps_the_shape_not_the_text(monkeypatch):
    monkeypatch.setattr(et, "clean_message", _boom)
    failed = {
        "id": "resp_1",
        "object": "response",
        "status": "failed",
        "error": {"code": "server_error", "message": LEAK},
    }

    async def responses(request: Request):
        return JSONResponse(failed)

    response = asyncio.run(_post(_app([Route("/v1/responses", responses, methods=["POST"])]), "/v1/responses"))
    assert response.status_code == 200
    assert response.json() == {**failed, "error": {"code": "server_error", "message": et.FAILED_MESSAGE}}


def test_a_large_failed_200_body_is_still_cleaned():
    failed = {
        "id": "resp_1",
        "object": "response",
        "status": "failed",
        "error": {"code": "server_error", "message": LEAK},
        "output_text": "x" * (et.BUFFER_MAX + 10),
    }
    raw = json.dumps(failed).encode()
    chunks = [raw[i : i + 65536] for i in range(0, len(raw), 65536)]

    async def app(scope, receive, send):
        await send(_json_start(200))
        for index, chunk in enumerate(chunks):
            await send({"type": "http.response.body", "body": chunk, "more_body": index < len(chunks) - 1})

    sent = asyncio.run(_asgi(et.ErrorTextMiddleware(app), path="/v1/responses"))
    body = json.loads(b"".join(m.get("body", b"") for m in sent[1:]))
    assert body["status"] == "failed" and "firecrawl.svc" not in body["error"]["message"]


def test_an_oversized_error_body_becomes_a_generic_error():
    async def app(scope, receive, send):
        await send(_json_start(500))
        for _ in range(20):
            await send({"type": "http.response.body", "body": b"x" * 65536 + b"svc.cluster.local", "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    sent = asyncio.run(_asgi(et.ErrorTextMiddleware(app)))
    body = b"".join(m.get("body", b"") for m in sent[1:])
    assert sent[0]["status"] == 500 and json.loads(body)["error"]["message"] == et.FAILED_MESSAGE


def test_a_non_body_message_is_never_sent_before_the_start():
    async def app(scope, receive, send):
        await send(_json_start(400))
        await send({"type": "http.response.body", "body": b'{"error": {"mess', "more_body": True})
        await send({"type": "http.response.trailers", "headers": [], "more_trailers": False})

    sent = asyncio.run(_asgi(et.ErrorTextMiddleware(app)))
    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body", "http.response.trailers"]


def test_a_stream_loses_its_content_length():
    async def app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream"), (b"content-length", b"10")],
            }
        )
        await send({"type": "http.response.body", "body": b"data: {}\n\n", "more_body": False})

    sent = asyncio.run(_asgi(et.ErrorTextMiddleware(app)))
    assert b"content-length" not in dict(sent[0]["headers"])


@pytest.mark.parametrize(
    "extra", [{"root_path": "/gw", "path": "/gw/v1/chat/completions"}, {"path": "//v1//chat/completions"}]
)
def test_route_matching_uses_the_routed_path(extra):
    async def app(scope, receive, send):
        await send(_json_start(500))
        await send(
            {
                "type": "http.response.body",
                "body": json.dumps({"error": {"message": LEAK}}).encode(),
                "more_body": False,
            }
        )

    sent = asyncio.run(_asgi(et.ErrorTextMiddleware(app), extra))
    assert b"firecrawl.svc" not in sent[1]["body"]


@pytest.mark.parametrize(
    "message, status",
    [
        (
            "[{'type': 'string_too_long', 'loc': ('body', 'stop'), 'msg': 'too long', 'input': 'prompt is too long'}]",
            400,
        ),
        ("The value 'maximum context length' is not a valid stop sequence (got 'maximum context length')", 400),
        (
            "Error code: 429 - {'error': {'message': \"echo {'code': 'context_length_exceeded'}\", 'type': 'rate_limit'}}",
            429,
        ),
        ("Error code: 429 - {'error': {'message': 'slow down', 'code': 'context_length_exceeded'}}", 429),
        ("This model's maximum context length is 8192 tokens.", 429),
    ],
)
def test_the_code_is_not_inferred_from_echoes_or_wrong_statuses(message, status):
    payload = {"error": {"message": message, "type": "x", "param": None, "code": str(status)}}
    et.clean_payload(payload, _ctx(status))
    assert payload["error"]["code"] == str(status)


def test_the_envelope_code_member_is_read():
    message = "Error code: 429 - {'error': {'message': 'slow down', 'code': 'rate_limit_exceeded'}}"
    payload = {"error": {"message": message, "type": "throttling_error", "param": None, "code": "429"}}
    et.clean_payload(payload, _ctx(429))
    assert payload["error"]["code"] == "rate_limit_exceeded"


def test_a_failed_tool_result_keeps_the_tools_own_report():
    report = (
        'Traceback (most recent call last):\n  File "/home/alice/src/main.py", line 3, in <module>\n'
        "    main()\nZeroDivisionError: division by zero\nfetched from http://sglang-kimi.nim.svc:30000/v1"
    )
    payload = {"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": [{"type": "text", "text": report}]}}
    et.clean_payload(payload, _ctx(200))
    text = payload["result"]["content"][0]["text"]
    assert "Traceback" in text and '/home/alice/src/main.py", line 3' in text and "ZeroDivisionError" in text
    assert "svc" not in text
    served = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {"isError": True, "content": [{"type": "text", "text": "failed in /app/firecrawl/scrape.js"}]},
    }
    et.clean_payload(served, _ctx(200))
    assert "/app/" not in served["result"]["content"][0]["text"]  # a system-root path of our tool server goes


@pytest.mark.parametrize("host", ["llm.kubetee.ai", "staging-llm.kubetee.ai", "kbs.kubetee.ai", "docs.kubetee.ai"])
def test_public_kubetee_hosts_stay(host):
    assert host in et.clean_message(f"See https://{host}/v1/models and {host} for details.")[0]


def test_backend_serving_hosts_bare_services_and_ipv6_urls_go():
    text, _ = et.clean_message(
        "at https://kimi.na-us-dallas-132.inference.kubetee.ai/v1, http://sglang-kimi:30000/v1 and http://[fd00::7]:8000/x"
    )
    assert "inference.kubetee" not in text and "sglang-kimi" not in text and "fd00" not in text


@pytest.mark.parametrize(
    "message", ["File not found: /home/alice/src/main.py", "File not found: src/main.py", "Cannot open /tmp/job/run.py"]
)
def test_client_source_paths_stay(message):
    assert et.clean_message(message)[0] == message


def test_real_proxy_runs_with_the_stdout_scrub_of_kubetee_privacy(real_proxy):
    """kubetee_privacy v4 (stdout-exception-text) is active in the same process: the
    client bodies above are this module's output, and the process output carries
    none of the backend's error text (the two act on different outputs)."""
    assert real_proxy["privacy_serving"] is True
    output = real_proxy["process_output"]
    for marker in ("kimi-0.kimi.svc.cluster.local", "sglang/srt/entrypoints", "maximum context length is 8192"):
        assert marker not in output, marker
