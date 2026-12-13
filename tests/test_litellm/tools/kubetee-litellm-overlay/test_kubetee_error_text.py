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
    assert _error(body).get("code") == _error(original).get("code")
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
