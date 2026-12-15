"""The gateway generates the id of every call; what a client sends as one is ignored.

LiteLLM takes ``litellm_call_id`` from the ``x-litellm-call-id`` request header, and on some
routes from the body. The id is stored in the spend-log row (its ``litellm_call_id`` column, and
its ``request_id`` when the response has no id of its own), is named on log lines and answers in
the response header.

The proxy tests send a request through the real proxy app and router to a local backend, with
an id of the client's choice in the header, in the body and in both, and read the three places.
The unit tests cover the other ways in: the request data a route hands to LiteLLM, a call that
fails before LiteLLM gave it an id, and a route that asks for the id twice.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_privacy as privacy  # noqa: E402

privacy.install_on_import()

import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import common_request_processing, litellm_pre_call_utils, proxy_server  # noqa: E402
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth  # noqa: E402
from litellm.proxy.hooks import proxy_track_cost_callback  # noqa: E402
from litellm.proxy.spend_tracking import spend_tracking_utils  # noqa: E402

on_one_loop = pytest.mark.asyncio(loop_scope="module")

GROUP = "moonshotai/kimi-k3.1-pro-tee"
DEPLOYMENT = "openai/moonshotai/Kimi-K3.1-Pro"
MASTER_KEY = "sk-unit-test-master"
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
# What a client could send: free text, and a well-formed UUID of its own choice.
CLIENT_TEXT = "KTMARK-patient-4711-of-clinic-north"
CLIENT_UUID = "0b4ad3f2-7c1e-4d5a-9f00-3c2b1a0d9e8f"
BODY_UUID = "5f0c2a11-9b7d-4e3a-8c66-1d2e3f4a5b6c"
RESPONSE_ID = "chatcmpl-backend"
HEADER = "x-litellm-call-id"
FIELD = "litellm_call_id"


class Backend:
    """An OpenAI-compatible backend: answers, or rejects a chat call whose first message has the role ``fail``.

    A chat answer has an id of its own (``chatcmpl-backend``); an embeddings answer has none.
    """

    def __init__(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                if self.path.endswith("/embeddings"):
                    status, answer = (
                        200,
                        {
                            "object": "list",
                            "model": "kimi",
                            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
                            "usage": {"prompt_tokens": 1000, "total_tokens": 1000},
                        },
                    )
                elif body.get("messages", [{}])[0].get("role") == "fail":
                    status, answer = 400, {"error": {"message": "invalid role", "type": "BadRequestError", "code": 400}}
                else:
                    status, answer = (
                        200,
                        {
                            "id": RESPONSE_ID,
                            "object": "chat.completion",
                            "created": 0,
                            "model": "kimi",
                            "choices": [
                                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
                            ],
                            "usage": {"prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000},
                        },
                    )
                payload = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Seen:
    """What LiteLLM recorded for the calls of one request.

    ``call_ids``: the id of every logging object it set up. ``rows``: the spend-log row of each
    call that succeeded, built by LiteLLM's row function from what the proxy's cost callback got.
    ``failed``: the call id in the request data that the proxy's failure logging got. ``lines``:
    the log lines of LiteLLM's loggers.
    """

    def __init__(self) -> None:
        self.call_ids: list[str] = []
        self.rows: list[dict] = []
        self.failed: list[object] = []
        self.lines: list[str] = []

    def stored_ids(self) -> set[object]:
        return {*self.call_ids, *(row["litellm_call_id"] for row in self.rows), *self.failed}

    def text(self) -> str:
        return "\n".join([*self.lines, json.dumps([self.rows, self.failed], default=str)])


@pytest.fixture
def gateway(monkeypatch):
    backend = Backend()
    configured = Router(
        model_list=[
            {
                "model_name": GROUP,
                "litellm_params": {
                    "model": DEPLOYMENT,
                    "api_base": backend.api_base,
                    "api_key": "sk-unit-test-backend",
                    "num_retries": 0,
                    "input_cost_per_token": 0.000001,
                    "output_cost_per_token": 0.000002,
                },
                "model_info": {"id": "kubetee-row"},
            }
        ],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", configured)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    seen = Seen()

    # Every logging object LiteLLM sets up: its id is what the spend-log row is written under.
    function_setup = litellm.utils.function_setup

    def records_setup(*args, **kwargs):
        logging_obj, call_kwargs = function_setup(*args, **kwargs)
        seen.call_ids.append(logging_obj.litellm_call_id)
        return logging_obj, call_kwargs

    monkeypatch.setattr(litellm.utils, "function_setup", records_setup)

    # The proxy's own cost callback: the row it would write, built by LiteLLM's row function.
    db_logger = proxy_track_cost_callback._ProxyDBLogger
    track_cost = db_logger._PROXY_track_cost_callback

    async def records_row(self, kwargs, completion_response, start_time=None, end_time=None):
        seen.rows.append(
            spend_tracking_utils.get_logging_payload(
                kwargs=kwargs, response_obj=completion_response, start_time=start_time, end_time=end_time
            )
        )
        return await track_cost(self, kwargs, completion_response, start_time, end_time)

    monkeypatch.setattr(db_logger, "_PROXY_track_cost_callback", records_row)
    failed = db_logger.async_post_call_failure_hook

    async def records_failure(self, request_data, *args, **kwargs):
        seen.failed.append(request_data.get(FIELD))
        return await failed(self, request_data, *args, **kwargs)

    monkeypatch.setattr(db_logger, "async_post_call_failure_hook", records_failure)
    if not any(isinstance(callback, db_logger) for callback in litellm.callbacks):
        monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, db_logger()])

    class Lines(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.lines.append(record.getMessage())

    handler = Lines()
    levels = {name: logging.getLogger(name).level for name in privacy.LITELLM_LOGGERS}
    for name in levels:
        logging.getLogger(name).setLevel(logging.DEBUG)
        logging.getLogger(name).addHandler(handler)
    privacy._SEEN.clear()
    privacy._KNOWN.reset()
    privacy.mark_serving()
    yield seen
    privacy._SERVING.clear()
    privacy._SEEN.clear()
    privacy._KNOWN.reset()
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)
        logging.getLogger(name).removeHandler(handler)
    backend.close()


async def post(path: str, body: dict, headers: dict[str, str] | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        response = await client.post(
            path, json=body, headers={"Authorization": f"Bearer {MASTER_KEY}", **(headers or {})}
        )
    await asyncio.sleep(0.3)  # the cost callback and failure logging run after the response
    return response


def chat(role: str = "user", **extra: object) -> dict:
    return {"model": GROUP, "max_tokens": 8, "messages": [{"role": role, "content": "hi"}], **extra}


SENT = {
    "header, free text": ({HEADER: CLIENT_TEXT}, {}),
    "header, a UUID": ({HEADER: CLIENT_UUID}, {}),
    "body": ({}, {FIELD: BODY_UUID}),
    "body, free text": ({}, {FIELD: CLIENT_TEXT}),
    "header and body": ({HEADER: CLIENT_UUID}, {FIELD: BODY_UUID}),
    "metadata": ({}, {"metadata": {FIELD: CLIENT_TEXT}}),
}
CLIENT_VALUES = (CLIENT_TEXT, CLIENT_UUID, BODY_UUID)


@on_one_loop
@pytest.mark.parametrize("case", SENT)
async def test_a_call_that_succeeds_is_stored_and_answered_under_a_generated_id(gateway, case):
    headers, fields = SENT[case]
    response = await post("/v1/chat/completions", chat(**fields), headers)
    assert response.status_code == 200, response.text
    answered = response.headers[HEADER]
    # The response header: a new UUID, not what the client sent.
    assert UUID.fullmatch(answered) and answered not in CLIENT_VALUES
    # The spend-log row: its call id is the one the response answers with; its request_id is the response's own id.
    assert [(row["litellm_call_id"], row["request_id"]) for row in gateway.rows] == [(answered, RESPONSE_ID)]
    assert gateway.stored_ids() == {answered}
    # Nothing the gateway stored or logged for the call carries the client's value.
    assert not any(value in gateway.text() for value in CLIENT_VALUES)
    assert not any(value in json.dumps(dict(response.headers)) for value in CLIENT_VALUES)


@on_one_loop
@pytest.mark.parametrize("case", SENT)
async def test_a_call_that_fails_is_logged_and_answered_under_a_generated_id(gateway, case):
    headers, fields = SENT[case]
    response = await post("/v1/chat/completions", chat("fail", **fields), headers)
    assert response.status_code == 400, response.text
    answered = response.headers[HEADER]
    assert UUID.fullmatch(answered) and answered not in CLIENT_VALUES
    assert gateway.stored_ids() == {answered}
    # The failure line names the generated id.
    assert any(f"litellm_call_id={answered}" in line for line in gateway.lines), gateway.lines
    assert not any(value in gateway.text() for value in CLIENT_VALUES)
    assert not any(value in response.text for value in CLIENT_VALUES)


@on_one_loop
async def test_a_call_without_an_id_behaves_as_before(gateway):
    first = await post("/v1/chat/completions", chat())
    second = await post("/v1/chat/completions", chat())
    ids = [first.headers[HEADER], second.headers[HEADER]]
    assert all(UUID.fullmatch(value) for value in ids) and ids[0] != ids[1]
    assert [row["litellm_call_id"] for row in gateway.rows] == ids


@on_one_loop
async def test_two_calls_that_send_the_same_id_get_two_rows(gateway):
    """Before, a client that repeated an id put two calls under one call id."""
    answers = [await post("/v1/chat/completions", chat(), {HEADER: CLIENT_UUID}) for _ in range(2)]
    ids = [answer.headers[HEADER] for answer in answers]
    assert len(set(ids)) == 2 and CLIENT_UUID not in ids
    assert [row["litellm_call_id"] for row in gateway.rows] == ids


@on_one_loop
@pytest.mark.parametrize("case", SENT)
async def test_a_response_without_an_id_of_its_own_is_stored_under_the_generated_id(gateway, case):
    """An embeddings answer has no id: the row's ``request_id`` is then the call id."""
    headers, fields = SENT[case]
    response = await post("/v1/embeddings", {"model": GROUP, "input": "hi", **fields}, headers)
    assert response.status_code == 200, response.text
    answered = response.headers[HEADER]
    assert UUID.fullmatch(answered) and answered not in CLIENT_VALUES
    assert [(row["litellm_call_id"], row["request_id"]) for row in gateway.rows] == [(answered, answered)]
    assert not any(value in gateway.text() for value in CLIENT_VALUES)


@on_one_loop
async def test_the_charge_stays_matched_to_the_call(gateway):
    """Gamma and the SayGM connector read the cost and the key's spend from the response, per key.

    Neither keys on the call id. The row that carries the charge has the id the response answers with,
    and the spend the response reports, with or without an id from the client.
    """
    plain = await post("/v1/chat/completions", chat())
    with_id = await post("/v1/chat/completions", chat(**{FIELD: BODY_UUID}), {HEADER: CLIENT_UUID})
    for response, row in zip((plain, with_id), gateway.rows, strict=True):
        assert row["litellm_call_id"] == response.headers[HEADER]
        assert row["spend"] == pytest.approx(float(response.headers["x-litellm-response-cost"]))
        assert row["spend"] == pytest.approx(0.003)
    assert plain.headers["x-litellm-response-cost"] == with_id.headers["x-litellm-response-cost"]


@on_one_loop
async def test_a_route_that_takes_the_id_on_its_own_path_generates_it_too(gateway):
    """Moderations, speech, transcription, images, rerank and pass-through read the header themselves."""
    response = await post("/v1/moderations", {"model": GROUP, "input": "hi", FIELD: BODY_UUID}, {HEADER: CLIENT_UUID})
    answered = response.headers.get(HEADER)
    assert not any(value in json.dumps(dict(response.headers)) for value in CLIENT_VALUES)
    assert gateway.call_ids, "the route set up no call"
    assert all(UUID.fullmatch(value) and value not in CLIENT_VALUES for value in gateway.call_ids)
    assert answered is None or answered in gateway.call_ids
    assert not any(value in gateway.text() for value in CLIENT_VALUES)


@on_one_loop
@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/batches", {"input_file_id": "file-1", "endpoint": "/v1/chat/completions", "completion_window": "24h"}),
        ("/v1/fine_tuning/jobs", {"training_file": "file-1"}),
    ],
)
async def test_a_route_that_hands_the_body_on_as_it_came_generates_the_id_too(gateway, path, body):
    """Batch and fine-tuning routes give LiteLLM the body without setting an id: the body's would be used.

    The fine-tuning route is refused here (an enterprise route); its failure is logged with the body as request data.
    """
    response = await post(path, {"model": GROUP, **body, FIELD: BODY_UUID}, {HEADER: CLIENT_UUID})
    assert gateway.call_ids or gateway.failed, f"the route set up no call: {response.status_code} {response.text}"
    stored = gateway.stored_ids()
    # A failure that LiteLLM logs without setting up a call has no id at all.
    assert all(value is None or UUID.fullmatch(str(value)) for value in stored), (stored, response.text)
    assert not stored & set(CLIENT_VALUES)
    assert not any(value in gateway.text() for value in CLIENT_VALUES)
    assert not any(value in json.dumps(dict(response.headers)) for value in CLIENT_VALUES)


@on_one_loop
async def test_the_token_counter_answers_and_logs_one_generated_id(gateway):
    """The route resolves the id twice: the second time it holds the generated one and must get it back."""
    response = await post(
        "/utils/token_counter", {"model": GROUP, "messages": [{"role": "user", "content": "hi"}]}, {HEADER: CLIENT_UUID}
    )
    assert response.status_code == 200, response.text
    answered = response.headers[HEADER]
    assert UUID.fullmatch(answered) and answered != CLIENT_UUID
    named = {match for line in gateway.lines for match in UUID.findall(line)}
    assert named <= {answered}, named
    assert CLIENT_UUID not in gateway.text()


def in_a_request(function):
    """Run ``function`` as a request does: in a context of its own."""
    return contextvars.copy_context().run(function)


def test_the_header_function_ignores_its_argument_and_gives_back_its_own_id():
    resolve = common_request_processing.resolve_litellm_call_id

    def request():
        generated = resolve(CLIENT_UUID)
        assert UUID.fullmatch(generated) and generated != CLIENT_UUID
        assert resolve(CLIENT_TEXT) not in (generated, CLIENT_TEXT)
        assert resolve("x" * 300) != "x" * 300  # LiteLLM already generated one for an over-long value
        assert UUID.fullmatch(resolve(None)) and UUID.fullmatch(resolve(""))
        # A route that asks again with the id it was given keeps it.
        assert resolve(generated) == generated
        return generated

    generated = in_a_request(request)
    # Another request cannot reuse it: there it is a client's value like any other.
    assert in_a_request(lambda: resolve(generated)) != generated


def test_a_task_that_outlives_a_request_keeps_only_its_latest_ids():
    resolve = common_request_processing.resolve_litellm_call_id

    def worker():
        ids = [resolve(None) for _ in range(50)]
        kept = privacy._GENERATED_CALL_IDS.get()
        assert kept == tuple(ids[-privacy._GENERATED_CALL_IDS_KEPT :])
        # The latest are still the gateway's own; one that fell out is generated again.
        assert resolve(ids[-1]) == ids[-1]
        assert resolve(ids[0]) != ids[0]

    in_a_request(worker)


def test_every_importer_holds_the_patched_function():
    holders = [
        name
        for name, module in list(sys.modules.items())
        if module is not None and name.startswith("litellm.") and "resolve_litellm_call_id" in vars(module)
    ]
    assert {"litellm.proxy.common_request_processing", "litellm.proxy.proxy_server"} <= set(holders)
    assert all(privacy._is_marked(vars(sys.modules[name])["resolve_litellm_call_id"]) for name in holders)
    for module in (proxy_server, common_request_processing):
        assert privacy._is_marked(module.add_litellm_data_to_request)


@pytest.mark.parametrize("value", [CLIENT_TEXT, CLIENT_UUID, 7, None, ["x"]])
def test_request_data_loses_a_call_id_the_gateway_did_not_generate(value):
    def request():
        data = {"model": GROUP, FIELD: value}
        privacy.ignore_client_call_id(data)
        return data

    assert in_a_request(request) == {"model": GROUP}


def test_request_data_keeps_the_id_a_route_generated_for_it():
    def request():
        generated = common_request_processing.resolve_litellm_call_id(CLIENT_UUID)
        data = {"model": GROUP, FIELD: generated}
        privacy.ignore_client_call_id(data)
        common_request_processing.ProxyBaseLLMRequestProcessing(data=data)
        return data, generated

    data, generated = in_a_request(request)
    assert data == {"model": GROUP, FIELD: generated}


def test_the_request_processor_drops_the_body_id_before_anything_reads_it():
    def request():
        for build in (
            lambda body: common_request_processing.ProxyBaseLLMRequestProcessing(body),
            lambda body: common_request_processing.ProxyBaseLLMRequestProcessing(data=body),
        ):
            body = {"model": GROUP, FIELD: BODY_UUID}
            processing = build(body)
            assert FIELD not in body and processing.litellm_call_id is None

    in_a_request(request)


@on_one_loop
async def test_the_pre_call_step_drops_the_body_id_on_any_route():
    """Batch, file and fine-tuning routes hand the body to this step without setting an id first.

    The real step is called, with nothing a request needs: it must have dropped the id before it fails.
    """
    for call in (
        lambda data: litellm_pre_call_utils.add_litellm_data_to_request(data, None, None, None),
        lambda data: proxy_server.add_litellm_data_to_request(
            data=data, request=None, user_api_key_dict=None, proxy_config=None
        ),
    ):
        data = {"model": GROUP, FIELD: BODY_UUID}
        with pytest.raises(Exception):  # noqa: B017, PT011  # whatever the real step raises without a request
            await call(data)
        assert FIELD not in data


@on_one_loop
async def test_a_call_that_fails_before_it_has_an_id_is_logged_under_a_generated_one(gateway):
    """A failure before the pre-call step leaves the body as the request data of the failure log."""
    data = {"model": GROUP, "messages": [{"role": "user", "content": "hi"}], FIELD: BODY_UUID}
    await proxy_server.proxy_logging_obj.post_call_failure_hook(
        request_data=data,
        original_exception=ProxyException(message="no access", type="auth_error", param=None, code=401),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-unit", user_id="u", request_route="/v1/chat/completions"),
        error_type=ProxyErrorTypes.auth_error,
        route="/v1/chat/completions",
    )
    await asyncio.sleep(0.2)
    # LiteLLM set up the failure's logging under an id of its own and wrote it back to the data.
    assert len(gateway.call_ids) == 1 and UUID.fullmatch(gateway.call_ids[0])
    assert data[FIELD] == gateway.call_ids[0] != BODY_UUID
    assert BODY_UUID not in gateway.text()


def test_the_startup_check_passes_and_names_what_is_wrong(monkeypatch):
    assert privacy._call_id_problems(common_request_processing) == []
    privacy.assert_installed()
    # Upstream takes the client's value again: the check fails.
    monkeypatch.setattr(privacy, "generated_call_id", lambda value: True)
    problems = privacy._call_id_problems(common_request_processing)
    assert "a generated call id is not a UUID" in problems
    with pytest.raises(RuntimeError, match="the call id is not the gateway's own"):
        privacy.assert_installed()


def test_the_startup_check_fails_on_an_importer_that_kept_the_original(monkeypatch):
    def original(client_call_id):
        return client_call_id or str(uuid.uuid4())

    monkeypatch.setattr(proxy_server, "resolve_litellm_call_id", original)
    problems = privacy._call_id_problems(common_request_processing)
    assert problems == ["not patched: litellm.proxy.proxy_server.resolve_litellm_call_id"]


def test_the_startup_check_leaves_no_warning_and_no_id_behind(caplog):
    privacy._warned.clear()
    with caplog.at_level(logging.WARNING):
        assert in_a_request(lambda: privacy._call_id_problems(common_request_processing)) == []
    assert not [record for record in caplog.records if "call" in record.getMessage()]
    assert privacy._GENERATED_CALL_IDS.get() == ()


def test_a_client_id_is_named_once_in_a_warning(caplog):
    privacy._warned.clear()
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        for _ in range(3):
            in_a_request(lambda: common_request_processing.resolve_litellm_call_id(CLIENT_TEXT))
            in_a_request(lambda: privacy.ignore_client_call_id({FIELD: CLIENT_TEXT}))
    messages = [record.getMessage() for record in caplog.records if "generates the id" in record.getMessage()]
    assert len(messages) == 2
    assert any(HEADER in message for message in messages) and any(FIELD in message for message in messages)
    assert CLIENT_TEXT not in "\n".join(messages)


def test_the_module_names_the_header_and_the_field_litellm_uses():
    assert (privacy.CALL_ID_HEADER, privacy.CALL_ID_FIELD) == (HEADER, FIELD)
    from litellm.proxy.common_utils.openai_error_payload import LITELLM_CALL_ID_HEADER

    assert LITELLM_CALL_ID_HEADER == HEADER


def test_the_invariant_is_published():
    stated = {invariant.id: invariant.statement for invariant in privacy.INVARIANTS}
    assert "x-litellm-call-id" in stated["call-id-generated"] and "ignored" in stated["call-id-generated"]


# --- What the pinned LiteLLM does with the header: a change there must be looked at. ---

PROXY_SOURCE = Path(proxy_server.__file__).resolve().parent
HEADER_NAMES = ('"x-litellm-call-id"', "LITELLM_CALL_ID_HEADER")
REQUEST_READ = re.compile(r"request\.headers\.get\(\s*(?:\"x-litellm-call-id\"|LITELLM_CALL_ID_HEADER)\s*\)")


def test_litellm_reads_the_request_header_only_through_the_patched_function():
    unguarded = [
        f"{path.relative_to(PROXY_SOURCE)}:{number}"
        for path in sorted(PROXY_SOURCE.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if REQUEST_READ.search(line) and "resolve_litellm_call_id(" not in line
    ]
    assert unguarded == []
    # The token counter takes the header as a parameter and resolves it in the function body.
    declared = [
        path.relative_to(PROXY_SOURCE).as_posix()
        for path in sorted(PROXY_SOURCE.rglob("*.py"))
        if re.search(r"alias=(?:\"x-litellm-call-id\"|LITELLM_CALL_ID_HEADER)", path.read_text(encoding="utf-8"))
    ]
    assert declared == ["proxy_server.py"]


def test_the_billing_modules_do_not_key_on_the_call_id():
    """Gamma charges through the key's spend; measured MCP billing through the tool call's own metadata."""
    for name in (
        "kubetee_gamma_gateway.py",
        "kubetee_mcp_provider_costs.py",
        "kubetee_proof.py",
        "kubetee_attestation.py",
    ):
        source = (OVERLAY / name).read_text(encoding="utf-8")
        assert FIELD not in source and HEADER not in source, name
