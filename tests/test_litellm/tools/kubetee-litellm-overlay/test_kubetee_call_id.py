# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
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
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_privacy as privacy  # noqa: E402

privacy.install_on_import()

import httpx  # noqa: E402
from fastapi import HTTPException  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.exceptions import ModifyResponseException  # noqa: E402
from litellm.litellm_core_utils.litellm_logging import Logging as logging_class  # noqa: E402, N813
from litellm.proxy import common_request_processing, litellm_pre_call_utils, proxy_server  # noqa: E402
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth  # noqa: E402
from litellm.proxy.hooks import proxy_track_cost_callback  # noqa: E402
from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pass_through_module  # noqa: E402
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
    ``failed``: the call id in the request data that the proxy's failure logging got.
    ``failure_rows``: the spend-log row of each failed call, built by the same row function from
    what the failure logging hands to the database writer. ``lines``: the log lines of LiteLLM's
    loggers.
    """

    def __init__(self) -> None:
        self.call_ids: list[str] = []
        self.rows: list[dict] = []
        self.failed: list[object] = []
        self.failure_rows: list[dict] = []
        self.lines: list[str] = []

    def stored_ids(self) -> set[object]:
        rows = [*self.rows, *self.failure_rows]
        return {*self.call_ids, *(row["litellm_call_id"] for row in rows), *self.failed}

    def text(self) -> str:
        return "\n".join([*self.lines, json.dumps([self.rows, self.failure_rows, self.failed], default=str)])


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

    # The row of a failed call: built by the same row function from what the failure logging would write.
    write_failure_rows = db_logger._write_failure_spend_rows

    async def records_failure_rows(self, **kwargs):
        seen.failure_rows.extend(
            spend_tracking_utils.get_logging_payload(
                kwargs=dict(row_kwargs),
                response_obj=kwargs["original_exception"],
                start_time=kwargs["start_time"],
                end_time=datetime.now(),
            )
            for _, row_kwargs in kwargs["spend_rows"]
        )
        return await write_failure_rows(self, **kwargs)

    monkeypatch.setattr(db_logger, "_write_failure_spend_rows", records_failure_rows)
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


# A marker in every place of a body that could be read as a call id.
NESTED = {
    FIELD: "KTM-top",
    "litellm_params": {FIELD: "KTM-params", "metadata": {FIELD: "KTM-params-metadata"}},
    "metadata": {FIELD: "KTM-metadata"},
    "litellm_metadata": {FIELD: "KTM-litellm-metadata"},
    "proxy_server_request": {"body": {FIELD: "KTM-request-body"}},
    "standard_logging_object": {"id": "KTM-logged-id", FIELD: "KTM-logged-call-id", "trace_id": "KTM-logged-trace"},
}
MARKER = re.compile(r"KTM-[a-z-]+")
WAYS_TO_FAIL_OR_NOT = {
    # Refused before LiteLLM sets up a call, and not as a proxy-only error: the body is the row's data.
    "fine-tuning, refused": ("/v1/fine_tuning/jobs", {"model": GROUP, "training_file": "file-1"}, 500),
    # Refused by the common processor before its pre-call step: a proxy-only error, logged under a new id.
    "chat, refused before the pre-call step": ("/v1/chat/completions", {**chat(), "model": 5}, 400),
    "chat, the backend fails": ("/v1/chat/completions", chat("fail"), 400),
    "chat, succeeds": ("/v1/chat/completions", chat(), 200),
}


@on_one_loop
@pytest.mark.parametrize("case", WAYS_TO_FAIL_OR_NOT)
async def test_no_nested_field_of_the_body_becomes_the_stored_id(gateway, case):
    """The row falls back to ``litellm_params.litellm_call_id`` when the call has no id: that is the body's.

    The other places are not read as an id by the row function at this pin; the test holds them to it.
    """
    path, body, status = WAYS_TO_FAIL_OR_NOT[case]
    response = await post(path, {**body, **NESTED})
    assert response.status_code == status, response.text
    rows = [*gateway.rows, *gateway.failure_rows]
    assert len(rows) == 1, rows
    assert MARKER.findall(json.dumps(rows, default=str)) == []
    assert MARKER.findall(gateway.text()) == []
    assert MARKER.findall(json.dumps(dict(response.headers))) == []
    stored = rows[0]["litellm_call_id"]
    assert UUID.fullmatch(stored), stored
    if case == "fine-tuning, refused":
        # LiteLLM set up no call. The failure is logged under an id the gateway generated in place of the body's.
        assert gateway.call_ids == [] and gateway.failed == [stored]
    else:
        assert gateway.stored_ids() == {stored}
        assert response.headers.get(HEADER) in (stored, None)


@on_one_loop
async def test_an_id_only_under_litellm_params_leaves_the_failure_as_for_a_body_without_one(gateway):
    """Before, the row of a call refused before LiteLLM set it up took this id: any text, of any length."""
    body = {"model": GROUP, "training_file": "file-1"}
    plain = await post("/v1/fine_tuning/jobs", body)
    sent = await post("/v1/fine_tuning/jobs", {**body, "litellm_params": {FIELD: CLIENT_TEXT}})
    assert (plain.status_code, sent.status_code) == (500, 500)
    assert [row["litellm_call_id"] for row in gateway.failure_rows] == [None, None]
    assert CLIENT_TEXT not in gateway.text()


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


@pytest.mark.parametrize("value", [CLIENT_TEXT, CLIENT_UUID, 7, None])
def test_request_data_loses_a_call_id_under_litellm_params(value):
    def request():
        data = {"model": GROUP, "litellm_params": {FIELD: value, "api_base": "x"}}
        privacy.ignore_client_call_id(data)
        return data

    assert in_a_request(request) == {"model": GROUP, "litellm_params": {"api_base": "x"}}


@pytest.mark.parametrize("params", [None, "text", [FIELD], {"metadata": {FIELD: CLIENT_TEXT}}])
def test_request_data_with_other_litellm_params_is_left_as_it_is(params):
    data = {"model": GROUP, "litellm_params": params}
    in_a_request(lambda: privacy.ignore_client_call_id(data))
    assert data == {"model": GROUP, "litellm_params": params}


def set_up_call(call_id: str):
    """The logging object LiteLLM sets up for a call, as the proxy does."""
    logging_obj, _ = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        litellm_call_id=call_id,
        model=GROUP,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert logging_obj.litellm_call_id == call_id
    return logging_obj


def test_request_data_keeps_the_id_of_the_call_litellm_set_up_for_it():
    """A call's id stays its own after its context generated many more (sub-requests of one task do)."""
    resolve = common_request_processing.resolve_litellm_call_id

    def request():
        own = resolve(None)
        logging_obj = set_up_call(own)
        later = [resolve(None) for _ in range(3 * privacy._GENERATED_CALL_IDS_KEPT)]
        assert not privacy.generated_call_id(own) and privacy.generated_call_id(later[-1])
        data = {"model": GROUP, FIELD: own, "litellm_params": {FIELD: own}, "litellm_logging_obj": logging_obj}
        privacy.ignore_client_call_id(data)
        assert data[FIELD] == own and data["litellm_params"] == {FIELD: own}
        # Without the call's logging object the id is no longer known as the gateway's, and is removed.
        bare = {"model": GROUP, FIELD: own}
        privacy.ignore_client_call_id(bare)
        assert bare == {"model": GROUP}

    in_a_request(request)


def test_only_a_real_logging_object_with_the_same_id_vouches_for_an_id():
    logging_obj = in_a_request(lambda: set_up_call(str(uuid.uuid4())))

    class LooksLikeOne:
        litellm_call_id = CLIENT_TEXT

    for vouching, sent in (
        ({FIELD: CLIENT_TEXT}, CLIENT_TEXT),  # what a JSON body can hold
        (LooksLikeOne(), CLIENT_TEXT),
        (logging_obj, CLIENT_TEXT),  # a real one, for another id
        (None, logging_obj.litellm_call_id),
    ):
        data = {FIELD: sent, "litellm_params": {FIELD: sent}, "litellm_logging_obj": vouching}
        in_a_request(lambda: privacy.ignore_client_call_id(data))  # noqa: B023  # called in the loop
        assert data == {"litellm_params": {}, "litellm_logging_obj": vouching}


def test_a_failed_calls_data_gets_a_generated_id_in_place_of_one_that_is_not_its_own():
    """Where a failure is logged LiteLLM does not always give an id: the gateway does, so the row keeps one."""

    def request():
        data = {"model": GROUP, FIELD: CLIENT_TEXT, "litellm_params": {FIELD: CLIENT_UUID}}
        privacy.ignore_client_call_id(data, replace=True)
        generated = data[FIELD]
        assert UUID.fullmatch(generated) and privacy.generated_call_id(generated)
        assert data == {"model": GROUP, FIELD: generated, "litellm_params": {}}
        # Asked again (LiteLLM's failure logging runs more than one hook over the same data): unchanged.
        privacy.ignore_client_call_id(data, replace=True)
        assert data[FIELD] == generated
        # Data without an id is left without one.
        bare = {"model": GROUP}
        privacy.ignore_client_call_id(bare, replace=True)
        assert bare == {"model": GROUP}

    in_a_request(request)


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


def test_the_startup_check_fails_when_litellm_params_keeps_a_clients_id(monkeypatch):
    ignore = privacy.ignore_client_call_id

    def top_level_only(data, **how):
        params = data.pop("litellm_params", None)
        ignore(data, **how)
        if params is not None:
            data["litellm_params"] = params

    monkeypatch.setattr(privacy, "ignore_client_call_id", top_level_only)
    problems = privacy._call_id_problems(common_request_processing)
    assert problems == [
        "a client's id stays in litellm_params of the request data",
        "a failed call keeps a client's id",
    ]
    # A failure hook that removes the id, as it did before, would leave some failures without one.
    monkeypatch.setattr(privacy, "ignore_client_call_id", lambda data, **how: ignore(data))
    assert privacy._call_id_problems(common_request_processing) == ["a failed call keeps a client's id"]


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


def test_an_ignored_id_is_named_once_in_a_warning_that_is_true_of_it(caplog):
    privacy._warned.clear()
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        for _ in range(3):
            in_a_request(lambda: common_request_processing.resolve_litellm_call_id(CLIENT_TEXT))
            in_a_request(lambda: privacy.ignore_client_call_id({FIELD: CLIENT_TEXT}))
            in_a_request(lambda: privacy.ignore_client_call_id({"litellm_params": {FIELD: CLIENT_TEXT}}))
    messages = [record.getMessage() for record in caplog.records if "generates the id" in record.getMessage()]
    assert len(messages) == 3
    assert CLIENT_TEXT not in "\n".join(messages)
    # The header is always a client's. A field in request data can also be one LiteLLM set itself.
    header, field, nested = messages
    assert header.startswith(f"kubetee_privacy: request header {HEADER} sent by a client is ignored")
    assert field.startswith(f"kubetee_privacy: {FIELD} in request data is not used")
    assert nested.startswith(f"kubetee_privacy: litellm_params.{FIELD} in request data is not used")
    for message in (field, nested):
        assert "a client sent it, or LiteLLM set it" in message and "sent by a client is ignored" not in message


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
    ):
        source = (OVERLAY / name).read_text(encoding="utf-8")
        assert FIELD not in source and HEADER not in source, name


def test_attestation_reads_the_call_id_only_for_the_refusal_mark_and_the_provider_evidence():
    """The fresh-mint refusal mark and the evidence of an outside provider's TEE are kept by the gateway-generated
    call id; nothing else there reads it."""
    lines = (OVERLAY / "kubetee_attestation.py").read_text(encoding="utf-8").splitlines()
    code = [n for n, line in enumerate(lines) if (FIELD in line or HEADER in line) and not line.lstrip().startswith("#")]
    starts = [lines[max(n for n in range(at) if lines[n].startswith(("def ", "async def ")))] for at in code]
    assert [start.split("(")[0] for start in starts] == [
        "def _refusal_key", "def _follow_stream", "async def _backend_identity_headers"]
    # And only the mark's own two functions use that helper.
    callers = [n for n, line in enumerate(lines) if "_refusal_key" in line and not line.lstrip().startswith("#")]
    assert len(callers) == 3
    enclosing = {lines[max(m for m in range(n + 1) if lines[m].startswith("def "))].split("(")[0] for n in callers}
    assert enclosing == {"def _refusal_key", "def _mark_mint_refused", "def _take_mint_refused"}


# --- The generic pass-through: its id is made by the route, not by the header function. ---

PASS_PATH = "/kubetee-test-pass"


@pytest.fixture
async def pass_through(gateway, monkeypatch):
    """A pass-through endpoint to the local backend. ``handed``: what each call gave its success callbacks."""
    module = pass_through_module
    await module.initialize_pass_through_endpoints(
        [
            {
                "path": PASS_PATH,
                "target": f"{proxy_server.llm_router.model_list[0]['litellm_params']['api_base']}/chat/completions",
                "headers": {"Authorization": "Bearer sk-unit-test-backend"},
                "auth": True,
            }
        ]
    )
    gateway.handed = []
    succeeded = logging_class.async_success_handler

    async def records_what_callbacks_get(self, *args, **kwargs):
        gateway.handed.append(dict(self.model_call_details))
        return await succeeded(self, *args, **kwargs)

    monkeypatch.setattr(logging_class, "async_success_handler", records_what_callbacks_get)
    yield gateway
    await module.initialize_pass_through_endpoints([])


def refuse_before_the_call(monkeypatch, refusal):
    """A pre-call check of the proxy (a rate limit, a budget, a guardrail) refuses the request.

    It runs where the real ones do: after the route set up its call, before it takes LiteLLM's
    parameters, the call id among them, out of the body.
    """

    async def pre_call_hook(*args, **kwargs):
        raise refusal(kwargs["data"])

    monkeypatch.setattr(proxy_server.proxy_logging_obj, "pre_call_hook", pre_call_hook)


def rate_limited(data):
    return HTTPException(status_code=429, detail="rate limited")


def answered_by_a_guardrail(data):
    return ModifyResponseException(
        message="blocked", model=GROUP, request_data=data, guardrail_name="unit-test", log_as_failure=True
    )


def answered_by_a_guardrail_that_copies_the_request(data):
    """Without the call's logging object: the route's own id is then all that names the call."""
    return answered_by_a_guardrail({key: value for key, value in data.items() if key != "litellm_logging_obj"})


CLIENT_ID_IN_A_PASS_THROUGH = {FIELD: CLIENT_TEXT, "litellm_params": {FIELD: CLIENT_UUID}}


@on_one_loop
async def test_a_pass_through_call_hands_its_callbacks_the_route_id_and_no_id_of_the_client(pass_through):
    response = await post(PASS_PATH, {**chat(), **CLIENT_ID_IN_A_PASS_THROUGH}, {HEADER: BODY_UUID})
    assert response.status_code == 200, response.text
    answered = response.headers[HEADER]
    assert UUID.fullmatch(answered) and answered not in CLIENT_VALUES
    (handed,) = pass_through.handed
    assert handed[FIELD] == answered
    # Before, the body's id travelled to every callback as litellm_params.litellm_call_id.
    assert FIELD not in handed["litellm_params"]
    assert CLIENT_TEXT not in json.dumps(handed["litellm_params"], default=str)
    assert not any(value in pass_through.text() for value in CLIENT_VALUES)
    # The row LiteLLM's row function builds from what the callbacks got.
    row = spend_tracking_utils.get_logging_payload(
        kwargs=handed, response_obj=response.json(), start_time=datetime.now(), end_time=datetime.now()
    )
    assert row["litellm_call_id"] == answered
    assert not any(value in json.dumps(row, default=str) for value in CLIENT_VALUES)


@on_one_loop
@pytest.mark.parametrize(
    ("refusal", "status"),
    [
        (rate_limited, 429),
        (answered_by_a_guardrail, 200),
        (answered_by_a_guardrail_that_copies_the_request, 200),
    ],
)
async def test_a_refused_pass_through_call_is_logged_under_the_id_it_is_answered_with(
    pass_through, monkeypatch, refusal, status
):
    """The body still holds the client's id when a pre-call check refuses: the row gets the route's id."""
    refuse_before_the_call(monkeypatch, refusal)
    response = await post(PASS_PATH, {**chat(), **CLIENT_ID_IN_A_PASS_THROUGH}, {HEADER: BODY_UUID})
    assert response.status_code == status, response.text
    answered = response.headers[HEADER]
    assert UUID.fullmatch(answered) and answered not in CLIENT_VALUES
    assert [row["litellm_call_id"] for row in pass_through.failure_rows] == [answered]
    assert pass_through.failed == [answered]
    assert not any(value in pass_through.text() for value in CLIENT_VALUES)


@on_one_loop
async def test_a_refused_pass_through_call_without_a_client_id_is_logged_as_before(pass_through, monkeypatch):
    """LiteLLM writes that failure row without a call id: unchanged."""
    refuse_before_the_call(monkeypatch, rate_limited)
    response = await post(PASS_PATH, chat())
    assert response.status_code == 429 and UUID.fullmatch(response.headers[HEADER])
    assert [row["litellm_call_id"] for row in pass_through.failure_rows] == [None]


def test_a_failed_calls_data_gets_the_id_of_the_call_litellm_set_up_for_it():
    """Not a new one: the call has an id, the one its response header answers with."""
    logging_obj = in_a_request(lambda: set_up_call(str(uuid.uuid4())))

    def request():
        data = {FIELD: CLIENT_TEXT, "litellm_params": {FIELD: CLIENT_UUID}, "litellm_logging_obj": logging_obj}
        privacy.ignore_client_call_id(data, replace=True)
        assert data == {FIELD: logging_obj.litellm_call_id, "litellm_params": {}, "litellm_logging_obj": logging_obj}
        # Where request data comes in the field is removed all the same: LiteLLM gives the call its id there.
        arriving = {FIELD: CLIENT_TEXT, "litellm_logging_obj": logging_obj}
        privacy.ignore_client_call_id(arriving)
        assert arriving == {"litellm_logging_obj": logging_obj}

    in_a_request(request)


def test_the_id_of_a_call_litellm_sets_up_is_the_gateways_own_in_that_request():
    """A route that makes the id itself (the generic pass-through, an MCP operation) asks no function for it."""
    made_by_a_route = str(uuid.uuid4())

    def request():
        assert not privacy.generated_call_id(made_by_a_route)
        set_up_call(made_by_a_route)
        assert privacy.generated_call_id(made_by_a_route)
        # The route's failure data names the call by that id, with or without the logging object.
        data = {FIELD: made_by_a_route}
        privacy.ignore_client_call_id(data, replace=True)
        assert data == {FIELD: made_by_a_route}
        # Set up twice under one id (a retry): recorded once.
        set_up_call(made_by_a_route)
        assert privacy._GENERATED_CALL_IDS.get().count(made_by_a_route) == 1

    in_a_request(request)
    # Another request cannot use it.
    assert not in_a_request(lambda: privacy.generated_call_id(made_by_a_route))


@pytest.mark.parametrize(
    ("holder", "name", "check"),
    [
        (logging_class, "__init__", "generated call id (call set up)"),
        (
            pass_through_module.HttpPassThroughEndpointHelpers,
            "init_kwargs_for_pass_through_endpoint",
            "generated call id (pass-through, init_kwargs_for_pass_through_endpoint)",
        ),
        (
            pass_through_module.HttpPassThroughEndpointHelpers,
            "_init_kwargs_for_pass_through_endpoint",
            "generated call id (pass-through, _init_kwargs_for_pass_through_endpoint)",
        ),
    ],
)
def test_the_startup_check_fails_without_the_patch_of_a_call_set_up_or_of_the_pass_through(
    monkeypatch, holder, name, check
):
    patched = getattr(holder, name)
    assert privacy._is_marked(patched)
    original = patched.__wrapped__
    monkeypatch.setattr(holder, name, original if name == "__init__" else staticmethod(original))
    with pytest.raises(RuntimeError, match=re.escape(check)):
        privacy.assert_installed()
