"""A request names at most 100 of each thing that only the gateway reads (kubetee_request_entries).

The first part calls the module's own functions, and the functions of LiteLLM as the module wraps them. The second
runs the real proxy application under uvicorn in a process of its own, with every overlay hook as ``sitecustomize``
installs them, and sends each list at the limit and one over it three ways: with a usable key, signed with a
hotkey, and without a key. The same process then sends what the OpenAI and the Anthropic libraries send, which must
not be refused. It refuses every connection that does not go to this machine.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

OVERLAY = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_request_entries as entries  # noqa: E402

# As sitecustomize does at the start of the gateway, before anything of LiteLLM's proxy is imported: the first
# part calls LiteLLM's functions as the gateway has them. A second registration finds them wrapped and leaves them.
entries.install_on_import()

MOST = entries.MAX_ENTRIES
SENTENCE = "This request has {count} entries in {where}. The gateway accepts at most 100."


def _strings(count):
    return [f"{number:07d}" for number in range(count)]


# --- counting -------------------------------------------------------------------------------------


def test_the_limit_is_one_number():
    assert entries.MAX_ENTRIES == 100
    assert entries.MAX_ENTRIES_IN_ALL == 1000
    assert entries.sentence("'tags'", 101) == SENTENCE.format(count=101, where="'tags'")


@pytest.mark.parametrize(
    ("body", "where"),
    [
        (lambda n: {"tags": _strings(n)}, "'tags'"),
        (lambda n: {"tags": [{"a": number} for number in range(n)]}, "'tags'"),
        (lambda n: {"guardrails": _strings(n)}, "'guardrails'"),
        (lambda n: {"fallbacks": _strings(n)}, "'fallbacks'"),
        (lambda n: {"fallbacks": [{"model": name} for name in _strings(n)]}, "'fallbacks'"),
        (lambda n: {"model": _strings(n)}, "'model'"),
        (lambda n: {"model": ",".join(_strings(n))}, "'model'"),
        (lambda n: {"model": [",".join(_strings(n))]}, "'model'"),
        (lambda n: {"model": [",".join(_strings(n)[:40]), *_strings(n)[40:]]}, "'model'"),
        (lambda n: {"model": {",".join(_strings(n)[:40]), *_strings(n)[40:]}}, "'model'"),
        (lambda n: {"target_model_names": [",".join(_strings(n)[:40]), None, *_strings(n)[40:]]}, "'target_model_names'"),
        (lambda n: {"target_model_names": ",".join(_strings(n))}, "'target_model_names'"),
        (lambda n: {"target_model_names": _strings(n)}, "'target_model_names'"),
        (lambda n: {"metadata": {"tags": _strings(n)}}, "'metadata.tags'"),
        (lambda n: {"metadata": {"guardrails": _strings(n)}}, "'metadata.guardrails'"),
        (lambda n: {"litellm_metadata": {"tags": _strings(n)}}, "'litellm_metadata.tags'"),
        (lambda n: {"litellm_metadata": {"guardrails": _strings(n)}}, "'litellm_metadata.guardrails'"),
        (lambda n: {"metadata": json.dumps({"tags": _strings(n)})}, "'metadata.tags'"),
        (lambda n: {"litellm_metadata": json.dumps({"guardrails": _strings(n)})}, "'litellm_metadata.guardrails'"),
    ],
)
def test_a_list_of_the_body_may_have_100_entries_and_not_101(body, where):
    assert entries.body_excess(body(MOST)) is None
    assert entries.body_excess(body(MOST + 1)) == (where, MOST + 1)


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "user", "content": "x"}] * 5000},
        {"tools": [{"type": "function", "function": {"name": f"f{number}"}} for number in range(5000)]},
        {"stop": _strings(5000)},
        {"input": _strings(5000)},
        {"input": [[1, 2]] * 5000},
        {"prompt": _strings(5000)},
        {"documents": _strings(5000)},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}] * 5000}]},
        {"logit_bias": {str(number): 1 for number in range(5000)}},
        {"metadata": {f"k{number}": "v" for number in range(5000)}},
        {"metadata": "a text, with commas" + ", and more" * 500},
        {"metadata": json.dumps({"note": _strings(5000)})},
        {"model": "one-model", "tags": "a,b" * 5000, "guardrails": "a", "fallbacks": None},
        {},
        None,
        [],
        "text",
    ],
)
def test_what_goes_to_a_provider_and_what_is_no_list_is_not_counted(body):
    assert entries.body_excess(body) is None


def _scope(headers=(), query=b""):
    return {"type": "http", "path": "/v1/chat/completions", "http_version": "1.1", "headers": list(headers),
            "query_string": query}


def test_the_head_of_a_request_may_have_100_of_each_and_not_101():
    field = (b"x-a", b"1")
    tags = lambda count: [(b"X-LiteLLM-Tags", b",".join(b"t%d" % number for number in range(count)))]  # noqa: E731
    query = lambda count: b"&".join(b"k%d=1" % number for number in range(count))  # noqa: E731
    assert entries.head_excess(_scope([field] * MOST, query(MOST))) is None
    assert entries.head_excess(_scope(tags(MOST))) is None
    assert entries.head_excess(_scope([field] * (MOST + 1))) == ("its header fields", MOST + 1)
    assert entries.head_excess(_scope([field], query(MOST + 1))) == ("its query string", MOST + 1)
    assert entries.head_excess(_scope(tags(MOST + 1))) == ("the header 'x-litellm-tags'", MOST + 1)
    # The same header sent twice is one list, and an empty piece of a query string is no parameter.
    assert entries.head_excess(_scope(tags(60) + tags(41))) == ("the header 'x-litellm-tags'", 101)
    assert entries.head_excess(_scope(query=b"&" * 200 + query(MOST))) is None
    assert entries.head_excess(_scope(query=b"a=" + b"x" * 1000)) is None
    assert entries.head_excess({"type": "http"}) is None


def test_a_blank_value_in_the_query_string_is_a_name_as_the_application_reads_it():
    """LiteLLM keeps a parameter without a value, so the count keeps it too."""
    names = _joined(MOST).decode()
    where = "the parameter 'model' of its query string"
    assert entries.head_excess(_scope(query=f"model={names}".encode())) is None
    assert entries.head_excess(_scope(query=f"model={names}&model=".encode())) == (where, MOST + 1)
    assert entries.head_excess(_scope(query=f"model=&model={names}".encode())) == (where, MOST + 1)
    assert entries.head_excess(_scope(query=f"model&model={names}".encode())) == (where, MOST + 1)
    # A blank value of another parameter is no model name.
    assert entries.head_excess(_scope(query=f"model={names}&other=&target_model_names=".encode())) is None
    blanks = "&".join(["model="] * 59 + ["target_model_names="] * 40)
    assert entries.head_excess(_scope(query=(blanks + "&x=" + "," * 10).encode())) is None
    # 98 blank values and one with three names.
    assert entries.head_excess(_scope(query=("&".join(["model="] * 98) + "&x=,&model=a,b,c").encode())) == (where, 101)
    assert entries.head_excess(_scope(query=("&".join(["model="] * 98) + "&x=,&model=a,b").encode())) is None


# --- the path -------------------------------------------------------------------------------------

SEGMENTS = entries.MAX_SEGMENTS
LONGEST = entries.MAX_PATH
PATH_SENTENCE = "This request has {count} {what} in its path. The gateway accepts at most {limit}."


def _path(path, kind="http"):
    return {"type": kind, "path": path, "raw_path": path.encode(), "http_version": "1.1", "headers": [],
            "query_string": b""}


def test_the_limits_of_a_path_are_three_numbers():
    assert (entries.MAX_SEGMENTS, entries.MAX_PATH, entries.MAX_ENTRIES) == (32, 8192, 100)


@pytest.mark.parametrize(
    ("path", "excess"),
    [
        ("/mcp/" + "a/" * (SEGMENTS - 2) + "b", None),
        ("/mcp/" + "a/" * (SEGMENTS - 1) + "b", ("segments", SEGMENTS + 1, SEGMENTS)),
        ("/" * SEGMENTS, None),
        ("/" * (SEGMENTS + 1), ("segments", SEGMENTS + 1, SEGMENTS)),
        ("/mcp/" + ",".join(["a"] * MOST), None),
        ("/mcp/" + ",".join(["a"] * (MOST + 1)), ("names", MOST + 1, MOST)),
        ("/mcp/a" + "," * MOST, ("names", MOST + 1, MOST)),
        ("/v1/files/" + "a" * (LONGEST - 10), None),
        ("/v1/files/" + "a" * (LONGEST - 9), ("characters", LONGEST + 1, LONGEST)),
        # Counted in characters of the decoded path, whatever their size in bytes.
        ("/v1/files/" + "\u00e9" * (LONGEST - 10), None),
        # The length first, then the segments, then the names.
        ("/v1/files/" + "a" * LONGEST + "/b,c" * MOST, ("characters", LONGEST + 10 + 4 * MOST, LONGEST)),
        ("/v1/files" + "/b,c" * MOST, ("segments", MOST + 2, SEGMENTS)),
        ("/v1/chat/completions", None),
        ("", None),
    ],
    ids=lambda value: None if isinstance(value, str) else str(value),
)
def test_a_path_may_have_32_segments_100_names_and_8192_characters_and_not_one_more(path, excess):
    assert entries.path_excess(_path(path)) == excess
    assert entries.path_excess(_path(path, "websocket")) == excess


def test_a_scope_without_a_path_and_a_query_string_are_not_counted_as_a_path():
    assert entries.path_excess({"type": "lifespan"}) is None
    assert entries.path_excess({"type": "http", "path": None}) is None
    long_query = {**_path("/v1/files"), "query_string": b"a=" + b"/,b" * 200}
    assert entries.path_excess(long_query) is None and entries.head_excess(long_query) is None


@pytest.mark.parametrize("kind", ["http", "websocket"])
@pytest.mark.parametrize(
    ("path", "what", "count", "limit"),
    [
        ("/v1/files/" + "a/" * 30, "segments", 33, SEGMENTS),
        ("/mcp/" + "name-4711," * 200, "names", 201, MOST),
        ("/v1/files/" + "secret-4711" * 800, "characters", 8810, LONGEST),
    ],
    ids=["segments", "names", "characters"],
)
def test_a_path_over_a_limit_is_refused_with_a_short_400_that_does_not_repeat_it(kind, path, what, count, limit):
    scope = {**_path(path, kind), "extensions": {"websocket.http.response": {}}}
    sent, reached = asyncio.run(_answer(scope))
    assert not reached
    start, content = ("websocket.http.response.start", "websocket.http.response.body") if kind == "websocket" else (
        "http.response.start", "http.response.body")
    assert [message["type"] for message in sent] == [start, content]
    assert sent[0]["status"] == 400
    answer = json.loads(sent[1]["body"])
    message = PATH_SENTENCE.format(count=count, what=what, limit=limit)
    assert answer == {"error": {"message": message, "type": "invalid_request_error", "param": "path", "code": "400"}}
    assert len(sent[1]["body"]) < 200 and b"4711" not in sent[1]["body"] and b"a/a" not in sent[1]["body"]
    assert int(dict(sent[0]["headers"])[b"content-length"]) == len(sent[1]["body"])


def test_a_websocket_whose_server_cannot_answer_before_accepting_is_closed_without_being_accepted():
    sent, reached = asyncio.run(_answer(_path("/v1/realtime" + "/a" * 40, "websocket")))
    assert not reached and sent == [{"type": "websocket.close", "code": 1008}]
    sent, reached = asyncio.run(_answer(_path("/v1/realtime", "websocket")))
    assert reached


def test_a_refused_path_is_answered_in_the_error_shape_of_how_it_begins_and_nothing_reads_the_rest(monkeypatch):
    from litellm.proxy.common_utils import anthropic_error_payload

    seen = []
    real = anthropic_error_payload.route_error_content

    def route_error_content(scope, *rest):
        seen.append(scope["path"])
        return real(scope, *rest)

    monkeypatch.setattr(anthropic_error_payload, "route_error_content", route_error_content)
    sent, _ = asyncio.run(_answer(_path("/anthropic/" + "a" * 9000)))
    message = PATH_SENTENCE.format(count=9000 + 11, what="characters", limit=LONGEST)
    assert json.loads(sent[1]["body"]) == {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    sent, _ = asyncio.run(_answer(_path("/v1/messages" + "/a" * 40)))
    assert "param" in json.loads(sent[1]["body"])["error"]
    assert [len(path) for path in seen] == [256, 92]


def test_the_path_is_counted_before_the_rest_of_the_head_and_logged_without_the_request(caplog):
    entries._logged_at.clear()
    caplog.set_level(logging.WARNING, logger="kubetee.request_entries")
    scope = {**_path("/v1/files/" + "secret-4711/" * 40), "headers": [(b"x-a", b"1")] * 150}
    sent, _ = asyncio.run(_answer(scope))
    assert json.loads(sent[1]["body"])["error"]["param"] == "path"
    assert [record.getMessage() for record in caplog.records] == [
        "refused a request with more than 32 entries in its path"
    ]
    entries._logged_at.clear()


def _joined(count, between=b","):
    return between.join(b"m%d" % number for number in range(count))


@pytest.mark.parametrize(
    ("head", "where"),
    [
        (lambda n: _scope([(b"X-LiteLLM-Model", _joined(n))]), "the header 'x-litellm-model'"),
        (lambda n: _scope([(b"x-litellm-model", _joined(n - 50)), (b"x-litellm-model", _joined(50))]),
         "the header 'x-litellm-model'"),
        (lambda n: _scope(query=b"model=" + _joined(n)), "the parameter 'model' of its query string"),
        (lambda n: _scope(query=b"a=1&MODEL=" + _joined(n) + b"&b=2"), "the parameter 'model' of its query string"),
        (lambda n: _scope(query=b"model=" + _joined(n, b"%2C")), "the parameter 'model' of its query string"),
        (lambda n: _scope(query=b"model=" + _joined(n, b"%2c")), "the parameter 'model' of its query string"),
        (lambda n: _scope(query=b"m%6Fdel=" + _joined(n)), "the parameter 'model' of its query string"),
        (lambda n: _scope(query=b"model=" + _joined(n - 50) + b"&model=" + _joined(50)),
         "the parameter 'model' of its query string"),
        (lambda n: _scope(query=b"target_model_names=" + _joined(n)),
         "the parameter 'target_model_names' of its query string"),
        (lambda n: _scope(query=b"Target_Model_Names=" + _joined(n)),
         "the parameter 'target_model_names' of its query string"),
    ],
)
def test_the_model_names_in_the_head_of_a_request_may_be_100_and_not_101(head, where):
    assert entries.head_excess(head(MOST)) is None
    assert entries.head_excess(head(MOST + 1)) == (where, MOST + 1)


def test_commas_in_other_parts_of_the_head_are_no_model_names():
    assert entries.head_excess(_scope([(b"accept", _joined(200))], b"include=" + _joined(200))) is None
    assert entries.head_excess(_scope(query=b"models=" + _joined(200) + b"&model=one")) is None


def test_the_refusal_names_the_list_in_param_for_a_head_as_for_a_body():
    """The members and the values LiteLLM gives the refusal of a body are those of a refused head."""
    places = {
        "its header fields": "headers",
        "its query string": "query",
        "the header 'x-litellm-tags'": "x-litellm-tags",
        "the header 'x-litellm-model'": "x-litellm-model",
        "the parameter 'model' of its query string": "model",
        "the parameter 'target_model_names' of its query string": "target_model_names",
        "'tags'": "tags",
        "'metadata.guardrails'": "metadata.guardrails",
        "its tags": "tags",
        "its guardrails": "guardrails",
        "its model names": "model",
    }
    for where, named in places.items():
        assert entries.param(where) == named
        of_a_body = entries.refusal(where, 101).to_dict()
        assert of_a_body == {"message": SENTENCE.format(count=101, where=where), "type": "invalid_request_error",
                             "param": named, "code": "400"}
    heads = {
        "its header fields": _scope([(b"x-a", b"1")] * 101),
        "its query string": _scope(query=b"&".join([b"a=1"] * 101)),
        "the header 'x-litellm-tags'": _scope([(b"x-litellm-tags", _joined(101))]),
        "the header 'x-litellm-model'": _scope([(b"x-litellm-model", _joined(101))]),
        "the parameter 'model' of its query string": _scope(query=b"model=" + _joined(101)),
    }
    for where, scope in heads.items():
        sent, _ = asyncio.run(_answer(scope))
        assert json.loads(sent[1]["body"]) == {"error": entries.refusal(where, 101).to_dict()}


def test_a_refusal_is_logged_once_a_minute_for_each_list_and_without_the_request(caplog, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(entries.time, "monotonic", lambda: now[0])
    entries._logged_at.clear()
    caplog.set_level(logging.WARNING, logger="kubetee.request_entries")
    for _ in range(50):
        entries.refusal("'tags'", 4711)
        asyncio.run(_answer(_scope([(b"x-secret-4711", b"1")] * 150)))
    assert sorted(record.getMessage() for record in caplog.records) == [
        "refused a request with more than 100 entries in 'tags'",
        "refused a request with more than 100 entries in its header fields",
    ]
    assert "4711" not in caplog.text
    now[0] += 59
    entries.refusal("'tags'", 101)
    assert len(caplog.records) == 2
    now[0] += 2
    entries.refusal("'tags'", 101)
    assert len(caplog.records) == 3
    entries._logged_at.clear()


async def _answer(scope):
    sent = []
    reached = []

    async def application(_scope, _receive, send):
        reached.append(True)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    async def send(message):
        sent.append(message)

    await entries.RequestEntriesMiddleware(application)(scope, None, send)
    return sent, bool(reached)


@pytest.mark.parametrize(
    ("path", "shape"),
    [
        ("/v1/chat/completions", "openai"),
        ("/v1/embeddings", "openai"),
        ("/v1/messages", "anthropic"),
        ("/anthropic/v1/messages", "anthropic"),
    ],
)
def test_the_head_is_refused_in_the_error_shape_of_the_route(path, shape):
    scope = {**_scope([(b"x-a", b"1")] * 150), "path": path}
    sent, reached = asyncio.run(_answer(scope))
    assert not reached
    assert sent[0]["status"] == 400
    headers = dict(sent[0]["headers"])
    assert headers[b"content-type"] == b"application/json" and headers[b"connection"] == b"close"
    assert int(headers[b"content-length"]) == len(sent[1]["body"])
    answer = json.loads(sent[1]["body"])
    message = SENTENCE.format(count=150, where="its header fields")
    if shape == "anthropic":
        assert answer == {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    else:
        assert answer == {
            "error": {"message": message, "type": "invalid_request_error", "param": "headers", "code": "400"}
        }


def test_a_head_within_the_limit_and_other_kinds_of_connection_pass():
    sent, reached = asyncio.run(_answer(_scope([(b"x-a", b"1")] * MOST)))
    assert reached and sent[0]["status"] == 200
    # HTTP/2 has no Connection header.
    sent, _ = asyncio.run(_answer({**_scope([(b"x-a", b"1")] * 150), "http_version": "2"}))
    assert sent[0]["status"] == 400 and b"connection" not in dict(sent[0]["headers"])
    sent, reached = asyncio.run(_answer({"type": "websocket", "headers": [(b"x-a", b"1")] * 150}))
    assert reached
    sent, reached = asyncio.run(_answer({"type": "lifespan"}))
    assert reached


def test_repeated_model_names_are_removed_as_litellm_removes_them():
    from litellm.proxy.auth import auth_utils

    litellms = getattr(auth_utils._dedupe_model_candidates, "__wrapped__", auth_utils._dedupe_model_candidates)
    assert litellms.__module__ == entries.MODELS_MODULE
    chosen = random.Random(7)
    for _ in range(300):
        names = [chosen.choice(["a", "b", "c", "a/b", "", " a", "A"]) for _ in range(chosen.randrange(0, 12))]
        assert entries.unique_in_order(names) == litellms(names)
        assert entries.unique_in_order(tuple(names)) == litellms(tuple(names))


# --- a body that is read again --------------------------------------------------------------------


def _request(body):
    from starlette.requests import Request

    text = json.dumps(body).encode()

    async def receive():
        return {"type": "http.request", "body": text, "more_body": False}

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"",
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(text)).encode())]}
    return Request(scope, receive), scope


def _refused(call):
    from litellm.proxy._types import ProxyException

    try:
        call()
    except ProxyException as error:
        assert str(error.code) == "400" and error.type == "invalid_request_error"
        return error.message
    return None


def test_a_refused_body_is_refused_at_every_reading():
    """A caller that reads the body ahead of the application and sets the refusal aside does not open the limit."""
    from litellm.proxy.auth import user_api_key_auth as key_check
    from litellm.proxy.common_utils import http_parsing_utils

    request, scope = _request({"model": "m", "tags": _strings(MOST + 1)})
    expected = SENTENCE.format(count=MOST + 1, where="'tags'")
    assert not entries.is_refused(scope)
    for reader in (http_parsing_utils.read_request_body, key_check._read_request_body,
                   http_parsing_utils._read_request_body, http_parsing_utils.read_request_body):
        assert _refused(lambda reader=reader: asyncio.run(reader(request))) == expected
        assert entries.is_refused(scope)


def test_a_body_within_the_limit_is_counted_once_and_not_when_the_gateway_has_added_to_it():
    from litellm.proxy.common_utils import http_parsing_utils

    request, scope = _request({"model": "m", "tags": _strings(MOST)})
    body = asyncio.run(http_parsing_utils.read_request_body(request))
    assert len(body["tags"]) == MOST and not entries.is_refused(scope)
    # LiteLLM adds the tags of the key to the object it keeps with the request.
    body["tags"].append("of-the-key")
    again = asyncio.run(http_parsing_utils.read_request_body(request))
    assert len(again["tags"]) == MOST + 1 and not entries.is_refused(scope)


# --- model names, where LiteLLM collects them -----------------------------------------------------


def _names(count):
    return [f"m{number}" for number in range(count)]


def _held_in_id(names, twice=True):
    text = "litellm_proxy:application/octet-stream;unified_id,abc;target_model_names," + ",".join(names)
    if twice:
        text += ";llm_output_file_id,x;llm_output_file_model_id,y"
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


PLACES = {
    "model": lambda names: ("/v1/chat/completions", {"model": ",".join(names)}, {}),
    "model, a list": lambda names: ("/v1/chat/completions", {"model": names}, {}),
    "model, a list with commas": lambda names: ("/v1/chat/completions", {"model": [",".join(names[:70]), *names[70:]]}, {}),
    "target_model_names": lambda names: ("/v1/chat/completions", {"target_model_names": ",".join(names)}, {}),
    "target_model_names on files": lambda names: ("/v1/files", {"model": names[0], "target_model_names": names[1:]}, {}),
    "session.model": lambda names: ("/v1/realtime/client_secrets", {"session": {"model": ",".join(names)}}, {}),
    "completion.model": lambda names: ("/v1/evals/e1/runs", {"completion": {"model": ",".join(names)}}, {}),
    "query model": lambda names: ("/v1/files", {}, {"request_query_params": {"model": ",".join(names)}}),
    "query Model": lambda names: ("/v1/batches", {}, {"request_query_params": {"Model": ",".join(names)}}),
    "header x-litellm-model": lambda names: ("/v1/batches", {}, {"request_headers": {"x-litellm-model": ",".join(names)}}),
    "query target_model_names": lambda names: (
        "/v1/files", {}, {"request_query_params": {"target_model_names": ",".join(names)}}),
    "a file id": lambda names: ("/v1/batches", {"input_file_id": _held_in_id(names)}, {}),
    "a file id of another form": lambda names: ("/v1/files/x", {"file_id": _held_in_id(names, twice=False)}, {}),
    "two file ids": lambda names: (
        "/v1/fine_tuning/jobs", {"training_file": _held_in_id(names[:60]), "validation_file": _held_in_id(names[60:])}, {}),
    "several places": lambda names: (
        "/v1/files",
        {"model": names[:30], "target_model_names": ",".join(names[30:50]), "file_id": _held_in_id(names[50:70])},
        {"request_query_params": {"model": ",".join(names[70:80]), "target_model_names": ",".join(names[80:90])},
         "request_headers": {"X-LiteLLM-Model": ",".join(names[90:])}},
    ),
}


def _collect(place, names):
    from litellm.proxy.auth import auth_utils

    path, body, more = PLACES[place](names)
    return auth_utils._extract_model_candidates_from_request(request_data=body, route=path, **more)


@pytest.mark.parametrize("place", PLACES)
def test_the_model_names_litellm_collects_for_one_request_may_be_100_and_not_101(place):
    assert sorted(_collect(place, _names(MOST))) == sorted(_names(MOST))
    expected = SENTENCE.format(count=MOST + 1, where="its model names")
    assert _refused(lambda: _collect(place, _names(MOST + 1))) == expected


def test_a_name_that_litellm_reads_from_several_places_is_one_name():
    """The count is of the names LiteLLM is left with: the same 100 in every place of a request pass."""
    from litellm.proxy.auth import auth_utils

    names = _names(MOST)
    joined = ",".join(names)
    body = {"model": [joined, *names], "target_model_names": f" {joined} ,,", "file_id": _held_in_id(names),
            "input_file_id": _held_in_id(names), "batch_id": _held_in_id(names)}
    more = {"request_query_params": {"model": joined, "target_model_names": joined},
            "request_headers": {"x-litellm-model": joined}}
    assert auth_utils._extract_model_candidates_from_request(request_data=body, route="/v1/files", **more) == names
    assert _refused(lambda: auth_utils._extract_model_candidates_from_request(
        request_data={**body, "output_file_id": _held_in_id(["one-more"])}, route="/v1/files", **more
    )) == SENTENCE.format(count=MOST + 1, where="its model names")


def test_the_names_of_other_requests_do_not_add_up():
    for _ in range(5):
        assert len(_collect("a file id", _names(MOST))) == MOST
        assert len(_collect("model", _names(MOST))) == MOST


def test_names_are_read_as_litellm_reads_them():
    from litellm.proxy.auth import auth_utils

    litellms = auth_utils._append_model_candidates.__wrapped__
    chosen = random.Random(11)
    pieces = ["a", "b", " a", "a ", "", " ", "a/b", "A", None, 7, 7.5, True, "x,y", ",", "a,,b ,"]
    for _ in range(300):
        value = [chosen.choice(pieces) for _ in range(chosen.randrange(0, 8))]
        value = chosen.choice([value, tuple(value), ",".join(str(piece) for piece in value), value[:1] and value[0], None])
        collected = []
        litellms(collected, value)
        assert entries._distinct(value) == set(collected), value


@pytest.mark.parametrize("more", [{}, {"stream": True}, {"stream": False, "fastest_response": True}], ids=str)
def test_one_request_is_sent_to_100_models_and_not_to_101(more):
    """The step that splits ``model`` at its commas, with and without ``stream``, whatever way the names came."""
    from litellm.proxy import route_llm_request

    reached = []

    class Router:
        def registry(self):
            reached.append("router")
            raise LookupError("as far as LiteLLM's own step")

    def send(names):
        data = {"model": ",".join(names), "messages": [{"role": "user", "content": "x"}], **more}
        return asyncio.run(route_llm_request.route_request(
            data=data, llm_router=Router(), user_model=None, route_type="acompletion"
        ))

    expected = SENTENCE.format(count=MOST + 1, where="its model names")
    assert _refused(lambda: send(_names(MOST + 1))) == expected and reached == []
    with pytest.raises(LookupError):
        send(_names(MOST))
    assert reached and set(reached) == {"router"}


# --- the second check on what LiteLLM has put together --------------------------------------------


@pytest.mark.parametrize("slot", ["metadata", "litellm_metadata"])
def test_more_than_1000_guardrails_in_either_metadata_are_refused_before_litellm_works_on_them(slot):
    from litellm.proxy.utils import ProxyLogging

    reached = []

    class Stops:
        def __getattr__(self, name):
            reached.append(name)
            raise LookupError("as far as LiteLLM's own function")

    def process(count):
        return ProxyLogging._process_guardrail_metadata(Stops(), {slot: {"guardrails": _strings(count)}})

    expected = SENTENCE.format(count=1001, where="its guardrails").replace("at most 100.", "at most 1000.")
    assert _refused(lambda: process(1001)) == expected and reached == []
    try:
        process(1000)
    except LookupError:
        pass
    assert _refused(lambda: process(1000)) is None


def test_more_than_1000_tags_in_all_are_refused_before_litellm_merges_them():
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup as setup

    expected = SENTENCE.format(count=1001, where="its tags").replace("at most 100.", "at most 1000.")
    for merge in (setup.merge_tags, setup._merge_tags):
        assert merge(_strings(500), _strings(1000)[500:]) == _strings(1000)
        assert _refused(lambda merge=merge: merge(_strings(500), _strings(1001)[500:])) == expected
        assert _refused(lambda merge=merge: merge(_strings(1001), None)) == expected
        assert _refused(lambda merge=merge: merge(None, _strings(1001))) == expected


# --- the place of the layer -----------------------------------------------------------------------


def _layer(name):
    def __init__(self, app):
        self.app = app

    return type(name, (), {"__init__": __init__})


def _application(*outermost_first):
    from starlette.applications import Starlette

    app = Starlette()
    for layer in reversed(outermost_first):
        app.add_middleware(layer)
    return app


def test_the_start_check_wants_the_layer_once_inside_the_size_check_and_outside_the_rest():
    size, errors, other = _layer("RequestSizeMiddleware"), _layer("RequestErrorsMiddleware"), _layer("OtherMiddleware")
    ours = entries.RequestEntriesMiddleware
    entries.assert_placed(_application(size, ours, other))
    entries.assert_placed(_application(_layer("ErrorTextMiddleware"), size, errors, ours, other))
    with pytest.raises(RuntimeError, match="is not installed on this application"):
        entries.assert_placed(_application(size, other))
    with pytest.raises(RuntimeError, match="is not installed on this application"):
        entries.assert_placed(_application(size, ours, ours, other))
    with pytest.raises(RuntimeError, match="must sit inside the check of large request bodies"):
        entries.assert_placed(_application(ours, other))
    with pytest.raises(RuntimeError, match="must sit inside the check of large request bodies"):
        entries.assert_placed(_application(ours, size, other))
    with pytest.raises(RuntimeError, match="must sit outside OtherMiddleware"):
        entries.assert_placed(_application(size, other, ours))


def test_install_puts_the_layer_in_its_place_whatever_is_added_afterwards():
    from starlette.applications import Starlette

    size, other, later = _layer("RequestSizeMiddleware"), _layer("OtherMiddleware"), _layer("LaterMiddleware")
    app = Starlette()
    app.add_middleware(other)
    entries.install(app)
    entries.install(app)
    app.add_middleware(later)
    app.add_middleware(size)
    entries.assert_placed(app)
    names = [type(layer).__name__ for layer in entries._layers(app)]
    assert names[1:5] == ["RequestSizeMiddleware", "RequestEntriesMiddleware", "LaterMiddleware", "OtherMiddleware"]


# --- the functions of LiteLLM ---------------------------------------------------------------------


def _other_text(candidates):
    return sorted(set(candidates))


def test_a_function_with_another_text_stops_the_start():
    """LiteLLM's function was replaced by one with other source: nothing is wrapped, and the error names it."""
    module = SimpleNamespace(_dedupe_model_candidates=_other_text)
    with pytest.raises(RuntimeError, match="_dedupe_model_candidates is not the function"):
        entries._replace_dedupe(module)
    assert module._dedupe_model_candidates is _other_text

    async def read_request_body(request):
        return {}

    module = SimpleNamespace(read_request_body=read_request_body, _read_request_body=read_request_body)
    with pytest.raises(RuntimeError, match="read_request_body is not the function"):
        entries._wrap_reader(module)
    assert module.read_request_body is read_request_body

    setup = type("LiteLLMProxyRequestSetup", (), {"merge_tags": staticmethod(lambda request_tags, tags_to_add: [])})
    with pytest.raises(RuntimeError, match="merge_tags is not the function"):
        entries._wrap_tags(SimpleNamespace(LiteLLMProxyRequestSetup=setup))
    logging_class = type("ProxyLogging", (), {"_process_guardrail_metadata": lambda self, data: None})
    with pytest.raises(RuntimeError, match="_process_guardrail_metadata is not the function"):
        entries._wrap_guardrails(SimpleNamespace(ProxyLogging=logging_class))

    from litellm.proxy import route_llm_request
    from litellm.proxy.auth import auth_utils

    def other(*args, **kwargs):
        return []

    append, from_id = auth_utils._append_model_candidates.__wrapped__, auth_utils._extract_models_from_managed_resource_id.__wrapped__
    for names, match in (
        ({"_append_model_candidates": other, "_extract_models_from_managed_resource_id": from_id},
         "_append_model_candidates is not the function"),
        ({"_append_model_candidates": append, "_extract_models_from_managed_resource_id": other},
         "_extract_models_from_managed_resource_id is not the function"),
    ):
        module = SimpleNamespace(**names)
        with pytest.raises(RuntimeError, match=match):
            entries._wrap_collection(module)
        assert vars(module) == names
    handler = type("MCPRequestHandler", (), {"extract_target_server_names_from_path": staticmethod(other)})
    with pytest.raises(RuntimeError, match="extract_target_server_names_from_path is not the function"):
        entries._replace_servers(SimpleNamespace(MCPRequestHandler=handler))
    assert handler.extract_target_server_names_from_path is other
    module = SimpleNamespace(_get_mcp_servers_in_path=other)
    with pytest.raises(RuntimeError, match="_get_mcp_servers_in_path is not the function"):
        entries._replace_servers_of_route(module)
    assert module._get_mcp_servers_in_path is other
    module = SimpleNamespace(_route_request_single_attempt=other)
    with pytest.raises(RuntimeError, match="_route_request_single_attempt is not the function"):
        entries._wrap_route(module)
    assert module._route_request_single_attempt is other
    assert route_llm_request._route_request_single_attempt.__wrapped__.__module__ == entries.ROUTE_MODULE


# The start check, part by part: each test breaks one thing that only that part of the check can see, in the
# functions as the gateway has them, and the check has to stop the start with the sentence of that part.


def _stand_in(function, behaviour):
    """What a later edit could leave in place of a wrapper: marked as the module's own, with the text of LiteLLM's
    function behind it, and another behaviour."""
    import functools
    import inspect

    if inspect.iscoroutinefunction(behaviour):
        async def stand_in(*args, **kwargs):
            return await behaviour(*args, **kwargs)
    else:
        def stand_in(*args, **kwargs):
            return behaviour(*args, **kwargs)

    return entries._marked(functools.wraps(inspect.unwrap(function))(stand_in))


def test_the_start_check_passes_on_the_functions_as_the_gateway_has_them():
    entries.assert_functions()


@pytest.mark.parametrize(
    ("name", "sentence"),
    [
        ("_append_model_candidates", "101 model names in a request to /v1/chat/completions are not refused where"),
        ("_extract_models_from_managed_resource_id", "101 model names in a request to /v1/batches are not refused"),
    ],
)
def test_the_start_check_rehearses_the_places_model_names_are_collected_from(monkeypatch, name, sentence):
    from litellm.proxy.auth import auth_utils

    wrapper = getattr(auth_utils, name)
    monkeypatch.setattr(auth_utils, name, _stand_in(wrapper, wrapper.__wrapped__))
    with pytest.raises(RuntimeError, match=sentence):
        entries.assert_functions()


def test_the_start_check_rehearses_a_request_to_more_models_than_the_limit(monkeypatch):
    from litellm.proxy import route_llm_request

    wrapper = route_llm_request._route_request_single_attempt

    async def answers(*args, **kwargs):
        return {}

    monkeypatch.setattr(route_llm_request, "_route_request_single_attempt", _stand_in(wrapper, answers))
    with pytest.raises(RuntimeError, match="a request to more than 100 models is not refused before it is sent"):
        entries.assert_functions()


def test_the_start_check_reads_a_refused_body_a_second_time(monkeypatch):
    """A reader that refuses a body once and keeps nothing with the request lets the second reading through."""
    from litellm.proxy.auth import user_api_key_auth as key_check
    from litellm.proxy.common_utils import http_parsing_utils

    original = http_parsing_utils.read_request_body.__wrapped__
    refused_once = set()

    async def forgets(request, *args, **kwargs):
        body = await original(request, *args, **kwargs)
        found = entries.body_excess(body)
        if found and id(request.scope) not in refused_once:
            refused_once.add(id(request.scope))
            raise entries.refusal(*found)
        return body

    async def does_not_keep(request, *args, **kwargs):
        body = await original(request, *args, **kwargs)
        found = entries.body_excess(body)
        if found:
            raise entries.refusal(*found)
        return body

    for reader, sentence in (
        (does_not_keep, "a refused request body is not kept as refused with its request"),
        (forgets, "a refused request body is not kept as refused with its request"),
    ):
        stand_in = _stand_in(http_parsing_utils.read_request_body, reader)
        for module, name in ((http_parsing_utils, "read_request_body"), (http_parsing_utils, "_read_request_body"),
                             (key_check, "_read_request_body")):
            monkeypatch.setattr(module, name, stand_in)
        with pytest.raises(RuntimeError, match=sentence):
            entries.assert_functions()
    # Kept with the request, and let through at the second reading all the same.
    kept = set()

    async def lets_the_second_through(request, *args, **kwargs):
        body = await original(request, *args, **kwargs)
        found = entries.body_excess(body)
        if found and not request.scope.get(entries._COUNTED):
            request.scope[entries._COUNTED] = found
            raise entries.refusal(*found)
        return body

    stand_in = _stand_in(http_parsing_utils.read_request_body, lets_the_second_through)
    for module, name in ((http_parsing_utils, "read_request_body"), (http_parsing_utils, "_read_request_body"),
                         (key_check, "_read_request_body")):
        monkeypatch.setattr(module, name, stand_in)
    with pytest.raises(RuntimeError, match="a request body that was refused is not refused when it is read again"):
        entries.assert_functions()
    assert not kept


def _readers():
    from litellm.proxy.auth import user_api_key_auth as key_check
    from litellm.proxy.common_utils import http_parsing_utils

    return ((http_parsing_utils, "read_request_body"), (http_parsing_utils, "_read_request_body"),
            (key_check, "_read_request_body"))


def test_the_start_check_reads_a_body_at_the_limit_and_one_over_it(monkeypatch):
    from litellm.proxy.common_utils import http_parsing_utils

    original = http_parsing_utils.read_request_body.__wrapped__

    async def refuses_nothing(request, *args, **kwargs):
        return await original(request, *args, **kwargs)

    async def shortens(request, *args, **kwargs):
        body = await original(request, *args, **kwargs)
        return {**body, "tags": body["tags"][:5]} if isinstance(body.get("tags"), list) else body

    for reader, sentence in (
        (refuses_nothing, "a request body with 101 entries in tags is not refused when it is read"),
        (shortens, "a request body with 100 entries in a list is not read as it was sent"),
    ):
        stand_in = _stand_in(http_parsing_utils.read_request_body, reader)
        for module, name in _readers():
            monkeypatch.setattr(module, name, stand_in)
        with pytest.raises(RuntimeError, match=sentence):
            entries.assert_functions()


def test_the_start_check_rehearses_repeated_names_tags_and_guardrails(monkeypatch):
    from litellm.proxy import litellm_pre_call_utils, utils
    from litellm.proxy.auth import auth_utils

    with monkeypatch.context() as patch:
        patch.setattr(auth_utils, "_dedupe_model_candidates", _stand_in(auth_utils._dedupe_model_candidates, sorted))
        with pytest.raises(RuntimeError, match="repeated model names are not removed as LiteLLM removes them"):
            entries.assert_functions()
    setup = litellm_pre_call_utils.LiteLLMProxyRequestSetup
    merge = setup.merge_tags.__wrapped__
    for behaviour, sentence in (
        (merge, "a merge of more than 1000 tags is not refused"),
        (lambda request_tags, tags_to_add: [*request_tags, *tags_to_add], "two tag lists are not merged as LiteLLM"),
    ):
        with monkeypatch.context() as patch:
            stand_in = staticmethod(_stand_in(setup.merge_tags, behaviour))
            patch.setattr(setup, "merge_tags", stand_in)
            patch.setattr(setup, "_merge_tags", stand_in)
            with pytest.raises(RuntimeError, match=sentence):
                entries.assert_functions()
    with monkeypatch.context() as patch:
        guardrails = utils.ProxyLogging._process_guardrail_metadata
        patch.setattr(utils.ProxyLogging, "_process_guardrail_metadata", _stand_in(guardrails, lambda self, data: None))
        with pytest.raises(RuntimeError, match="more than 1000 guardrails in the metadata of a request are not refused"):
            entries.assert_functions()
    entries.assert_functions()


def test_the_start_check_wants_every_name_of_a_function_wrapped(monkeypatch):
    """Each name LiteLLM calls a function by: one of them left as LiteLLM's own stops the start."""
    from litellm.proxy import litellm_pre_call_utils, route_llm_request, utils
    from litellm.proxy.auth import auth_utils
    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler as handler

    setup = litellm_pre_call_utils.LiteLLMProxyRequestSetup
    places = [*_readers(), (auth_utils, "_dedupe_model_candidates"), (auth_utils, "_append_model_candidates"),
              (auth_utils, "_extract_models_from_managed_resource_id"),
              (route_llm_request, "_route_request_single_attempt"), (setup, "merge_tags"), (setup, "_merge_tags"),
              (utils.ProxyLogging, "_process_guardrail_metadata"),
              (handler, "extract_target_server_names_from_path"), (server, "_get_mcp_servers_in_path")]
    assert len(places) == 12
    for holder, name in places:
        with monkeypatch.context() as patch:
            own = getattr(holder, name).__wrapped__
            patch.setattr(holder, name, staticmethod(own) if holder in (setup, handler) else own)
            with pytest.raises(RuntimeError, match="is not wrapped by kubetee_request_entries"):
                entries.assert_functions()
    entries.assert_functions()


def test_the_start_check_compares_the_text_of_each_function_behind_a_wrapper(monkeypatch):
    """A wrapper of the module around a function with another text, which does the same in the rehearsal: only
    the comparison of the text inside the check stops the start."""
    import functools

    from litellm.proxy.auth import auth_utils

    def same_result_other_text(candidates):
        seen = []
        for candidate in candidates:
            if candidate not in seen:
                seen.append(candidate)
        return seen

    stand_in = entries._marked(functools.wraps(same_result_other_text)(lambda candidates: same_result_other_text(candidates)))
    monkeypatch.setattr(auth_utils, "_dedupe_model_candidates", stand_in)
    with pytest.raises(RuntimeError, match="_dedupe_model_candidates is not the function kubetee_request_entries was"):
        entries.assert_functions()
    monkeypatch.undo()
    # The same for a member of a class, which the check reaches by its dotted name.
    from litellm.proxy import litellm_pre_call_utils

    setup = litellm_pre_call_utils.LiteLLMProxyRequestSetup

    def merge(request_tags, tags_to_add):
        return [*request_tags, *(tag for tag in tags_to_add if tag not in request_tags)]

    wrapped = entries._marked(functools.wraps(merge)(lambda request_tags, tags_to_add: _merged(merge, request_tags, tags_to_add)))
    monkeypatch.setattr(setup, "merge_tags", staticmethod(wrapped))
    monkeypatch.setattr(setup, "_merge_tags", staticmethod(wrapped))
    with pytest.raises(RuntimeError, match="merge_tags is not the function kubetee_request_entries was written for"):
        entries.assert_functions()


def _merged(merge, request_tags, tags_to_add):
    if len(request_tags) + len(tags_to_add) > entries.MAX_ENTRIES_IN_ALL:
        raise entries.refusal("its tags", len(request_tags) + len(tags_to_add), entries.MAX_ENTRIES_IN_ALL)
    return merge(request_tags, tags_to_add)


@pytest.mark.parametrize(
    ("name", "sentence"),
    [
        ("head_excess", "the head of a request is not answered with 400 at the limit of entries"),
        ("path_excess", "a request is not answered with 400 at the limits of its path"),
    ],
)
def test_the_start_check_rehearses_the_head_and_the_path_of_a_request(monkeypatch, name, sentence):
    monkeypatch.setattr(entries, name, lambda scope: None)
    with pytest.raises(RuntimeError, match=sentence):
        entries.assert_functions()


def test_the_start_check_rehearses_a_websocket_with_and_without_an_answer_of_its_own(monkeypatch):
    real = entries.path_excess
    monkeypatch.setattr(entries, "path_excess", lambda scope: real(scope) if scope["type"] == "http" else None)
    with pytest.raises(RuntimeError, match="a request is not answered with 400 at the limits of its path"):
        entries.assert_functions()


def test_the_start_check_stops_when_one_limit_of_the_path_is_another(monkeypatch):
    for name, value in (("MAX_SEGMENTS", 33), ("MAX_PATH", 8193)):
        real = entries.path_excess

        def wider(scope, name=name, value=value, real=real):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(entries, name, value)
                return real(scope)

        monkeypatch.setattr(entries, "path_excess", wider)
        with pytest.raises(RuntimeError, match="at the limits of its path"):
            entries.assert_functions()
        monkeypatch.undo()


def _only_this_path(differs, answer):
    """The count of a path with another answer for the one path of the rehearsal that `differs` picks."""
    real = entries.path_excess
    return lambda scope: answer if scope["type"] == "http" and differs(scope["path"]) else real(scope)


@pytest.mark.parametrize(
    ("differs", "answer", "status"),
    [
        # One segment over the limit, in a request.
        (lambda path: path.count("/") == SEGMENTS + 1, None, 400),
        # One name over the limit.
        (lambda path: path.count(",") == MOST, None, 400),
        # At the limit of segments and of names, and shorter than the longest path.
        (lambda path: path.count("/") == SEGMENTS and path.count(",") == MOST - 1 and len(path) < LONGEST,
         ("segments", SEGMENTS, SEGMENTS), 200),
    ],
    ids=["one segment over", "one name over", "at the limit"],
)
def test_the_start_check_rehearses_each_single_path_of_its_list(monkeypatch, differs, answer, status):
    """Three paths of the rehearsal are the only ones of their kind: each is answered otherwise here, and nothing
    but its own row of the check sees that."""
    monkeypatch.setattr(entries, "path_excess", _only_this_path(differs, answer))
    with pytest.raises(RuntimeError, match=f"a request is not answered with {status} at the limits of its path"):
        entries.assert_functions()


# --- the tool servers a text names ----------------------------------------------------------------


def _own_readers():
    """LiteLLM's own two readers, from behind the replacements."""
    import inspect

    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    return (inspect.unwrap(MCPRequestHandler.extract_target_server_names_from_path),
            inspect.unwrap(server._get_mcp_servers_in_path))


def _assert_read_as_litellm_reads(texts):
    of_handler, of_route = _own_readers()
    count = 0
    for text in texts:
        names = entries.servers_in_path(text)
        assert names == of_route(text) and (names or []) == of_handler(text), repr(text)
        count += 1
    return count


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("/mcp", None),
        ("/mcp/sse", None),
        ("/v1/chat/completions", None),
        ("/mcp/made_up", ["made_up"]),
        ("/mcp/group/made_up/tools/list", ["group/made_up"]),
        ("/made_up/mcp", ["made_up"]),
        ("/mcp/one,two", ["one", "two"]),
        ("/mcp/one, group/two ,three/tools/list", ["one", "group/two", "three"]),
        ("/mcp/one,two/", ["one", "two/"]),
        ("/mcp/,", []),
    ],
)
def test_the_tool_servers_a_text_names(text, names):
    assert entries.servers_in_path(text) == names
    assert _assert_read_as_litellm_reads([text]) == 1


def test_every_short_text_names_the_tool_servers_litellm_reads_from_it():
    """All texts of up to five characters out of seven, alone and after each beginning the readers tell apart."""
    import itertools

    letters = "/,a ?#\n"
    beginnings = ("", "/mcp/", "/mcp", "/mcp/a,", "/mcp/sse", "/a/mcp", "/mcp/sse/messages")
    texts = (beginning + "".join(rest) for beginning in beginnings for length in range(6)
             for rest in itertools.product(letters, repeat=length))
    assert _assert_read_as_litellm_reads(texts) == len(beginnings) * sum(7**length for length in range(6))


def test_300000_random_texts_name_the_tool_servers_litellm_reads_from_them():
    chosen = random.Random(90)
    alphabets = ("/,a", "/,ab ", "/,a ?#\n", "/,abc\n\r\t?#%\\ ", "/mcpse,")
    beginnings = ("/mcp/", "/mcp/", "/mcp/", "", "/", "/mcp/sse/", "/x/mcp/")
    texts = (chosen.choice(beginnings) + "".join(chosen.choices(chosen.choice(alphabets), k=chosen.randint(0, 60)))
             for _ in range(300000))
    assert _assert_read_as_litellm_reads(texts) == 300000


def test_both_readers_of_litellm_are_the_one_reader_and_answer_in_their_own_kind():
    from litellm.proxy.mcp_server import server
    from litellm.proxy.mcp_server.auth import user_api_key_auth_mcp

    handler = user_api_key_auth_mcp.MCPRequestHandler
    assert entries._is_ours(handler.extract_target_server_names_from_path)
    assert isinstance(vars(handler)["extract_target_server_names_from_path"], staticmethod)
    assert entries._is_ours(server._get_mcp_servers_in_path)
    # Where no server is named, the one answers an empty list and the other nothing, as LiteLLM's own do.
    assert handler.extract_target_server_names_from_path("/v1/files") == []
    assert server._get_mcp_servers_in_path("/v1/files") is None
    assert handler.extract_target_server_names_from_path("/mcp/a,b/c") == server._get_mcp_servers_in_path("/mcp/a,b/c")


@pytest.mark.parametrize(
    "other",
    [
        lambda real, text: real(text) or [],
        lambda real, text: real(text.rstrip("/")),
        lambda real, text: real(text.replace("//", "/")),
        lambda real, text: real(text.split("?")[0]),
    ],
    ids=["a list for nothing", "a slash at the end", "an empty segment", "a second line"],
)
def test_the_start_check_compares_the_reader_of_tool_servers_with_litellms_own(monkeypatch, other):
    real = entries.servers_in_path
    monkeypatch.setattr(entries, "servers_in_path", lambda text: other(real, text))
    with pytest.raises(RuntimeError, match="the tool servers of a text are not read as LiteLLM reads them"):
        entries.assert_functions()


def test_a_metadata_text_nested_deeper_than_the_parser_goes_is_passed_on_as_it_came():
    """Not counted and not an error of the gateway: LiteLLM answers such a request as it did before."""
    commas = "," * MOST
    for text in ("[" * 100_000 + commas, "[" * 100_000 + commas + "]" * 100_000, '{"a":' * 50_000 + commas,
                 "not json" + commas):
        assert entries._metadata(text) is None
        for slot in ("metadata", "litellm_metadata"):
            assert entries.body_excess({"model": "m", slot: text}) is None
    from litellm.proxy.common_utils import http_parsing_utils

    body = {"model": "m", "metadata": "[" * 100_000 + commas, "litellm_metadata": '{"a":' * 50_000 + commas}
    request, scope = _request(body)
    assert asyncio.run(http_parsing_utils.read_request_body(request)) == body
    assert not entries.is_refused(scope)
    # Fewer commas than the limit: the text is not read at all.
    assert entries._metadata("[" * 100_000) == "[" * 100_000
    # A text that can be read is still counted.
    assert entries.body_excess({"metadata": json.dumps({"tags": _strings(MOST + 1)})}) == ("'metadata.tags'", MOST + 1)


def test_every_known_function_is_the_one_of_this_litellm():
    """The hashes in KNOWN are those of the LiteLLM these tests run on, so the start check passes on it."""
    import importlib

    assert len(entries.KNOWN) == 9
    for (module_name, name), known in entries.KNOWN.items():
        target = importlib.import_module(module_name)
        for part in name.split("."):
            target = getattr(target, part)
        assert entries._fingerprint(target) == known, name


# --- the real proxy under uvicorn -----------------------------------------------------------------

_FACTORY_MODULE = textwrap.dedent(
    """
    import httpx

    async def _verify(method, target, headers, body):
        if headers["x-bittensor-signature"] != "0x01":
            raise RuntimeError("gamma_auth_failed")
        return "5Client"

    def build():
        return {
            "verify_identity": _verify,
            "key_for_hotkey": lambda hotkey: "sk-unit-hotkey",
            "receiver_hotkey": "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE",
            "netuid": 90,
            "reconciler_url": "https://reconciler.gamma.svc:8443",
            "reconciler_client": lambda: httpx.AsyncClient(),
            "public_base_url": "https://gateway.example",
        }
    """
)

_PROBE = textwrap.dedent(
    r"""
    import asyncio, base64, inspect, json, os, re, socket, threading, time
    # This process reaches this machine only: any other address is refused before a connection is made.
    LOCAL = ("127.0.0.1", "localhost", "::1", "0.0.0.0", None, "")
    turned_away = []
    def only_here(real, host_of):
        def call(*args, **kwargs):
            host = host_of(*args)
            host = host.decode() if isinstance(host, bytes) else host
            if host not in LOCAL:
                turned_away.append(str(host))
                raise OSError(f"this process reaches this machine only, not {host!r}")
            return real(*args, **kwargs)
        return call
    host_of_address = lambda sock, *args: args[-1][0] if isinstance(args[-1], tuple) else None
    socket.getaddrinfo = only_here(socket.getaddrinfo, lambda host, *rest: host)
    for name in ("connect", "connect_ex", "sendto"):
        setattr(socket.socket, name, only_here(getattr(socket.socket, name), host_of_address))
    def attempt(call):
        try:
            call()
        except OSError as error:
            return str(error)
        return "connected"
    async def opened(host):
        await asyncio.wait_for(asyncio.open_connection(host, 9), 5)
    def by_number(host):
        with socket.socket() as sock:
            sock.settimeout(5)
            sock.connect((host, 9))
    # 192.0.2.1 is an address for examples that belongs to nobody.
    GUARD = {"by name": attempt(lambda: socket.create_connection(("gateway.invalid", 9), timeout=5)),
             "by number": attempt(lambda: by_number("192.0.2.1")),
             "from the event loop": attempt(lambda: asyncio.run(opened("192.0.2.1"))),
             "this machine": attempt(lambda: socket.getaddrinfo("127.0.0.1", 9))}
    CONFIG = os.path.abspath("config.yaml")
    with open(CONFIG, "w") as config:
        config.write('''
    model_list:
      - model_name: made-up-tee
        litellm_params: {model: openai/made-up, api_base: "http://127.0.0.1:9/v1", api_key: none, mock_response: "hello", tags: ["tee"]}
        model_info: {id: row-1, mode: chat}
      - model_name: made-up-embed-tee
        litellm_params: {model: openai/made-up-embed, api_base: "http://127.0.0.1:9/v1", api_key: none, mock_response: "hello"}
        model_info: {id: row-2, mode: embedding}
    router_settings: {enable_pre_call_checks: true}
    litellm_settings: {turn_off_message_logging: true}
    general_settings: {master_key: sk-unit-entries}
    mcp_servers:
      made_up:
        url: "http://127.0.0.1:9/mcp"
        transport: http
        description: "made up"
    ''')
    os.environ["CONFIG_FILE_PATH"] = CONFIG
    import litellm.proxy.proxy_server as proxy_server
    import uvicorn
    import kubetee_gamma_hotkey_auth as auth
    import kubetee_request_entries, kubetee_request_size
    from litellm.proxy.utils import hash_token
    from litellm.repositories.verification_token_repository import VerificationTokenRepository

    app = proxy_server.app
    report = {"guard": GUARD, "start_line": kubetee_request_entries.assert_installed(app),
              "layers": [type(layer).__name__ for layer in kubetee_request_size.built_layers(app)]}
    VARIANT = os.environ.get("ENTRIES_VARIANT", "")
    if VARIANT == "not_wrapped":
        import litellm.proxy.auth.user_api_key_auth as key_check
        key_check._read_request_body = key_check._read_request_body.__wrapped__
        try:
            kubetee_request_entries.assert_installed(app)
            report["not_wrapped"] = "passed"
        except RuntimeError as error:
            report["not_wrapped"] = str(error)
        print("ENTRIES " + json.dumps(report))
        raise SystemExit(0)

    class NoDatabase:
        "Stands where the database client stands; every call answers nothing."
        def __getattr__(self, name): return NoDatabase()
        async def __call__(self, *args, **kwargs): return None

    ROWS = {hash_token(key): {"token": hash_token(key), "user_id": "u", "models": ["all-proxy-models"],
                              "metadata": {"tags": ["plan-a"]}} for key in ("sk-unit-good", "sk-unit-hotkey")}

    async def find_for_auth(self, hashed_token, *, use_writer=False):
        return ROWS.get(hashed_token)

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on", loop="asyncio"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    VerificationTokenRepository.find_for_auth = find_for_auth
    proxy_server.prisma_client = NoDatabase()
    # The tool servers are those of the settings: there is no database to read others from.
    load = proxy_server.should_load_db_object
    proxy_server.should_load_db_object = lambda name, *args, **kwargs: name != "mcp" and load(name, *args, **kwargs)
    port = server.servers[0].sockets[0].getsockname()[1]

    def caller(who):
        if who == "key":
            return [("authorization", "Bearer sk-unit-good")]
        if who == "hotkey":
            values = {name.decode(): "1" for name in auth._BT_REQUIRED_HEADERS}
            values.update({"x-bittensor-version": str(auth.bt.http_auth.VERSION), "x-bittensor-signature": "0x01",
                           "x-bittensor-receiver": "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE"})
            return list(values.items())
        return []

    def exchange(who, body, path="/v1/chat/completions", headers=(), method="POST"):
        "One raw HTTP/1.1 request: the status and the body of the answer."
        head = f"{method} {path} HTTP/1.1\r\nhost: gateway\r\ncontent-type: application/json\r\ncontent-length: {len(body)}\r\n"
        head += "".join(f"{name}: {value}\r\n" for name, value in [*caller(who), *headers])
        with socket.create_connection(("127.0.0.1", port), timeout=120) as sock:
            sock.sendall(head.encode() + b"\r\n" + body)
            reader = sock.makefile("rb")
            line = reader.readline().decode().strip()
            answer = {}
            while (raw := reader.readline().decode().strip()):
                name, _, value = raw.partition(":")
                answer[name.lower()] = value.strip()
            text = reader.read(int(answer.get("content-length", 0)))
        try:
            parsed = json.loads(text or b"null")
        except ValueError:
            parsed = text.decode("utf-8", "replace")[:200]
        return {"status": line.split(" ", 2)[1] if line else "none", "body": parsed}

    S = lambda count: ["%07d" % number for number in range(count)]
    BATCH = {"input_file_id": "file-made-up", "endpoint": "/v1/chat/completions", "completion_window": "24h"}

    def held_in_id(names):
        text = "litellm_proxy:application/octet-stream;unified_id,abc;target_model_names," + ",".join(names)
        text += ";llm_output_file_id,x;llm_output_file_model_id,y"
        return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")
    CHAT = {"model": "made-up-tee", "messages": [{"role": "user", "content": "x"}]}
    chat = lambda **more: (json.dumps({**CHAT, **more}).encode(), "/v1/chat/completions", [])
    # name: count -> (body, path, headers)
    LISTS = {
        "tags": lambda n: chat(tags=S(n)),
        "tags of objects": lambda n: chat(tags=[{"a": number} for number in range(n)]),
        "metadata.tags": lambda n: chat(metadata={"tags": S(n)}),
        "litellm_metadata.tags": lambda n: chat(litellm_metadata={"tags": S(n)}),
        "metadata as a string": lambda n: chat(metadata=json.dumps({"tags": S(n)})),
        "guardrails": lambda n: chat(guardrails=S(n)),
        "metadata.guardrails": lambda n: chat(metadata={"guardrails": S(n)}),
        "fallbacks": lambda n: chat(fallbacks=[{"model": name} for name in S(n)]),
        "model as a list": lambda n: (json.dumps({**CHAT, "model": S(n)}).encode(), "/v1/chat/completions", []),
        "model with commas": lambda n: (json.dumps({**CHAT, "model": ",".join(S(n))}).encode(), "/v1/chat/completions", []),
        "tags on messages": lambda n: (json.dumps({**CHAT, "max_tokens": 5, "tags": S(n)}).encode(), "/v1/messages", []),
        "tags on responses": lambda n: (json.dumps({"model": "made-up-tee", "input": "x", "tags": S(n)}).encode(), "/v1/responses", []),
        "tags on embeddings": lambda n: (json.dumps({"model": "made-up-embed-tee", "input": "x", "tags": S(n)}).encode(), "/v1/embeddings", []),
        "header x-litellm-tags": lambda n: (json.dumps(CHAT).encode(), "/v1/chat/completions", [("x-litellm-tags", ",".join(S(n)))]),
        "header fields": lambda n: (json.dumps(CHAT).encode(), "/v1/chat/completions", [(f"x-h{number:07d}", "1") for number in range(n)]),
        "query string": lambda n: (json.dumps(CHAT).encode(), "/v1/chat/completions?" + "&".join(f"k{number:07d}=1" for number in range(n)), []),
        # Model names, by every way LiteLLM reads them.
        "model, a list with commas": lambda n: (json.dumps({**CHAT, "model": [",".join(S(n))]}).encode(), "/v1/chat/completions", []),
        "target_model_names": lambda n: (json.dumps({"messages": CHAT["messages"], "target_model_names": ",".join(S(n))}).encode(), "/v1/chat/completions", []),
        "query model": lambda n: (json.dumps(CHAT).encode(), "/v1/chat/completions?model=" + ",".join(S(n)), []),
        "query model, no model in the body": lambda n: (json.dumps({"messages": CHAT["messages"]}).encode(), "/v1/chat/completions?model=" + ",".join(S(n)), []),
        "query model, stream": lambda n: (json.dumps({**CHAT, "stream": True}).encode(), "/v1/chat/completions?model=" + ",".join(S(n)), []),
        "query target_model_names": lambda n: (b"{}", "/v1/files?target_model_names=" + ",".join(S(n)), []),
        "header x-litellm-model": lambda n: (json.dumps(BATCH).encode(), "/v1/batches", [("x-litellm-model", ",".join(S(n)))]),
        "session.model": lambda n: (json.dumps({"session": {"type": "realtime", "model": ",".join(S(n))}}).encode(), "/v1/realtime/client_secrets", []),
        "completion.model": lambda n: (json.dumps({"completion": {"model": ",".join(S(n))}}).encode(), "/v1/evals/e1/runs", []),
        "names in a file id": lambda n: (json.dumps({**BATCH, "input_file_id": held_in_id(S(n))}).encode(), "/v1/batches", []),
    }
    # What a provider receives: the same counts, which must pass.
    PASSED_ON = {
        "stop": lambda n: chat(stop=S(n)),
        "messages": lambda n: (json.dumps({"model": "made-up-tee", "messages": [{"role": "user", "content": "x"}] * n}).encode(), "/v1/chat/completions", []),
        "tools": lambda n: chat(tools=[{"type": "function", "function": {"name": f"f{number:07d}", "parameters": {"type": "object", "properties": {}}}} for number in range(n)]),
        "embedding inputs": lambda n: (json.dumps({"model": "made-up-embed-tee", "input": S(n)}).encode(), "/v1/embeddings", []),
    }

    def send(who, request):
        body, path, headers = request
        return exchange(who, body, path, headers)

    def clients():
        "What the OpenAI and the Anthropic libraries send, with the members LiteLLM's documentation shows."
        import anthropic, httpx, openai
        fields = []
        seen = lambda request: fields.append(len(request.headers.raw))
        base = f"http://127.0.0.1:{port}"
        of_openai = openai.OpenAI(base_url=base + "/v1", api_key="sk-unit-good", max_retries=0, timeout=30,
                                  http_client=httpx.Client(event_hooks={"request": [seen]}))
        of_anthropic = anthropic.Anthropic(base_url=base, api_key="sk-unit-good", max_retries=0, timeout=30,
                                           http_client=httpx.Client(event_hooks={"request": [seen]}))
        messages = [{"role": "user", "content": "x"}]
        gateway = {"metadata": {"tags": ["team-a", "plan-b"]}, "fallbacks": ["made-up-embed-tee"]}
        managed = held_in_id(["made-up-tee", "made-up-embed-tee"])
        tool = {"name": "f", "description": "d", "input_schema": {"type": "object", "properties": {}}}
        calls = {
            "openai chat": lambda: of_openai.chat.completions.create(model="made-up-tee", messages=messages, extra_body=gateway),
            "openai chat, stream": lambda: list(of_openai.chat.completions.create(model="made-up-tee", messages=messages, stream=True, stream_options={"include_usage": True})),
            "openai chat, header tags": lambda: of_openai.chat.completions.create(model="made-up-tee", messages=messages, extra_headers={"x-litellm-tags": "team-a,plan-b"}),
            "openai chat, two models": lambda: of_openai.with_raw_response.chat.completions.create(model="made-up-tee, made-up-tee", messages=messages),
            "openai responses": lambda: of_openai.responses.create(model="made-up-tee", input="x", store=False),
            "openai embeddings": lambda: of_openai.embeddings.create(model="made-up-embed-tee", input=["x", "y"], encoding_format="float"),
            "openai files.create, names as text": lambda: of_openai.files.create(file=("a.jsonl", b"{}\n"), purpose="batch", extra_body={"target_model_names": "made-up-tee, made-up-embed-tee"}),
            "openai files.create, names as a list": lambda: of_openai.files.create(file=("a.jsonl", b"{}\n"), purpose="user_data", extra_body={"target_model_names": ["made-up-tee"]}),
            "openai files.list": lambda: of_openai.files.list(purpose="batch", limit=20, extra_query={"target_model_names": "made-up-tee"}),
            "openai files.retrieve": lambda: of_openai.files.retrieve(managed),
            "openai files.content": lambda: of_openai.files.content(managed),
            "openai batches.create": lambda: of_openai.batches.create(input_file_id=managed, endpoint="/v1/chat/completions", completion_window="24h", metadata={"job": "nightly"}),
            "openai batches.list": lambda: of_openai.batches.list(limit=20, extra_query={"target_model_names": "made-up-tee"}),
            "openai batches.retrieve": lambda: of_openai.batches.retrieve(managed),
            "openai batches.cancel": lambda: of_openai.batches.cancel(managed),
            "anthropic messages": lambda: of_anthropic.messages.create(model="made-up-tee", max_tokens=5, messages=messages, tools=[tool], metadata={"user_id": "u"}),
            "anthropic messages, stream": lambda: list(of_anthropic.messages.create(model="made-up-tee", max_tokens=5, messages=messages, stream=True)),
            "anthropic beta messages": lambda: of_anthropic.beta.messages.create(model="made-up-tee", max_tokens=5, messages=messages, betas=["made-up-beta-1", "made-up-beta-2"]),
            "anthropic count_tokens": lambda: of_anthropic.messages.count_tokens(model="made-up-tee", messages=messages),
            "anthropic batches.create": lambda: of_anthropic.messages.batches.create(requests=[{"custom_id": "a", "params": {"model": "made-up-tee", "max_tokens": 5, "messages": messages}}]),
            "anthropic files.list": lambda: of_anthropic.beta.files.list(),
        }
        answers = {}
        for name, call in calls.items():
            try:
                call()
                answers[name] = "ok"
            except (openai.APIStatusError, anthropic.APIStatusError) as error:
                answers[name] = f"{error.status_code} {error.response.text[:400]}"
            except Exception as error:
                answers[name] = f"{type(error).__name__} {str(error)[:400]}"
        return {"answers": answers, "header_fields": [min(fields), max(fields)]}

    for who in ("key", "hotkey"):
        report["warm " + who] = [send(who, chat())["status"] for _ in range(3)]
    for name, make in LISTS.items():
        case = report.setdefault("lists", {}).setdefault(name, {})
        for who in ("key", "hotkey", "none"):
            room = 100 - (len(caller(who)) + 3) if name == "header fields" else 100
            case[who] = {"at_limit": send(who, make(room)), "over": send(who, make(room + 1))}
    for name, make in PASSED_ON.items():
        report.setdefault("passed_on", {})[name] = {who: send(who, make(5000)) for who in ("key", "hotkey")}
    # --- the path: its segments, its names and its length.
    SEGMENTS, LONGEST = kubetee_request_entries.MAX_SEGMENTS, kubetee_request_entries.MAX_PATH
    def deep(start, count, end=""):
        "`start` and segments until the path has `count` of them."
        return start + "/b" * (count - start.count("/") - end.count("/")) + end
    def padded(start, length):
        "`start` and letters until the path has this length."
        return start + "c" * (length - len(start))
    # name: (what it counts, the path at the limit, the path one over it)
    PATHS = {
        "segments: a file id": ("segments", deep("/v1/files", SEGMENTS), deep("/v1/files", SEGMENTS + 1)),
        "segments: a tool server": ("segments", deep("/mcp/made_up", SEGMENTS), deep("/mcp/made_up", SEGMENTS + 1)),
        "segments: a model in the path": ("segments", deep("/openai/deployments", SEGMENTS, "/chat/completions"),
                                          deep("/openai/deployments", SEGMENTS + 1, "/chat/completions")),
        "segments: no route": ("segments", "/" * SEGMENTS, "/" * (SEGMENTS + 1)),
        "names: tool servers": ("names", "/mcp/" + ",".join(S(100)), "/mcp/" + ",".join(S(101))),
        "names: a model in the path": ("names", "/engines/" + ",".join(S(100)) + "/chat/completions",
                                       "/engines/" + ",".join(S(101)) + "/chat/completions"),
        "characters: a file id": ("characters", padded("/v1/files/", LONGEST), padded("/v1/files/", LONGEST + 1)),
    }
    for name, (what, at_limit, over) in PATHS.items():
        report.setdefault("paths", {})[name] = {"what": what, **{
            who: {"at_limit": send(who, (json.dumps(CHAT).encode(), at_limit, [])),
                  "over": send(who, (json.dumps(CHAT).encode(), over, []))} for who in ("key", "hotkey", "none")}}

    # --- the tool servers: the readers of LiteLLM behind the replacement, put back for a second answer to compare.
    from litellm.proxy.mcp_server import server as tool_servers
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
    ours = (MCPRequestHandler.extract_target_server_names_from_path, tool_servers._get_mcp_servers_in_path)
    def readers(of_handler, of_route):
        MCPRequestHandler.extract_target_server_names_from_path = staticmethod(of_handler)
        tool_servers._get_mcp_servers_in_path = of_route
    def both(ask):
        "What `ask` gives with the readers of this module, and with LiteLLM's own."
        answers = [ask()]
        readers(*(inspect.unwrap(reader) for reader in ours))
        try:
            answers.append(ask())
        finally:
            readers(*ours)
        return answers
    def shown(answer):
        "An answer without what differs from one request to the next."
        text = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f-]{22}", "(id)", json.dumps(answer["body"]))
        return [answer["status"], text]
    SERVERS = ["/mcp", "/mcp/made_up", "/made_up/mcp", "/mcp/made_up/tools/list", "/mcp/made_up,other",
               "/mcp/made_up,other/tools/list", "/mcp/other", "/mcp/sse"]
    initialize = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "made-up", "version": "1"}}}).encode()
    accept = [("accept", "application/json, text/event-stream")]
    report["servers"] = {f"{path}; {who}": both(lambda: shown(exchange(who, initialize, path, accept)))
                         for path in SERVERS for who in ("key", "none")}

    def websocket(who, path):
        "The opening of a WebSocket: the status and the body of what the server answers before any frame."
        head = f"GET {path} HTTP/1.1\r\nhost: gateway\r\nupgrade: websocket\r\nconnection: Upgrade\r\n"
        head += "sec-websocket-key: dGhlIHNhbXBsZSBub25jZQ==\r\nsec-websocket-version: 13\r\n"
        head += "".join(f"{name}: {value}\r\n" for name, value in caller(who))
        with socket.create_connection(("127.0.0.1", port), timeout=60) as sock:
            sock.sendall(head.encode() + b"\r\n")
            reader = sock.makefile("rb")
            line = reader.readline().decode().strip()
            answer = {}
            while (raw := reader.readline().decode().strip()):
                name, _, value = raw.partition(":")
                answer[name.lower()] = value.strip()
            text = reader.read(int(answer.get("content-length", 0))) if line.split(" ", 2)[1:2] != ["101"] else b""
        try:
            parsed = json.loads(text or b"null")
        except ValueError:
            parsed = text.decode("utf-8", "replace")[:200]
        return {"status": line.split(" ", 2)[1] if line else "none", "body": parsed}
    OPENED = {
        "segments": (deep("/v1/realtime", SEGMENTS), deep("/v1/realtime", SEGMENTS + 1)),
        "names": ("/v1/realtime/" + ",".join(S(100)), "/v1/realtime/" + ",".join(S(101))),
        "characters": (padded("/v1/realtime/", LONGEST), padded("/v1/realtime/", LONGEST + 1)),
    }
    report["websocket"] = {}
    for who in ("key", "none"):
        for name, (at_limit, over) in OPENED.items():
            report["websocket"][f"{name}; {who}"] = {"what": name, "at_limit": websocket(who, at_limit), "over": websocket(who, over)}
        report["websocket"][f"plain; {who}"] = websocket(who, "/v1/realtime?model=made-up-tee")
    # A metadata text nested deeper than the parser goes: answered as without this module.
    DEEP = "[" * 100000 + "," * 150
    report["nested"] = {who: {name: send(who, request) for name, request in {
        "metadata": chat(metadata=DEEP), "litellm_metadata": chat(litellm_metadata=DEEP),
        "metadata on messages": (json.dumps({**CHAT, "max_tokens": 5, "metadata": DEEP}).encode(), "/v1/messages", []),
        "closed": chat(metadata="[" * 100000 + "," * 150 + "]" * 100000)}.items()} for who in ("key", "hotkey", "none")}
    # Every list at its limit in one request.
    full = chat(tags=S(100), guardrails=S(100), metadata={"tags": S(100)})
    full = (full[0], full[1] + "?" + "&".join(f"k{number}=1" for number in range(100)), [("x-litellm-tags", ",".join(S(100)))])
    report["full"] = send("key", full)
    report["clients"] = clients()
    report["after"] = send("key", chat())
    report["turned_away"] = sorted(set(turned_away))
    server.should_exit = True
    print("ENTRIES " + json.dumps(report))
    """
)


def _run_probe(folder, **variables):
    (folder / "request_size_factory.py").write_text(_FACTORY_MODULE)
    env = {name: value for name, value in os.environ.items() if not name.startswith(("KUBETEE_", "ENTRIES_"))}
    env["PYTHONPATH"] = os.pathsep.join([str(folder), str(OVERLAY), env.get("PYTHONPATH", "")])
    env["KUBETEE_GAMMA_AUTH_FACTORY"] = "request_size_factory:build"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["LITELLM_MASTER_KEY"] = "sk-unit-entries"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The library that reads the opening of a WebSocket for uvicorn stops at 8 kB a line by itself.
    env["WEBSOCKETS_MAX_LINE_LENGTH"] = "200000"
    env.update(variables)
    result = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=folder, env=env, capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("ENTRIES "))
    return json.loads(line.removeprefix("ENTRIES "))


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return _run_probe(tmp_path_factory.mktemp("request-entries"))


LISTS = {
    "tags": "'tags'",
    "tags of objects": "'tags'",
    "metadata.tags": "'metadata.tags'",
    "litellm_metadata.tags": "'litellm_metadata.tags'",
    "metadata as a string": "'metadata.tags'",
    "guardrails": "'guardrails'",
    "metadata.guardrails": "'metadata.guardrails'",
    "fallbacks": "'fallbacks'",
    "model as a list": "'model'",
    "model with commas": "'model'",
    "tags on messages": "'tags'",
    "tags on responses": "'tags'",
    "tags on embeddings": "'tags'",
    "header x-litellm-tags": "the header 'x-litellm-tags'",
    "header fields": "its header fields",
    "query string": "its query string",
    "model, a list with commas": "'model'",
    "target_model_names": "'target_model_names'",
    "query model": "the parameter 'model' of its query string",
    "query model, no model in the body": "the parameter 'model' of its query string",
    "query model, stream": "the parameter 'model' of its query string",
    "query target_model_names": "the parameter 'target_model_names' of its query string",
    "header x-litellm-model": "the header 'x-litellm-model'",
    "session.model": "its model names",
    "completion.model": "its model names",
    "names in a file id": "its model names",
}
# Lists that LiteLLM answers itself at 100 entries: names of models that do not exist, a tag that is no text, a
# route that wants more than this request holds.
ANSWERED_BY_LITELLM = {"model as a list", "model with commas", "fallbacks", "tags of objects", *list(LISTS)[16:]}
WHO = ("key", "hotkey", "none")


def _message(answer):
    body = answer["body"]
    if not isinstance(body, dict) or not isinstance(body.get("error"), dict):
        return ""
    return body["error"].get("message", "")


def test_real_proxy_start_check_and_place(report):
    assert report["start_line"] == (
        "request entries: at most 100 header fields, query parameters, tags, guardrails, model names and "
        "fallbacks in one request, and a path of at most 32 segments, 100 names and 8192 characters"
    )
    layers = report["layers"]
    assert layers[:3] == ["ServerErrorMiddleware", "ErrorTextMiddleware", "RequestSizeMiddleware"]
    assert layers.index("RequestEntriesMiddleware") < layers.index("GammaHotkeyMiddleware")
    assert layers.count("RequestEntriesMiddleware") == 1
    assert report["warm key"] == ["200"] * 3 and report["warm hotkey"] == ["200"] * 3


def test_real_proxy_reaches_this_machine_only(report):
    """The guard of the probe, proven before the proxy is imported: an address elsewhere is refused by name, by
    number and from the event loop, and this machine is not."""
    guard = report["guard"]
    for way in ("by name", "by number", "from the event loop"):
        assert guard[way].startswith("this process reaches this machine only, not "), guard
    assert guard["this machine"] == "connected", guard
    assert {"gateway.invalid", "192.0.2.1"} <= set(report["turned_away"])


def test_real_proxy_start_check_fails_when_the_key_check_reads_with_litellms_own_reader(tmp_path):
    answer = _run_probe(tmp_path, ENTRIES_VARIANT="not_wrapped")
    assert answer["not_wrapped"] == "the reader as the key check has bound it is not wrapped by kubetee_request_entries"


@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize("name", LISTS)
def test_real_proxy_refuses_101_entries_and_not_100(report, name, who):
    case = report["lists"][name][who]
    over = case["over"]
    assert (over["status"], _message(over)) == ("400", SENTENCE.format(count=101, where=LISTS[name])), over
    at_limit = case["at_limit"]
    assert "The gateway accepts at most" not in json.dumps(at_limit["body"]), at_limit
    if who == "none":
        assert at_limit["status"] == "401", at_limit
    elif name in ANSWERED_BY_LITELLM:
        assert at_limit["status"].isdigit(), at_limit
    else:
        assert at_limit["status"] == "200", at_limit


@pytest.mark.parametrize("name", ["tags on messages"])
def test_real_proxy_refuses_in_the_error_shape_of_the_route(report, name):
    body = report["lists"][name]["key"]["over"]["body"]
    assert body["type"] == "error" and body["error"]["type"] == "invalid_request_error", body
    openai = report["lists"]["tags"]["key"]["over"]["body"]["error"]
    assert (openai["type"], openai["param"], str(openai["code"])) == ("invalid_request_error", "tags", "400"), openai


@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize(
    ("name", "param"),
    [
        ("tags", "tags"),
        ("metadata.tags", "metadata.tags"),
        ("header x-litellm-tags", "x-litellm-tags"),
        ("header fields", "headers"),
        ("query string", "query"),
        ("query model", "model"),
        ("query target_model_names", "target_model_names"),
        ("header x-litellm-model", "x-litellm-model"),
        ("session.model", "model"),
        ("names in a file id", "model"),
    ],
)
def test_real_proxy_refuses_a_head_and_a_body_in_the_same_form(report, name, param, who):
    """The same members with the same kinds of value, whether the head or the body holds the list."""
    of_a_body = report["lists"]["tags"][who]["over"]["body"]["error"]
    error = report["lists"][name][who]["over"]["body"]["error"]
    assert sorted(error) == sorted(of_a_body) == ["code", "message", "param", "request_id", "type"], error
    assert (error["type"], error["param"], str(error["code"])) == ("invalid_request_error", param, "400"), error


def test_real_proxy_does_not_refuse_what_the_client_libraries_send(report):
    clients = report["clients"]
    for name, answer in clients["answers"].items():
        assert "The gateway accepts at most" not in answer, (name, answer)
    for name in ("openai chat", "openai chat, stream", "openai chat, header tags", "openai chat, two models",
                 "openai responses", "openai embeddings", "anthropic messages", "anthropic messages, stream",
                 "anthropic beta messages"):
        assert clients["answers"][name] == "ok", (name, clients["answers"][name])
    fewest, most = clients["header_fields"]
    assert 5 < fewest <= most < MOST // 2, clients["header_fields"]


# --- the path, through the real proxy ---------------------------------------------------------------

PATHS = [
    "segments: a file id",
    "segments: a tool server",
    "segments: a model in the path",
    "segments: no route",
    "names: tool servers",
    "names: a model in the path",
    "characters: a file id",
]
OPENED = ["segments", "names", "characters"]
PATH_LIMITS = {"segments": SEGMENTS, "names": MOST, "characters": LONGEST}


def _assert_refused_path(answer, what, shape):
    message = PATH_SENTENCE.format(count=PATH_LIMITS[what] + 1, what=what, limit=PATH_LIMITS[what])
    assert (answer["status"], _message(answer)) == ("400", message), answer
    error = answer["body"]["error"]
    # The members of the refusal of a body; the id of the request is added on the routes that get one.
    assert sorted(set(error) - {"request_id"}) == sorted(set(shape) - {"request_id"}) == ["code", "message", "param", "type"], error
    assert (error["type"], error["param"], str(error["code"])) == ("invalid_request_error", "path", "400"), error
    # Short, and without any part of the path.
    assert len(json.dumps(answer["body"])) < 300, answer
    assert not any(part in error["message"] for part in ("/b", "ccc", "0001")), answer


@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize("name", PATHS)
def test_real_proxy_refuses_a_path_one_over_a_limit_and_not_at_it(report, name, who):
    case = report["paths"][name]
    _assert_refused_path(case[who]["over"], case["what"], report["lists"]["tags"][who]["over"]["body"]["error"])
    at_limit = case[who]["at_limit"]
    # Passed on to LiteLLM, which answers for the route.
    assert at_limit["status"].isdigit(), at_limit
    assert "The gateway accepts at most" not in json.dumps(at_limit["body"]), at_limit
    if "tool server" in name:
        # The tool servers of the path were read and the caller was checked for them: the settings of the tool
        # servers have loaded, and this is the answer of that check.
        assert at_limit["status"] in TOOL_SERVERS_AT_LIMIT[who], at_limit
    if who == "none" and "a model in the path" in name:
        assert at_limit["status"] == "401", at_limit


# A key that is not allowed the servers, a hotkey without credit for them, and no key.
TOOL_SERVERS_AT_LIMIT = {"key": ("401", "406"), "hotkey": ("402", "406"), "none": ("401",)}


def test_real_proxy_answers_for_a_tool_server_as_with_litellms_own_readers(report):
    """Each form of a path that names tool servers, with a key and without: the same answer with the readers of
    this module and with LiteLLM's own put back."""
    servers = report["servers"]
    assert len(servers) == 16
    for name, (ours, own) in servers.items():
        assert ours == own, name
        assert ours[0].isdigit() and ours[0] != "503", (name, ours)
    # One server by either form of its path: no key is asked to sign in, a key that is not allowed it is told so.
    for path in ("/mcp/made_up", "/made_up/mcp"):
        assert servers[f"{path}; none"][0][0] == "401" and servers[f"{path}; key"][0][0] == "403", path
        assert "made_up" in servers[f"{path}; key"][0][1], servers[f"{path}; key"]
    assert "made_up, other" in servers["/mcp/made_up,other; key"][0][1], servers["/mcp/made_up,other; key"]


@pytest.mark.parametrize("who", ["key", "none"])
@pytest.mark.parametrize("name", OPENED)
def test_real_proxy_refuses_the_path_of_a_websocket_like_that_of_a_request(report, name, who):
    case = report["websocket"][f"{name}; {who}"]
    _assert_refused_path(case["over"], case["what"], report["lists"]["tags"][who]["over"]["body"]["error"])
    for answer in (case["at_limit"], report["websocket"][f"plain; {who}"]):
        assert answer["status"].isdigit() and "The gateway accepts at most" not in json.dumps(answer["body"]), answer


@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize("name", ["metadata", "litellm_metadata", "metadata on messages", "closed"])
def test_real_proxy_answers_a_metadata_text_nested_too_deeply_as_litellm_does(report, name, who):
    """No error of the gateway and no refusal of this module: the answers LiteLLM gives without it."""
    answer = report["nested"][who][name]
    assert "The gateway accepts at most" not in json.dumps(answer["body"]), answer
    expected = "401" if who == "none" else "400" if name == "metadata on messages" else "200"
    assert answer["status"] == expected, answer


def test_real_proxy_passes_every_list_at_its_limit_in_one_request(report):
    assert report["full"]["status"] == "200", report["full"]


@pytest.mark.parametrize("who", ["key", "hotkey"])
@pytest.mark.parametrize("name", ["stop", "messages", "tools", "embedding inputs"])
def test_real_proxy_passes_what_a_provider_receives(report, name, who):
    answer = report["passed_on"][name][who]
    assert answer["status"] == "200", answer


def test_real_proxy_serves_on_after_the_refusals(report):
    assert report["after"]["status"] == "200", report["after"]
