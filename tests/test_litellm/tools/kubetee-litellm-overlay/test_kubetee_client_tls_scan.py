# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Which names in a request change what a backend receives: a scan of the pinned base.

``kubetee_client_tls`` refuses the names it lists. This file looks for the ones it does not list:
it collects every name the pinned base can read from a call (``candidates``), sends each one in a
request with the refusal taken out, and compares what the backend received with the same request
without the name. A name that changes the path, a header, the host or the deployment of the
outbound request, or that gets an answer with no request to a backend at all, must be one
the module refuses, or one listed here with the reason it is left alone. A base update that
starts to honour another name fails here.

Each name is sent at the root of the request, and inside ``extra_body`` (``PLACEMENTS``). A
fallback entry needs no scan: the module accepts no key in one but ``model``.

Where the names come from:

- every field a deployment can carry (``GenericLiteLLMParams``), LiteLLM's own list of call
  settings (``all_litellm_params``) and upstream's list of deployment credential fields;
- every ``kwargs.get("…")``, ``kwargs.pop("…")`` and ``kwargs["…"]`` in the ``litellm`` package,
  and the same reads of ``litellm_params``;
- the same reads of ``optional_params``, ``non_default_params`` and ``params`` outside the
  provider directories and in the providers the gateway's deployments use (``PROVIDER_CODE``);
- the same reads of the request body (``data``, ``request_data``) in the proxy's request path;
- the named parameters of the entry functions (``ENTRY_FUNCTIONS``).

What it cannot find: a name that only acts with a value of its own shape (the header fields,
which have their own tests), a name that acts only on a provider or a deployment setting the
rows of this file do not have, and a name whose effect is not in what leaves the gateway (what
is logged or billed for a call).
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "kubetee_client_tls_cases", Path(__file__).with_name("test_kubetee_client_tls.py")
)
assert _SPEC is not None and _SPEC.loader is not None
cases = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = cases
_SPEC.loader.exec_module(cases)

import aiohttp  # noqa: E402
import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.litellm_core_utils import clientside_credential_handler  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402
from litellm.proxy.auth import auth_utils  # noqa: E402
from litellm.types import utils as types_utils  # noqa: E402
from litellm.types.router import GenericLiteLLMParams  # noqa: E402

tls = cases.tls
gateway = cases.gateway
without_the_refusal = cases.without_the_refusal

PACKAGE = Path(litellm.__file__).parent
PROVIDER_CODE = (
    "llms/openai/",
    "llms/hosted_vllm/",
    "llms/openai_like/",
    "llms/azure/",
    "llms/custom_httpx/",
    "llms/base_llm/",
)
# The proxy's request path; the management, guardrail, database and UI directories read their own bodies.
NOT_THE_REQUEST_PATH = ("proxy/management_endpoints/", "proxy/_experimental/", "proxy/guardrails/", "proxy/db/")
ENTRY_FUNCTIONS = (
    "completion",
    "acompletion",
    "embedding",
    "aembedding",
    "text_completion",
    "atext_completion",
    "responses",
    "aresponses",
    "image_generation",
    "aimage_generation",
    "anthropic_messages",
    "rerank",
    "arerank",
    "transcription",
    "speech",
    "moderation",
    "get_llm_provider",
)


def _reads(variables: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + variables + r")(?:\.(?:get|pop)\(\s*|\[)[\"'](\w+)[\"']")


KEYWORD_READS = _reads("kwargs|litellm_params")
PARAMETER_READS = _reads("optional_params|non_default_params|params")
BODY_READS = _reads("data|request_data|_data")


def candidates() -> dict[str, set[str]]:
    """The names a call of the pinned base can read, by where they were found."""
    found: dict[str, set[str]] = {
        "deployment fields": set(GenericLiteLLMParams.model_fields),
        "call settings": set(types_utils.all_litellm_params),
        "credential fields": set(clientside_credential_handler._ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE),
        "keyword reads": set(),
        "parameter reads": set(),
        "body reads": set(),
        "entry functions": set(),
    }
    for path in PACKAGE.rglob("*.py"):
        name = path.relative_to(PACKAGE).as_posix()
        text = path.read_text(errors="ignore")
        found["keyword reads"] |= set(KEYWORD_READS.findall(text))
        if name.startswith("proxy/"):
            if name.count("/") <= 2 and not name.startswith(NOT_THE_REQUEST_PATH):
                found["body reads"] |= set(BODY_READS.findall(text))
        elif not name.startswith(("llms/", "integrations/")) or name.startswith(PROVIDER_CODE):
            found["parameter reads"] |= set(PARAMETER_READS.findall(text))
    for function_name in ENTRY_FUNCTIONS:
        try:
            parameters = inspect.signature(getattr(litellm, function_name)).parameters
        except (AttributeError, TypeError, ValueError):
            continue
        found["entry functions"] |= {
            name
            for name, parameter in parameters.items()
            if parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)
        }
    return found


# The request itself, and the containers whose contents have their own tests.
THE_REQUEST = {
    "model",
    "messages",
    "input",
    "prompt",
    "stream",
    "max_tokens",
    "metadata",
    "litellm_metadata",
    "fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
    "router_settings_override",
    *tls.KEYWORD_CONTAINERS,
}
REFUSED = {*tls.REFUSED_FIELDS, *tls.SELECTOR_FIELDS, *tls.CALL_ARGUMENT_FIELDS, *tls.HEADER_FIELDS}
# Where a name is sent, and what the module refuses there beyond ``REFUSED``.
PLACEMENTS = {
    "at the root": lambda name, value: {name: value},
    "in extra_body": lambda name, value: {"extra_body": {name: value}},
}
# Names of the refused ones that a plain value shows at these rows: the scan must find them, or it
# is not looking.
MUST_BE_FOUND = {
    "api_key",
    "azure",
    "deployment_id",
    "litellm_credential_name",
    "organization",
    "text_completion",
    "use_chat_completions_api",
    "use_litellm_proxy",
    "extra_headers",
    "headers",
}
# Names that change the outbound request and are left alone, with the reason.
LEFT_ALONE: dict[str, str] = {
    # The client library reports the read timeout of the call in ``x-stainless-read-timeout``.
    "timeout": "a request parameter, held to a number of seconds in range by the module; the backend sees it "
    "as the read timeout header of the client library",
    "request_timeout": "the same, under LiteLLM's older name",
    # Parameters of the Anthropic Messages API. LiteLLM serves a Messages request on an ``openai/``
    # deployment through the Responses API, and through chat completions when the request uses a
    # parameter that path does not carry: same host, same key, another API of the same backend.
    "stop_sequences": "a Messages parameter; LiteLLM's own choice of the API that carries it",
    "compaction": "a Messages parameter; LiteLLM's own choice of the API that carries it",
}
# Names that change the outbound request from inside ``extra_body`` and are left alone.
LEFT_ALONE_IN_EXTRA_BODY: dict[str, str] = {}
# The text the scan sends: the name of a stored credential, and of a deployment no request of
# the scan names, so a name that selects either one shows.
STORED = "kt-probe"
VALUES: tuple[object, ...] = (STORED, True, {STORED: STORED})
# Headers that follow the body or the client library, not a name of the request.
VOLATILE = {"content-length", "content-type", "accept", "accept-encoding", "connection", "user-agent"}
COMBINATIONS = (
    ("at the root", "chat", "hosted_vllm-row"),
    ("at the root", "chat", "openai-row"),
    ("at the root", "chat", "stored-row"),
    ("at the root", "responses", "hosted_vllm-row"),
    ("at the root", "messages", "openai-row"),
    ("at the root", "embeddings", "hosted_vllm-row"),
    ("in extra_body", "chat", "hosted_vllm-row"),
    ("in extra_body", "chat", "openai-row"),
)


def differs(got: tuple, status: int, usual: tuple) -> bool:
    """Whether a request left the gateway another way than the same request without the name.

    Nothing sent at all is the base refusing or failing the request before any call, unless the
    client still got a 200: then something other than a backend answered it.
    """
    if got == usual:
        return False
    return got != ((), ()) or status == 200


def test_an_answer_without_a_backend_call_counts_as_a_change():
    usual = ((("/v1/chat/completions", "served", ()),), ())
    assert not differs(usual, 200, usual)
    assert not differs(((), ()), 400, usual)
    assert not differs(((), ()), 500, usual)
    assert differs(((), ()), 200, usual)
    assert differs(((("/v1/chat/completions", "served-other", ()),), ()), 200, usual)
    assert differs(((("/v1/completions", "served", ()),), ()), 200, usual)
    assert differs((usual[0], ("POST http://elsewhere.test/v1/chat/completions",)), 200, usual)
    assert differs(((), ("POST http://elsewhere.test/v1/chat/completions",)), 502, usual)


def test_the_scan_reads_the_places_it_says():
    found = candidates()
    assert all(found.values()), {where: len(names) for where, names in found.items()}
    every = set().union(*found.values())
    # The names refused only so that a base update cannot start to honour them are read nowhere.
    read = {*tls.SELECTOR_FIELDS, *tls.CALL_ARGUMENT_FIELDS, "ssl_verify", "extra_headers", "headers"}
    assert read <= every, sorted(read - every)
    assert MUST_BE_FOUND <= every - set(auth_utils._BANNED_REQUEST_BODY_PARAMS)
    assert len(every) > 800, len(every)


def test_a_candidate_upstream_refuses_is_refused_by_upstreams_own_check():
    """The scan leaves these out: the base refuses them in a request before any call is made."""
    check = auth_utils.is_request_body_safe.__wrapped__
    banned = set().union(*candidates().values()) & set(auth_utils._BANNED_REQUEST_BODY_PARAMS)
    assert len(banned) > 200
    for name in sorted(banned):
        with pytest.raises(ValueError):
            check(request_body={"model": "m", name: "x"}, general_settings={}, llm_router=None, model="m")


@cases.on_one_loop
async def test_no_name_outside_the_refused_ones_changes_what_a_backend_receives(
    gateway, without_the_refusal, monkeypatch
):
    from litellm.models.credentials import CredentialItem

    other = cases.Backend()
    backend = gateway.backend
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="row-credential",
                credential_info={},
                credential_values={"api_key": cases.ROW_KEY, "api_base": backend.api_base},
            ),
            # A stored credential under the text the scan sends: a name that selects one shows.
            CredentialItem(
                credential_name=STORED,
                credential_info={},
                credential_values={"api_key": "sk-unit-test-other-credential", "api_base": other.api_base},
            ),
        ],
    )
    # Each deployment serves a model of its own name, so the backend can tell which one called it.
    rows = [
        cases._row("hosted_vllm-row", "hosted_vllm/served-a", backend.api_base),
        cases._row("openai-row", "openai/served-b", backend.api_base),
        {
            "model_name": "stored-row",
            "litellm_params": {
                "model": "hosted_vllm/served-c",
                "litellm_credential_name": "row-credential",
                "num_retries": 0,
            },
            "model_info": {"id": "stored-row"},
        },
        # No request of the scan names this one: a name that routes to it shows as another model.
        cases._row(STORED, "hosted_vllm/served-other", backend.api_base),
        # Nothing listens there: the request below moves to its fallback.
        cases._row("dead-row", "hosted_vllm/dead", "http://127.0.0.1:9/v1"),
    ]
    monkeypatch.setattr(
        proxy_server, "llm_router", Router(model_list=rows, num_retries=0, allowed_fails=100000, cooldown_time=0)
    )

    own = urlsplit(backend.api_base).netloc
    elsewhere: list[str] = []

    def record(method: str, url: object) -> None:
        netloc = urlsplit(str(url)).netloc
        if netloc not in (own, "gateway.test"):
            elsewhere.append(f"{method} {url}")

    aiohttp_request = aiohttp.ClientSession._request

    async def records_aiohttp(self, method, url, *args, **kwargs):
        record(method, url)
        return await aiohttp_request(self, method, url, *args, **kwargs)

    monkeypatch.setattr(aiohttp.ClientSession, "_request", records_aiohttp)
    httpx_send = httpx.AsyncClient.send

    async def records_httpx(self, request, *args, **kwargs):
        record(request.method, request.url)
        return await httpx_send(self, request, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", records_httpx)
    httpx_send_sync = httpx.Client.send

    def records_httpx_sync(self, request, *args, **kwargs):
        record(request.method, request.url)
        return httpx_send_sync(self, request, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", records_httpx_sync)

    transport = httpx.ASGITransport(app=proxy_server.app)
    authorization = {"Authorization": f"Bearer {cases.MASTER_KEY}"}

    async def received(client: httpx.AsyncClient, path: str, body: dict) -> tuple[tuple, int]:
        """What left the gateway for this request, and the status the client got."""
        litellm.in_memory_llm_clients_cache.flush_cache()
        backend.hits.clear()
        backend.headers.clear()
        backend.models.clear()
        elsewhere.clear()
        response = await client.post(path, headers=authorization, json=body)
        await response.aread()
        sent = tuple(
            (hit, model, tuple(sorted((name, value) for name, value in headers.items() if name not in VOLATILE)))
            for hit, model, headers in zip(list(backend.hits), list(backend.models), list(backend.headers))
        )
        return (sent, tuple(sorted(set(elsewhere)))), response.status_code

    names = sorted(set().union(*candidates().values()) - set(auth_utils._BANNED_REQUEST_BODY_PARAMS) - THE_REQUEST)
    changed: dict[str, dict[str, list[str]]] = {placement: {} for placement in PLACEMENTS}
    requests = 0
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=60) as client:
            # The scan sees an answer that no backend sent: the canned answer of a fallback entry.
            path, make = cases.ROUTES["chat"]
            usual, status = await received(client, path, {**make("dead-row"), "fallbacks": [{"model": STORED}]})
            assert status == 200 and [model for _, model, _ in usual[0]] == ["served-other"], (status, usual)
            canned = {**make("dead-row"), "fallbacks": [{"model": STORED, "mock_response": "canned"}]}
            got, status = await received(client, path, canned)
            assert status == 200 and not got[0] and differs(got, status, usual), (status, got)
            for placement, route, row in COMBINATIONS:
                path, make = cases.ROUTES[route]
                usual, status = await received(client, path, make(row))
                assert status == 200 and usual[0] and not usual[1], (route, row, status, usual)
                assert (await received(client, path, make(row)))[0] == usual, (route, row)
                for name in names:
                    for value in VALUES:
                        got, status = await received(client, path, {**make(row), **PLACEMENTS[placement](name, value)})
                        requests += 1
                        if differs(got, status, usual):
                            headers = {pair for _, _, sent in got[0] for pair in sent}
                            headers ^= {pair for _, _, sent in usual[0] for pair in sent}
                            changed[placement].setdefault(name, []).append(
                                f"{route} on {row}, {value!r}: {status}, to the backend "
                                f"{[(hit, model) for hit, model, _ in got[0]]}, headers that differ {sorted(headers)}, "
                                f"elsewhere {list(got[1])}"
                            )
    finally:
        other.close()
    found = {placement: len(names_) for placement, names_ in changed.items()}
    print(f"scan: {len(names)} names, {requests} requests, names that change the outbound request: {found}")  # noqa: T201
    for placement, names_ in changed.items():
        for name, where in sorted(names_.items()):
            print(f"scan: {placement}: {name}: {where[0]}")  # noqa: T201
    at_the_root, in_extra_body = changed["at the root"], changed["in extra_body"]
    unexpected = {name: where for name, where in at_the_root.items() if name not in REFUSED and name not in LEFT_ALONE}
    assert not unexpected, unexpected
    assert MUST_BE_FOUND <= set(at_the_root), sorted(MUST_BE_FOUND - set(at_the_root))
    assert set(LEFT_ALONE) <= set(at_the_root), sorted(set(LEFT_ALONE) - set(at_the_root))
    unexpected = {
        name: where
        for name, where in in_extra_body.items()
        if name not in REFUSED and not tls.is_control_field(name) and name not in LEFT_ALONE_IN_EXTRA_BODY
    }
    assert not unexpected, unexpected
    assert set(LEFT_ALONE_IN_EXTRA_BODY) <= set(in_extra_body), sorted(
        set(LEFT_ALONE_IN_EXTRA_BODY) - set(in_extra_body)
    )
