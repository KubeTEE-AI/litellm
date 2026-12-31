# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Text completions answer with the clients of chat completions, on every kind of row, streamed or not.

The real proxy app and router, with the overlay's sitecustomize hooks. Local TLS servers stand in for a
backend that requires a client certificate and for the outside providers; the names resolve to them.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
from pathlib import Path

import certifi
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # test-quality-ok: the support modules beside this file

import backend_pin_support as support  # noqa: E402
from content_filter_support import MASTER_KEY, call, load_overlay  # noqa: E402
from tls_provider_support import TEXT, Provider  # noqa: E402

# The gateway's east-west directory, in place before sitecustomize reads its path: CA, client certificate and key.
_DIRECTORY = tempfile.TemporaryDirectory(prefix="kubetee-text-completion-")
EASTWEST = support.Authority(Path(_DIRECTORY.name))
for issued, name in zip(EASTWEST.issue("gateway-client", client=True)[:2], ("tls.crt", "tls.key")):
    issued.rename(EASTWEST.directory / name)
os.environ["KUBETEE_EASTWEST_DIR"] = str(EASTWEST.directory)  # test-quality-ok: read once, when sitecustomize runs

load_overlay()

import httpcore  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import redpill_tee  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.llms.custom_httpx import http_handler  # noqa: E402
from litellm.llms.openai.completion import handler as text  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

on_module_loop = pytest.mark.asyncio(loop_scope="module")

OWN = "own"
OWN_HOST = "backend.example.test"
OUTSIDE = {upstream.origin: upstream for upstream in redpill_tee.UPSTREAMS}
KEY = "unit-test-" + "key"


def tags(origin: str) -> list[str]:
    return [f"origin={origin}", "tee"]


def row(name: str, api_base: str, api_key: str, model: str = "openai/served-model") -> dict:
    info = {"id": f"row-{name}", "tags": tags("kubetee" if name == OWN else name), "allow_fail_open": False}
    if name != OWN:
        info |= {"upstream_tracking": "receipt-forwarded-unverified", "access_groups": ["origin-redpill-models"]}
    return {"model_name": name, "model_info": info,
            "litellm_params": {"model": model, "api_base": api_base, "api_key": api_key, "tags": info["tags"], "num_retries": 0}}


@pytest.fixture
def servers(monkeypatch, tmp_path):
    """The own backend and the outside provider, and the router with one row per origin."""
    public = support.Authority(tmp_path)
    own = Provider(EASTWEST, OWN_HOST, client_ca=EASTWEST, require_client=True)
    outside = Provider(public, "provider.example.test", client_ca=EASTWEST, extra_hosts=tuple(u.host for u in OUTSIDE.values()))
    hosts = {OWN_HOST: own.port, **{upstream.host: outside.port for upstream in OUTSIDE.values()}}
    real, connect = socket.getaddrinfo, httpcore._backends.auto.AutoBackend.connect_tcp

    def getaddrinfo(host, port, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        return real("127.0.0.1", hosts[name], *args, **kwargs) if name in hosts else real(host, port, *args, **kwargs)

    async def connect_tcp(self, host, port, **kwargs):
        return await connect(self, "127.0.0.1" if host in hosts else host, hosts.get(host, port), **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(httpcore._backends.auto.AutoBackend, "connect_tcp", connect_tcp)
    monkeypatch.setattr(certifi, "where", lambda: str(public.ca_file))
    monkeypatch.setattr(litellm, "ssl_verify", str(EASTWEST.ca_file))
    monkeypatch.setattr(http_handler, "_ssl_context_cache", {})
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    rows = [row(OWN, f"https://{OWN_HOST}:{own.port}/v1", KEY)]
    for origin, upstream in OUTSIDE.items():
        monkeypatch.setenv(upstream.key_env, KEY)
        served = upstream.models[0] if upstream.models else f"served-model{upstream.tee_suffix or ''}"
        rows.append(row(origin, upstream.api_base, f"os.environ/{upstream.key_env}", f"openai/{served}"))
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=rows, num_retries=0))
    yield {OWN: own, **dict.fromkeys(OUTSIDE, outside)}
    own.close()
    outside.close()
    litellm.in_memory_llm_clients_cache.flush_cache()


@on_module_loop
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("name", [OWN, *OUTSIDE])
@pytest.mark.parametrize(("path", "body"), [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}]}),
    ("/v1/completions", {"prompt": "hello"}),
], ids=["chat", "text"])
async def test_the_row_answers(servers, path, body, name, stream):
    response = await call("POST", path, json={"model": name, "stream": stream, **body})
    assert response.status_code == 200 and TEXT in response.text, response.text
    server = servers[name]
    assert [sent for sent, _ in server.requests if sent == path] == [path]
    # The client certificate is presented to the backend that requires it, and to no other server.
    assert server.client_certificates == (len(server.requests) if name == OWN else 0)


# ---------------------------------------------------------------- the clients the handler builds


BUILDERS = ("build_openai_client", "build_async_openai_client")


def other_factory():
    raise AssertionError("not the client factory of chat completions")


def build(name: str, api_base: str, litellm_params: dict):
    return getattr(text, name)(api_key=KEY, api_base=api_base, timeout=5.0, max_retries=None, organization=None,
                               litellm_params=litellm_params, static_key_http_client_factory=other_factory)


@pytest.mark.parametrize("origin", OUTSIDE)
@pytest.mark.parametrize("name", BUILDERS)
def test_an_outside_provider_gets_the_client_of_chat_completions(origin, name):
    upstream = OUTSIDE[origin]
    params = {"model_info": {"tags": tags(origin)}}
    client = build(name, upstream.api_base, params)
    chat = redpill_tee.build_public_upstream_client(is_async=name == BUILDERS[1], api_base=upstream.api_base,
                                                    api_key=KEY, litellm_params=params)
    assert type(client._client._transport) is type(chat._client._transport)
    assert client.max_retries == chat.max_retries
    if origin == "redpill" and name == BUILDERS[1]:
        assert isinstance(client._client._transport, receipts.ReceiptCapturingTransport)


@pytest.mark.parametrize("name", BUILDERS)
def test_a_row_without_its_provider_tags_gets_no_client(name):
    for upstream in OUTSIDE.values():
        with pytest.raises(ValueError, match=upstream.name):
            build(name, upstream.api_base, {"model_info": {"tags": []}})


def test_the_builders_are_replaced_once():
    before = [getattr(text, name) for name in BUILDERS]
    redpill_tee.apply_text_completion_clients()
    assert [getattr(text, name) for name in BUILDERS] == before


def test_the_builders_are_not_replaced_again_under_the_encrypted_transports_guard(monkeypatch):
    for name in BUILDERS:
        def guard(*args, _inner=getattr(text, name), **kwargs):
            return _inner(*args, **kwargs)
        guard._kubetee_original = getattr(text, name)
        monkeypatch.setattr(text, name, guard)
    before = [getattr(text, name) for name in BUILDERS]
    redpill_tee.apply_text_completion_clients()
    assert [getattr(text, name) for name in BUILDERS] == before


def test_the_start_check_passes_and_refuses_other_clients(monkeypatch):
    redpill_tee.assert_text_completion_clients()
    for name in BUILDERS:
        with monkeypatch.context() as patch:
            patch.setattr(text, name, getattr(text, name).__wrapped__)
            with pytest.raises(RuntimeError, match="do not use the clients of chat completions"):
                redpill_tee.assert_text_completion_clients()

    class Moved:
        """A handler without the two builders."""

    monkeypatch.setattr(text, "OpenAITextCompletion", Moved)
    with pytest.raises(RuntimeError, match="no longer builds its clients with build_openai_client"):
        redpill_tee.assert_text_completion_clients()
