# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final, Protocol, cast

import httpx
import pytest
import respx

import litellm

_MODULE_PATH: Final = (
    Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay" / "kubetee_firecrawl_self_hosted.py"
)
_SPEC: Final = importlib.util.spec_from_file_location("kubetee_firecrawl_self_hosted", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None, f"cannot load {_MODULE_PATH}"
_MODULE: Final = importlib.util.module_from_spec(_SPEC)
sys.modules["kubetee_firecrawl_self_hosted"] = _MODULE
_SPEC.loader.exec_module(_MODULE)

from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.firecrawl.search.transformation import FirecrawlSearchConfig


class _FirecrawlWithSelfHostedSearch(Protocol):
    """Interface installed by the measured overlay on the real provider."""

    def validate_environment(
        self,
        headers: dict[str, str],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,
    ) -> dict[str, str]: ...


class _SearchOperation(Protocol):
    """The public SDK fields needed by this transport test."""

    def __call__(
        self,
        *,
        query: str,
        search_provider: str,
        api_base: str,
        max_results: int,
    ) -> object: ...


class _SearchApi(Protocol):
    search: _SearchOperation


class _RecordedCall(Protocol):
    """The recorded request is checked as an actual HTTP request below."""

    request: object


def _provider() -> _FirecrawlWithSelfHostedSearch:
    return cast(_FirecrawlWithSelfHostedSearch, FirecrawlSearchConfig())


def _search_self_hosted(query: str, api_base: str, max_results: int) -> SearchResponse:
    operation: Final = cast(_SearchApi, litellm).search
    result: Final = operation(
        query=query,
        search_provider="firecrawl",
        api_base=api_base,
        max_results=max_results,
    )
    # Do not assume the SDK's sync/async union: require the actual sync result.
    assert isinstance(result, SearchResponse)
    return result


def test_keyless_custom_api_base_preserves_supplied_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)

    headers: Final = _provider().validate_environment(
        headers={"X-Client-Header": "preserved"},
        api_base="http://firecrawl.internal:3002/v2",
    )

    assert headers == {
        "X-Client-Header": "preserved",
        "Content-Type": "application/json",
    }


@pytest.mark.parametrize(
    "api_base",
    [None, "https://api.firecrawl.dev/v2", "https://API.FIRECRAWL.DEV:443/v2/"],
)
def test_cloud_without_a_credential_preserves_the_original_failure(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None
) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)
    headers: Final = {"X-Client-Header": "preserved"}

    with pytest.raises(
        ValueError,
        match=r"^FIRECRAWL_API_KEY is not set\. Set `FIRECRAWL_API_KEY` environment variable\.$",
    ):
        _provider().validate_environment(headers=headers, api_base=api_base)

    assert headers == {"X-Client-Header": "preserved"}


def test_custom_api_base_sends_a_caller_supplied_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)

    headers: Final = _provider().validate_environment(
        headers={"X-Client-Header": "preserved"},
        api_key="synthetic-self-hosted-key",
        api_base="http://firecrawl.internal:3002/v2",
    )

    assert headers == {
        "X-Client-Header": "preserved",
        "Authorization": "Bearer synthetic-self-hosted-key",
        "Content-Type": "application/json",
    }


def test_custom_api_base_preserves_the_server_credential_destination_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FIRECRAWL_API_KEY", "server-managed-key")
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)

    with pytest.raises(ValueError, match="Refusing to send the server-configured FIRECRAWL_API_KEY"):
        _provider().validate_environment(
            headers={},
            api_base="http://firecrawl.internal:3002/v2",
        )


def test_keyless_custom_api_base_uses_the_standard_search_transport(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)
    route: Final = respx_mock.post("http://firecrawl.internal:3002/v2/search").mock(
        return_value=httpx.Response(
            200,
            json={"success": True, "data": {"web": [{"title": "Self-hosted", "url": "https://example.com"}]}},
        )
    )

    response: Final = _search_self_hosted(
        query="test query",
        api_base="http://firecrawl.internal:3002/v2",
        max_results=1,
    )

    assert route.call_count == 1
    recorded: Final = cast(_RecordedCall, route.calls[0])
    sent: Final = recorded.request
    assert isinstance(sent, httpx.Request)
    assert "authorization" not in sent.headers
    assert sent.headers["content-type"] == "application/json"
    assert json.loads(sent.content) == {
        "query": "test query",
        "limit": 1,
        "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True},
    }
    assert [(result.title, result.url) for result in response.results] == [("Self-hosted", "https://example.com")]


def test_proxy_import_process_activates_the_overlay_through_sitecustomize() -> None:
    repo_root: Final = Path(__file__).resolve().parents[4]
    env: Final = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(repo_root / "tools/kubetee-litellm-overlay"), str(repo_root)))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("FIRECRAWL_API_KEY", None)
    env.pop("FIRECRAWL_API_BASE", None)

    result: Final = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            """
import sys
import litellm.proxy.proxy_server
assert "kubetee_firecrawl_self_hosted" in sys.modules, "sitecustomize did not load the overlay"
from litellm.llms.firecrawl.search.transformation import FirecrawlSearchConfig
headers = FirecrawlSearchConfig().validate_environment(
    headers={"X-Client-Header": "preserved"},
    api_base="http://firecrawl.internal:3002/v2",
)
assert headers == {"X-Client-Header": "preserved", "Content-Type": "application/json"}
""",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
