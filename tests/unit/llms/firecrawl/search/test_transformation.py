import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.firecrawl.search.transformation import FirecrawlSearchConfig


def test_firecrawl_search_request_body(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIRECRAWL_API_KEY", "test-api-key")
    route: Final = respx_mock.post("https://api.firecrawl.dev/v2/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "success": True,
                "data": {"web": [{"title": "Test Title", "url": "https://example.com", "markdown": "Test content"}]},
            },
        )
    )

    response: Final = litellm.search(query="test query", search_provider="firecrawl", max_results=10, country="US")

    assert route.call_count == 1
    sent: Final = route.calls[0].request
    assert sent.headers["authorization"] == "Bearer test-api-key"
    body: Final = json.loads(sent.content)
    assert body["query"] == "test query"
    assert body["limit"] == 10
    assert body["country"] == "US"
    assert [(result.title, result.url) for result in response.results] == [("Test Title", "https://example.com")]


def test_firecrawl_search_passes_through_typed_sources_and_categories() -> None:
    sources: Final = [{"type": "web", "tbs": "qdr:d"}, {"type": "images"}]
    categories: Final = [{"type": "pdf"}]

    result: Final = FirecrawlSearchConfig().transform_search_request(
        query="typed filters",
        optional_params={"sources": sources, "categories": categories},
    )

    assert result["sources"] == sources
    assert result["categories"] == categories


@pytest.mark.parametrize(
    ("field_name", "domain"),
    [("includeDomains", "docs.example.com"), ("excludeDomains", "blocked.example.com")],
)
def test_firecrawl_search_passes_through_domain_filters(field_name: str, domain: str) -> None:
    result: Final = FirecrawlSearchConfig().transform_search_request(
        query="domain filters",
        optional_params={field_name: [domain]},
    )

    assert result[field_name] == [domain]


def test_firecrawl_self_hosted_search_sends_a_caller_supplied_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)

    headers: Final = FirecrawlSearchConfig().validate_environment(
        headers={},
        api_key="synthetic-self-hosted-key",
        api_base="http://firecrawl.internal:3002/v2",
    )

    assert headers == {
        "Authorization": "Bearer synthetic-self-hosted-key",
        "Content-Type": "application/json",
    }


def test_firecrawl_self_hosted_search_does_not_require_or_send_an_api_key(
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

    response: Final = litellm.search(
        query="test query",
        search_provider="firecrawl",
        api_base="http://firecrawl.internal:3002/v2",
        max_results=1,
    )

    assert route.call_count == 1
    sent: Final = route.calls[0].request
    assert "authorization" not in sent.headers
    assert sent.headers["content-type"] == "application/json"
    assert json.loads(sent.content) == {
        "query": "test query",
        "limit": 1,
        "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True},
    }
    assert [(result.title, result.url) for result in response.results] == [("Self-hosted", "https://example.com")]


def test_firecrawl_cloud_search_still_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)

    with pytest.raises(ValueError, match="FIRECRAWL_API_KEY is not set"):
        FirecrawlSearchConfig().validate_environment(headers={})


def test_firecrawl_explicit_cloud_url_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_BASE", raising=False)

    with pytest.raises(ValueError, match="FIRECRAWL_API_KEY is not set"):
        FirecrawlSearchConfig().validate_environment(
            headers={},
            api_base="https://api.firecrawl.dev/v2",
        )
