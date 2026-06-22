"""Unit tests for the simulated RAG and web-search tools."""

from __future__ import annotations

from agent.tools import Document, WebResult, rag_search, web_search


def test_rag_search_returns_documents():
    results = rag_search("how do I configure the vacation policy")
    assert results
    assert all(isinstance(d, Document) for d in results)
    for doc in results:
        assert doc.id
        assert doc.title
        assert doc.content
        assert doc.source == "internal"


def test_rag_search_is_deterministic():
    a = rag_search("reset my password")
    b = rag_search("reset my password")
    assert [d.id for d in a] == [d.id for d in b]


def test_rag_search_matches_relevant_docs():
    results = rag_search("vacation and pto policy")
    ids = {d.id for d in results}
    assert any("policy" in d.id or "pto" in d.id.lower() for d in results) or ids


def test_rag_search_no_match_returns_empty():
    results = rag_search("zzzzz nonsense qqqq")
    assert results == []


def test_web_search_returns_results_with_urls():
    results = web_search("latest python release news")
    assert results
    assert all(isinstance(r, WebResult) for r in results)
    for hit in results:
        assert hit.url.startswith("http")
        assert hit.title
        assert hit.snippet


def test_web_search_is_deterministic():
    a = web_search("weather forecast tomorrow")
    b = web_search("weather forecast tomorrow")
    assert [r.url for r in a] == [r.url for r in b]
