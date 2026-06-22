"""Unit tests for the graph node factories (LLM is mocked)."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from agent import nodes as nodes_module
from agent.circuit_breaker import CircuitBreaker
from agent.nodes import (
    ToolDecision,
    make_analyze_query_node,
    make_rag_node,
    make_synthesize_node,
    make_web_node,
)
from agent.tools import ToolError
from tests.fakes import FakeLLM


def base_state(query: str) -> dict:
    return {
        "messages": [HumanMessage(content=query)],
        "query": "",
        "needed_tools": [],
        "rag_results": [],
        "web_results": [],
        "citations": [],
        "errors": [],
        "degraded_tools": [],
    }


def test_analyze_query_sets_query_and_tools():
    llm = FakeLLM(router=lambda q: ["rag"])
    node = make_analyze_query_node(llm)
    out = node(base_state("what is the pto policy"))
    assert out["query"] == "what is the pto policy"
    assert out["needed_tools"] == ["rag"]


def test_analyze_query_resets_previous_turn_artifacts():
    llm = FakeLLM(router=lambda q: ["web"])
    node = make_analyze_query_node(llm)
    state = base_state("new question")
    state["rag_results"] = [{"id": "stale"}]
    state["citations"] = [{"x": 1}]
    out = node(state)
    assert out["rag_results"] == []
    assert out["web_results"] == []
    assert out["citations"] == []


def test_analyze_query_falls_back_when_llm_fails():
    class BoomLLM(FakeLLM):
        def with_structured_output(self, schema):
            class R:
                def invoke(self, messages, *a, **k):
                    raise RuntimeError("llm down")
            return R()

    node = make_analyze_query_node(BoomLLM())
    out = node(base_state("anything"))
    # graceful fallback: still routes to something and records the error
    assert out["needed_tools"]
    assert out["errors"]


def test_rag_node_runs_when_needed():
    llm = FakeLLM()
    breaker = CircuitBreaker("rag", failure_threshold=3, reset_timeout=10)
    node = make_rag_node(breaker)
    state = base_state("vacation policy")
    state["needed_tools"] = ["rag"]
    state["query"] = "vacation policy"
    out = node(state)
    assert "rag_results" in out
    assert isinstance(out["rag_results"], list)


def test_rag_node_skips_when_not_needed():
    breaker = CircuitBreaker("rag", failure_threshold=3, reset_timeout=10)
    node = make_rag_node(breaker)
    state = base_state("hello")
    state["needed_tools"] = ["web"]
    out = node(state)
    assert out.get("rag_results", []) == []


def test_rag_node_degrades_when_breaker_open():
    breaker = CircuitBreaker("rag", failure_threshold=1, reset_timeout=10)
    # Force the breaker open.
    try:
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("x")))
    except RuntimeError:
        pass
    node = make_rag_node(breaker)
    state = base_state("vacation policy")
    state["needed_tools"] = ["rag"]
    state["query"] = "vacation policy"
    out = node(state)
    assert "rag" in out["degraded_tools"]
    assert out["errors"]


def test_rag_node_degrades_on_persistent_tool_error(monkeypatch):
    calls = {"n": 0}

    def boom(query):
        calls["n"] += 1
        raise ToolError("simulated outage")

    monkeypatch.setattr(nodes_module, "rag_search", boom)
    breaker = CircuitBreaker("rag", failure_threshold=10, reset_timeout=10)
    node = make_rag_node(breaker, max_attempts=3)
    state = base_state("vacation policy")
    state["needed_tools"] = ["rag"]
    state["query"] = "vacation policy"

    out = node(state)
    assert calls["n"] == 3  # retried up to max_attempts, never raised
    assert "rag" in out["degraded_tools"]
    assert out["errors"]


def test_web_node_runs_when_needed():
    breaker = CircuitBreaker("web", failure_threshold=3, reset_timeout=10)
    node = make_web_node(breaker)
    state = base_state("news today")
    state["needed_tools"] = ["web"]
    state["query"] = "news today"
    out = node(state)
    assert "web_results" in out
    assert isinstance(out["web_results"], list)


def test_synthesize_builds_answer_and_citations():
    llm = FakeLLM(synthesizer=lambda prompt: "Here is the answer.")
    node = make_synthesize_node(llm)
    state = base_state("vacation policy")
    state["rag_results"] = [
        {"id": "doc-1", "title": "PTO Policy", "content": "Take time off.",
         "source": "internal"}
    ]
    state["web_results"] = [
        {"title": "HR News", "url": "https://example.com/hr",
         "snippet": "stuff"}
    ]
    out = node(state)
    msg = out["messages"][-1]
    assert isinstance(msg, AIMessage)
    assert "Here is the answer." in msg.content
    # citations referenced in state and rendered in the message
    assert out["citations"]
    assert any(c.get("url") == "https://example.com/hr" for c in out["citations"])
    assert any(c.get("id") == "doc-1" for c in out["citations"])
    assert "example.com/hr" in msg.content
    assert "PTO Policy" in msg.content


def test_synthesize_handles_no_sources():
    llm = FakeLLM(synthesizer=lambda prompt: "General answer.")
    node = make_synthesize_node(llm)
    state = base_state("hi")
    out = node(state)
    msg = out["messages"][-1]
    assert isinstance(msg, AIMessage)
    assert "General answer." in msg.content
    assert out["citations"] == []


def test_tool_decision_schema_defaults():
    d = ToolDecision()
    assert d.needed_tools == []
