"""Integration tests for the compiled LangGraph agent (LLM is mocked)."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from agent.circuit_breaker import CircuitBreaker
from agent.graph import build_graph
from tests.fakes import FakeLLM


def run_turn(graph, text, thread_id="t1"):
    return graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        {"configurable": {"thread_id": thread_id}},
    )


def test_single_turn_uses_both_tools_and_cites():
    llm = FakeLLM(
        router=lambda q: ["rag", "web"],
        synthesizer=lambda prompt: "Synthesized answer.",
    )
    graph = build_graph(llm=llm)
    state = run_turn(graph, "what is the pto policy and recent news")

    assert state["rag_results"]
    assert state["web_results"]
    assert state["citations"]
    final = state["messages"][-1]
    assert isinstance(final, AIMessage)
    assert "Synthesized answer." in final.content


def test_routing_to_web_only_leaves_rag_empty():
    llm = FakeLLM(router=lambda q: ["web"])
    graph = build_graph(llm=llm)
    state = run_turn(graph, "latest news headlines")
    assert state["rag_results"] == []
    assert state["web_results"]


def test_routing_to_none_still_answers():
    llm = FakeLLM(router=lambda q: [], synthesizer=lambda p: "Just chatting.")
    graph = build_graph(llm=llm)
    state = run_turn(graph, "hello there")
    assert state["rag_results"] == []
    assert state["web_results"] == []
    assert isinstance(state["messages"][-1], AIMessage)


def test_multi_turn_memory_accumulates():
    llm = FakeLLM(router=lambda q: ["rag"])
    graph = build_graph(llm=llm)
    first = run_turn(graph, "first question", thread_id="conv-1")
    second = run_turn(graph, "second question", thread_id="conv-1")
    # History from the first turn is retained for the second.
    assert len(second["messages"]) > len(first["messages"])
    human_texts = [m.content for m in second["messages"]
                   if isinstance(m, HumanMessage)]
    assert "first question" in human_texts
    assert "second question" in human_texts


def test_threads_are_isolated():
    llm = FakeLLM(router=lambda q: [])
    graph = build_graph(llm=llm)
    run_turn(graph, "alpha", thread_id="A")
    state_b = run_turn(graph, "beta", thread_id="B")
    human_texts = [m.content for m in state_b["messages"]
                   if isinstance(m, HumanMessage)]
    assert human_texts == ["beta"]


def test_degraded_path_when_rag_breaker_open():
    llm = FakeLLM(
        router=lambda q: ["rag", "web"],
        synthesizer=lambda prompt: "Answer despite degradation.",
    )
    rag_breaker = CircuitBreaker("rag", failure_threshold=1, reset_timeout=999)
    try:
        rag_breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("x")))
    except RuntimeError:
        pass

    graph = build_graph(llm=llm, rag_breaker=rag_breaker)
    state = run_turn(graph, "policy plus news")

    assert "rag" in state["degraded_tools"]
    assert state["rag_results"] == []
    assert state["web_results"]  # web still works
    assert isinstance(state["messages"][-1], AIMessage)
