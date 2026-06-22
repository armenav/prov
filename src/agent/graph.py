"""Assemble and compile the LangGraph agent.

Flow (per turn):

    START -> analyze_query -> rag_node -> web_node -> synthesize -> END

``analyze_query`` decides which tools are needed; the tool nodes are gated on
that decision and skip immediately when they aren't required. Each tool node
is wrapped with a circuit breaker and bounded retries and degrades gracefully
in place (returning partial state rather than raising), so the turn always
reaches ``synthesize`` and produces an answer even when a tool is down.

Note: degradation is handled inside the tool nodes rather than via LangGraph's
node-level ``error_handler``, because a handler node does not inherit the
failed node's outgoing edges -- using it here would stop the turn before
synthesis. Handling failures in-node keeps the linear flow intact.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .circuit_breaker import CircuitBreaker
from .config import Settings, settings
from .llm import make_llm
from .nodes import (
    make_analyze_query_node,
    make_rag_node,
    make_synthesize_node,
    make_web_node,
)
from .state import AgentState


def build_graph(
    *,
    llm=None,
    rag_breaker: CircuitBreaker | None = None,
    web_breaker: CircuitBreaker | None = None,
    checkpointer=None,
    config: Settings = settings,
):
    """Build and compile the agent graph.

    Pass ``llm`` (e.g. a fake) to avoid creating a real OpenAI client.
    """
    if llm is None:
        llm = make_llm(config)
    if rag_breaker is None:
        rag_breaker = CircuitBreaker(
            "rag",
            failure_threshold=config.breaker_failure_threshold,
            reset_timeout=config.breaker_reset_timeout,
        )
    if web_breaker is None:
        web_breaker = CircuitBreaker(
            "web",
            failure_threshold=config.breaker_failure_threshold,
            reset_timeout=config.breaker_reset_timeout,
        )
    if checkpointer is None:
        checkpointer = InMemorySaver()

    builder = StateGraph(AgentState)
    builder.add_node("analyze_query", make_analyze_query_node(llm))
    builder.add_node(
        "rag_node", make_rag_node(rag_breaker, config.node_max_attempts)
    )
    builder.add_node(
        "web_node", make_web_node(web_breaker, config.node_max_attempts)
    )
    builder.add_node("synthesize", make_synthesize_node(llm))

    builder.add_edge(START, "analyze_query")
    builder.add_edge("analyze_query", "rag_node")
    builder.add_edge("rag_node", "web_node")
    builder.add_edge("web_node", "synthesize")
    builder.add_edge("synthesize", END)

    return builder.compile(checkpointer=checkpointer)
