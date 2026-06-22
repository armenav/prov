"""Conversation state shared across graph nodes.

``messages`` uses LangGraph's ``add_messages`` reducer so history accumulates
across turns (combined with a checkpointer this gives multi-turn memory). The
remaining per-turn fields are overwritten each turn; ``analyze_query`` resets
them at the start of every turn so stale results never leak between turns.
"""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    needed_tools: list[str]
    rag_results: list[dict[str, Any]]
    web_results: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    errors: list[str]
    degraded_tools: list[str]
