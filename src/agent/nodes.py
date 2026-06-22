"""Graph node factories.

Each factory returns a plain ``callable(state) -> dict`` that LangGraph runs as
a node. Factories receive their dependencies (LLM, circuit breakers) by
injection so they can be unit tested with fakes and without network access.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from typing_extensions import Literal

from .circuit_breaker import CircuitBreaker, CircuitBreakerError
from .tools import Document, ToolError, WebResult, rag_search, web_search

ToolName = Literal["rag", "web"]


class ToolDecision(BaseModel):
    """Structured routing decision returned by the analyze step."""

    needed_tools: list[ToolName] = Field(default_factory=list)
    normalized_query: str = ""


ROUTER_SYSTEM = (
    "You are a routing assistant for a question-answering agent. Decide which "
    "tools are needed to answer the user's latest message.\n"
    "- Use 'rag' to search INTERNAL company documents (HR, IT, policies, "
    "onboarding, security, expenses).\n"
    "- Use 'web' to search the public internet for external, current, or "
    "general-knowledge information.\n"
    "You may choose both, one, or neither (neither for greetings or small "
    "talk). Also return a concise normalized version of the query."
)

SYNTH_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "provided context (internal documents and web results). Cite sources "
    "inline using bracketed markers like [1], [2] that correspond to the "
    "numbered sources. If the context is empty, answer from general knowledge "
    "and do not fabricate citations. Be concise."
)


def _extract_query(state: dict) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message.content
        if getattr(message, "type", None) == "human":
            return message.content
    return ""


def _doc_to_dict(doc: Document) -> dict[str, Any]:
    return {
        "id": doc.id,
        "title": doc.title,
        "content": doc.content,
        "source": doc.source,
    }


def _web_to_dict(hit: WebResult) -> dict[str, Any]:
    return {"title": hit.title, "url": hit.url, "snippet": hit.snippet}


def make_analyze_query_node(llm) -> Callable[[dict], dict]:
    """Node that decides which tools are needed and resets per-turn state."""

    def analyze_query(state: dict) -> dict:
        query = _extract_query(state)
        reset = {
            "query": query,
            "rag_results": [],
            "web_results": [],
            "citations": [],
            "errors": [],
            "degraded_tools": [],
        }
        try:
            decision: ToolDecision = llm.with_structured_output(
                ToolDecision
            ).invoke(
                [SystemMessage(content=ROUTER_SYSTEM),
                 HumanMessage(content=query)]
            )
            tools = [t for t in decision.needed_tools if t in ("rag", "web")]
            reset["needed_tools"] = tools
            if decision.normalized_query:
                reset["query"] = decision.normalized_query
        except Exception as exc:  # pragma: no cover - exercised via fake
            # Graceful fallback: try both retrieval tools and record the error.
            reset["needed_tools"] = ["rag", "web"]
            reset["errors"] = [f"routing failed, defaulting to all tools: {exc}"]
        return reset

    return analyze_query


def _run_with_resilience(breaker: CircuitBreaker, tool, query: str,
                         max_attempts: int):
    """Run ``tool`` through the breaker with bounded retries.

    Returns ``(results, error_message)``. ``results`` is ``None`` when the
    tool could not produce output, in which case ``error_message`` explains
    why so the caller can degrade gracefully (never raises).

    - A :class:`CircuitBreakerError` fails fast (the breaker is open, so
      retrying is pointless).
    - Transient :class:`ToolError` (and other exceptions) are retried up to
      ``max_attempts`` times; each failure is recorded by the breaker, which
      will trip open once its threshold is reached.
    """
    last_error: Exception | None = None
    for _ in range(max(1, max_attempts)):
        try:
            return breaker.call(tool, query), None
        except CircuitBreakerError:
            return None, "circuit breaker open"
        except ToolError as exc:
            last_error = exc
        except Exception as exc:  # pragma: no cover - defensive
            last_error = exc
    return None, f"tool failed after retries: {last_error}"


def make_rag_node(breaker: CircuitBreaker,
                  max_attempts: int = 3) -> Callable[[dict], dict]:
    """Node that runs the simulated RAG tool when routed to it."""

    def rag_node(state: dict) -> dict:
        if "rag" not in state.get("needed_tools", []):
            return {}
        docs, error = _run_with_resilience(
            breaker, rag_search, state.get("query", ""), max_attempts
        )
        if error is not None:
            return {
                "degraded_tools": state.get("degraded_tools", []) + ["rag"],
                "errors": state.get("errors", []) + [f"rag {error}"],
            }
        return {"rag_results": [_doc_to_dict(d) for d in docs]}

    return rag_node


def make_web_node(breaker: CircuitBreaker,
                  max_attempts: int = 3) -> Callable[[dict], dict]:
    """Node that runs the simulated web-search tool when routed to it."""

    def web_node(state: dict) -> dict:
        if "web" not in state.get("needed_tools", []):
            return {}
        hits, error = _run_with_resilience(
            breaker, web_search, state.get("query", ""), max_attempts
        )
        if error is not None:
            return {
                "degraded_tools": state.get("degraded_tools", []) + ["web"],
                "errors": state.get("errors", []) + [f"web {error}"],
            }
        return {"web_results": [_web_to_dict(h) for h in hits]}

    return web_node


def _build_citations(rag_results: list[dict], web_results: list[dict]):
    """Return numbered citations from the sources actually gathered."""
    citations: list[dict[str, Any]] = []
    index = 1
    for doc in rag_results:
        citations.append({
            "marker": index,
            "type": "internal",
            "id": doc.get("id"),
            "title": doc.get("title"),
        })
        index += 1
    for hit in web_results:
        citations.append({
            "marker": index,
            "type": "web",
            "title": hit.get("title"),
            "url": hit.get("url"),
        })
        index += 1
    return citations


def _format_context(rag_results: list[dict], web_results: list[dict],
                    citations: list[dict]) -> str:
    if not citations:
        return "(no sources retrieved)"
    lines = []
    by_marker = {c["marker"]: c for c in citations}
    for doc in rag_results:
        marker = next(c["marker"] for c in citations
                      if c["type"] == "internal" and c["id"] == doc.get("id"))
        lines.append(
            f"[{marker}] (internal doc: {doc.get('title')}) {doc.get('content')}"
        )
    for hit in web_results:
        marker = next(c["marker"] for c in citations
                      if c["type"] == "web" and c["url"] == hit.get("url"))
        lines.append(
            f"[{marker}] (web: {hit.get('title')} - {hit.get('url')}) "
            f"{hit.get('snippet')}"
        )
    _ = by_marker
    return "\n".join(lines)


def _format_citation_block(citations: list[dict]) -> str:
    if not citations:
        return ""
    lines = ["", "Sources:"]
    for c in citations:
        if c["type"] == "internal":
            lines.append(
                f"[{c['marker']}] Internal doc: {c['title']} ({c['id']})"
            )
        else:
            lines.append(f"[{c['marker']}] {c['title']} - {c['url']}")
    return "\n".join(lines)


def make_synthesize_node(llm) -> Callable[[dict], dict]:
    """Node that composes the final, cited answer."""

    def synthesize(state: dict) -> dict:
        rag_results = state.get("rag_results", [])
        web_results = state.get("web_results", [])
        citations = _build_citations(rag_results, web_results)
        context = _format_context(rag_results, web_results, citations)

        history = list(state.get("messages", []))
        prompt = [SystemMessage(content=SYNTH_SYSTEM)] + history + [
            HumanMessage(content=f"Context:\n{context}")
        ]

        errors = list(state.get("errors", []))
        try:
            response = llm.invoke(prompt)
            answer = response.content
        except Exception as exc:  # pragma: no cover - exercised via fake
            errors = errors + [f"synthesis failed, returned fallback: {exc}"]
            answer = _fallback_answer(rag_results, web_results)

        answer_with_citations = answer + _format_citation_block(citations)
        return {
            "messages": [AIMessage(content=answer_with_citations)],
            "citations": citations,
            "errors": errors,
        }

    return synthesize


def _fallback_answer(rag_results: list[dict], web_results: list[dict]) -> str:
    if not rag_results and not web_results:
        return (
            "I'm temporarily unable to generate a full answer. Please try "
            "again shortly."
        )
    parts = ["I couldn't fully synthesize an answer, but here is what I found:"]
    for doc in rag_results:
        parts.append(f"- Internal: {doc.get('title')}")
    for hit in web_results:
        parts.append(f"- Web: {hit.get('title')} ({hit.get('url')})")
    return "\n".join(parts)
