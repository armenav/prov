"""Test doubles shared across the suite.

The real agent uses an OpenAI chat model for routing and synthesis. Tests
inject ``FakeLLM`` instead so the suite is fully offline and deterministic.
"""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage


def last_human_content(messages) -> str:
    """Return the content of the last human message in a prompt."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content
        role = getattr(message, "type", None)
        if role == "human":
            return message.content
    return ""


class _StructuredRunnable:
    """Mimics ``llm.with_structured_output(schema)`` return value."""

    def __init__(self, fn: Callable):
        self._fn = fn

    def invoke(self, messages, *args, **kwargs):
        return self._fn(messages)


class FakeLLM:
    """Deterministic stand-in for ``ChatOpenAI``.

    Parameters
    ----------
    router:
        Maps a query string to a list of needed tool names.
    synthesizer:
        Maps the rendered prompt text to an answer string.
    """

    def __init__(self, *, router: Callable[[str], list[str]] | None = None,
                 synthesizer: Callable[[str], str] | None = None):
        self._router = router or (lambda query: ["rag", "web"])
        self._synth = synthesizer or (lambda prompt: "FAKE ANSWER")
        self.invoke_calls: list = []
        self.structured_calls: list = []

    def with_structured_output(self, schema):
        def fn(messages):
            query = last_human_content(messages)
            self.structured_calls.append(query)
            return schema(needed_tools=list(self._router(query)),
                          normalized_query=query)

        return _StructuredRunnable(fn)

    def invoke(self, messages, *args, **kwargs):
        self.invoke_calls.append(messages)
        prompt_text = "\n".join(
            str(getattr(m, "content", "")) for m in messages
        )
        return AIMessage(content=self._synth(prompt_text))
