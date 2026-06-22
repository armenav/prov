# LangGraph Agentic System

A multi-tool agent built on [LangGraph](https://docs.langchain.com/oss/python/langgraph)
that:

- analyzes a user query to decide which tools are needed,
- calls a **simulated** RAG tool over internal docs,
- optionally calls a **simulated** web-search tool,
- synthesizes a final answer with citations (internal docs / websites used),
- keeps multi-turn conversation state in memory,
- guards each tool with a circuit breaker and graceful error handling.

> Note: the RAG and web-search tools are simulated (no real network/search).
> The query-routing and answer-synthesis steps use a real OpenAI model.

## Status

Work in progress. See the implementation plan and commit history.
