# LangGraph Agentic System

A multi-tool question-answering agent built on
[LangGraph](https://docs.langchain.com/oss/python/langgraph). Given a user
question it:

1. **Analyzes** the query to decide which tools are needed.
2. Calls a **simulated** RAG tool over internal docs.
3. Optionally calls a **simulated** web-search tool.
4. **Synthesizes** a final answer with inline citations of the internal docs
   and websites used.
5. Maintains **multi-turn** conversation state in memory.
6. Guards each tool with a **circuit breaker**, bounded retries, and graceful
   degradation so a failing tool never crashes a turn.

> The RAG and web-search tools are simulated (deterministic canned results, no
> real network/search). Query routing and answer synthesis use a real OpenAI
> model.

## Architecture

```
START -> analyze_query -> rag_node -> web_node -> synthesize -> END
```

- **`analyze_query`** uses the LLM (structured output) to pick the needed tools
  (`rag`, `web`, both, or none) and resets per-turn state.
- **`rag_node` / `web_node`** run their simulated tools through a
  `CircuitBreaker` with bounded retries. They are gated on the routing
  decision and skip when not needed. On failure (breaker open or persistent
  error) they record a degraded tool and continue.
- **`synthesize`** composes the final answer from the gathered sources and
  appends a numbered citations block. If the LLM call fails it returns a
  source-listing fallback.
- Multi-turn memory comes from compiling with an `InMemorySaver` checkpointer
  keyed by `thread_id`.

Why degradation is handled inside the tool nodes (rather than LangGraph's
node-level `error_handler`): an auto-generated handler node does not inherit
the failed node's outgoing edges, so using it would end the turn before
synthesis. Handling failures in-node keeps the linear flow intact and always
produces an answer.

## Project layout

```
src/agent/
  circuit_breaker.py   # CLOSED/OPEN/HALF_OPEN breaker (injectable clock)
  tools.py             # simulated rag_search / web_search
  state.py             # AgentState (messages + per-turn fields)
  llm.py               # ChatOpenAI factory
  nodes.py             # analyze_query, rag/web, synthesize node factories
  graph.py             # build_graph(): wiring + InMemorySaver checkpointer
  config.py            # settings (env-overridable)
app.py                 # Streamlit chat UI
tests/                 # pytest suite (LLM mocked, fully offline)
```

## Setup

Requires Python 3.10+. This repo uses a `uv`-managed virtualenv.

```bash
uv venv                       # create .venv (if not present)
uv pip install -r requirements.txt
```

Set your OpenAI key (used for routing and synthesis only):

```bash
echo "OPENAI_API_KEY=sk-..." > .env
```

Optional overrides (with defaults): `AGENT_MODEL` (`gpt-4o-mini`),
`AGENT_TEMPERATURE` (`0`), `BREAKER_FAILURE_THRESHOLD` (`3`),
`BREAKER_RESET_TIMEOUT` (`30`), `NODE_MAX_ATTEMPTS` (`3`).

## Run

```bash
uv run streamlit run app.py
```

Then chat in the browser. Use **New conversation** in the sidebar to start a
fresh thread. Each assistant reply has a collapsible **Sources** panel and a
warning if any tool was degraded.

Example questions:

- "What is the PTO / vacation policy?" (routes to internal docs)
- "What's new in the latest Python release?" (routes to web search)
- "Summarize our expense policy and any recent news about it." (both tools)

## Tests

The suite mocks the LLM, so it runs fully offline and deterministically (no
API key required):

```bash
uv run pytest
```

Coverage includes circuit-breaker state transitions, the simulated tools,
node behavior (routing, reset, fallback, synthesis/citations), and graph
integration (tool routing, multi-turn memory, thread isolation, and degraded
tool paths).
