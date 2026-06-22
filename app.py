"""Streamlit chat interface for the LangGraph agent.

Run with::

    streamlit run app.py

Requires ``OPENAI_API_KEY`` (used for routing and synthesis). The RAG and
web-search tools are simulated.
"""

from __future__ import annotations

import os
import sys
import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

# Ensure the ``src`` layout is importable when launched via ``streamlit run``.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from agent.config import settings  # noqa: E402
from agent.graph import build_graph  # noqa: E402

st.set_page_config(page_title="LangGraph Agent", page_icon="*", layout="centered")


def _init_session() -> None:
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph()
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "history" not in st.session_state:
        st.session_state.history = []


def _render_message(entry: dict) -> None:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("degraded"):
            st.warning(
                "Degraded tools this turn: " + ", ".join(entry["degraded"])
            )
        citations = entry.get("citations") or []
        if citations:
            with st.expander(f"Sources ({len(citations)})"):
                for c in citations:
                    if c.get("type") == "internal":
                        st.markdown(
                            f"**[{c['marker']}]** Internal doc: "
                            f"{c['title']} (`{c['id']}`)"
                        )
                    else:
                        st.markdown(
                            f"**[{c['marker']}]** [{c['title']}]({c['url']})"
                        )


st.title("LangGraph Agentic Assistant")
st.caption(
    "Routes your question to a simulated internal-docs (RAG) tool and/or a "
    "simulated web search, then synthesizes a cited answer."
)

with st.sidebar:
    st.header("Session")
    st.write(f"Model: `{settings.model}`")
    if "thread_id" in st.session_state:
        st.write(f"Thread: `{st.session_state.thread_id[:8]}`")
    if st.button("New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()
    st.divider()
    st.caption(
        "Internal docs and web results are simulated. Routing and answer "
        "synthesis use a real OpenAI model."
    )

try:
    _init_session()
except Exception as exc:  # noqa: BLE001 - surface setup errors to the user
    st.error(
        "Failed to initialize the agent. Make sure OPENAI_API_KEY is set in "
        f"your environment or .env file.\n\nDetails: {exc}"
    )
    st.stop()

for entry in st.session_state.history:
    _render_message(entry)

prompt = st.chat_input("Ask a question...")
if prompt:
    user_entry = {"role": "user", "content": prompt}
    st.session_state.history.append(user_entry)
    _render_message(user_entry)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                state = st.session_state.graph.invoke(
                    {"messages": [HumanMessage(content=prompt)]},
                    {"configurable": {"thread_id": st.session_state.thread_id}},
                )
                answer = state["messages"][-1].content
                assistant_entry = {
                    "role": "assistant",
                    "content": answer,
                    "citations": state.get("citations", []),
                    "degraded": state.get("degraded_tools", []),
                }
            except Exception as exc:  # noqa: BLE001
                assistant_entry = {
                    "role": "assistant",
                    "content": (
                        "Sorry, something went wrong while answering. "
                        f"Please try again.\n\n`{exc}`"
                    ),
                }

    st.session_state.history.append(assistant_entry)
    # Re-render the latest assistant entry with citations/degraded info.
    st.rerun()
