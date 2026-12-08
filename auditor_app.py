"""Phase 3 UI: Streamlit chat for the PCB dataset auditor.

Run from the project root:  streamlit run auditor_app.py

UI only: chunks, retrieval, tools and the model chain live in
llm_auditor.py. Each question is answered on its own: no earlier question
or answer is sent to the model. Earlier answers stay on the page only so
they can be read again. Every question is written to logs/retrieval.log
with source "streamlit".
"""

from __future__ import annotations

import streamlit as st

import llm_auditor as la

# ===================================================================== config
APP_SOURCE = "streamlit"  # source name in logs/retrieval.log


# ================================================================ resources
@st.cache_resource(show_spinner="Loading the embedding model and store...")
def resources() -> tuple[la.Store, la.ToolContext, dict]:
    """Embedding model, vector store, tool data and LLM clients, loaded
    once per server (not again for every question)."""
    store = la.load_store(la.BgeEmbedder())
    clients = la.make_clients(la.read_keys([p["key"] for p in la.PROVIDERS]))
    return store, la.load_tool_context(), clients


def answer(question: str, force_fail: frozenset) -> dict:
    """Ask one question with retrieval, tools and the model chain; returns
    the answer as plain data. If every model fails, the answer is the data
    shown directly (provider la.NO_LLM)."""
    store, ctx, clients = resources()
    try:
        a = la.ask(question, store, ctx, clients, APP_SOURCE, force_fail)
    except RuntimeError as err:  # unexpected; the chain itself never raises
        return {"question": question, "error": str(err)}
    return la.answer_record(a)


# ======================================================================= UI
def sidebar(clients: dict) -> tuple[str | None, frozenset]:
    """Demo-question buttons, the fallback test switches and key status.
    Returns (clicked demo question or None, providers made to fail)."""
    st.sidebar.header("Demo questions")
    picked = None
    for q in la.DEMO_QUESTIONS:
        if st.sidebar.button(q, use_container_width=True):
            picked = q
    st.sidebar.header("Fallback tests")
    force = set()
    if st.sidebar.checkbox("Make Groq fail (OpenRouter answers)"):
        force.add("groq")
    if st.sidebar.checkbox("Make OpenRouter fail too (no-AI fallback)"):
        force.add("openrouter")
    st.sidebar.header("Models")
    for p in la.PROVIDERS:
        state = "ready" if clients.get(p["name"]) else f"{p['key']} missing"
        st.sidebar.caption(f"{p['name']}: `{p['model']}` ({state})")
    return picked, frozenset(force)


def show_chunks(chunks: list[dict]) -> None:
    """The retrieved chunks with rank, id, type, similarity and text."""
    with st.expander(f"Retrieved chunks ({len(chunks)})"):
        for c in chunks:
            st.markdown(
                f"**[C{c['rank']}] `{c['id']}`** · {c['kind']} · "
                f"similarity {c['similarity']:.3f} · {c['via']}"
            )
            st.text(c["text"])


def show_tools(calls: list[dict]) -> None:
    """Each tool call with its arguments and full JSON result."""
    with st.expander(f"Tool calls ({len(calls)})"):
        if not calls:
            st.write("No tool call: answered from the chunks.")
        for c in calls:
            st.markdown(f"`{c['name']}({c['arguments']})`")
            st.json(c["result"], expanded=False)


def show_answer(rec: dict) -> None:
    """One answer: text, the model that answered, chunks, tools, attempts."""
    if "error" in rec:
        st.error(f"No model could answer: {rec['error']}")
        return
    if rec["provider"] == la.NO_LLM:
        st.warning("No AI model could answer (see Model attempts). The data "
                   "below is shown directly from the files.")  # fmt: skip
    st.markdown(rec["answer"])
    u = rec["usage"]
    if rec["provider"] != la.NO_LLM:
        st.caption(f"Answered by {rec['provider']} `{rec['model']}` in "
                   f"{rec['seconds']} s · tokens {u['prompt']} in / "
                   f"{u['completion']} out")  # fmt: skip
    show_chunks(rec["chunks"])
    show_tools(rec["tool_calls"])
    with st.expander("Model attempts"):
        for t in rec["attempts"]:
            st.write(f"{t['provider']} `{t['model']}` -> {t['outcome']}")


def main() -> None:
    """Page layout: title, sidebar, chat input, then the answers so far."""
    st.set_page_config(page_title="PCB dataset auditor", layout="wide")
    st.title("PCB dataset auditor")
    st.caption("Answers come from retrieved chunks of annotations.json and "
               "metrics.jsonl and from two Python tools. The boxes were "
               "drawn by Grounding DINO, not by people.")  # fmt: skip
    _, _, clients = resources()
    picked, force = sidebar(clients)
    typed = st.chat_input("Ask about the dataset or the training run")
    history = st.session_state.setdefault("history", [])
    question = typed or picked
    if question:
        with st.spinner("Retrieving chunks and asking the model..."):
            history.append(answer(question, force))
    for rec in history:
        with st.chat_message("user"):
            st.write(rec["question"])
        with st.chat_message("assistant"):
            show_answer(rec)


if __name__ == "__main__":
    main()
