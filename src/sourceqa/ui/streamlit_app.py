from __future__ import annotations

from typing import Any

import streamlit as st

from sourceqa.config import get_settings
from sourceqa.runtime import AgentRuntime, create_runtime

DOC_TYPE_OPTIONS = ["faq", "guide", "policy", "release-note", "runbook"]
TOPIC_OPTIONS = ["access", "billing", "deploy", "integrations", "security"]
EXAMPLE_QUESTIONS = [
    "How should API keys be stored?",
    "How do I enable multi-factor authentication?",
    "What should support do during a billing dispute?",
    "What is the weather in London today?",
]


@st.cache_resource(show_spinner=False)
def get_runtime() -> AgentRuntime:
    settings = get_settings()
    return create_runtime(settings=settings, graph_mode=settings.graph_mode)


def build_filters(*, doc_types: list[str], topics: list[str]) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    if doc_types:
        filters["doc_type"] = doc_types
    if topics:
        filters["topic"] = topics
    return filters


def render_citations(citations: list[str]) -> None:
    if not citations:
        st.info("No citations returned.")
        return
    for citation in citations:
        st.markdown(f"- `{citation}`")


def render_answer(result: dict[str, Any]) -> None:
    status = str(result.get("status", "unknown"))
    if status == "ok":
        st.success("Answerable from the knowledge base.")
    elif status == "clarify":
        st.warning("The agent needs a more specific question.")
    elif status == "refuse":
        st.warning("The agent refused to answer outside the knowledge base.")
    else:
        st.info(f"Status: {status}")

    st.markdown(str(result.get("answer", "")))

    with st.expander("Sources", expanded=True):
        render_citations(list(result.get("citations", [])))

    trace_id = result.get("trace_id")
    if trace_id:
        st.caption(f"trace_id: `{trace_id}`")


def answer_question(*, question: str, filters: dict[str, Any]) -> dict[str, Any]:
    runtime = get_runtime()
    return runtime.answer(
        session_id="streamlit-demo",
        message=question,
        filters=filters or None,
    )


def reindex_corpus() -> dict[str, Any]:
    runtime = get_runtime()
    return runtime.ingest(recreate_collection=True)


def main() -> None:
    st.set_page_config(page_title="SourceQA", layout="wide")
    st.title("SourceQA")
    st.caption("Optional Streamlit demo over the same runtime used by FastAPI and CLI.")

    with st.sidebar:
        st.header("Runtime")
        settings = get_settings()
        st.text(f"graph: {settings.graph_mode}")
        st.text(f"model: {settings.llm_model}")
        st.text(f"collection: {settings.qdrant_collection}")

        if st.button("Clear runtime cache", use_container_width=True):
            get_runtime.clear()
            st.success("Runtime cache cleared.")

        if st.button("Reindex corpus", use_container_width=True):
            try:
                with st.spinner("Indexing Markdown corpus..."):
                    ingest_result = reindex_corpus()
                st.json(ingest_result)
            except RuntimeError as exc:
                st.error(str(exc))

        st.divider()
        st.header("Filters")
        selected_doc_types = st.multiselect("Document types", DOC_TYPE_OPTIONS)
        selected_topics = st.multiselect("Topics", TOPIC_OPTIONS)

    filters = build_filters(doc_types=selected_doc_types, topics=selected_topics)

    st.subheader("Ask the knowledge base")
    question = st.chat_input("Ask a question about access, billing, deploys, or security")

    st.write("Try one:")
    example_columns = st.columns(2)
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        if example_columns[index % 2].button(example, use_container_width=True):
            question = example

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents and drafting an answer..."):
                    result = answer_question(question=question, filters=filters)
                render_answer(result)
            except RuntimeError as exc:
                st.error(str(exc))
    else:
        st.info("Run indexing first, then ask an answerable and an out-of-scope question.")


if __name__ == "__main__":
    main()
