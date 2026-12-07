from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from sourceqa.agents.guardrails import (
    build_clarification_message,
    build_refusal_message,
    ensure_citations,
    is_insufficient_answer,
)
from sourceqa.agents.state import AgentState
from sourceqa.retrieval.hybrid import HybridRetriever
from sourceqa.retrieval.retriever import is_grounded_match, supporting_citations


def build_full_graph(*, retriever, model_gateway, settings):
    hybrid = HybridRetriever(dense_retriever=retriever)

    def supervisor_node(state: AgentState) -> AgentState:
        route = model_gateway.route(state["user_message"])
        return {
            **state,
            "route": route,
            "status": "clarify" if route == "clarify" else "researching",
            "trace": [*state["trace"], f"supervisor:{route}"],
        }

    def research_node(state: AgentState) -> AgentState:
        if state["route"] != "research":
            return state
        chunks = hybrid.retrieve(
            state["user_message"],
            filters=state["filters"],
            top_k=settings.top_k + 1,
        )
        route = (
            "finalize"
            if chunks and is_grounded_match(state["user_message"], chunks)
            else "refuse"
        )
        citations = (
            supporting_citations(state["user_message"], chunks)
            if route == "finalize"
            else []
        )
        return {
            **state,
            "retrieved_chunks": chunks,
            "citations": citations,
            "route": route,
            "status": "review" if route == "finalize" else "refuse",
            "trace": [*state["trace"], f"hybrid:{len(chunks)}-chunks"],
        }

    def writer_node(state: AgentState) -> AgentState:
        if state["route"] != "finalize":
            return state
        draft = model_gateway.draft_answer(state["user_message"], state["retrieved_chunks"])
        return {
            **state,
            "draft_answer": draft,
            "status": "review",
            "trace": [*state["trace"], "writer:draft-ready"],
        }

    def reviewer_node(state: AgentState) -> AgentState:
        if state["route"] != "finalize":
            return state
        revised = model_gateway.review_answer(
            state["user_message"],
            state["draft_answer"],
            state["retrieved_chunks"],
        )
        return {
            **state,
            "draft_answer": revised,
            "trace": [*state["trace"], "reviewer:checked"],
        }

    def guardrails_node(state: AgentState) -> AgentState:
        if state["route"] == "clarify":
            final_answer = build_clarification_message()
            status = "clarify"
        elif (
            state["route"] == "refuse"
            or not state["citations"]
            or is_insufficient_answer(state["draft_answer"])
        ):
            final_answer = build_refusal_message()
            status = "refuse"
        else:
            final_answer = ensure_citations(state["draft_answer"], state["citations"])
            status = "ok"
        return {
            **state,
            "final_answer": final_answer,
            "status": status,
            "trace": [*state["trace"], f"guardrails:{status}"],
        }

    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("research", research_node)
    graph.add_node("writer", writer_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("guardrails", guardrails_node)
    graph.add_edge(START, "supervisor")
    graph.add_edge("supervisor", "research")
    graph.add_edge("research", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_edge("reviewer", "guardrails")
    graph.add_edge("guardrails", END)
    return graph.compile()
