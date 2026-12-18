"""LangGraph wiring: parse -> employee -> ontology -> rag -> decide -> (record) -> draft."""
from typing import Any

from langgraph.graph import END, START, StateGraph

from policypilot.agent.nodes import (
    AgentDeps, decide, draft_response, fetch_employee, parse_claim, query_ontology,
    record_claim, retrieve_policy,
)
from policypilot.agent.state import ClaimState


def build_graph(deps: AgentDeps) -> Any:
    g = StateGraph(ClaimState)
    g.add_node("parse", lambda s: parse_claim(s, deps))
    g.add_node("employee", lambda s: fetch_employee(s, deps))
    g.add_node("ontology", lambda s: query_ontology(s, deps))
    g.add_node("rag", lambda s: retrieve_policy(s, deps))
    g.add_node("decide", lambda s: decide(s, deps))
    g.add_node("record", lambda s: record_claim(s, deps))
    g.add_node("draft", lambda s: draft_response(s, deps))

    # A node that cannot continue (missing info, tool failure) sets "decision" and we skip to the reply.
    def after_parse(s: ClaimState) -> str:
        return "draft" if s.get("decision") else "employee"

    def after_employee(s: ClaimState) -> str:
        return "draft" if s.get("decision") else "ontology"

    def after_decide(s: ClaimState) -> str:
        return "record" if s.get("decision") == "approve" and deps.submit_claims else "draft"

    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", after_parse, {"draft": "draft", "employee": "employee"})
    g.add_conditional_edges("employee", after_employee, {"draft": "draft", "ontology": "ontology"})
    g.add_edge("ontology", "rag")
    g.add_edge("rag", "decide")
    g.add_conditional_edges("decide", after_decide, {"record": "record", "draft": "draft"})
    g.add_edge("record", "draft")
    g.add_edge("draft", END)
    return g.compile()


def run_claim(app: Any, text: str, employee_id: str) -> ClaimState:
    return app.invoke({"raw_text": text, "employee_id": employee_id})