"""CLI:  python -m policypilot.agent.run "Rs 11,000 for 2 nights at Taj Bengaluru, receipt attached" --employee E101

Needs the expense API running (uvicorn policypilot.api.main:app) and GROQ_API_KEY in .env.
"""
import argparse

from policypilot.agent.graph import build_graph, run_claim
from policypilot.agent.nodes import AgentDeps


def build_deps(model: str | None, submit: bool, embedding: str) -> AgentDeps:
    from policypilot.agent.llm import make_llm_call
    from policypilot.agent.tools import ServerTools
    from policypilot.knowledge.chunking import chunk_by_clause, load_clauses
    from policypilot.knowledge.ontology import PolicyOntology
    from policypilot.knowledge.rag import MODELS, PolicyIndex, sentence_transformer_embedder

    index = PolicyIndex(chunk_by_clause(load_clauses()), sentence_transformer_embedder(MODELS[embedding]))
    return AgentDeps(
        llm_call=make_llm_call(model),
        tools=ServerTools(),
        ontology=PolicyOntology(),
        search=lambda query, k: index.search(query, k),
        submit_claims=submit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Process one expense claim")
    parser.add_argument("claim", help="the claim in plain English")
    parser.add_argument("--employee", required=True, help="employee ID, e.g. E101")
    parser.add_argument("--submit", action="store_true", help="record approved claims in the expense API")
    parser.add_argument("--model", default=None, help="Groq model name (default: POLICYPILOT_MODEL)")
    parser.add_argument("--embedding", default="minilm", choices=["minilm", "bge-small"])
    args = parser.parse_args()

    app = build_graph(build_deps(args.model, args.submit, args.embedding))
    state = run_claim(app, args.claim, args.employee)

    print(f"\nDecision : {state.get('decision')}")
    if state.get("escalate_to"):
        print(f"Escalated: {state['escalate_to']}")
    print(f"Clauses  : {', '.join(state.get('citations', [])) or '-'}")
    for reason in state.get("reasons", []):
        print(f"  - {reason}")
    if state.get("errors"):
        print(f"Errors   : {state['errors']}")
    print(f"\nReply    : {state['final_message']}\n")


if __name__ == "__main__":
    main()