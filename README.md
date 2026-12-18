# PolicyPilot

![CI](https://github.com/sumangalagouda/PolicyPilot/actions/workflows/ci.yml/badge.svg)

An expense-policy agent and the knowledge infrastructure behind it. An employee describes a claim in plain
English; a LangGraph agent decides whether to **approve**, **reject**, **escalate** (and to whom), or **ask for
missing details**, and replies with the policy clauses it relied on.

All data (policies, employees, claims) is **synthetic**.

## What is in here

| Part | What it does | Where |
|---|---|---|
| Mock expense API | FastAPI service for employees, budgets and claims, protected by OAuth2 (client-credentials flow, scoped JWTs) | `src/policypilot/api` |
| MCP tool server | Exposes the API as tools (`get_employee`, `get_budget`, `list_claims`, `submit_claim`) with token caching, retry with exponential backoff, timeouts and structured errors | `src/policypilot/mcp_server` |
| Policy ontology | OWL/RDF (Turtle) model of limits, approvers, categories and roles, queried with SPARQL via rdflib; every rule carries its source clause ID | `data/policy_ontology.ttl`, `knowledge/ontology.py` |
| RAG index | Clause-aware chunking, sentence-transformers embeddings, Chroma; includes a chunking x embedding-model experiment | `knowledge/chunking.py`, `rag.py`, `experiments.py` |
| Knowledge Router | An LLM decides whether each policy fact belongs in the ontology, the RAG index or the prompt, logs its reasoning and flags low-confidence cases for human review | `knowledge/router.py`, `docs/DECISIONS.md` |
| LangGraph agent | Parse, look up, check, retrieve, decide, reply | `src/policypilot/agent` |
| Evaluation | 42-claim golden set, failure attribution (agent / tool / data), model-version comparison | `src/policypilot/eval` |

## Architecture

```mermaid
flowchart TD
    A[Claim text and employee ID] --> B[parse: LLM extracts the claim]
    B -->|missing details or LLM error| H
    B --> C[employee: role, budget, past claims via tools]
    C -->|unknown employee or tool error| H
    C --> D[ontology: limits and approvers via SPARQL]
    D --> E[rag: retrieve policy clauses from Chroma]
    E --> F[decide: deterministic policy rules]
    F -->|approved and --submit| G[record claim via tools]
    F --> H[draft: LLM reply with citation guardrail]
    G --> H
    H --> I[Decision, escalation target, cited clauses, reply]
```

Where each kind of knowledge lives (decided by the Knowledge Router, see `docs/DECISIONS.md`):

```mermaid
flowchart LR
    P[Policy sentences and agent rules] --> R{Knowledge Router}
    R -->|exact values: limits, roles, flags| O[Ontology + SPARQL]
    R -->|procedures, exceptions, evidence| G[RAG index]
    R -->|assistant behavior| M[Prompt]
```

## How a decision is made

The LLM reads the claim and writes the reply. The **decision itself is deterministic**, so it is repeatable
and testable. In order:

1. A claim matching an earlier one (same amount, vendor and date) is rejected as a duplicate.
2. Categories marked not reimbursable (for example alcohol) are rejected.
3. A missing receipt above the receipt threshold, or a missing city for city-dependent limits, asks the employee for details.
4. Amounts over the limit go to the approver the ontology names, or are rejected when no approver exists.
5. Claims above the remaining monthly budget go to Finance.
6. Employees cannot approve their own claims, so approval authority comes from the role above the claimant.
7. Anything left is approved.

Every failure path ends in "ask for details" or "escalate", never a guess: unknown employee, tool outage, LLM
outage and unparseable model output are all handled and tested.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env               # then put your Groq API key in .env
```

Run the agent (needs the API running and a Groq key):

```bash
# terminal 1
uvicorn policypilot.api.main:app

# terminal 2
python -m policypilot.agent.run "2 nights at the Taj in Bengaluru, Rs 11,000, receipt attached, 2026-11-20" --employee E101
python -m policypilot.agent.run "2 nights at the Taj in Mumbai, Rs 15,000, receipt attached" --employee E101
python -m policypilot.agent.run "2 nights at the Taj in Bengaluru, Rs 11,000, receipt attached" --employee E104
```

Add `--submit` to record approved claims; running the same approved claim twice then returns a duplicate rejection.
Delete `data/expenses.db` to reset.

Other commands:

```bash
python -m pytest -q                                           # tests, including the offline golden-set regression
python -m policypilot.knowledge.experiments                   # RAG chunking x embedding comparison -> docs/rag_experiments.md
python -m policypilot.knowledge.router --evaluate             # router vs hand-labeled facts
python -m policypilot.knowledge.router                        # route all facts -> docs/routing_log.jsonl, docs/open_questions.md
python -m policypilot.eval.run_eval --oracle                  # golden set, offline (scripted extraction)
python -m policypilot.eval.run_eval                           # golden set, live LLM -> docs/eval_reports/
python -m policypilot.eval.compare_models                     # two models side by side, lists regressions
npx @modelcontextprotocol/inspector python -m policypilot.mcp_server.server   # inspect the MCP tools (needs Node.js)
```

## Evaluation

- **Golden set:** 42 claims in `data/golden_claims.jsonl`, covering approvals, rejections, escalations at every
  level, boundary amounts, duplicates, missing information, an unknown employee and a tool outage.
  A case passes only if the decision, the escalation target and the expected clauses are all right.
- **Offline regression:** each golden case carries the extraction a perfect reader would produce, so the
  decision logic is tested without any LLM. This runs in CI on every push; changing a rule or an ontology
  value that flips a golden decision fails the build.
- **Live evaluation:** `run_eval` uses the real LLM for extraction. Every failure is attributed to the **tool**
  (unexpected tool or RAG error), the **data** (decision right but expected clause not cited) or the **agent**
  (LLM output, extraction, or logic). `compare_models` reruns the set on two models and lists cases that
  passed with one and failed with the other. Reports are written to `docs/eval_reports/`.
- **Router:** agreement with 20 hand-labeled facts went from 65% to 85% after tightening the prompt. The prompt
  was tuned on those labels, so the second figure is optimistic. Details in `docs/DECISIONS.md`.

## Limitations

- The agent calls the MCP server's tool functions in-process. It does not yet talk to the server over the MCP protocol.
- Escalation produces a review ticket in the output. The graph does not pause and resume for a human.
- Assumption: compliant claims up to the Manager approval limit (Rs 25,000) are auto-approved, because the synthetic policy does not define auto-approval.
- Monthly and yearly limits (software, training) are checked per claim, not cumulatively.
- The live evaluation depends on LLM extraction quality and on Groq's free-tier rate limits.
- Synthetic policies are short and clean; real policy documents would need more careful ingestion.

## Explained for a finance manager

Employees type their expense claim in everyday language. The system works out what kind of expense it is,
checks the exact limits and approval rules in a structured rulebook, looks up the relevant policy wording,
and answers: approved, rejected, sent to the right approver, or "please send me the receipt". Every answer
points to the policy clause behind it. The same 42 test claims are re-checked after every change, so a
policy edit cannot quietly change how claims are decided.

## Project layout

```
data/            policy clauses, employees, ontology, golden claims, labels
src/policypilot/
  api/           mock expense API with OAuth2
  mcp_server/    MCP tools, HTTP client with retry and token cache
  knowledge/     ontology, chunking, RAG, experiments, facts, router
  agent/         LangGraph graph, nodes, tools, LLM access, CLI
  eval/          golden-set evaluation, attribution, model comparison
tests/           pytest suite (fake LLMs, fake tools, fake embedders; runs offline)
docs/            decisions, patterns, experiment and evaluation reports
```