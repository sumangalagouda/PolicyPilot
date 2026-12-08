# Knowledge Router decisions

Where should each policy fact live: the **ontology**, the **RAG index** or the **prompt**?
All policy data is synthetic.

## Criteria
- **Ontology:** the fact's value is something code can store and compare exactly (a number or limit,
  an approval role, a category, a city tier, a reimbursable flag). Test: can a program decide it by
  comparing a value, without reading a sentence?
- **RAG:** the fact must be read in context (procedures, documentation requirements, exceptions,
  consequences, definitions, rules that need judgment).
- **Prompt:** an instruction about what the assistant itself must or must not do (cite clauses, ask for
  missing details, escalate on tool errors, privacy, tone).
- A fact that mixes a hard value with a condition goes to whichever part the code actually checks, and is
  flagged for review when the model is unsure (confidence below 0.7).

## How the router was evaluated
I hand-labeled 20 clear cases (`data/routing_labels.jsonl`) and compared the model's routing with them.

| Run | Prompt | Agreement | Notes |
|---|---|---|---|
| 1 | First version | 65% (13/20) | All 7 misses went to the ontology, each at 0.95 confidence. |
| 2 | Tightened | 85% (17/20) | All 3 misses were low-confidence or a parse failure, so each would reach human review. |

**What went wrong in run 1.** My prompt called any yes/no rule an ontology fact, but almost any sentence can
be written as a (subject, property, value) triple. The model also reported 0.95 on everything, so the
review threshold never triggered.

**What I changed.** I narrowed the ontology criterion to values code can compare, defined "prompt" as
instructions about the assistant's own behavior, and asked for lower confidence on mixed facts.

**Caveat.** I changed the prompt after seeing those 20 labels, so run 2 is optimistic. [Add the result on
extra labels you wrote before running, if you did.]

## Human overrides
- **SFT-002-0** (software above Rs 5,000/month needs Director approval): model said rag (0.55). Override:
  **ontology**, because the threshold and approver are checked by code (`approverAboveLimit`).
- **TRV-005-0** (hotel up to 25% over the limit needs Manager approval): model said rag (0.60). Override:
  **ontology**, for the same reason (`overLimitTolerance`, `approverAboveLimit`).
- **CLE-001-0**: the model's output could not be parsed, so the router defaulted to rag for review.
  [Say what the raw output was and what you decided.]

## Full routing run
[After running `python -m policypilot.knowledge.router`, paste the summary line (counts per destination and
number flagged), then list 5 to 10 interesting decisions from `docs/routing_log.jsonl` and what you did
about the entries in `docs/open_questions.md`.]