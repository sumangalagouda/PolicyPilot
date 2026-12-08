# Open questions

Routing decisions the model was unsure about. Review each one and record your call in DECISIONS.md.

- **CLE-001-0** (suggested: ontology, confidence 0.60)
  - Fact: Client dinners are reimbursed up to Rs 2,500 per person and need Manager pre-approval.
  - Reasoning: The fact contains a numeric limit (Rs 2,500 per person) and an approval role (Manager). Both are exact values that a program can store and compare directly. Since the sentence mixes two ontology‑type facts, we choose the better fit—here the numeric limit is the primary policy value—and assign a moderate confidence.
- **MEL-001-0** (suggested: rag, confidence 0.55)
  - Fact: During business travel, meals are reimbursed up to Rs 1,500 per day in Tier-1 cities and Rs 1,000 per day elsewhere.
  - Reasoning: The fact combines a numeric limit with a conditional clause (Tier‑1 cities vs elsewhere), so it cannot be represented as a single, unconditional value in the ontology. It requires contextual interpretation of the city tier condition, making it best suited for rag.
- **TRN-002-0** (suggested: rag, confidence 0.60)
  - Fact: Training above Rs 30,000 per year needs Director approval and a signed 12-month retention agreement.
  - Reasoning: The fact contains a conditional rule—training costs above Rs 30,000 per year trigger the need for Director approval and a signed 12‑month retention agreement—so it requires contextual reading rather than a simple numeric comparison.
- **TRV-005-0** (suggested: rag, confidence 0.60)
  - Fact: A hotel stay up to 25% above the nightly limit needs Manager approval.
  - Reasoning: The fact is a conditional rule: it applies only when a hotel stay is up to 25% above the nightly limit, and it requires Manager approval. This rule involves a numeric threshold and a condition that must be evaluated in context, so it fits the rag category. The numeric value alone is not sufficient for a direct comparison without reading the sentence, and the rule’s exception nature places it in rag.
- **TRV-005-1** (suggested: rag, confidence 0.00)
  - Fact: Anything beyond 25% above the limit needs Director approval.
  - Reasoning: Unparseable LLM output (no JSON object found; got: ''); defaulted to rag for human review.
- **TRV-006-0** (suggested: rag, confidence 0.60)
  - Fact: Cab and local transport is reimbursed up to Rs 1,500 per day while travelling on business.
  - Reasoning: The fact contains a numeric limit (Rs 1,500 per day) that is conditional on traveling on business, so it requires contextual interpretation rather than a simple value comparison.
