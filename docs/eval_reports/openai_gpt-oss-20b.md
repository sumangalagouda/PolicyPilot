# Evaluation report: openai_gpt-oss-20b

42 golden claims (synthetic). A case passes only if the decision, the escalation target and the expected policy citations are all right.

| Metric | Result |
|---|---|
| Overall pass rate | 93% (39/42) |
| Decision accuracy | 93% |
| Escalation target accuracy | 95% |
| Citation accuracy | 92% |

| Expected decision | Correct | Total |
|---|---|---|
| approve | 9 | 10 |
| reject | 8 | 9 |
| escalate | 18 | 19 |
| needs_info | 4 | 4 |

## Failures (3)

| ID | Expected | Got | Cause | Detail |
|---|---|---|---|---|
| c19 | approve | reject | agent | extraction:category |
| c34 | escalate to Manager | reject | agent | extraction:category |
| c38 | reject | approve | agent | logic |
