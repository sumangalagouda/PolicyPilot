"""Compare two LLMs on the golden set and list regressions.

  python -m policypilot.eval.compare_models --baseline openai/gpt-oss-120b --candidate openai/gpt-oss-20b
"""
import argparse
from typing import Any

from policypilot.config import LLM_MODEL
from policypilot.eval import run_eval
from policypilot.knowledge.ontology import PolicyOntology


def compare(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    base, cand = {r["id"]: r for r in baseline}, {r["id"]: r for r in candidate}
    shared = sorted(base.keys() & cand.keys())
    return {
        "regressions": [i for i in shared if base[i]["passed"] and not cand[i]["passed"]],
        "improvements": [i for i in shared if not base[i]["passed"] and cand[i]["passed"]],
        "baseline_accuracy": sum(base[i]["passed"] for i in shared) / len(shared) if shared else None,
        "candidate_accuracy": sum(cand[i]["passed"] for i in shared) / len(shared) if shared else None,
    }


def to_markdown(baseline_label: str, candidate_label: str, diff: dict[str, Any],
                baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> str:
    base, cand = {r["id"]: r for r in baseline}, {r["id"]: r for r in candidate}
    lines = [
        f"# Model comparison: {baseline_label} (baseline) vs {candidate_label} (candidate)", "",
        f"- Baseline pass rate: {run_eval._pct(diff['baseline_accuracy'])}",
        f"- Candidate pass rate: {run_eval._pct(diff['candidate_accuracy'])}",
        f"- Regressions (pass with baseline, fail with candidate): {len(diff['regressions'])}",
        f"- Improvements (fail with baseline, pass with candidate): {len(diff['improvements'])}", "",
    ]
    for title, ids, src in (("Regressions", diff["regressions"], cand), ("Improvements", diff["improvements"], base)):
        lines += [f"## {title}", ""]
        if not ids:
            lines += ["None.", ""]
            continue
        lines += ["| ID | Case | Expected | Failing run got | Cause |", "|---|---|---|---|---|"]
        for i in ids:
            r = src[i]
            lines.append(f"| {i} | {r['text'][:60]} | {r['expected_decision']} | {r['decision']} | {r['cause']}: {r['detail']} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two models on the golden set")
    parser.add_argument("--baseline", default="openai/gpt-oss-120b")
    parser.add_argument("--candidate", default=LLM_MODEL)
    parser.add_argument("--pause", type=float, default=2.1)
    parser.add_argument("--embedding", default="minilm", choices=["minilm", "bge-small"])
    args = parser.parse_args()

    cases, ontology = run_eval.load_golden(), PolicyOntology()
    search = run_eval.make_live_search(args.embedding)
    runs = {}
    for model in (args.baseline, args.candidate):
        results = run_eval.evaluate_cases(cases, run_eval.make_live_llm_factory(model), ontology, search, args.pause)
        run_eval.save_report(model.replace("/", "_"), run_eval.summarize(results), results)
        runs[model] = results
        print(f"{model}: {sum(r['passed'] for r in results)}/{len(results)} passed")

    diff = compare(runs[args.baseline], runs[args.candidate])
    run_eval.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = run_eval.REPORT_DIR / "comparison.md"
    path.write_text(to_markdown(args.baseline, args.candidate, diff, runs[args.baseline], runs[args.candidate]),
                    encoding="utf-8")
    print(f"regressions: {diff['regressions']}\nreport: {path}")


if __name__ == "__main__":
    main()