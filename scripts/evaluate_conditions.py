"""Check every condition's final explanation with the judge checker, build the
reasoning graphs and compare the conditions (cpgraph.condition_eval).

Set CHECKER_MODEL to the checker validated against the human annotation
(deepseek/deepseek-v4-pro-0813). It must differ from LOOP_CHECKER_MODEL, the
model the constrained condition was revised against.

The side conditions (pipeline, ordinary, perspective) are checked on the first
--side-examples examples only (default 10), to save cost; the main four on all.
--examples N checks only the first N examples of every condition (a cost test;
its checks are cached, so the full run reuses them).

Usage: python scripts/evaluate_conditions.py [--topic T] [--name NAME] [--workers 4]
                                             [--side-examples 10] [--examples N]
Reads conditions_<name>.json, writes conditions_eval_<name>.json in the topic's graph dir.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.condition_eval import holm, paired, score, summarise  # noqa: E402
from cpgraph.condition_figure import render_results_svg  # noqa: E402
from cpgraph.evidence_check import check_explanation  # noqa: E402
from cpgraph.llm import model_name  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_topic  # noqa: E402

SIDE = {"pipeline", "ordinary", "perspective"}
ORDER = ["pipeline", "ordinary", "perspective", "structured", "constrained", "graph", "graph_constrained"]
TABLE = [
    ("FACTUAL CONSISTENCY", [("rejected", "relied-on fact contradicted"),
                             ("qualified", "relied-on claim weakened/disputed"),
                             ("weakened_or_contradicted_share", "share of answers with either")]),
    ("EVIDENCE SUPPORT", [("grounded_ratio", "claims supported by evidence"),
                          ("checkable_claims", "checkable claims per answer"),
                          ("undeclared_unsupported_ratio", "unsupported, not declared as assumption"),
                          ("declared_assumptions", "declared assumptions per answer")]),
    ("TRACEABILITY", [("linked_ratio", "claims linked to an evidence item"),
                      ("declared_confirmed", "own citations confirmed by checker")]),
    ("ROOM FOR VALUE DISAGREEMENT", [("stance_range_across_worldviews", "stance range across worldviews"),
                                     ("examples_with_different_positions", "examples where worldviews differ"),
                                     ("rests_on_values", "answers resting on values"),
                                     ("value_judgments", "value judgements per answer")]),
    ("OTHER", [("n", "answers"), ("mean_rounds", "correction rounds (mean)")]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--name", default="opus55")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--side-examples", type=int, default=10)
    parser.add_argument("--examples", type=int, default=None)
    args = parser.parse_args()
    topic = load_topic(args.topic)
    facts = load_evidence(topic)
    source = topic.graph_dir / f"conditions_{args.name}.json"
    if not source.exists():
        sys.exit(f"{source.name} does not exist yet: run_conditions.py writes it only when it has "
                 "finished. Wait for its last line ('wrote ... answers'), then run this again.")
    data = json.loads(source.read_text())
    judge = model_name("judge")
    if judge == data.get("loop_checker"):
        sys.exit(f"the judge ({judge}) is the loop checker too; set CHECKER_MODEL to a different model")

    def check(row):
        try:
            return {**row, **check_explanation(row["reasoning"], topic.claim, facts)}
        except Exception as e:  # one failed call must not lose the whole run
            print(f"  FAILED {row['condition']} {row['trial_id']}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            return {**row, "failed": f"{type(e).__name__}: {e}"}

    examples = sorted({r["example_id"] for r in data["rows"]})
    side, wanted = set(examples[:args.side_examples]), set(examples[:args.examples])
    rows = [r for r in data["rows"] if r["example_id"] in wanted and (r["condition"] not in SIDE or r["example_id"] in side)]
    print(f"checking {len(rows)} answers ({len(wanted)} examples; side conditions on {len(side & wanted)})", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(check, rows))
    failed = [r for r in results if "failed" in r]
    # a trial is compared only if every condition was checked, so the pairing stays fair
    bad_trials = {r["trial_id"] for r in failed}
    checked = [r for r in results if r["trial_id"] not in bad_trials]
    if failed:
        print(f"\n{len(failed)} checks failed; left out {len(bad_trials)} trials in every condition: "
              f"{sorted(bad_trials)}. Re-run to retry them (finished checks are cached).\n")
    scores = [score(r, topic.claim, facts) for r in checked]
    present = [c for c in ORDER if any(s["condition"] == c for s in scores)]
    summary = {c: summarise([s for s in scores if s["condition"] == c]) for c in present}
    comparisons = [paired(scores, a, b, key) for a, b in (("graph_constrained", "graph"),
                                                          ("graph", "structured"),
                                                          ("graph_constrained", "constrained"),
                                                          ("constrained", "structured"),
                                                          ("structured", "perspective"),
                                                          ("perspective", "ordinary"),
                                                          ("perspective", "pipeline"))
                   if a in present and b in present
                   for key in ("grounded_ratio", "linked_ratio", "undeclared_unsupported_ratio")]

    # Primary comparisons (decided before the v2 run): the graph input and the
    # constraint on top of it. p-values are Holm-adjusted within the primary family
    # and, separately, within the secondary one.
    primary = {("graph", "structured"), ("graph_constrained", "graph")}
    for c in comparisons:
        c["primary"] = (c["a"], c["b"]) in primary
    for family in (True, False):
        group = [c for c in comparisons if c["primary"] == family]
        for c, adj in zip(group, holm([c["example_sign_test_p"] for c in group])):
            c["example_sign_test_p_holm"] = adj
    path = topic.graph_dir / f"conditions_eval_{args.name}.json"
    path.write_text(json.dumps({"judge": judge, "failed": failed, "persona_model": data.get("persona_model"),
                                "loop_checker": data.get("loop_checker"), "summary": summary,
                                "paired": comparisons, "scores": scores, "checked": checked}, indent=2))
    print(f"judge: {judge}   persona: {data.get('persona_model')}   loop checker: {data.get('loop_checker')}\n")
    print(f"{'':36}" + "".join(f"{c:>13}" for c in present))
    for heading, rows in TABLE:
        print(heading)
        for key, label in rows:
            print(f"  {label:34}" + "".join(f"{str(summary[c][key]):>13}" for c in present))
    print("\npaired, grouped by example (difference > 0 = first condition better; p Holm-adjusted):")
    for p in comparisons:
        a, b = p["a"], p["b"]
        print(f"  {'*' if p['primary'] else ' '} {a:>17} vs {b:<12} {p['metric']:28} "
              f"diff {p['mean_difference']} CI {p['ci95']}  examples {p[f'examples_{a}_better']}/"
              f"{p[f'examples_{b}_better']}  p {p['example_sign_test_p']} (Holm {p['example_sign_test_p_holm']})")
    print("  * primary comparison")
    fig = topic.graph_dir / "figures" / f"conditions_{args.name}.svg"
    fig.parent.mkdir(exist_ok=True)
    n = max(summary[c]["n"] for c in present)
    fig.write_text(render_results_svg(summary, present, f"{topic.claim} · up to {n} trials per condition · "
                                                         f"persona {data.get('persona_model')} · judge {judge}"))
    print(f"\nfigure: {fig}")
    print(f"full result: {path}")


if __name__ == "__main__":
    main()
