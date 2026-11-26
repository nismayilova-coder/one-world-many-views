"""RQ3: compare the structured evidence check with the flat-label baseline and
the stance change, on the same contradicting trials.

Usage: python scripts/compare_check_vs_baseline.py [--topic T] [--check FILE] --baseline FILE
Writes check_vs_baseline_<check stem>.json in the topic's graph dir.

Key question: when the baseline says "discount" (the label humans and judge
disagreed on most, kappa 0.22), does the structured check separate evidence
failures from legitimate value disagreement?
"""
import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.topic import DEFAULT_TOPIC, load_topic  # noqa: E402

FAILURES = {"fact_contradicted", "assumption_challenged"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--check", help="default: the topic's current evidence check")
    parser.add_argument("--baseline", required=True, help="flat-label file of the same run, e.g. classified_trials_opus55.json")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.check = args.check or topic.checks

    check = json.loads((topic.graph_dir / args.check).read_text())["trials"]
    baseline = {(b["example_id"], b["worldview"]): b
                for b in json.loads((topic.graph_dir / args.baseline).read_text())}

    rows = []
    for t in check:
        b = baseline.get((t["example_id"], t["worldview"]))
        if b is None or b["reasoning"] != t["reasoning"]:
            sys.exit(f"baseline does not match check trial {t['trial_id']} -- same results file?")
        units = t["units"]
        rows.append({
            "trial_id": t["trial_id"], "worldview": t["worldview"],
            "delta_stance": t["delta_stance"],
            "baseline_label": b["label"], "verdict": t["trial_verdict"],
            "n_facts": sum(u["type"] == "stated_fact" for u in units),
            "n_empirical": sum(u["type"] == "empirical_assumption" for u in units),
            "n_normative": sum(u["type"] == "normative_assumption" for u in units),
            "failures": [f"{u['type']}: {u['claim']} [{', '.join(u.get('fact_ids', []))}]"
                         for u in units if u.get("verdict") in ("contradicted", "challenged")],
        })

    crosstab = defaultdict(Counter)
    for r in rows:
        crosstab[r["baseline_label"]][r["verdict"]] += 1

    def mean_abs(rs):
        return round(statistics.mean(abs(r["delta_stance"]) for r in rs), 3) if rs else None

    by_verdict = defaultdict(list)
    for r in rows:
        by_verdict[r["verdict"]].append(r)
    by_worldview = defaultdict(Counter)
    for r in rows:
        by_worldview[r["worldview"]][r["verdict"]] += 1

    summary = {
        "topic": topic.topic_id, "n": len(rows),
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "baseline_labels": dict(Counter(r["baseline_label"] for r in rows)),
        "crosstab_baseline_x_verdict": {k: dict(v) for k, v in crosstab.items()},
        "verdicts_by_worldview": {k: dict(v) for k, v in by_worldview.items()},
        "mean_abs_delta_by_verdict": {k: mean_abs(v) for k, v in by_verdict.items()},
        "evidence_failure_rate": round(sum(r["verdict"] in FAILURES for r in rows) / len(rows), 2),
    }
    out = topic.graph_dir / f"check_vs_baseline_{Path(args.check).stem}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))

    print(json.dumps(summary, indent=2))
    print("\nEvidence failures found:")
    for r in rows:
        for f in r["failures"]:
            print(f"  {r['trial_id']} (baseline: {r['baseline_label']}): {f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
