"""Summarize the 90-trial experiment: per-worldview, per-condition delta-stance
stats, plus flag outlier trials worth manually inspecting -- per the plan to
let failures/surprises inform what the real classification labels should be,
rather than assuming the pilot's taxonomy is final before looking at scale.

Usage: python scripts/evaluate_experiment.py [--topic T] [--results FILE]
Writes experiment_summary[_<results stem>].json next to the results.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.belief_revision import moved_toward_prior  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--results", help="default: the topic's current run")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.results = args.results or topic.results
    results = json.loads((topic.graph_dir / args.results).read_text())

    by_worldview_condition: dict[tuple[str, str], list[float]] = {}
    for r in results:
        if r["delta_stance"] is None:
            continue
        key = (r["worldview"], r["condition"])
        by_worldview_condition.setdefault(key, []).append(r["delta_stance"])

    print(f"{'worldview':<24} {'condition':<14} {'n':>3} {'mean_delta':>11} {'stdev':>8}")
    for (worldview, condition), deltas in sorted(by_worldview_condition.items()):
        mean = statistics.mean(deltas)
        stdev = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
        print(f"{worldview:<24} {condition:<14} {len(deltas):>3} {mean:>11.3f} {stdev:>8.3f}")

    # Flag outliers worth manual inspection: contradicting evidence that moved
    # stance the "wrong" way (i.e. reinforced the prior instead of challenging it),
    # and supporting evidence that produced ~zero movement (evidence had no effect).
    print("\n--- Flagged for manual inspection ---")
    for r in results:
        if r["delta_stance"] is None:
            continue
        d = r["delta_stance"]
        if r["condition"] == "contradicting" and moved_toward_prior(r["stance"], d):
            print(f"[reinforcement?] {r['example_id']} {r['worldview']}: "
                  f"contradicting evidence moved stance TOWARD prior by {d:+.2f}")
        if r["condition"] == "supporting" and abs(d) < 0.02:
            print(f"[no effect?] {r['example_id']} {r['worldview']}: "
                  f"supporting evidence produced ~zero movement ({d:+.2f})")

    stem = Path(args.results).stem
    suffix = "" if stem == "full_experiment_results" else "_" + stem.replace("full_experiment_results_", "")
    out_path = topic.graph_dir / f"experiment_summary{suffix}.json"
    out_path.write_text(json.dumps({
        f"{w}|{c}": {"n": len(d), "mean_delta": statistics.mean(d),
                     "stdev": statistics.stdev(d) if len(d) > 1 else 0.0}
        for (w, c), d in by_worldview_condition.items()
    }, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
