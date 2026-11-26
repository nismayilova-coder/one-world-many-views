"""Baseline: label the contradicting-condition trials with the flat
engage / discount / reinterpret / normative_override / deflect / ignore
taxonomy (src/cpgraph/classify.py). This is the prompting baseline that the
structured evidence check (scripts/run_evidence_check.py) is compared against.

Usage: python scripts/classify_experiment_trials.py [--topic T] [--results FILE] [--out FILE]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.classify import classify_reasoning  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_profile, load_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--results", help="default: the topic's current run")
    parser.add_argument("--out", default="classified_trials.json")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.results = args.results or topic.results

    descriptions = {}
    for path in topic.worldviews:
        p = load_profile(path)
        descriptions[p["worldview_id"]] = p.get("description") or "; ".join(
            f"{v['name']}: {v['desc']}" for v in p.get("core_values", []))

    results = json.loads((topic.graph_dir / args.results).read_text())
    target = [r for r in results if r["condition"] == "contradicting"]
    print(f"classifying {len(target)} trials...")

    out = []
    for i, r in enumerate(target, start=1):
        print(f"[{i}/{len(target)}] {r['example_id']} {r['worldview']}...", flush=True)
        classification = classify_reasoning(
            claim=topic.claim,
            evidence_text=r["evidence_text"],
            reasoning_text=r["reasoning"],
            worldview_description=descriptions[r["worldview"]],
        )
        out.append({
            "example_id": r["example_id"],
            "worldview": r["worldview"],
            "delta_stance": r["delta_stance"],
            "evidence_text": r["evidence_text"],
            "reasoning": r["reasoning"],
            **classification,
        })

    out_path = topic.graph_dir / args.out
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")
    print("label distribution:", dict(Counter(o["label"] for o in out)))


if __name__ == "__main__":
    main()
