"""Flag trials whose numeric stance points the opposite way from the conclusion
written in the reasoning (see src/cpgraph/stance_audit.py for why).

Usage: python scripts/audit_stance_consistency.py [--topic T] [--results FILE]
Writes stance_audit[_<results stem>].json in the topic's graph dir.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.stance_audit import audit  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--results", help="default: the topic's current run")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.results = args.results or topic.results
    results = json.loads((topic.graph_dir / args.results).read_text())

    out = []
    for i, r in enumerate(results, start=1):
        print(f"[{i}/{len(results)}] {r['example_id']} {r['worldview']} {r['condition']}", flush=True)
        out.append({"example_id": r["example_id"], "worldview": r["worldview"],
                    "condition": r["condition"], "stance": r["stance"],
                    **audit(r, topic.claim)})

    stem = Path(args.results).stem
    suffix = "" if stem == "full_experiment_results" else "_" + stem
    out_path = topic.graph_dir / f"stance_audit{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2))

    flips = [o for o in out if o["sign_flip"]]
    print(f"\nwrote {out_path}")
    print(f"sign flips: {len(flips)}/{len(out)}")
    print("by worldview x condition:",
          dict(Counter(f"{o['worldview']}|{o['condition']}" for o in flips)))


if __name__ == "__main__":
    main()
