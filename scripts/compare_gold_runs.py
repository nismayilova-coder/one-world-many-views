"""Run-to-run stability of the evidence check: compare two gold-set runs
(e.g. --run a and a fresh-sample --run b) item by item.

Usage: python scripts/compare_gold_runs.py [--topic T] [--a a] [--b b]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.topic import DEFAULT_TOPIC, load_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--a", default="a")
    parser.add_argument("--b", default="b")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    runs = [json.loads((topic.graph_dir / f"evidence_check_gold_{r}.json").read_text())
            for r in (args.a, args.b)]
    a, b = ({i["gold_id"]: i["trial_verdict"] for i in r["items"]} for r in runs)
    same = [g for g in a if a[g] == b.get(g)]
    print(f"{topic.topic_id}: accuracy {runs[0]['summary']['accuracy']} vs {runs[1]['summary']['accuracy']}; "
          f"same verdict on {len(same)}/{len(a)} items")
    for g in a:
        if a[g] != b.get(g):
            print(f"  differs: {g}: {a[g]} vs {b.get(g)}")


if __name__ == "__main__":
    main()
