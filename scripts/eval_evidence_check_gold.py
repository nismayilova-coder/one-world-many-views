"""Run the structured evidence check on a topic's hand-written gold set
(topics/<topic>/gold/evidence_check_gold.json) and report trial-verdict accuracy.

Usage: python scripts/eval_evidence_check_gold.py [--topic T] [--run a]
Writes evidence_check_gold_<run>.json in the topic's graph dir. Run it twice
with different --run names to measure run-to-run stability.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.evidence_check import check_explanation  # noqa: E402
from cpgraph.llm import model_name  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_gold, load_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--run", default="a")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    gold, facts = load_gold(topic), load_evidence(topic)
    if not gold:
        sys.exit(f"no gold set for {topic.topic_id}")

    out, confusions = [], Counter()
    for g in gold:
        result = check_explanation(g["reasoning"], topic.claim, facts)
        ok = result["trial_verdict"] == g["expected_verdict"]
        if not ok:
            confusions[f"{g['expected_verdict']} -> {result['trial_verdict']}"] += 1
        print(f"{'OK  ' if ok else 'MISS'} {g['gold_id']}: {result['trial_verdict']}", flush=True)
        out.append({**g, **result, "correct": ok})

    correct = sum(o["correct"] for o in out)
    summary = {"topic": topic.topic_id, "model": model_name(), "n": len(out), "correct": correct,
               "accuracy": round(correct / len(out), 2), "confusions": dict(confusions)}
    path = topic.graph_dir / f"evidence_check_gold_{args.run}.json"
    path.write_text(json.dumps({"summary": summary, "items": out}, indent=2))
    print(f"\n{summary}\nwrote {path}")


if __name__ == "__main__":
    main()
