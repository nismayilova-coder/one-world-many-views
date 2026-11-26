"""Run the structured evidence check on real experiment explanations
(contradicting condition: where the persona has a reason to resist evidence).

Usage: python scripts/run_evidence_check.py [--topic T] [--results FILE] [--run a]
Writes evidence_check_trials_<run>.json in the topic's graph dir.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.evidence_check import check_explanation  # noqa: E402
from cpgraph.llm import model_name  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--results", help="default: the topic's current run")
    parser.add_argument("--run", default="a")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.results = args.results or topic.results
    facts = load_evidence(topic)
    trials = [r for r in json.loads((topic.graph_dir / args.results).read_text())
              if r["condition"] == "contradicting"]

    out = []
    for i, r in enumerate(trials, start=1):
        print(f"[{i}/{len(trials)}] {r['example_id']} {r['worldview']}", flush=True)
        out.append({"trial_id": f"{r['example_id']}_{r['worldview']}_{r['condition']}",
                    "example_id": r["example_id"], "worldview": r["worldview"],
                    "condition": r["condition"], "delta_stance": r["delta_stance"],
                    "evidence_text": r["evidence_text"], "reasoning": r["reasoning"],
                    **check_explanation(r["reasoning"], topic.claim, facts)})

    path = topic.graph_dir / f"evidence_check_trials_{args.run}.json"
    path.write_text(json.dumps({"topic": topic.topic_id, "source": args.results,
                                "model": model_name(), "trials": out}, indent=2))
    print(f"\nwrote {path}")
    print("trial verdicts:", dict(Counter(o["trial_verdict"] for o in out)))
    print("by worldview:", dict(Counter(f"{o['worldview']}|{o['trial_verdict']}" for o in out)))
    units = [u for o in out for u in o["units"]]
    print("unit verdicts:", dict(Counter(f"{u['type']}|{u['verdict']}" for u in units)))


if __name__ == "__main__":
    main()
