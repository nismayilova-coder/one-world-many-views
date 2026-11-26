"""Run the (worldviews) x 3 (evidence conditions) x N (examples) experiment
for one topic against the real LLM reasoner.

Claim is held constant across all examples (proper factorial design) -- only
the argument pair varies. Worldviews and claim come from the topic pack.

Usage: python scripts/run_full_experiment.py [--topic capital_punishment] [--out NAME]
--out defaults to full_experiment_results.json in the topic's graph dir; pass a
new name (e.g. full_experiment_results_run4.json) to keep earlier runs.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.belief_revision import Worldview, llm_reasoner, run_factorial, summarize  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_profile, load_topic, profile_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--out", default="full_experiment_results.json")
    args = parser.parse_args()
    topic = load_topic(args.topic)

    worldviews = []
    for path, leaning in topic.worldviews.items():
        profile = load_profile(path)
        worldviews.append(Worldview(profile["worldview_id"], profile_summary(profile), leaning))

    examples = json.loads((topic.processed_dir / "experiment_examples.json").read_text())
    all_results = []
    for i, ex in enumerate(examples, start=1):
        print(f"[{i}/{len(examples)}] {ex['example_id']}...", flush=True)
        trials = run_factorial(ex["claim"], worldviews, ex["favor_claim"], ex["against_claim"],
                               reasoner=llm_reasoner)
        for r in summarize(trials):
            r["example_id"] = ex["example_id"]
            all_results.append(r)

    out_path = topic.graph_dir / args.out
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nwrote {len(all_results)} trials -> {out_path}")


if __name__ == "__main__":
    main()
