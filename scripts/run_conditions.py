"""Generate the baseline and graph-constrained answers (cpgraph.conditions) for the
contradicting trials of an existing persona run, so every condition answers the
same (example, worldview, shown argument) and can be compared trial by trial.

Set the models in the environment (the persona model should be the one the
pipeline run used):
  LLM_MODEL=anthropic/claude-opus-5.5        persona
  LOOP_CHECKER_MODEL=openai/gpt-oss-120b     checker inside the correction loop

Usage: python scripts/run_conditions.py [--topic T] [--results FILE] [--name NAME]
                                        [--conditions ordinary perspective ...]
                                        [--examples ex01 ex02 ...] [--workers 4]
Writes conditions_<name>.json in the topic's graph dir. Finished calls are cached,
so an interrupted run continues where it stopped.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.conditions import BASE, CONDITIONS, generate  # noqa: E402
from cpgraph.llm import model_name  # noqa: E402
from cpgraph.stance_audit import position_from_stance  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_profile, load_topic, profile_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--results", help="default: the topic's current run")
    parser.add_argument("--name", default="opus55")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--examples", nargs="+", default=None, help="example ids (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.results = args.results or topic.results
    facts = load_evidence(topic)
    profiles = {}
    for path in topic.worldviews:
        profile = load_profile(path)
        profiles[profile["worldview_id"]] = profile_summary(profile)

    runs = [r for r in json.loads((topic.graph_dir / args.results).read_text())
            if r["condition"] == "contradicting" and (not args.examples or r["example_id"] in args.examples)]
    rows = []
    for r in runs:  # the existing pipeline answer is the reference condition
        trial_id = f"{r['example_id']}_{r['worldview']}_contradicting"
        base = {"trial_id": trial_id, "example_id": r["example_id"], "worldview": r["worldview"],
                "evidence_text": r["evidence_text"], "evidence_direction": r["evidence_direction"]}
        rows.append({**base, "condition": "pipeline", "reasoning": r["reasoning"], "stance": r["stance"],
                     "position": position_from_stance(r["stance"])})
    trials = list(rows)
    # Base conditions first, so each constrained condition's round 0 is read from the
    # cache instead of being sampled again (see conditions.BASE).
    dependent = [c for c in args.conditions if c in BASE]
    first = [c for c in args.conditions if c not in BASE]
    warm_only = [b for b in {BASE[c] for c in dependent} if b not in first]

    def run(job):
        row, condition = job
        answer = generate(condition, topic.claim, row["evidence_text"], facts,
                          profiles[row["worldview"]], salt=row["trial_id"],
                          shown_direction=row["evidence_direction"])
        print(f"  {condition:12} {row['trial_id']}" + (f"  rounds={answer['rounds']}" if "rounds" in answer else ""),
              flush=True)
        return {**{k: row[k] for k in ("trial_id", "example_id", "worldview", "evidence_text",
                                      "evidence_direction")}, "condition": condition, **answer}

    print(f"{len(trials) * len(args.conditions)} answers to generate "
          f"({len(trials)} trials x {len(args.conditions)} conditions)")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        answers = list(pool.map(run, [(row, c) for row in trials for c in first + warm_only]))
        rows += [a for a in answers if a["condition"] in first]
        base_answers = {(a["trial_id"], a["condition"]): a for a in answers}
        rows += list(pool.map(run, [(row, c) for row in trials for c in dependent]))
    drifted = [f"{r['condition']} {r['trial_id']}" for r in rows if r["condition"] in BASE
               and r["loop"][0]["reasoning"] != base_answers[(r["trial_id"], BASE[r["condition"]])]["reasoning"]]
    if drifted:
        print(f"WARNING: round 0 differs from the base answer in {len(drifted)} rows: {drifted[:5]}")

    path = topic.graph_dir / f"conditions_{args.name}.json"
    path.write_text(json.dumps({"topic": topic.topic_id, "source": args.results,
                                "persona_model": model_name("persona"), "loop_checker": model_name("loop"),
                                "rows": rows}, indent=2))
    print(f"wrote {path} ({len(rows)} answers)")


if __name__ == "__main__":
    main()
