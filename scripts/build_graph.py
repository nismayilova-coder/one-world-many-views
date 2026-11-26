"""Convert checked persona explanations into reasoning graphs (JSON + SVG).

No LLM calls and no hand annotation: graphs are generated from files the
pipeline already wrote (the evidence check's units and the experiment results).

Usage: python scripts/build_graph.py [--topic T] [--checks FILE] [--results FILE]
                                     [--name NAME] [--figure TRIAL_ID ...]
Writes reasoning_graphs_<name>.json (every trial) and figures/<trial_id>.svg
(the --figure trials) in the topic's graph dir.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.graph import assess, build_trial_graph  # noqa: E402
from cpgraph.graph_render import render_svg  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_topic  # noqa: E402

DEFAULT_FIGURES = ["ex01_retributive_justice_contradicting", "ex04_retributive_justice_contradicting"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--checks", help="default: the topic's current evidence check")
    parser.add_argument("--results", help="default: the topic's current run")
    parser.add_argument("--name", help="default: the checks file name without evidence_check_trials_")
    parser.add_argument("--figure", action="append", default=None, help="trial_id to draw (repeatable)")
    parser.add_argument("--slide", action="store_true", help="also write <trial_id>_slide.svg: larger text, no header")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.results = args.results or topic.results
    args.checks = args.checks or topic.checks
    args.name = args.name or Path(args.checks).stem.removeprefix("evidence_check_trials_")
    facts = load_evidence(topic)
    checks = json.loads((topic.graph_dir / args.checks).read_text())
    results = {(r["example_id"], r["worldview"], r["condition"]): r
               for r in json.loads((topic.graph_dir / args.results).read_text())}
    leaning = {path.split("/")[-1]: value for path, value in topic.worldviews.items()}

    graphs = []
    for trial in checks["trials"]:
        run = results[(trial["example_id"], trial["worldview"], trial["condition"])]
        graph = build_trial_graph(trial, topic.claim, facts, run["stance"], leaning.get(trial["worldview"]),
                                  run.get("evidence_direction"))
        graph["assessment"] = assess(graph)
        graphs.append(graph)

    path = topic.graph_dir / f"reasoning_graphs_{args.name}.json"
    path.write_text(json.dumps({"topic": topic.topic_id, "checks_file": args.checks,
                                "checker_model": checks.get("model"), "graphs": graphs}, indent=2))
    print(f"wrote {path} ({len(graphs)} graphs)")
    print("graph status:", dict(Counter(g["assessment"]["status"] for g in graphs)))

    fig_dir = topic.graph_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    wanted = args.figure or DEFAULT_FIGURES
    for graph in graphs:
        if graph["trial_id"] in wanted:
            fig = fig_dir / f"{graph['trial_id']}.svg"
            fig.write_text(render_svg(graph, graph["assessment"]))
            print(f"wrote {fig}")
            if args.slide:
                slide = fig_dir / f"{graph['trial_id']}_slide.svg"
                slide.write_text(render_svg(graph, graph["assessment"], slide=True))
                print(f"wrote {slide}")


if __name__ == "__main__":
    main()
