"""Draw reasoning graphs as explanatory "story" figures (cpgraph.story_render):
what the worldview was shown -> how it reasoned -> what the evidence says.

No LLM calls: reads a reasoning_graphs_<name>.json written by build_graph.py.
Usage: python scripts/render_story.py [--topic T] --graphs FILE --trial TRIAL_ID [--trial ...]
Writes figures/<trial_id>_story.svg in the topic's graph dir.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.story_render import render_story_svg  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_topic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--graphs", required=True, help="reasoning_graphs_<name>.json in the topic's graph dir")
    parser.add_argument("--trial", action="append", required=True, help="trial_id to draw (repeatable)")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    graphs = {g["trial_id"]: g for g in json.loads((topic.graph_dir / args.graphs).read_text())["graphs"]}
    n_evidence = len(load_evidence(topic))
    fig_dir = topic.graph_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    for trial_id in args.trial:
        if trial_id not in graphs:
            sys.exit(f"{trial_id} is not in {args.graphs}")
        path = fig_dir / f"{trial_id}_story.svg"
        path.write_text(render_story_svg(graphs[trial_id], n_evidence))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
