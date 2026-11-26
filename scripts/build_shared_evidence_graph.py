"""Build the shared evidence graph that several perspectives reason from (no LLM calls).

This is the graph the `graph` condition (cpgraph.conditions) already shows the persona,
written out as a file with provenance on every node and edge:

  claim               the topic claim                       (topic pack)
  evidence            every fact in topics/<topic>/evidence/ (curated: source, regime)
  presented_evidence  the Touché argument shown in the trial (Touché stance + value labels)
  perspective         the worldviews that will reason from it (topic pack leaning)

  evidence -> claim             supports | attacks | context   (fact's curated `leans_toward`)
  presented_evidence -> claim   supports | attacks             (Touché `Stance` label)

It is an INPUT graph, not a reasoning graph: there are no persona units yet, so nothing
in it is inferred. Its node types are graph.NODE_TYPES; its evidence -> claim edges are
not in graph.EDGE_RULES (a reasoning graph links evidence to persona claims, never to the
topic claim), so it is checked with `validate_shared` below instead of graph.validate.

Every node and edge has `provenance`:
  {"kind": "source_annotation", "origin": <file>, "field": <field(s)>}   or
  {"kind": "inferred", "origin": <results/checks file>, "model": <model>} (none here)
A value the loader filled in (not in the source file) is listed in `defaults`.

The prompt-ready text is exactly what the `graph` condition sends:
PromptTemplates.with_graph_user_prompt(...) + PromptTemplates.graph_instructions().

Usage: python scripts/build_shared_evidence_graph.py [--topic T] [--example ex04]
           [--worldviews justice/retributive_justice justice/restorative_justice]
           [--side favor_claim]
Writes data/graph/e2e/shared_evidence_graph_<example>.json and .txt (topic graph dir).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.graph import NODE_TYPES  # noqa: E402
from cpgraph.llm.prompt_templates import PromptTemplates as T  # noqa: E402
from cpgraph.topic import ROOT, DEFAULT_TOPIC, Topic, load_evidence, load_topic  # noqa: E402

LEANS_TO_RELATION = {"favor_claim": "supports", "against_claim": "attacks"}  # anything else: context
TOUCHE_STANCE = {"in favor of": "favor_claim", "against": "against_claim"}
SHARED_EDGE_RULES = {
    "supports": {("evidence", "claim"), ("presented_evidence", "claim")},
    "attacks": {("evidence", "claim"), ("presented_evidence", "claim")},
    "context": {("evidence", "claim")},
}
PROVENANCE_KINDS = ("source_annotation", "inferred")
REGIMES = ("settled", "contested")


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _annotation(origin: str, field, **extra) -> dict:
    return {"kind": "source_annotation", "origin": origin, "field": field, **extra}


def raw_evidence(topic: Topic) -> dict[str, tuple[str, dict]]:
    """fact_id -> (file, fact as written in the file, before load_evidence's defaults)."""
    out = {}
    for path in sorted((topic.pack_dir / "evidence").glob("*.json")):
        for f in json.loads(path.read_text()):
            out[f["fact_id"]] = (_rel(path), f)
    return out


def touche_argument(topic: Topic, argument_id: str) -> dict:
    processed = json.loads((topic.processed_dir / f"{topic.topic_id}.json").read_text())
    for arg in processed["touche"]:
        if arg["argument_id"] == argument_id:
            return {**arg, "_file": _rel(topic.processed_dir / f"{topic.topic_id}.json")}
    raise KeyError(f"Touché argument {argument_id} not in processed {topic.topic_id}.json")


def build(topic: Topic, example_id: str, worldviews: list[str], side: str = "favor_claim") -> dict:
    examples_path = topic.processed_dir / "experiment_examples.json"
    example = next(e for e in json.loads(examples_path.read_text()) if e["example_id"] == example_id)
    arg = touche_argument(topic, example[side.split("_")[0] + "_argument_id"])
    direction = TOUCHE_STANCE[arg["stance"]]
    if direction != side:
        raise ValueError(f"{arg['argument_id']}: Touché stance {arg['stance']!r} != example side {side!r}")
    topic_file = _rel(topic.pack_dir / "topic.json")
    raw = raw_evidence(topic)

    nodes = [{"id": "claim", "type": "claim", "text": topic.claim,
              "provenance": _annotation(topic_file, "claim", also="Touché conclusion " + repr(arg["conclusion"]))}]
    edges = []
    for fact in load_evidence(topic):  # the facts every condition sees, in the same order
        file, written = raw[fact["fact_id"]]
        defaults = [k for k in ("evidence_regime",) if k not in written]
        nodes.append({
            "id": fact["fact_id"], "type": "evidence", "text": fact["text"],
            "source": fact["source"], "source_url": fact.get("source_url"),
            "evidence_regime": fact["evidence_regime"], "leans_toward": fact.get("leans_toward"),
            "provenance": _annotation(file, [k for k in ("text", "source", "source_url", "evidence_regime",
                                                         "leans_toward") if k in written]),
            "defaults": {k: f"cpgraph.topic.load_evidence sets {fact[k]!r}: field absent in {file}"
                         for k in defaults},
        })
        edges.append({"source": fact["fact_id"], "target": "claim",
                      "relation": LEANS_TO_RELATION.get(fact.get("leans_toward"), "context"),
                      "provenance": _annotation(file, "leans_toward", value=fact.get("leans_toward"))})
    values_file = "data/raw/touche23-valueeval/labels-" + arg["split"] + ".tsv"
    nodes.append({"id": "presented", "type": "presented_evidence", "prompt_label": "shown_argument",
                  "text": arg["premise"], "argument_id": arg["argument_id"], "direction": direction,
                  "values": arg["values"],
                  "provenance": _annotation(f"data/raw/touche23-valueeval/arguments-{arg['split']}.tsv",
                                            ["Premise", "Stance"], via=arg["_file"],
                                            values_origin=values_file)})
    edges.append({"source": "presented", "target": "claim", "relation": LEANS_TO_RELATION[direction],
                  "provenance": _annotation(f"data/raw/touche23-valueeval/arguments-{arg['split']}.tsv",
                                            "Stance", value=arg["stance"], argument_id=arg["argument_id"])})
    for path in worldviews:
        if path not in topic.worldviews:
            raise KeyError(f"{path} is not a worldview of {topic.topic_id}")
        nodes.append({"id": f"perspective:{path}", "type": "perspective", "profile": path,
                      "leaning": topic.worldviews[path],
                      "provenance": _annotation(topic_file, f"worldviews[{path!r}]",
                                                profile=f"worldviews/{path}.json")})
    return {
        "graph_kind": "shared_evidence_graph",
        "topic": topic.topic_id, "example_id": example_id, "claim": topic.claim,
        "shown_side": side, "shown_argument_id": arg["argument_id"],
        "worldviews": worldviews,
        "note": ("Input graph shared by all perspectives; same content as the `graph` condition's "
                 "prompt. Contains source annotations only; persona answers add inferred nodes later."),
        "built_by": "scripts/build_shared_evidence_graph.py (no LLM calls)",
        "nodes": nodes, "edges": edges,
    }


def validate_shared(graph: dict) -> None:
    """Raise ValueError unless types, edges, provenance and evidence fields are well formed."""
    ids = {}
    for item in graph["nodes"] + graph["edges"]:
        prov = item.get("provenance") or {}
        if prov.get("kind") not in PROVENANCE_KINDS or not prov.get("origin"):
            raise ValueError(f"missing or bad provenance on {item.get('id', item)}")
        if prov["kind"] == "inferred" and not prov.get("model"):
            raise ValueError(f"inferred item without model: {item.get('id', item)}")
    for node in graph["nodes"]:
        if node["type"] not in NODE_TYPES:
            raise ValueError(f"unknown node type {node['type']!r}")
        if node["id"] in ids:
            raise ValueError(f"duplicate node id {node['id']!r}")
        ids[node["id"]] = node["type"]
        if node["type"] == "evidence" and (not node.get("source") or node.get("evidence_regime") not in REGIMES):
            raise ValueError(f"evidence {node['id']} needs a source and a regime in {REGIMES}")
    for edge in graph["edges"]:
        if edge["source"] not in ids or edge["target"] not in ids:
            raise ValueError(f"edge {edge} points at a missing node")
        pair = (ids[edge["source"]], ids[edge["target"]])
        if pair not in SHARED_EDGE_RULES.get(edge["relation"], set()):
            raise ValueError(f"{edge['relation']!r} is not allowed from {pair[0]} to {pair[1]}")


def facts_from_graph(graph: dict) -> list[dict]:
    """The evidence list as the condition prompts take it, read back from the graph file."""
    return [{"fact_id": n["id"], "text": n["text"], "evidence_regime": n["evidence_regime"],
             "leans_toward": n["leans_toward"]} for n in graph["nodes"] if n["type"] == "evidence"]


def prompt_text(graph: dict) -> str:
    """User-side task the `graph` condition gives every persona (system prompt = the persona)."""
    shown = next(n for n in graph["nodes"] if n["type"] == "presented_evidence")
    return (T.with_graph_user_prompt(graph["claim"], shown["text"], facts_from_graph(graph), shown["direction"])
            + T.graph_instructions())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--example", default="ex04")
    parser.add_argument("--worldviews", nargs="+",
                        default=["justice/retributive_justice", "justice/restorative_justice"])
    parser.add_argument("--side", default="favor_claim", choices=("favor_claim", "against_claim"))
    args = parser.parse_args()
    topic = load_topic(args.topic)
    graph = build(topic, args.example, args.worldviews, args.side)
    validate_shared(graph)
    out_dir = topic.graph_dir / "e2e"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"shared_evidence_graph_{args.example}"
    for path in (stem.with_suffix(".json"), stem.with_suffix(".txt")):
        if path.exists():
            raise FileExistsError(f"{path} exists; results are never overwritten -- delete it on purpose first")
    stem.with_suffix(".json").write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n")
    stem.with_suffix(".txt").write_text(prompt_text(graph) + "\n")
    n_ev = sum(n["type"] == "evidence" for n in graph["nodes"])
    print(f"wrote {_rel(stem.with_suffix('.json'))} ({len(graph['nodes'])} nodes, {n_ev} evidence, "
          f"{len(graph['edges'])} edges) and .txt")


if __name__ == "__main__":
    main()
