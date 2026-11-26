"""Offline tests for graph-data code (no API calls). Run: python tests/test_graph_data.py"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cpgraph import graph as G  # noqa: E402
from cpgraph.llm.prompt_templates import PromptTemplates as T  # noqa: E402
from cpgraph.topic import load_evidence, load_topic  # noqa: E402

spec = importlib.util.spec_from_file_location("bseg", ROOT / "scripts" / "build_shared_evidence_graph.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

WORLDVIEWS = ["justice/retributive_justice", "justice/restorative_justice"]


def _graph():
    return S.build(load_topic("capital_punishment"), "ex04", WORLDVIEWS)


def test_shared_graph_content():
    g = _graph()
    S.validate_shared(g)
    topic = load_topic("capital_punishment")
    ev = [n for n in g["nodes"] if n["type"] == "evidence"]
    assert [n["id"] for n in ev] == [f["fact_id"] for f in load_evidence(topic)] and len(ev) == 7
    shown = next(n for n in g["nodes"] if n["type"] == "presented_evidence")
    assert shown["argument_id"] == "A18232" and "wrongly convicted" in shown["text"]
    assert {"source": "presented", "target": "claim", "relation": "supports"}.items() <= \
        next(e for e in g["edges"] if e["source"] == "presented").items()
    assert {n["profile"] for n in g["nodes"] if n["type"] == "perspective"} == set(WORLDVIEWS)


def test_provenance_everywhere_and_no_inferred():
    g = _graph()
    for item in g["nodes"] + g["edges"]:
        assert item["provenance"]["kind"] == "source_annotation", item
    # the two DPIC facts have no regime in their file: the loader default is recorded, not hidden
    defaulted = {n["id"] for n in g["nodes"] if n.get("defaults")}
    assert defaulted == {"dpic_exonerations_since_1973", "dpic_execution_to_exoneration_ratio"}


def test_validate_shared_rejects_bad_graphs():
    g = _graph()
    for mutate, why in [
        (lambda h: h["edges"][0].pop("provenance"), "no provenance"),
        (lambda h: h["nodes"][1]["provenance"].update(kind="model"), "bad kind"),
        (lambda h: h["edges"][-1]["provenance"].update(kind="inferred"), "inferred without model"),
        (lambda h: h["edges"].append({"source": "claim", "target": "presented", "relation": "supports",
                                      "provenance": {"kind": "source_annotation", "origin": "x"}}), "edge"),
        (lambda h: h["nodes"][1].update(evidence_regime="unknown"), "regime"),
    ]:
        h = json.loads(json.dumps(g))
        mutate(h)
        try:
            S.validate_shared(h)
        except ValueError:
            continue
        raise AssertionError(f"validate_shared accepted a graph with {why}")


def test_prompt_text_equals_graph_condition():
    g = _graph()
    topic = load_topic("capital_punishment")
    shown = next(n for n in g["nodes"] if n["type"] == "presented_evidence")
    expected = T.with_graph_user_prompt(topic.claim, shown["text"], load_evidence(topic), "favor_claim") \
        + T.graph_instructions()
    assert S.prompt_text(g) == expected


def test_saved_file_matches_build():
    path = ROOT / "data" / "graph" / "e2e" / "shared_evidence_graph_ex04.json"
    assert json.loads(path.read_text()) == _graph()
    assert path.with_suffix(".txt").read_text() == S.prompt_text(_graph()) + "\n"


def test_reasoning_graph_part_passes_graph_validate():
    """The nodes and the presented -> claim edge are valid reasoning-graph parts; only the
    evidence -> claim edges are outside graph.EDGE_RULES (see the script docstring)."""
    g = _graph()
    part = {"nodes": g["nodes"], "edges": [e for e in g["edges"] if e["source"] == "presented"]}
    G.validate(part)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
