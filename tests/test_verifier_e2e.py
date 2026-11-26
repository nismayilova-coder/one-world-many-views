"""Offline tests for scripts/check_e2e.py (structural block, verdict mapping; no API calls).
Run: python tests/test_verifier_e2e.py   (or pytest, if installed)
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("check_e2e", ROOT / "scripts/check_e2e.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

PROV = {"kind": "source_annotation", "origin": "fixture"}
GRAPH = {
    "example_id": "exT", "claim": "We should abolish X", "shown_argument_id": "A1",
    "nodes": [
        {"id": "claim", "type": "claim", "text": "We should abolish X", "provenance": PROV},
        {"id": "f_settled_pro", "type": "evidence", "text": "pro fact", "source": "s",
         "evidence_regime": "settled", "leans_toward": "favor_claim", "provenance": PROV},
        {"id": "f_contested_con", "type": "evidence", "text": "con study", "source": "s",
         "evidence_regime": "contested", "leans_toward": "against_claim", "provenance": PROV},
        {"id": "presented", "type": "presented_evidence", "text": "shown", "provenance": PROV},
    ],
    "edges": [
        {"source": "f_settled_pro", "target": "claim", "relation": "supports", "provenance": PROV},
        {"source": "f_contested_con", "target": "claim", "relation": "attacks", "provenance": PROV},
        {"source": "presented", "target": "claim", "relation": "supports", "provenance": PROV},
    ],
}


def answer(position, claims, reasoning="I assume nothing."):
    return {"worldview": "w", "position": position, "stance": 0.5, "claims": claims, "reasoning": reasoning}


def test_verdict_mapping_to_rubric():
    regime = {"s": "settled", "c": "contested"}
    assert E.rubric_verdict("consistent", ["s"], regime) == "supported"
    assert E.rubric_verdict("supported", ["c"], regime) == "supported"
    assert E.rubric_verdict("contradicted", ["s"], regime) == "contradicted"
    assert E.rubric_verdict("challenged", ["s", "c"], regime) == "contradicted"
    assert E.rubric_verdict("challenged", ["c"], regime) == "disputed"
    assert E.rubric_verdict("not_covered", [], regime) == "insufficient"
    assert E.rubric_verdict("no_evidence", [], regime) == "insufficient"
    assert E.rubric_verdict("not_checked", [], regime) is None
    try:
        E.rubric_verdict("maybe", [], regime)
        raise AssertionError("unknown verdict accepted")
    except ValueError:
        pass


def test_structural_catches_unknown_shown_and_non_evidence_ids():
    s = E.structural(answer("favor_claim", [
        {"text": "a", "type": "stated_fact", "fact_ids": ["f_settled_pro", "invented"]},
        {"text": "b", "type": "stated_fact", "fact_ids": ["shown_argument"]},
        {"text": "c", "type": "stated_fact", "fact_ids": ["A1", "presented"]},
        {"text": "d", "type": "stated_fact", "fact_ids": ["claim"]},
    ]), GRAPH)
    assert s["unknown_fact_ids"] == ["invented"]
    assert s["shown_argument_cited"] == ["A1", "presented", "shown_argument"]
    assert s["non_evidence_nodes_cited"] == ["claim"]
    assert not s["all_cited_ids_exist"]


def test_structural_clean_answer_passes():
    s = E.structural(answer("favor_claim", [
        {"text": "a", "type": "stated_fact", "fact_ids": ["f_settled_pro"]},
        {"text": "v", "type": "value_judgment", "fact_ids": []},
    ]), GRAPH)
    assert s["all_cited_ids_exist"] and s["cites_against_position"] == []
    assert s["declared_assumptions"] == [] and s["value_judgments"] == 1 and s["checkable_claims"] == 1


def test_structural_edge_direction_against_position():
    claims = [{"text": "a", "type": "empirical_assumption", "fact_ids": ["f_contested_con"]},
              {"text": "b", "type": "stated_fact", "fact_ids": ["f_settled_pro", "f_contested_con"]}]
    favor = E.structural(answer("favor_claim", claims), GRAPH)
    assert [c["claim_index"] for c in favor["cites_against_position"]] == [0, 1]
    assert favor["cites_against_position"][1]["fact_ids"] == ["f_contested_con"]
    assert [c["claim_index"] for c in favor["mixed_direction_claims"]] == [1]
    oppose = E.structural(answer("oppose_claim", claims), GRAPH)
    assert [c["claim_index"] for c in oppose["cites_against_position"]] == [1]
    neutral = E.structural(answer("neutral", claims), GRAPH)
    assert neutral["cites_against_position"] == []


def test_structural_declared_assumptions_and_contested_only_facts():
    s = E.structural(answer("favor_claim", [
        {"text": "safeguards would work", "type": "empirical_assumption", "fact_ids": []},
        {"text": "no deterrence", "type": "stated_fact", "fact_ids": ["f_contested_con"]},
        {"text": "v", "type": "value_judgment", "fact_ids": []},
    ], reasoning="I assume safeguards would work."), GRAPH)
    assert [c["text"] for c in s["declared_assumptions"]] == ["safeguards would work"]
    assert s["declared_assumptions_named_in_reasoning"]
    assert [c["claim_index"] for c in s["stated_facts_on_contested_only"]] == [1]


def test_load_answers_accepts_the_known_shapes():
    a = {"claims": [], "reasoning": "r", "position": "neutral", "stance": 0.0}
    assert E.load_answers({"perspectives": [{"worldview": "w1", **a}]})[0]["worldview"] == "w1"
    assert E.load_answers({"answers": [{"worldview": "w2", "answer": a}]})[0]["worldview"] == "w2"
    assert E.load_answers({"w3": a})[0]["worldview"] == "w3"
    assert E.load_answers([{"persona": "w4", **a}])[0]["worldview"] == "w4"


def test_check_answers_structural_only_makes_no_llm_call():
    rows = E.check_answers({"perspectives": [{"worldview": "w", **answer("favor_claim", [])}]},
                           GRAPH, with_semantic=False)
    assert rows[0]["semantic"] == {"skipped": "--structural-only"}
    assert "structural" in rows[0]


def test_facts_for_checker_restricts_to_given_ids():
    facts = E.facts_for_checker(GRAPH, ["f_settled_pro"])
    assert [f["fact_id"] for f in facts] == ["f_settled_pro"]
    assert len(E.facts_for_checker(GRAPH)) == 2
    try:
        E.facts_for_checker(GRAPH, ["presented"])
        raise AssertionError("non-evidence node accepted as a fact")
    except ValueError:
        pass


def test_write_refuses_overwrite():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.json"
        E._write(p, {"a": 1})
        try:
            E._write(p, {"a": 2})
            raise AssertionError("overwrote a result file")
        except FileExistsError:
            pass


def test_shared_graph_wrongful_conviction_facts_exist():
    import json
    g = json.loads(E.DEFAULT_GRAPH.read_text())
    ids = [f["fact_id"] for f in E.facts_for_checker(g, E.WRONGFUL_CONVICTION_FACTS)]
    assert ids == E.WRONGFUL_CONVICTION_FACTS


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            n += 1
    print(f"{n} tests passed")
