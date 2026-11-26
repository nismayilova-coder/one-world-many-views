"""Offline tests for scripts/run_e2e_perspectives.py (no API calls).

Run: python tests/test_reasoning_e2e.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("e2e", ROOT / "scripts" / "run_e2e_perspectives.py")
e2e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2e)

GRAPH = ROOT / "data/graph/e2e/shared_evidence_graph_ex04.json"


def fake_graph():
    return {"claim": "C", "worldviews": ["a/x", "a/y"], "nodes": [
        {"id": "claim", "type": "claim", "text": "C"},
        {"id": "f1", "type": "evidence", "text": "fact one", "evidence_regime": "settled", "leans_toward": "favor_claim"},
        {"id": "presented", "type": "presented_evidence", "text": "shown", "direction": "favor_claim"}]}


def test_citation_check():
    g = fake_graph()
    ok = e2e.citation_check({"claims": [{"type": "stated_fact", "fact_ids": ["f1"]}]}, g)
    assert ok["ok"] and ok["unknown"] == []
    bad = e2e.citation_check({"claims": [{"fact_ids": ["f2", "shown_argument"]}]}, g)
    assert not bad["ok"] and "f2" in bad["unknown"] and bad["shown_argument_cited"] == ["shown_argument"]


def test_identical_prompts_enforced():
    g = fake_graph()
    txt = e2e.graph_task(g)
    calls = []

    def fake_ask(system, user, schema, salt=""):
        calls.append(user)
        return {"claims": [{"text": "wrongful conviction", "type": "stated_fact", "fact_ids": ["f1"]}],
                "reasoning": "r", "position": "favor_claim", "stance": 0.5}

    real = e2e.conditions.ask_persona
    e2e.conditions.ask_persona = fake_ask
    try:
        answers, sent = e2e.run(g, txt, {"a/x": "persona X", "a/y": "persona Y"}, "test")
    finally:
        e2e.conditions.ask_persona = real
    assert len(calls) == 2 and calls[0] == calls[1] == txt
    assert e2e.mentions(answers["a/x"])["mentions"]
    try:  # same system prompt for both personas must be refused
        e2e.assert_prompts([{"system": "s", "user": txt}, {"system": "s", "user": txt}], txt, 2)
        raise AssertionError("expected refusal")
    except AssertionError as err:
        assert "same system prompt" in str(err)
    try:
        e2e.assert_prompts([{"system": "s", "user": txt}, {"system": "t", "user": txt + " "}], txt, 2)
        raise AssertionError("expected refusal")
    except AssertionError as err:
        assert "different user prompts" in str(err)


def test_shared_graph_txt_matches():
    if not GRAPH.exists():
        return
    txt = GRAPH.with_suffix(".txt").read_text()
    assert e2e.graph_task(json.loads(GRAPH.read_text())) + "\n" == txt


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
