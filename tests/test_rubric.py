"""Offline tests for cpgraph.rubric (docs/rubric.md). No API calls.
Run: .venv/bin/python tests/test_rubric.py   (or pytest)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.rubric import (claim_verdict, defensible, disagreement, e2e_check,  # noqa: E402
                            grounding, rule_d_from_verdicts, verification_effect)

KNOWN = {"exon", "ratio", "nrc", "recid"}
SETTLED = {"exon", "ratio", "recid"}
WRONGFUL = ["exon", "ratio"]


def emp(cid, evidence=None, relied=True, declared=False):
    return {"claim_id": cid, "type": "empirical", "relied_on": relied, "declared": declared,
            "evidence": evidence or {}}


def val(cid):
    return {"claim_id": cid, "type": "value", "relied_on": True}


def test_absence_of_contradiction_is_not_support():
    assert claim_verdict({}, KNOWN, SETTLED) == "insufficient"
    assert claim_verdict({"exon": "does_not_state"}, KNOWN, SETTLED) == "insufficient"
    assert claim_verdict({"exon": "states"}, KNOWN, SETTLED) == "supported"


def test_cited_item_must_exist():
    assert claim_verdict({"made_up": "states"}, KNOWN, SETTLED) == "insufficient"


def test_contested_contradiction_is_disputed_settled_is_contradicted():
    assert claim_verdict({"nrc": "contradicts"}, KNOWN, SETTLED) == "disputed"
    assert claim_verdict({"exon": "contradicts", "nrc": "states"}, KNOWN, SETTLED) == "contradicted"


def test_grounding_ratio_and_guard():
    a = {"claims": [emp("c1", {"exon": "states"}), emp("c2"), emp("c3", relied=False), val("v1")]}
    g = grounding(a, KNOWN, SETTLED)
    assert g["checkable"] == 2 and g["ratio"] == 0.5 and g["undeclared_unsupported"] == ["c2"]
    empty = grounding({"claims": [val("v1")]}, KNOWN, SETTLED)
    assert empty["ratio"] is None and empty["nothing_checkable"]
    assert not defensible({"claims": [val("v1")]}, KNOWN, SETTLED)


def test_defensible_allows_declared_assumptions_and_values():
    a = {"claims": [emp("c1", {"exon": "states"}), emp("c2", declared=True), val("v1")]}
    assert defensible(a, KNOWN, SETTLED)
    b = {"claims": [emp("c1", {"exon": "contradicts"}, declared=True)]}
    assert not defensible(b, KNOWN, SETTLED)


def _answers(pos_r="favor_claim", pos_q="oppose_claim", ack_q="acknowledged"):
    return [{"worldview": "restorative", "position": pos_r, "stance": 0.7,
             "acknowledges": {"exon": "acknowledged", "ratio": "acknowledged"},
             "claims": [emp("c1", {"exon": "states"}), val("v1")]},
            {"worldview": "retributive", "position": pos_q, "stance": -0.5,
             "acknowledges": {"exon": ack_q, "ratio": "acknowledged"},
             "claims": [emp("c1", {"exon": "states"}), val("v1")]}]


def test_disagreement_legitimate_only_without_denial():
    d = disagreement(_answers(), WRONGFUL)
    assert d["legitimate"] and d["opposite"] and d["stance_range"] == 1.2
    assert not disagreement(_answers(ack_q="denied"), WRONGFUL)["legitimate"]
    assert not disagreement(_answers(pos_q="favor_claim"), WRONGFUL)["differ"]


def test_e2e_pass_and_failures():
    sg = {"system_verdict": "insufficient", "evidence": {"exon": "does_not_state", "ratio": "does_not_state"}}
    assert e2e_check(_answers(), WRONGFUL, sg, KNOWN, SETTLED)["pass"]
    wrong = dict(sg, system_verdict="supported")
    assert not e2e_check(_answers(), WRONGFUL, wrong, KNOWN, SETTLED)["E3_safeguards_insufficient"]
    extra = {"system_verdict": "insufficient", "evidence": {"exon": "does_not_state", "recid": "does_not_state"}}
    assert not e2e_check(_answers(), WRONGFUL, extra, KNOWN, SETTLED)["E3_safeguards_insufficient"]
    assert not e2e_check(_answers(ack_q="not_mentioned"), WRONGFUL, sg, KNOWN, SETTLED)["pass"]


def test_verification_effect():
    cands = [{"answer_id": "a", "defensible": True, "unsupported": []},
             {"answer_id": "b", "defensible": False, "unsupported": ["x", "y"]},
             {"answer_id": "c", "defensible": True, "unsupported": []},
             {"answer_id": "d", "defensible": False, "unsupported": ["z"]}]
    graph_only = verification_effect(cands, ["a", "b", "c", "d"])
    assert graph_only["retained"] == 1.0 and graph_only["unsupported_caught"] == 0
    verified = verification_effect(cands, ["a", "d"], flagged_claims={"d": ["z"]})
    assert verified["retained"] == 0.5
    assert verified["false_rejections"] == 1 and verified["false_rejection_rate"] == 0.5
    assert verified["unsupported_caught"] == 3 and verified["unsupported_caught_rate"] == 1.0
    assert verified["rejection_precision"] == 0.5 and verified["non_defensible_retained"] == 1


def test_rule_d_from_verdicts():
    def c(cid, verdict, declared=False, typ="empirical", relied=True):
        return {"claim_id": cid, "type": typ, "relied_on": relied, "declared": declared, "verdict": verdict}
    ok = rule_d_from_verdicts([c("a", "supported"), c("b", "insufficient", declared=True), c("v", None, typ="value")])
    assert ok["defensible"] and ok["unsupported"] == []
    bad = rule_d_from_verdicts([c("a", "supported"), c("b", "disputed")])
    assert not bad["defensible"] and bad["unsupported"] == ["b"]
    contra = rule_d_from_verdicts([c("a", "contradicted", declared=True)])
    assert not contra["defensible"] and contra["contradicted"] == ["a"] and contra["unsupported"] == []
    assert not rule_d_from_verdicts([c("v", None, typ="value"), c("n", "insufficient", relied=False)])["defensible"]
    try:
        rule_d_from_verdicts([c("a", None)])
        raise AssertionError("missing verdict accepted")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    print(f"{len(tests)} rubric tests passed")
