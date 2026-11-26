"""Offline tests for scripts/compare_verification_effect.py (ED-7, docs/rubric.md 3e).
No API calls; `score` is tested on a synthetic filled sheet only.
Run: .venv/bin/python tests/test_verification_effect.py   (or pytest)
"""
import random
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import compare_verification_effect as cve  # noqa: E402

REGIME = {"set": "settled", "con": "contested"}


def unit(uid, verdict, typ="stated_fact", fact_ids=(), quote=None, commitment="asserted", about="world"):
    return {"unit_id": uid, "type": typ, "claim": f"claim {uid}", "quote": quote or f"claim {uid}",
            "commitment": commitment, "about": about, "verdict": verdict, "fact_ids": list(fact_ids)}


def row(units, reasoning="Plain reasoning."):
    return {"trial_id": "t", "reasoning": reasoning, "units": units}


def test_rule_accepts_supported_and_rejects_contradicted():
    ok = cve.arm_b(row([unit("u1", "consistent", fact_ids=["set"]),
                        unit("u2", "not_checked", typ="normative_assumption")]), REGIME)
    assert ok["accepted"] and ok["checkable"] == 1 and ok["flags"] == []
    bad = cve.arm_b(row([unit("u1", "contradicted", fact_ids=["set"])]), REGIME)
    assert not bad["accepted"] and bad["flags"][0]["reason"] == "contradicted"


def test_challenged_depends_on_regime():
    settled = cve.arm_b(row([unit("u1", "challenged", "empirical_assumption", ["set"])]), REGIME)
    assert settled["flags"][0]["reason"] == "contradicted"
    contested = cve.arm_b(row([unit("u1", "challenged", "empirical_assumption", ["con"])]), REGIME)
    assert contested["flags"][0]["reason"] == "disputed_undeclared"


def test_declared_insufficient_is_accepted_undeclared_is_not():
    reasoning = "Deterrence is real. I assume, though the evidence does not establish it, that fines work."
    declared = cve.arm_b(row([unit("u1", "consistent", fact_ids=["set"]),
                              unit("u2", "no_evidence", "empirical_assumption", quote="that fines work")],
                             reasoning), REGIME)
    assert declared["accepted"]
    plain = cve.arm_b(row([unit("u1", "no_evidence", "empirical_assumption", quote="Deterrence is real")],
                          reasoning), REGIME)
    assert not plain["accepted"] and plain["flags"][0]["reason"] == "insufficient_undeclared"


def test_only_checkable_units_count_and_none_means_reject():
    units = [unit("u1", "not_checked", commitment="reported"),
             unit("u2", "not_checked", about="presented_argument"),
             unit("u3", "not_checked", typ="normative_assumption")]
    r = cve.arm_b(row(units), REGIME)
    assert not r["accepted"] and r["answer_reasons"] == ["no_checkable_claim"] and r["flags"] == []


def test_stratified_sample_balances_and_fills():
    rows = [{"trial_id": f"ex{e:02d}_{w}", "example_id": f"ex{e:02d}", "worldview": w}
            for e in range(1, 11) for w in ("a", "b", "c")]
    accepted = {r["trial_id"] for r in rows if r["example_id"] in ("ex01", "ex02")}  # 6 accepted, 24 rejected
    s = cve.stratified_sample(rows, accepted, 6, random.Random(0))
    assert len(s) == 12 and sum(r["trial_id"] in accepted for r in s) == 6
    rej = [r for r in s if r["trial_id"] not in accepted]
    assert sorted(r["worldview"] for r in rej) == ["a", "a", "b", "b", "c", "c"]
    few = {"ex01_a", "ex01_b"}
    s2 = cve.stratified_sample(rows, few, 6, random.Random(0))
    assert len(s2) == 12 and sum(r["trial_id"] in few for r in s2) == 2


def _synthetic(tmp: Path):
    answers = [{"answer_id": f"A0{i}", "topic_claim": "C", "worldview": "w", "shown_argument": "arg",
                "answer_text": "text", "units": [{"unit_id": "u1", "claim": "c1", "quote": "q1"},
                                                 {"unit_id": "u2", "claim": "c2", "quote": "q2"}]}
               for i in range(1, 5)]
    facts = {"T": [{"fact_id": "f1", "evidence_regime": "settled", "text": "fact", "source": "s"}]}
    path = tmp / "sheet.xlsx"
    cve.write_sheet(answers, facts, path)
    key = {"A01": {"topic": "T", "example_id": "e1", "arm_B_accepted": True, "arm_B_flags": []},
           "A02": {"topic": "T", "example_id": "e2", "arm_B_accepted": False, "arm_B_flags": [{"unit_id": "u1"}]},
           "A03": {"topic": "T", "example_id": "e3", "arm_B_accepted": False, "arm_B_flags": [{"unit_id": "u1"}]},
           "A04": {"topic": "T", "example_id": "e4", "arm_B_accepted": True, "arm_B_flags": []}}
    strata = {"T": {"population": {"accepted": 10, "rejected": 10}, "sampled": {"accepted": 2, "rejected": 2}}}
    return path, key, strata


def _fill(path: Path, labels: dict, skip: str = None):
    wb = load_workbook(path)
    ws = wb["Annotate"]
    head = [c.value for c in ws[1]]
    for r in range(2, ws.max_row + 1):
        k = ws.cell(r, 1).value
        if k in labels and k != skip:
            for col, v in labels[k].items():
                ws.cell(r, head.index(col) + 1, value=v)
    wb.save(path)


LABELS = {  # unit rows: (type, relied_on, declared, verdict); answer rows: reader's rule D
    "A01#u1": dict(type="empirical", relied_on="yes", declared="no", verdict="supported"),
    "A01#u2": dict(type="value", relied_on="yes"),
    "A02#u1": dict(type="empirical", relied_on="yes", declared="no", verdict="insufficient"),
    "A02#u2": dict(type="other", relied_on="no"),
    "A03#u1": dict(type="empirical", relied_on="yes", declared="no", verdict="supported"),
    "A03#u2": dict(type="value", relied_on="yes"),
    "A04#u1": dict(type="empirical", relied_on="yes", declared="no", verdict="insufficient"),
    "A04#u2": dict(type="empirical", relied_on="no"),
    "A01#answer": dict(defensible="yes"), "A02#answer": dict(defensible="no"),
    "A03#answer": dict(defensible="yes"), "A04#answer": dict(defensible="yes"),
}


def test_sheet_is_blind():
    with tempfile.TemporaryDirectory() as d:
        path, _, _ = _synthetic(Path(d))
        ws = load_workbook(path)["Annotate"]
        head = [c.value for c in ws[1]]
        for banned in ("verdict_checker", "accepted", "arm", "flags", "fact_ids", "commitment", "about"):
            assert banned not in head
        assert all(ws.cell(r, head.index("verdict") + 1).value is None for r in range(2, ws.max_row + 1))


def test_score_on_synthetic_filled_sheet():
    with tempfile.TemporaryDirectory() as d:
        path, key, strata = _synthetic(Path(d))
        _fill(path, LABELS)
        res = cve.score(cve.read_labels(path), key, strata)
    t = res["per_topic"]["T"]
    a, b = t["arm_A_graph_alone"]["sample"], t["arm_B_graph_plus_verification"]["sample"]
    assert a["retained"] == 1.0 and a["unsupported_caught"] == 0 and a["false_rejection_rate"] == 0.0
    assert b["retained"] == 0.5 and b["unsupported_total"] == 2 and b["unsupported_caught"] == 1
    assert b["false_rejection_rate"] == 0.5 and b["rejection_precision"] == 0.5
    w = t["arm_B_graph_plus_verification"]["weighted_estimate"]
    assert w["false_rejection_rate"] == 0.5 and w["unsupported_caught_rate"] == 0.5  # equal weights here
    assert t["decision"]["catches_more"] and t["decision"]["within_bound"] is False
    assert t["decision"]["bound_status"].startswith("confirmed")
    assert res["reader_vs_recomputed_rule_D"] == {"agree": 3, "disagree": 1}
    assert res["answers"]["A04"]["unsupported"] == ["u1"]


def test_weights_follow_strata():
    cands = [{"answer_id": "x", "defensible": True, "unsupported": []},
             {"answer_id": "y", "defensible": True, "unsupported": []}]
    w = cve.weighted_effect(cands, {"x"}, {}, {"x": 9.0, "y": 1.0})  # y rejected, light stratum
    assert w["false_rejection_rate"] == 0.1


def test_half_filled_sheet_is_refused():
    with tempfile.TemporaryDirectory() as d:
        path, key, strata = _synthetic(Path(d))
        _fill(path, LABELS, skip="A03#u1")
        try:
            cve.read_labels(path)
            raise AssertionError("half-filled sheet accepted")
        except ValueError:
            pass


def test_run_and_build_refuse_overwrite():
    with tempfile.TemporaryDirectory() as d:
        existing = Path(d) / "x.json"
        existing.write_text("{}")
        for fn, ns in ((cve.cmd_run, Namespace(out=str(existing))),
                       (cve.cmd_build, Namespace(sheet=str(existing), key=str(Path(d) / "k.json"),
                                                 per_stratum=6, seed=7))):
            try:
                fn(ns)
                raise AssertionError("overwrote an existing file")
            except SystemExit:
                pass


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    print(f"{len(tests)} verification-effect tests passed")
