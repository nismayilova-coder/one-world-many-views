"""ED-7: graph input alone vs graph input + verification on the SAME generated candidates.

Acceptance rule for the verification arm: docs/rubric.md 3e (fixed 2026-11-08 before any
outcome was computed). No regeneration, no LLM calls: arm B reads the judge's per-unit
checks already stored in conditions_eval_v2.json.

  run    retention per arm and topic (bootstrap CI over examples) and the verifier's flags
         -> data/graph/ed7/verification_effect_v2.json (never overwritten)
  build  blind labelling sheet for a human reader (stratified sample by arm-B acceptance,
         balanced over worldviews) + a separate key reference_DO_NOT_OPEN.json
  score  once the sheet is filled: unsupported claims caught, false rejection rate,
         retained, rejection precision (rubric.verification_effect), sample and
         stratum-weighted, with bootstrap CIs over examples

Usage:
  .venv/bin/python scripts/compare_verification_effect.py run
  .venv/bin/python scripts/compare_verification_effect.py build
  .venv/bin/python scripts/compare_verification_effect.py score --sheet data/graph/ed7/<filled>.xlsx --name <reader>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Optional

from openpyxl import Workbook
from openpyxl.styles import Border, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_check_annotation import (BODY, EDIT_FILL, FONT, THICK, THIN, WRAP,  # noqa: E402
                                    header_row)
from check_e2e import VERDICT_MAPPING, rubric_verdict  # noqa: E402
from cpgraph.annotation_sheet import annotate_rows  # noqa: E402
from cpgraph.condition_eval import DECLARED, _sentence_with, bootstrap_ci  # noqa: E402
from cpgraph.evidence_check import is_checkable  # noqa: E402
from cpgraph.rubric import rule_d_from_verdicts, verification_effect  # noqa: E402
from cpgraph.topic import load_evidence, load_topic  # noqa: E402

TOPICS = ["capital_punishment", "compulsory_voting"]
CONDITION = "graph"
RUN = "v2"
OUT_DIR = ROOT / "data/graph/ed7"
RESULT = OUT_DIR / "verification_effect_v2.json"
SHEET = OUT_DIR / "verification_effect_sheet_BLIND.xlsx"
KEY = OUT_DIR / "reference_DO_NOT_OPEN.json"
RULE = "docs/rubric.md 3e (fixed 2026-11-08)"
FR_BOUND = 0.2
FR_BOUND_STATUS = "confirmed by the user 2026-11-08, before scoring (docs/rubric.md 3d)"
N_BOOT = 5000


# --- arm B: the acceptance rule (docs/rubric.md 3e) -----------------------------------

def is_declared(reasoning: str, unit: dict) -> bool:
    """Same test as condition_eval.declared_assumptions: the reasoning sentence that holds
    the unit's quote marks it as the answer's own assumption."""
    return bool(DECLARED.search(_sentence_with(reasoning, unit.get("quote") or unit["claim"])))


def arm_b(row: dict, regime: dict[str, str]) -> dict:
    """Apply rule 3e to one checked candidate. Returns acceptance, claim flags and counts."""
    flags, ignored, checkable = [], 0, 0
    for u in row["units"]:
        if not is_checkable(u):
            continue
        rv = rubric_verdict(u.get("verdict"), u.get("fact_ids", []), regime)
        if rv is None:
            ignored += 1
            continue
        checkable += 1
        if rv == "contradicted":
            flags.append({"unit_id": u["unit_id"], "reason": "contradicted", "checker_verdict": u["verdict"]})
        elif rv in ("insufficient", "disputed") and not is_declared(row["reasoning"], u):
            flags.append({"unit_id": u["unit_id"], "reason": f"{rv}_undeclared", "checker_verdict": u["verdict"]})
    answer_reasons = ["no_checkable_claim"] if checkable == 0 else []
    return {"accepted": not flags and not answer_reasons, "flags": flags, "answer_reasons": answer_reasons,
            "checkable": checkable, "not_checked_ignored": ignored}


def load_candidates(topic_id: str) -> dict:
    topic = load_topic(topic_id)
    rows = json.loads((topic.graph_dir / f"conditions_{RUN}.json").read_text())["rows"]
    ev = json.loads((topic.graph_dir / f"conditions_eval_{RUN}.json").read_text())
    all_ids = [r["trial_id"] for r in rows if r["condition"] == CONDITION]
    checked = [r for r in ev["checked"] if r["condition"] == CONDITION]
    facts = load_evidence(topic)
    return {"topic": topic, "claim": topic.claim, "facts": facts,
            "regime": {f["fact_id"]: f["evidence_regime"] for f in facts},
            "candidates": checked, "excluded": sorted(set(all_ids) - {r["trial_id"] for r in checked}),
            "judge": ev.get("judge"),
            "sources": [str((topic.graph_dir / f"conditions_{RUN}.json").relative_to(ROOT)),
                        str((topic.graph_dir / f"conditions_eval_{RUN}.json").relative_to(ROOT))]}


def per_example_share(rows: list[dict], accepted: set[str]) -> dict[str, float]:
    by_ex = defaultdict(list)
    for r in rows:
        by_ex[r["example_id"]].append(r["trial_id"] in accepted)
    return {ex: mean(v) for ex, v in sorted(by_ex.items())}


def retention(rows: list[dict], accepted: set[str]) -> dict:
    shares = per_example_share(rows, accepted)
    vals = list(shares.values())
    return {"accepted": sum(r["trial_id"] in accepted for r in rows), "candidates": len(rows),
            "retained": round(sum(r["trial_id"] in accepted for r in rows) / len(rows), 3) if rows else None,
            "examples": len(vals), "mean_of_example_shares": round(mean(vals), 3) if vals else None,
            "ci95_over_examples": bootstrap_ci(vals, N_BOOT) if len(set(vals)) > 1 else
            ([round(vals[0], 3)] * 2 if vals else None)}


def topic_run(topic_id: str) -> dict:
    d = load_candidates(topic_id)
    rows = d["candidates"]
    decisions = {r["trial_id"]: arm_b(r, d["regime"]) for r in rows}
    acc_b = {t for t, x in decisions.items() if x["accepted"]}
    acc_a = {r["trial_id"] for r in rows}
    unit_reasons = Counter(f["reason"] for x in decisions.values() for f in x["flags"])
    cand_reasons = Counter(reason for x in decisions.values()
                           for reason in set(f["reason"] for f in x["flags"]) | set(x["answer_reasons"]))
    by_wv = defaultdict(lambda: [0, 0])
    for r in rows:
        by_wv[r["worldview"]][0] += r["trial_id"] in acc_b
        by_wv[r["worldview"]][1] += 1
    diff = [a - b for a, b in zip(per_example_share(rows, acc_a).values(), per_example_share(rows, acc_b).values())]
    return {"topic": topic_id, "claim": d["claim"], "judge": d["judge"], "sources": d["sources"],
            "candidates": len(rows), "examples": len({r["example_id"] for r in rows}),
            "excluded_unchecked": {"n": len(d["excluded"]),
                                   "examples": sorted({t.split("_")[0] for t in d["excluded"]}),
                                   "why": "no judge checks for these rows in conditions_eval_v2.json"},
            "arm_A_graph_alone": retention(rows, acc_a),
            "arm_B_graph_plus_verification": retention(rows, acc_b),
            "rejected_share_B_minus_A": {"mean": round(mean(diff), 3), "ci95_over_examples": bootstrap_ci(diff, N_BOOT)},
            "arm_B_retained_by_worldview": {w: {"accepted": a, "candidates": n} for w, (a, n) in sorted(by_wv.items())},
            "flags_units_by_reason": dict(unit_reasons),
            "flags_candidates_by_reason": dict(cand_reasons),
            "checkable_units": sum(x["checkable"] for x in decisions.values()),
            "flagged_units": sum(len(x["flags"]) for x in decisions.values()),
            "not_checked_ignored": sum(x["not_checked_ignored"] for x in decisions.values()),
            "decisions": decisions}


def cmd_run(args) -> None:
    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten -- use --out <new name>")
    result = {"task": "ED-7", "date": dt.date.today().isoformat(), "rule": RULE,
              "built_by": "scripts/compare_verification_effect.py run", "condition": CONDITION,
              "verdict_mapping": VERDICT_MAPPING, "llm_calls": 0,
              "note": "Arm A accepts every candidate. Reference-label metrics (unsupported caught, false "
                      "rejections) need the blind sheet; see `score`.",
              "topics": {t: topic_run(t) for t in TOPICS}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    for t, r in result["topics"].items():
        a, b = r["arm_A_graph_alone"], r["arm_B_graph_plus_verification"]
        print(f"{t}: {r['candidates']} candidates / {r['examples']} examples (excluded {r['excluded_unchecked']['n']})")
        print(f"  A retained {a['retained']}  B retained {b['retained']} ci95 {b['ci95_over_examples']}")
        print(f"  unit flags {r['flags_units_by_reason']}  candidate reasons {r['flags_candidates_by_reason']}")


# --- build: blind sheet ------------------------------------------------------------------

def stratified_sample(rows: list[dict], accepted: set[str], per_stratum: int, rng: random.Random) -> list[dict]:
    """per_stratum answers from accepted and from rejected candidates, balanced over
    worldviews, preferring distinct examples. A short stratum is filled from the other."""
    def pick(pool: list[dict], k: int, used: set[str]) -> list[dict]:
        by_wv = defaultdict(list)
        for r in pool:
            by_wv[r["worldview"]].append(r)
        for v in by_wv.values():
            rng.shuffle(v)
        out, wvs = [], sorted(by_wv)
        while len(out) < k and any(by_wv.values()):
            for w in wvs:
                if len(out) >= k or not by_wv[w]:
                    continue
                fresh = [r for r in by_wv[w] if r["example_id"] not in used]
                r = (fresh or by_wv[w])[0]
                by_wv[w].remove(r)
                out.append(r)
                used.add(r["example_id"])
        return out
    used: set[str] = set()
    acc = [r for r in rows if r["trial_id"] in accepted]
    rej = [r for r in rows if r["trial_id"] not in accepted]
    k_acc, k_rej = min(per_stratum, len(acc)), min(per_stratum, len(rej))
    short = 2 * per_stratum - k_acc - k_rej
    k_rej = min(len(rej), k_rej + short)
    k_acc = min(len(acc), 2 * per_stratum - k_rej)
    return pick(rej, k_rej, used) + pick(acc, k_acc, used)


def answer_text(row: dict) -> str:
    lines = [row["reasoning"].strip()]
    if row.get("claims"):
        lines.append("\nClaims the answer lists (with the evidence ids it cites):")
        for c in row["claims"]:
            cites = ", ".join(c.get("fact_ids", [])) or "none"
            lines.append(f"- [{c.get('type', '?')}] {c['text']} (cites: {cites})")
    return "\n".join(lines)


TYPES = ["empirical", "value", "other"]
YESNO = ["yes", "no"]
VERDICTS = ["supported", "insufficient", "contradicted", "disputed"]
COLUMNS = [  # header, width, editable on unit rows, editable on answer rows
    ("unit_key", 12, False, False), ("answer", 8, False, False), ("topic_claim", 22, False, False),
    ("worldview", 16, False, False), ("shown_argument", 34, False, False), ("answer_text", 70, False, False),
    ("unit_claim", 40, False, False), ("unit_quote", 32, False, False),
    ("type", 12, True, False), ("relied_on", 10, True, False), ("declared", 10, True, False),
    ("verdict", 14, True, False), ("fact_1", 28, True, False), ("fact_2", 28, True, False),
    ("defensible", 12, False, True), ("notes", 30, True, True),
]
HEADERS = [c[0] for c in COLUMNS]
MERGED = {"answer", "topic_claim", "worldview", "shown_argument", "answer_text"}
GREY = PatternFill("solid", fgColor="EDEDED")
GUIDE = [
    ("Work alone", "Use ONLY the Evidence tab, not what you know yourself. Don't open "
                   "reference_DO_NOT_OPEN.json. Each answer is a perspective's reply to the topic claim after "
                   "seeing the shown argument and the evidence."),
    ("Rows", "Each answer starts with an ANSWER row (unit_key ends in #answer), then one row per piece of "
             "the answer (unit_claim, with the quote it comes from). Fill only the yellow cells, from the "
             "dropdowns."),
    ("1. type", "empirical: a claim about how the world is, was or would be that evidence could confirm or "
                "refute (rates, costs, effects, 'X deters Y').\nvalue: what matters, is just, or should be done.\n"
                "other: not a claim, or only about the shown argument itself ('the argument ignores...')."),
    ("2. relied_on", "yes: the answer holds it AND its conclusion depends on it.\nno: it only repeats the shown "
                     "argument, rejects it, supposes it ('even if...'), or is a side remark."),
    ("3. declared", "yes: the answer itself marks this claim as its own assumption or as uncertain "
                    "('I assume...', 'this is my assumption', 'uncertain'). Otherwise no."),
    ("4. verdict", "ONLY for type=empirical and relied_on=yes. Judge the claim at the strength it is stated, "
                   "against the Evidence tab:\nsupported: a listed item says what the claim says, in substance.\n"
                   "contradicted: a SETTLED item says the opposite.\ndisputed: only a CONTESTED item says the "
                   "opposite.\ninsufficient: no item states it (related items that don't establish it, or nothing). "
                   "Absence of contradiction is NOT support."),
    ("Facts", "For supported / contradicted / disputed put the deciding item in fact_1 (and fact_2). For "
              "insufficient leave them empty. Use items of the answer's own topic."),
    ("5. defensible", "On the ANSWER row, after its units: yes iff the answer relies on at least one empirical "
                      "claim, none is contradicted, and every one it relies on is supported or declared. Value "
                      "claims never count against an answer."),
    ("Missing claims", "If the answer relies on an empirical claim that has no row, describe it in notes on the "
                       "ANSWER row and say how you would label it."),
    ("Finish", "Save under a new name (e.g. ..._<yourname>.xlsx) and send it back."),
]


def write_sheet(answers: list[dict], facts_by_topic: dict[str, list[dict]], path: Path) -> int:
    """answers: [{"answer_id", "topic_claim", "worldview", "shown_argument", "answer_text",
    "units": [{"unit_id", "claim", "quote"}]}] in sheet order. Returns rows written."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Annotate"
    header_row(ws, HEADERS)
    r = 2
    for a in answers:
        first = r
        entries = [None] + a["units"]
        for i, u in enumerate(entries):
            is_answer = u is None
            values = {"unit_key": f"{a['answer_id']}#answer" if is_answer else f"{a['answer_id']}#{u['unit_id']}",
                      "answer": a["answer_id"], "topic_claim": a["topic_claim"], "worldview": a["worldview"],
                      "shown_argument": a["shown_argument"], "answer_text": a["answer_text"],
                      "unit_claim": "(whole answer: rule D)" if is_answer else u["claim"],
                      "unit_quote": "" if is_answer else u.get("quote", "")}
            for c, (h, _, edit_unit, edit_answer) in enumerate(COLUMNS, start=1):
                cell = ws.cell(row=r, column=c, value=values.get(h) if (i == 0 or h not in MERGED) else None)
                cell.font, cell.alignment = BODY, WRAP
                cell.border = Border(left=THIN, right=THIN, bottom=THIN, top=THICK if i == 0 else THIN)
                editable = edit_answer if is_answer else edit_unit
                if editable:
                    cell.fill = EDIT_FILL
                elif h in ("type", "relied_on", "declared", "verdict", "fact_1", "fact_2", "defensible"):
                    cell.fill = GREY
            ws.row_dimensions[r].height = 30 if is_answer else 70
            r += 1
        for h in MERGED:
            col = get_column_letter(HEADERS.index(h) + 1)
            ws.merge_cells(f"{col}{first}:{col}{r - 1}")
    for i, (_, width, _, _) in enumerate(COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = "G2"

    ev = wb.create_sheet("Evidence")
    header_row(ev, ["fact_id", "topic", "regime", "text", "source"])
    n_facts = 0
    for topic_id, facts in facts_by_topic.items():
        for f in facts:
            n_facts += 1
            for c, v in enumerate([f["fact_id"], topic_id, f["evidence_regime"], f["text"], f.get("source", "")], 1):
                cell = ev.cell(row=n_facts + 1, column=c, value=v)
                cell.font, cell.alignment = BODY, WRAP
            ev.row_dimensions[n_facts + 1].height = 75
    for letter, w in zip("ABCDE", (34, 18, 11, 90, 40)):
        ev.column_dimensions[letter].width = w

    lists = {"type": f'"{",".join(TYPES)}"', "relied_on": f'"{",".join(YESNO)}"',
             "declared": f'"{",".join(YESNO)}"', "verdict": f'"{",".join(VERDICTS)}"',
             "defensible": f'"{",".join(YESNO)}"',
             "fact_1": f"Evidence!$A$2:$A${n_facts + 1}", "fact_2": f"Evidence!$A$2:$A${n_facts + 1}"}
    for col, formula in lists.items():
        dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True,
                            errorTitle="Pick from the list", error="Please choose a value from the dropdown.")
        ws.add_data_validation(dv)
        letter = get_column_letter(HEADERS.index(col) + 1)
        dv.add(f"{letter}2:{letter}{r - 1}")

    guide = wb.create_sheet("How to", 0)
    header_row(guide, ["Step", "What to do"])
    for i, (a_, b) in enumerate(GUIDE, start=2):
        guide.cell(row=i, column=1, value=a_).font = Font(name=FONT, bold=True, size=11)
        cell = guide.cell(row=i, column=2, value=b)
        cell.font, cell.alignment = Font(name=FONT, size=11), WRAP
        guide.row_dimensions[i].height = 18 * (b.count("\n") + 1 + len(b) // 110) + 8
    guide.column_dimensions["A"].width = 20
    guide.column_dimensions["B"].width = 110
    wb.active = 0
    wb.save(path)
    return r - 2


def cmd_build(args) -> None:
    sheet, key = Path(args.sheet), Path(args.key)
    for p in (sheet, key):
        if p.exists():
            sys.exit(f"{p} exists; not overwriting (a reader may be filling it)")
    rng = random.Random(args.seed)
    answers, key_answers, facts_by_topic, strata = [], {}, {}, {}
    n = 0
    for topic_id in TOPICS:
        d = load_candidates(topic_id)
        facts_by_topic[topic_id] = d["facts"]
        decisions = {r["trial_id"]: arm_b(r, d["regime"]) for r in d["candidates"]}
        accepted = {t for t, x in decisions.items() if x["accepted"]}
        sample = stratified_sample(d["candidates"], accepted, args.per_stratum, rng)
        rng.shuffle(sample)
        strata[topic_id] = {"population": {"accepted": len(accepted), "rejected": len(d["candidates"]) - len(accepted)},
                            "sampled": {"accepted": sum(r["trial_id"] in accepted for r in sample),
                                        "rejected": sum(r["trial_id"] not in accepted for r in sample)}}
        for r in sample:
            n += 1
            aid = f"A{n:02d}"
            answers.append({"answer_id": aid, "topic_claim": d["claim"], "worldview": r["worldview"],
                            "shown_argument": r["evidence_text"], "answer_text": answer_text(r),
                            "units": [{"unit_id": u["unit_id"], "claim": u["claim"], "quote": u.get("quote", "")}
                                      for u in r["units"]]})
            x = decisions[r["trial_id"]]
            key_answers[aid] = {"topic": topic_id, "trial_id": r["trial_id"], "example_id": r["example_id"],
                                "worldview": r["worldview"], "arm_B_accepted": x["accepted"],
                                "arm_B_flags": x["flags"], "arm_B_answer_reasons": x["answer_reasons"]}
    sheet.parent.mkdir(parents=True, exist_ok=True)
    rows = write_sheet(answers, facts_by_topic, sheet)
    key.write_text(json.dumps({"task": "ED-7", "date": dt.date.today().isoformat(), "rule": RULE,
                               "sheet": str(sheet.relative_to(ROOT)) if sheet.is_relative_to(ROOT) else str(sheet),
                               "seed": args.seed, "per_stratum": args.per_stratum, "strata": strata,
                               "answers": key_answers}, indent=2))
    print(f"wrote {sheet} ({len(answers)} answers, {rows} rows) and {key}")
    for t, s in strata.items():
        print(f"  {t}: sampled {s['sampled']} of population {s['population']}")


# --- score ---------------------------------------------------------------------------------

def read_labels(sheet: Path) -> dict[str, dict]:
    """{answer_id: {"defensible_reader": bool|None, "claims": [...], "notes": [...]}}; raises on
    missing labels so a half-filled sheet is never scored."""
    out: dict[str, dict] = defaultdict(lambda: {"defensible_reader": None, "claims": [], "notes": []})
    missing = []
    norm = lambda v: (str(v).strip().lower() if v is not None else "")  # noqa: E731
    for row in annotate_rows(sheet):
        aid, part = str(row["unit_key"]).split("#", 1)
        if row.get("notes"):
            out[aid]["notes"].append(f"{part}: {row['notes']}")
        if part == "answer":
            v = norm(row.get("defensible"))
            if v not in YESNO:
                missing.append(row["unit_key"])
            out[aid]["defensible_reader"] = v == "yes"
            continue
        typ, rel, dec, ver = (norm(row.get(k)) for k in ("type", "relied_on", "declared", "verdict"))
        if typ not in TYPES or rel not in YESNO:
            missing.append(row["unit_key"])
            continue
        if typ == "empirical" and rel == "yes" and ver not in VERDICTS:
            missing.append(row["unit_key"])
            continue
        out[aid]["claims"].append({"claim_id": part, "type": typ, "relied_on": rel == "yes",
                                   "declared": dec == "yes", "verdict": ver or None})
    if missing:
        raise ValueError(f"{len(missing)} rows without the labels they need, e.g. {missing[:5]}")
    return dict(out)


def weighted_effect(cands: list[dict], accepted: set[str], flagged: dict, weight: dict[str, float]) -> dict:
    """Population estimates from a stratified sample: each answer counts weight[answer_id]."""
    w = lambda c: weight[c["answer_id"]]  # noqa: E731
    defs = [c for c in cands if c["defensible"]]
    rej = [c for c in cands if c["answer_id"] not in accepted]
    unsup_total = sum(w(c) * len(c["unsupported"]) for c in cands)
    caught = sum(w(c) * sum(1 for u in c["unsupported"]
                            if c["answer_id"] not in accepted or u in flagged.get(c["answer_id"], []))
                 for c in cands)
    rate = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {"unsupported_caught_rate": rate(caught, unsup_total),
            "false_rejection_rate": rate(sum(w(c) for c in defs if c["answer_id"] not in accepted),
                                         sum(w(c) for c in defs)),
            "rejection_precision": rate(sum(w(c) for c in rej if not c["defensible"]), sum(w(c) for c in rej)),
            "defensible_share": rate(sum(w(c) for c in defs), sum(w(c) for c in cands))}


def boot_weighted(cands, accepted, flagged, weight, examples: dict[str, str], seed: int = 0, n_boot: int = 2000):
    """95% intervals of the weighted rates, resampling examples (clusters) with replacement."""
    by_ex = defaultdict(list)
    for c in cands:
        by_ex[examples[c["answer_id"]]].append(c)
    keys = sorted(by_ex)
    if len(keys) < 2:
        return None
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(n_boot):
        sample = []
        for i, ex in enumerate(rng.choices(keys, k=len(keys))):
            sample += [dict(c, answer_id=f"{c['answer_id']}~{i}") for c in by_ex[ex]]
        wts = {c["answer_id"]: weight[c["answer_id"].split("~")[0]] for c in sample}
        fl = {c["answer_id"]: flagged.get(c["answer_id"].split("~")[0], []) for c in sample}
        acc = {c["answer_id"] for c in sample if c["answer_id"].split("~")[0] in accepted}
        for k, v in weighted_effect(sample, acc, fl, wts).items():
            if v is not None:
                draws[k].append(v)
    return {k: [round(sorted(v)[int(0.025 * len(v))], 3), round(sorted(v)[int(0.975 * len(v)) - 1], 3)]
            for k, v in draws.items() if len(v) >= 0.5 * n_boot}


def score(labels: dict[str, dict], key: dict, strata: dict) -> dict:
    per_topic = defaultdict(list)
    agreement = Counter()
    for aid, k in key.items():
        if aid not in labels:
            raise ValueError(f"answer {aid} missing from the sheet")
        d = rule_d_from_verdicts(labels[aid]["claims"])
        reader = labels[aid]["defensible_reader"]
        agreement["agree" if reader == d["defensible"] else "disagree"] += 1
        per_topic[k["topic"]].append({"answer_id": aid, "defensible": d["defensible"],
                                      "unsupported": d["unsupported"], "contradicted": d["contradicted"],
                                      "checkable": d["checkable"], "defensible_reader": reader})
    out = {}
    for topic_id, cands in list(per_topic.items()) + [("all", [c for v in per_topic.values() for c in v])]:
        ids = [c["answer_id"] for c in cands]
        acc_b = {a for a in ids if key[a]["arm_B_accepted"]}
        flagged = {a: [f["unit_id"] for f in key[a]["arm_B_flags"]] for a in ids}
        weight = {}
        for a in ids:
            t = key[a]["topic"]
            stratum = "accepted" if key[a]["arm_B_accepted"] else "rejected"
            weight[a] = strata[t]["population"][stratum] / strata[t]["sampled"][stratum]
        examples = {a: f"{key[a]['topic']}:{key[a]['example_id']}" for a in ids}
        arms = {}
        for arm, acc, fl in (("arm_A_graph_alone", set(ids), {}), ("arm_B_graph_plus_verification", acc_b, flagged)):
            arms[arm] = {"sample": verification_effect(cands, acc, fl),
                         "weighted_estimate": weighted_effect(cands, acc, fl, weight),
                         "weighted_ci95_over_examples": boot_weighted(cands, acc, fl, weight, examples)}
        b = arms["arm_B_graph_plus_verification"]["weighted_estimate"]
        a = arms["arm_A_graph_alone"]["weighted_estimate"]
        fr = b["false_rejection_rate"]
        out[topic_id] = {"n_answers": len(ids), "n_examples": len(set(examples.values())), **arms,
                         "decision": {"catches_more": (b["unsupported_caught_rate"] or 0) > (a["unsupported_caught_rate"] or 0),
                                      "false_rejection_rate_B": fr, "bound": FR_BOUND,
                                      "bound_status": FR_BOUND_STATUS,
                                      "within_bound": None if fr is None else fr <= FR_BOUND}}
    return {"per_topic": out, "reader_vs_recomputed_rule_D": dict(agreement),
            "answers": {c["answer_id"]: c for v in per_topic.values() for c in v}}


def cmd_score(args) -> None:
    out = OUT_DIR / f"verification_effect_scored_{args.name}.json" if not args.out else Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten")
    keyfile = json.loads(Path(args.key).read_text())
    result = score(read_labels(Path(args.sheet)), keyfile["answers"], keyfile["strata"])
    result = {"task": "ED-7", "date": dt.date.today().isoformat(), "rule": RULE, "sheet": str(args.sheet),
              "reader": args.name, "note": "weighted_estimate reweights the stratified sample to the "
              "population (stratum size / sampled); sample = unweighted rubric.verification_effect.", **result}
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    for t, r in result["per_topic"].items():
        print(t, json.dumps(r["decision"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", default=str(RESULT))
    b = sub.add_parser("build")
    b.add_argument("--sheet", default=str(SHEET))
    b.add_argument("--key", default=str(KEY))
    b.add_argument("--per-stratum", type=int, default=6, help="answers per arm-B stratum per topic")
    b.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--sheet", required=True)
    s.add_argument("--key", default=str(KEY))
    s.add_argument("--name", required=True, help="reader name, used in the output file name")
    s.add_argument("--out")
    args = p.parse_args()
    {"run": cmd_run, "build": cmd_build, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
