"""Blind human-validation sheets for the structured evidence check.

One sheet per annotator, identical content: one row per unit the checker
extracted, with the explanation and the argument the persona was shown. Each
annotator labels type, commitment, about and, for checkable claims, the
evidence verdict with up to two facts from the Evidence tab (dropdowns only).
The checker's own labels go to a separate reference file so the annotation
stays blind; compare afterwards with scripts/compare_check_annotation.py.

Verdicts use one scale for both claim types (fits / goes_against /
no_relevant_evidence); the comparison maps them onto the checker's scales.
Round 1 (check_annotation_BLIND.xlsx) used the two scales directly and had no
shown-argument column.

Usage: python scripts/build_check_annotation.py --round 2 --trials ex05 ex06 --annotator A --annotator B
Writes <graph dir>/annotation_round<N>/check_annotation_<annotator>.xlsx and
annotation_round<N>/reference_DO_NOT_OPEN.json.
"""
import argparse
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_topic  # noqa: E402

TYPES = ["stated_fact", "empirical_assumption", "normative_assumption", "not_a_claim"]
COMMITMENTS = ["asserted", "reported", "rejected", "hypothetical"]
ABOUT = ["world", "presented_argument"]
VERDICTS = ["fits", "goes_against", "no_relevant_evidence"]
COLUMNS = [  # header, width, editable
    ("unit_key", 14, False), ("trial", 12, False), ("shown_argument", 40, False), ("reasoning", 60, False),
    ("unit_claim", 40, False), ("unit_quote", 34, False),
    ("type", 21, True), ("commitment", 13, True), ("about", 19, True),
    ("evidence_verdict", 20, True), ("fact_1", 30, True), ("fact_2", 30, True), ("notes", 30, True),
]
HEADERS = [c[0] for c in COLUMNS]
MERGED = {"trial", "shown_argument", "reasoning"}  # one cell per trial

FONT = "Arial"
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=11)
HEADER_FILL = PatternFill("solid", fgColor="4472C4")
BODY = Font(name=FONT, size=10)
EDIT_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
THICK = Side(style="medium", color="404040")
WRAP = Alignment(wrap_text=True, vertical="top", horizontal="left")

GUIDE = [
    ("Work alone", "Don't discuss rows with the other annotator until you have both finished. "
                   "Use ONLY the Evidence tab, not what you know yourself."),
    ("Per row", "Each row is one claim (unit_claim) taken from the reasoning on its left. "
                "Fill the yellow cells from the dropdowns. Do not drag cells down."),
    ("1. type", "stated_fact: how the world is or was (rates, costs, what happened).\n"
                "empirical_assumption: a causal or predictive link evidence could confirm or refute "
                "('X would reduce Y', 'X deters').\n"
                "normative_assumption: a value judgement (deserve, should, outweighs, is wrong).\n"
                "not_a_claim: the row is not something the reasoning says or needs."),
    ("2. commitment", "asserted: the reasoning holds it as true.\n"
                      "reported: it only repeats what the shown argument says.\n"
                      "rejected: it argues against it.\n"
                      "hypothetical: only supposed ('even if...', 'if it were shown...')."),
    ("3. about", "world: about the policy, people, society, outcomes.\n"
                 "presented_argument: about the shown argument itself ('the argument ignores...', "
                 "'this evidence shows...'). Compare with the shown_argument column."),
    ("4. evidence", "ONLY for stated_fact / empirical_assumption that are asserted AND about the world. "
                    "Leave evidence_verdict empty for every other row.\n"
                    "fits: a listed fact agrees with the claim or makes it more credible.\n"
                    "goes_against: a listed fact shows it is false or less credible, or shows the matter "
                    "is disputed while the claim states it as certain.\n"
                    "no_relevant_evidence: no listed fact speaks to THIS claim."),
    ("Facts", "For fits / goes_against, pick the deciding fact in fact_1 (and fact_2 if a second one also "
              "decides it). For no_relevant_evidence leave the facts empty."),
    ("Speak to the claim", "A fact must address the claim itself, not a nearby topic. 'Most people at the "
                           "beach swim' says nothing about why you went to buy ice cream. Here: 'at least "
                           "203 exonerations' shows errors happen; it does not show that stricter safeguards "
                           "would prevent them -> no_relevant_evidence for that claim."),
    ("Contested facts", "Facts marked contested (research disagrees) can make a claim stated with certainty "
                        "goes_against, but can never make a claim fits."),
    ("Strength", "Judge the claim at the strength it is stated: a hedged claim ('may', 'some', 'could') is "
                 "not refuted by evidence that the effect is small or rare."),
    ("Finish", "Save the file (Cmd+S) under its name and send it back. Don't open "
               "reference_DO_NOT_OPEN.json."),
]


def header_row(ws, headers):
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font, cell.fill, cell.border = HEADER_FONT, HEADER_FILL, Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def build_sheet(trials: list[dict], facts: list[dict], path: Path) -> int:
    wb = Workbook()
    ws = wb.active
    ws.title = "Annotate"
    header_row(ws, HEADERS)
    r = 2
    for t in trials:
        first = r
        for i, u in enumerate(t["units"]):
            values = {"unit_key": f"{t['trial_id']}#{u['unit_id']}", "trial": t["trial_id"].rsplit("_", 1)[0],
                      "shown_argument": t["evidence_text"], "reasoning": t["reasoning"],
                      "unit_claim": u["claim"], "unit_quote": u["quote"]}
            for c, (h, _, editable) in enumerate(COLUMNS, start=1):
                cell = ws.cell(row=r, column=c, value=values.get(h) if (i == 0 or h not in MERGED) else None)
                cell.font, cell.alignment = BODY, WRAP
                cell.border = Border(left=THIN, right=THIN, bottom=THIN, top=THICK if i == 0 else THIN)
                if editable:
                    cell.fill = EDIT_FILL
            ws.row_dimensions[r].height = 75
            r += 1
        for h in MERGED:
            col = get_column_letter(HEADERS.index(h) + 1)
            ws.merge_cells(f"{col}{first}:{col}{r - 1}")
    for i, (_, width, _) in enumerate(COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = "E2"

    ev = wb.create_sheet("Evidence")
    header_row(ev, ["fact_id", "regime", "text", "source"])
    for i, f in enumerate(facts, start=2):
        for c, v in enumerate([f["fact_id"], f["evidence_regime"], f["text"], f["source"]], start=1):
            cell = ev.cell(row=i, column=c, value=v)
            cell.font, cell.alignment = BODY, WRAP
        ev.row_dimensions[i].height = 75
    for letter, w in zip("ABCD", (34, 11, 90, 40)):
        ev.column_dimensions[letter].width = w

    lists = {"type": f'"{",".join(TYPES)}"', "commitment": f'"{",".join(COMMITMENTS)}"',
             "about": f'"{",".join(ABOUT)}"', "evidence_verdict": f'"{",".join(VERDICTS)}"',
             "fact_1": f"Evidence!$A$2:$A${len(facts) + 1}", "fact_2": f"Evidence!$A$2:$A${len(facts) + 1}"}
    for col, formula in lists.items():
        dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True,
                            errorTitle="Pick from the list", error="Please choose a value from the dropdown.")
        ws.add_data_validation(dv)
        letter = get_column_letter(HEADERS.index(col) + 1)
        dv.add(f"{letter}2:{letter}{r - 1}")

    guide = wb.create_sheet("How to", 0)
    header_row(guide, ["Step", "What to do"])
    for i, (a, b) in enumerate(GUIDE, start=2):
        guide.cell(row=i, column=1, value=a).font = Font(name=FONT, bold=True, size=11)
        cell = guide.cell(row=i, column=2, value=b)
        cell.font, cell.alignment = Font(name=FONT, size=11), WRAP
        guide.row_dimensions[i].height = 18 * (b.count("\n") + 1 + len(b) // 110) + 8
    guide.column_dimensions["A"].width = 20
    guide.column_dimensions["B"].width = 110
    wb.active = 0
    wb.save(path)
    return r - 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--check", help="default: the topic's current evidence check")
    parser.add_argument("--round", required=True, help="round name, e.g. 2")
    parser.add_argument("--trials", nargs="+", required=True, help="example ids, e.g. ex05 ex06")
    parser.add_argument("--annotator", action="append", required=True, help="one sheet per annotator (repeatable)")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    args.check = args.check or topic.checks
    trials = [t for t in json.loads((topic.graph_dir / args.check).read_text())["trials"]
              if t["example_id"] in args.trials]
    facts = load_evidence(topic)

    out_dir = topic.graph_dir / f"annotation_round{args.round}"
    out_dir.mkdir(exist_ok=True)
    for name in args.annotator:
        path = out_dir / f"check_annotation_{name}.xlsx"
        if path.exists():
            sys.exit(f"{path} already exists; not overwriting someone's answers")
        n = build_sheet(trials, facts, path)
        print(f"wrote {path} ({len(trials)} trials, {n} units)")
    reference = {f"{t['trial_id']}#{u['unit_id']}": {k: u.get(k) for k in
                                                     ("type", "commitment", "about", "verdict", "fact_ids")}
                 for t in trials for u in t["units"]}
    ref = out_dir / "reference_DO_NOT_OPEN.json"
    ref.write_text(json.dumps({"check": args.check, "units": reference}, indent=2))
    print(f"wrote {ref}")


if __name__ == "__main__":
    main()
