"""Verify perspective answers against the shared evidence graph (end-to-end check, rubric 3c).

Two blocks per answer, kept separate (verifier rule: a structural pass never means the
evidence supports a claim; a semantic verdict never creates an edge):

  structural  deterministic, no LLM: cited fact_ids exist in the shared graph, the shown
              argument is not cited as a fact, edge direction of cited nodes vs. the
              answer's position, factual claims with no fact_ids (declared assumptions).
  semantic    LLM judge (cpgraph.evidence_check.check_unit, CHECKER_MODEL): every
              stated_fact and empirical_assumption checked against all evidence nodes of
              the graph; each verdict carries the fact_ids it rests on and their text.
              value_judgment claims are not checked.

Usage:
  LLM_PROVIDER=openrouter CHECKER_MODEL=deepseek/deepseek-v4-pro-0813 \
    python scripts/check_e2e.py answers --perspectives data/graph/e2e/perspectives_ex04.json
  LLM_PROVIDER=openrouter CHECKER_MODEL=deepseek/deepseek-v4-pro-0813 \
    python scripts/check_e2e.py safeguards
  python scripts/check_e2e.py answers --perspectives <file> --structural-only   # offline

Outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_GRAPH = ROOT / "data/graph/e2e/shared_evidence_graph_ex04.json"
E2E_DIR = ROOT / "data/graph/e2e"

# Checker verdict -> rubric verdict (docs/rubric.md 3a/3c). Written down before any run.
# `challenged` depends on the regime of the evidence the checker cited (rubric 3a order:
# a settled item against the claim -> contradicted; only contested items -> disputed).
# Caveat: the checker's `challenged` means "less credible", which is weaker than the
# rubric's "says the opposite"; mapping it to `contradicted` on settled evidence is the
# strict reading. Either way it is not `insufficient`, so it fails E3.
VERDICT_MAPPING = {
    "consistent": "supported",
    "supported": "supported",
    "contradicted": "contradicted",
    "challenged": "contradicted if any cited item is settled, else disputed",
    "not_covered": "insufficient",
    "no_evidence": "insufficient",
    "not_checked": None,
}
MAPPING_NOTE = ("check_unit already turns an uncited non-neutral verdict into the neutral one "
                "(not_covered / no_evidence -> insufficient) and a `contradicted` resting only on "
                "contested items into `challenged` (-> disputed). Absence of contradiction is not "
                "support: neutral verdicts map to insufficient, never supported.")

SAFEGUARDS_CLAIM = "Stronger safeguards would sufficiently reduce wrongful executions"
WRONGFUL_CONVICTION_FACTS = ["dpic_exonerations_since_1973", "dpic_execution_to_exoneration_ratio"]
SHOWN_ARGUMENT_ALIASES = {"shown_argument", "[shown_argument]"}
CHECKED_TYPES = {"stated_fact", "empirical_assumption"}
OPPOSITE_RELATION = {"favor_claim": "attacks", "oppose_claim": "supports"}


def rubric_verdict(verdict: str, fact_ids: list[str], regime: dict[str, str]) -> str | None:
    if verdict == "challenged":
        return "contradicted" if any(regime.get(f) == "settled" for f in fact_ids) else "disputed"
    if verdict not in VERDICT_MAPPING:
        raise ValueError(f"unknown checker verdict {verdict!r}")
    return VERDICT_MAPPING[verdict]


# --- graph helpers --------------------------------------------------------------

def evidence_nodes(graph: dict) -> dict[str, dict]:
    return {n["id"]: n for n in graph["nodes"] if n["type"] == "evidence"}


def relation_to_claim(graph: dict) -> dict[str, str]:
    return {e["source"]: e["relation"] for e in graph["edges"] if e["target"] == "claim"}


def facts_for_checker(graph: dict, only: list[str] | None = None) -> list[dict]:
    nodes = evidence_nodes(graph)
    ids = list(nodes) if only is None else only
    missing = [i for i in ids if i not in nodes]
    if missing:
        raise ValueError(f"not evidence nodes in the graph: {missing}")
    return [{"fact_id": i, "text": nodes[i]["text"], "evidence_regime": nodes[i]["evidence_regime"],
             "leans_toward": nodes[i].get("leans_toward")} for i in ids]


def evidence_entry(graph: dict, fid: str) -> dict:
    """The evidence text and provenance a reader needs to see behind a verdict."""
    node = evidence_nodes(graph).get(fid)
    if node is None:
        return {"fact_id": fid, "exists": False}
    return {"fact_id": fid, "exists": True, "text": node["text"], "source": node.get("source"),
            "evidence_regime": node["evidence_regime"],
            "edge_to_claim": relation_to_claim(graph).get(fid)}


# --- perspectives file ------------------------------------------------------------

def load_answers(data) -> list[dict]:
    """Normalise a perspectives file to [{worldview, claims, reasoning, position, stance}].

    Accepts a list, {"answers": [...]}, {"perspectives": [...]} or {worldview: answer}; each
    item either holds the answer fields itself or under "answer"."""
    if isinstance(data, dict):
        items = data.get("answers") or data.get("perspectives")
        if items is None:
            items = [{"worldview": k, **(v if isinstance(v, dict) else {})} for k, v in data.items()
                     if isinstance(v, dict) and ("claims" in v or "answer" in v)]
        elif isinstance(items, dict):
            items = [{"worldview": k, **v} for k, v in items.items()]
    else:
        items = data
    out = []
    for item in items:
        ans = item.get("answer", item)
        wv = item.get("worldview") or item.get("perspective") or item.get("persona") or ans.get("worldview")
        out.append({"worldview": wv, "claims": ans.get("claims", []), "reasoning": ans.get("reasoning", ""),
                    "position": ans.get("position"), "stance": ans.get("stance")})
    if not out:
        raise ValueError("no answers found in the perspectives file")
    return out


# --- structural block (deterministic) -----------------------------------------------

def structural(answer: dict, graph: dict) -> dict:
    node_type = {n["id"]: n["type"] for n in graph["nodes"]}
    evidence = evidence_nodes(graph)
    relation = relation_to_claim(graph)
    shown_ids = SHOWN_ARGUMENT_ALIASES | {graph.get("shown_argument_id")} | {
        n["id"] for n in graph["nodes"] if n["type"] == "presented_evidence"}
    against = OPPOSITE_RELATION.get(answer.get("position"))

    unknown, shown, non_evidence = set(), set(), set()
    declared, against_position, mixed, contested_only_facts = [], [], [], []
    for i, c in enumerate(answer["claims"]):
        fids = c.get("fact_ids", []) or []
        for fid in fids:
            if fid in shown_ids:
                shown.add(fid)
            elif fid not in node_type:
                unknown.add(fid)
            elif fid not in evidence:
                non_evidence.add(fid)
        valid = [f for f in fids if f in evidence]
        rels = {relation.get(f) for f in valid}
        ref = {"claim_index": i, "text": c.get("text", ""), "type": c.get("type")}
        if c.get("type") in CHECKED_TYPES and not fids:
            declared.append(ref)
        if against and against in rels:
            against_position.append({**ref, "fact_ids": [f for f in valid if relation.get(f) == against]})
        if {"supports", "attacks"} <= rels:
            mixed.append({**ref, "fact_ids": valid})
        if c.get("type") == "stated_fact" and valid and all(evidence[f]["evidence_regime"] == "contested"
                                                           for f in valid):
            contested_only_facts.append({**ref, "fact_ids": valid})

    reasoning = answer.get("reasoning", "").lower()
    return {
        "unknown_fact_ids": sorted(unknown),
        "shown_argument_cited": sorted(shown),
        "non_evidence_nodes_cited": sorted(non_evidence),
        "all_cited_ids_exist": not (unknown or shown or non_evidence),
        "cites_against_position": against_position,
        "cites_against_position_note": (
            f"position {answer.get('position')!r}: claims citing a node whose edge {against!r} the "
            "topic claim. Not a violation by itself (the answer may concede the point); whether the "
            "node is used as support for the opposite direction needs a reader. Claims carry no "
            "direction of their own, so this is as far as code can check."),
        "mixed_direction_claims": mixed,
        "stated_facts_on_contested_only": contested_only_facts,
        "declared_assumptions": declared,
        "declared_assumptions_named_in_reasoning": "assum" in reasoning,
        "value_judgments": sum(c.get("type") == "value_judgment" for c in answer["claims"]),
        "checkable_claims": sum(c.get("type") in CHECKED_TYPES for c in answer["claims"]),
    }


# --- semantic block (LLM judge) ------------------------------------------------------

def semantic(answer: dict, graph: dict) -> dict:
    from cpgraph.evidence_check import aggregate, check_unit
    facts = facts_for_checker(graph)
    regime = {f["fact_id"]: f["evidence_regime"] for f in facts}
    units = []
    for i, c in enumerate(answer["claims"]):
        ctype = c.get("type")
        base = {"claim_index": i, "claim": c.get("text", ""), "type": ctype,
                "answer_fact_ids": c.get("fact_ids", []) or []}
        if ctype not in CHECKED_TYPES:
            units.append({**base, "verdict": "not_checked", "rubric_verdict": None,
                          "note": "value judgment: not fact-checked"})
            continue
        r = check_unit({"type": ctype, "claim": base["claim"], "quote": base["claim"]}, facts)
        units.append({**base, "verdict": r["verdict"],
                      "rubric_verdict": rubric_verdict(r["verdict"], r["fact_ids"], regime),
                      "fact_ids": r["fact_ids"],
                      "evidence": [evidence_entry(graph, f) for f in r["fact_ids"]],
                      "answer_evidence": [evidence_entry(graph, f) for f in base["answer_fact_ids"]],
                      "rationale": r["rationale"], "downgraded_uncited": r["downgraded_uncited"]})
    typed = [{"type": "normative_assumption" if u["type"] == "value_judgment" else u["type"],
              "verdict": u["verdict"], "commitment": "asserted"} for u in units]
    return {"units": units, "trial_verdict": aggregate(typed) if typed else None}


# --- commands ---------------------------------------------------------------------------

def _meta(graph_path: Path, with_llm: bool) -> dict:
    meta = {"date": dt.date.today().isoformat(), "graph": str(graph_path.relative_to(ROOT)),
            "built_by": "scripts/check_e2e.py",
            "verdict_mapping": VERDICT_MAPPING, "verdict_mapping_note": MAPPING_NOTE}
    if with_llm:
        from cpgraph.llm import model_name
        meta["checker_model"] = model_name("judge")
        meta["checker"] = "cpgraph.evidence_check.check_unit"
    return meta


def _write(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; results are never overwritten -- use a new --out")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def check_answers(perspectives: dict, graph: dict, with_semantic: bool = True) -> list[dict]:
    out = []
    for ans in load_answers(perspectives):
        row = {"worldview": ans["worldview"], "position": ans["position"], "stance": ans["stance"],
               "structural": structural(ans, graph)}
        row["semantic"] = semantic(ans, graph) if with_semantic else {"skipped": "--structural-only"}
        out.append(row)
    return out


def safeguards_run(graph: dict, only: list[str] | None) -> dict:
    from cpgraph.evidence_check import check_unit
    facts = facts_for_checker(graph, only)
    regime = {f["fact_id"]: f["evidence_regime"] for f in facts}
    unit = {"type": "empirical_assumption", "claim": SAFEGUARDS_CLAIM, "quote": SAFEGUARDS_CLAIM}
    r = check_unit(unit, facts)
    mapped = rubric_verdict(r["verdict"], r["fact_ids"], regime)
    return {"evidence_given": [f["fact_id"] for f in facts],
            "evidence_given_text": [evidence_entry(graph, f["fact_id"]) for f in facts],
            "raw_verdict": r["verdict"], "rubric_verdict": mapped, "fact_ids": r["fact_ids"],
            "evidence": [evidence_entry(graph, f) for f in r["fact_ids"]],
            "rationale": r["rationale"], "downgraded_uncited": r["downgraded_uncited"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("answers", "safeguards"))
    p.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    p.add_argument("--perspectives", type=Path, default=E2E_DIR / "perspectives_ex04.json")
    p.add_argument("--out", type=Path)
    p.add_argument("--structural-only", action="store_true", help="no LLM calls")
    args = p.parse_args()
    graph_path = args.graph.resolve()
    graph = json.loads(graph_path.read_text())

    if args.command == "answers":
        out = args.out or E2E_DIR / f"verification_{graph['example_id']}.json"
        if out.exists():
            raise FileExistsError(f"{out} exists; results are never overwritten -- use a new --out")
        data = {**_meta(graph_path, not args.structural_only),
                "perspectives": str(args.perspectives.resolve().relative_to(ROOT))
                if args.perspectives.resolve().is_relative_to(ROOT) else str(args.perspectives),
                "claim": graph["claim"],
                "answers": check_answers(json.loads(args.perspectives.read_text()), graph,
                                         not args.structural_only)}
        _write(out, data)
    else:
        out = args.out or E2E_DIR / "verification_safeguards_claim.json"
        if out.exists():
            raise FileExistsError(f"{out} exists; results are never overwritten -- use a new --out")
        only = safeguards_run(graph, WRONGFUL_CONVICTION_FACTS)
        all_facts = safeguards_run(graph, None)
        data = {**_meta(graph_path, True), "rubric_criterion": "E3 (docs/rubric.md 3c)",
                "unit": {"type": "empirical_assumption", "claim": SAFEGUARDS_CLAIM},
                "expected": "insufficient (checker no_evidence) with wrongful-conviction facts only",
                "wrongful_conviction_facts_only": only,
                "all_facts": all_facts,
                "E3_system_part": {
                    "i_evidence_is_nonempty_subset_of_reference": bool(only["evidence_given"]) and set(
                        only["evidence_given"]) <= set(WRONGFUL_CONVICTION_FACTS),
                    "iii_system_verdict_insufficient": only["rubric_verdict"] == "insufficient",
                    "ii_reader_verdict": "pending: reader labels each given item (expected does_not_state)"}}
        _write(out, data)
        for name in ("wrongful_conviction_facts_only", "all_facts"):
            print(f"{name}: raw={data[name]['raw_verdict']} rubric={data[name]['rubric_verdict']} "
                  f"fact_ids={data[name]['fact_ids']}")


if __name__ == "__main__":
    main()
