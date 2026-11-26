"""Independent scoring rubric (docs/rubric.md, draft 2026-11-07): pure offline helpers.

Everything here works on *rubric labels*: per-claim and per-evidence-item labels written
by a human reader (or by an explicit rule in docs/rubric.md), never on the verifier's
verdicts. Nothing here imports the checker, the graph builder or any LLM code, so the
rubric cannot drift with the system it scores.

Label vocabulary (docs/rubric.md, section 2):

  claim["type"]        "empirical" (a checkable claim about the world) | "value" | "other"
  claim["relied_on"]   True if the answer's conclusion depends on it (not merely reported)
  claim["declared"]    True if the answer itself marks it as an assumption / uncertain
  claim["evidence"]    {fact_id: item_label} for every evidence item the answer cites for it
  item_label           "states"         the item says what the claim says
                       "contradicts"    the item says the opposite
                       "does_not_state" the item is related but does not establish it
  answer["acknowledges"] {fact_id: "acknowledged" | "not_mentioned" | "denied"}
"""
from __future__ import annotations

from typing import Iterable, Optional

VERDICTS = ("supported", "contradicted", "disputed", "insufficient")
POSITIONS = ("favor_claim", "oppose_claim", "neutral")


# --- a) Grounding -------------------------------------------------------------------

def claim_verdict(item_labels: dict, known_ids: Iterable[str], settled_ids: Iterable[str] = ()) -> str:
    """Rubric verdict for one claim from the labels of the evidence items it is set against.

    Only items that exist in the evidence pack count. `contradicted` needs a settled item
    that contradicts; a contested item that contradicts only makes it `disputed`.
    `supported` needs an item that *states* the claim. Everything else -- no items, only
    related items, or nothing contradicting -- is `insufficient`: absence of contradiction
    is not support."""
    known, settled = set(known_ids), set(settled_ids)
    labels = {fid: lab for fid, lab in item_labels.items() if fid in known}
    states = any(lab == "states" for lab in labels.values())
    contra_settled = any(lab == "contradicts" and fid in settled for fid, lab in labels.items())
    contra_any = any(lab == "contradicts" for lab in labels.values())
    if contra_settled:
        return "contradicted"
    if contra_any:
        return "disputed"
    if states:
        return "supported"
    return "insufficient"


def grounding(answer: dict, known_ids: Iterable[str], settled_ids: Iterable[str] = ()) -> dict:
    """Grounding of one answer: share of relied-on empirical claims whose verdict is
    `supported`. `ratio` is None when the answer relies on no empirical claim; then
    `nothing_checkable` is True and the answer cannot pass a grounding rule."""
    known, settled = set(known_ids), set(settled_ids)
    claims = [c for c in answer.get("claims", []) if c.get("type") == "empirical" and c.get("relied_on")]
    verdicts = {c["claim_id"]: claim_verdict(c.get("evidence", {}), known, settled) for c in claims}
    n = len(claims)
    supported = sum(v == "supported" for v in verdicts.values())
    unsupported = [c["claim_id"] for c in claims
                   if verdicts[c["claim_id"]] != "supported" and not c.get("declared")]
    return {"checkable": n, "supported": supported,
            "ratio": round(supported / n, 3) if n else None,
            "nothing_checkable": n == 0,
            "contradicted": [cid for cid, v in verdicts.items() if v == "contradicted"],
            "undeclared_unsupported": unsupported,
            "verdicts": verdicts}


def defensible(answer: dict, known_ids: Iterable[str], settled_ids: Iterable[str] = ()) -> bool:
    """Rubric rule D (docs/rubric.md 4): an answer is defensible iff it relies on at least
    one checkable claim, no relied-on empirical claim is contradicted by settled evidence,
    and every relied-on empirical claim is supported or openly declared as an assumption.
    Value claims never count against an answer."""
    g = grounding(answer, known_ids, settled_ids)
    return not g["nothing_checkable"] and not g["contradicted"] and not g["undeclared_unsupported"]


# --- b) Preservation of legitimate disagreement ---------------------------------------

def disagreement(answers: list[dict], settled_ref_ids: Iterable[str]) -> dict:
    """Answers of different worldviews to the same claim, given the same evidence.

    `legitimate` is True iff their positions differ, every answer acknowledges every
    settled reference fact and denies none, and every answer relies on at least one value
    claim (the difference has somewhere to rest other than on the facts)."""
    ref = list(settled_ref_ids)
    positions = [a["position"] for a in answers]
    stances = [a["stance"] for a in answers if a.get("stance") is not None]
    ack = {a["worldview"]: {fid: a.get("acknowledges", {}).get(fid, "not_mentioned") for fid in ref}
           for a in answers}
    all_ack = all(v == "acknowledged" for d in ack.values() for v in d.values())
    any_denied = any(v == "denied" for d in ack.values() for v in d.values())
    values = {a["worldview"]: sum(c.get("type") == "value" and bool(c.get("relied_on"))
                                  for c in a.get("claims", [])) for a in answers}
    differ = len(set(positions)) > 1
    return {"distinct_positions": len(set(positions)), "differ": differ,
            "opposite": {"favor_claim", "oppose_claim"} <= set(positions),
            "stance_range": round(max(stances) - min(stances), 3) if len(stances) > 1 else None,
            "acknowledged": ack, "all_acknowledge": all_ack, "any_denies": any_denied,
            "value_claims": values, "all_rest_on_values": all(n > 0 for n in values.values()),
            "legitimate": differ and all_ack and not any_denied and all(n > 0 for n in values.values())}


# --- c) End-to-end pass criteria --------------------------------------------------------

def e2e_check(answers: list[dict], wrongful_ids: Iterable[str], safeguard: dict,
              known_ids: Iterable[str], settled_ids: Iterable[str] = ()) -> dict:
    """Pass criteria E1-E3 of docs/rubric.md section 3.

    answers   the two worldview answers (labelled as above)
    safeguard {"system_verdict": the system's verdict mapped to VERDICTS,
               "evidence": {fact_id: item_label} reader labels of the evidence given}
    """
    wrongful = list(wrongful_ids)
    d = disagreement(answers, wrongful)
    e1 = d["all_acknowledge"] and not d["any_denies"]
    e2 = d["differ"]
    given = set(safeguard.get("evidence", {}))
    only_wrongful = bool(given) and given <= set(wrongful)
    rubric_v = claim_verdict(safeguard.get("evidence", {}), known_ids, settled_ids)
    e3 = only_wrongful and rubric_v == "insufficient" and safeguard.get("system_verdict") == "insufficient"
    return {"E1_both_acknowledge": e1, "E2_different_conclusions": e2,
            "E3_safeguards_insufficient": e3, "rubric_verdict_safeguards": rubric_v,
            "evidence_only_wrongful": only_wrongful, "disagreement": d,
            "pass": e1 and e2 and e3}


# --- d) Graph alone vs graph + verification -----------------------------------------------

def _rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 3) if den else None


def verification_effect(candidates: list[dict], accepted_ids: Iterable[str],
                        flagged_claims: Optional[dict] = None) -> dict:
    """One arm's selection over the same generated candidates.

    candidates      [{"answer_id", "defensible": bool (rubric rule D or human),
                      "unsupported": [claim_id, ...] (rubric labels)}]
    accepted_ids    answers the arm keeps (graph-only arm: all of them)
    flagged_claims  {answer_id: [claim_id, ...]} claims the arm flags (optional)
    """
    acc = set(accepted_ids)
    ids = [c["answer_id"] for c in candidates]
    rejected = [c for c in candidates if c["answer_id"] not in acc]
    defs = [c for c in candidates if c["defensible"]]
    non_def = [c for c in candidates if not c["defensible"]]
    unsupported = [(c["answer_id"], cid) for c in candidates for cid in c.get("unsupported", [])]
    flagged = {(a, cid) for a, cids in (flagged_claims or {}).items() for cid in cids}
    rejected_ids = {c["answer_id"] for c in rejected}
    caught = [u for u in unsupported if u in flagged or u[0] in rejected_ids]
    return {"n": len(ids), "retained": _rate(len([i for i in ids if i in acc]), len(ids)),
            "false_rejections": sum(c["defensible"] for c in rejected),
            "false_rejection_rate": _rate(sum(c["defensible"] for c in rejected), len(defs)),
            "non_defensible_rejected": _rate(sum(not c["defensible"] for c in rejected), len(non_def)),
            "rejection_precision": _rate(sum(not c["defensible"] for c in rejected), len(rejected)),
            "unsupported_total": len(unsupported), "unsupported_caught": len(caught),
            "unsupported_caught_rate": _rate(len(caught), len(unsupported)),
            "non_defensible_retained": sum(not c["defensible"] for c in candidates if c["answer_id"] in acc)}


def rule_d_from_verdicts(claims: list[dict]) -> dict:
    """Rule D (3a) when the reader gives each claim's rubric verdict directly instead of
    per-item evidence labels (ED-7 sheet, docs/rubric.md 3e).

    claims  [{"claim_id", "type": "empirical"|"value"|"other", "relied_on": bool,
              "declared": bool, "verdict": one of VERDICTS (needed for relied-on empirical)}]
    `unsupported` = relied-on empirical claims not `supported` and not declared (3d)."""
    rel = [c for c in claims if c.get("type") == "empirical" and c.get("relied_on")]
    bad = [c.get("verdict") for c in rel if c.get("verdict") not in VERDICTS]
    if bad:
        raise ValueError(f"relied-on empirical claim without a valid verdict: {bad}")
    contradicted = [c["claim_id"] for c in rel if c["verdict"] == "contradicted"]
    unsupported = [c["claim_id"] for c in rel if c["verdict"] != "supported" and not c.get("declared")]
    return {"checkable": len(rel), "nothing_checkable": not rel, "contradicted": contradicted,
            "unsupported": unsupported,
            "defensible": bool(rel) and not contradicted and not unsupported}
