"""Structured evidence check (the TruthSplit-gap proposal, docs/truthsplit-gap-examples.md).

Instead of one flat label for "how did the persona handle the evidence", an
explanation is split into units and only the checkable ones are checked:

  stated_fact            descriptive claim the text asserts     -> consistent / contradicted / not_covered
  empirical_assumption   causal / predictive premise it needs   -> supported / challenged / no_evidence
  normative_assumption   value judgement                        -> not checked (legitimate disagreement)

Only units the reasoning *asserts* about the *world* are checked. Explanations
often restate the argument they were shown, reject it, or reason
hypothetically; checking those as if they were the persona's own claims
produced most false alarms in the first real-data run (v1). The decompose step
records commitment + about for every unit, and the filter here is plain code.

Two LLM steps (decompose, check) and one deterministic step (aggregate). The
aggregate is plain code on purpose, so the trial verdict can be audited from
the unit labels without trusting a third model call. Topic-independent: the
claim and the evidence list come from a topic pack (cpgraph.topic).
"""
from __future__ import annotations

from cpgraph.llm import chat_json
from cpgraph.llm.prompt_templates import (ASSUMPTION_VERDICTS, FACT_VERDICTS,
                                          PromptTemplates as T)


OTHER_SCALE = {"supported": "consistent", "challenged": "challenged", "no_evidence": "not_covered",
               "consistent": "supported", "contradicted": "challenged", "not_covered": "no_evidence"}


# --- step 1: decompose --------------------------------------------------------

def decompose(reasoning: str, claim: str, role: str = "judge") -> list[dict]:
    parsed = chat_json(T.decompose_system_prompt(), T.decompose_user_prompt(claim, reasoning),
                       T.decompose_schema(), role=role)
    return [{"unit_id": f"u{i}", "type": u["type"], "claim": u["claim"], "quote": u.get("quote", ""),
             "commitment": u["commitment"], "about": u["about"]}
            for i, u in enumerate(parsed["units"], start=1)]


def retype(reasoning: str, claim: str, unit_claims: list[str], role: str = "judge") -> list[str]:
    """Type already-segmented units with the current type guide. Used to measure a
    change to the type guide on annotated units without re-segmenting them (a new
    decompose run would produce different units than the annotators labelled)."""
    parsed = chat_json(T.retype_system_prompt(), T.retype_user_prompt(claim, reasoning, unit_claims),
                       T.retype_schema(), role=role)
    if len(parsed["types"]) != len(unit_claims):
        raise ValueError(f"retype returned {len(parsed['types'])} types for {len(unit_claims)} units")
    return parsed["types"]


def is_checkable(unit: dict) -> bool:
    return (unit["type"] != "normative_assumption"
            and unit.get("commitment", "asserted") == "asserted"
            and unit.get("about", "world") == "world")


# --- step 2: check each checkable unit against the evidence -------------------

def contested_support_to_neutral(unit: dict, regime: dict[str, str]) -> dict:
    """V-5: contested evidence alone cannot support a claim. A
    `supported` / `consistent` verdict whose cited items are all contested becomes the
    neutral verdict of its scale. Pure function on a checked unit, so it can be applied
    to stored checks without new LLM calls. Not yet the default in `check_unit`: it is
    adopted only after its effect is measured (scripts/eval_v5_contested_support.py)."""
    cited = unit.get("fact_ids") or []
    if unit.get("verdict") in ("supported", "consistent") and cited \
            and all(regime.get(c) == "contested" for c in cited):
        neutral = "not_covered" if unit["type"] == "stated_fact" else "no_evidence"
        return {**unit, "verdict": neutral, "v5_downgraded_from": unit["verdict"]}
    return unit


def check_unit(unit: dict, facts: list[dict], role: str = "judge") -> dict:
    allowed = FACT_VERDICTS if unit["type"] == "stated_fact" else ASSUMPTION_VERDICTS
    neutral = allowed[-1]
    parsed = chat_json(T.check_system_prompt(), T.check_user_prompt(T.evidence_list(facts), unit),
                       T.check_schema(), role=role)
    verdict = parsed["verdict"]
    if verdict not in allowed:
        # e.g. "supported" for a stated fact: same polarity on the right scale. A stated
        # fact called "challenged" stays challenged: escalating it to "contradicted"
        # would turn a weakened claim into a refuted one.
        verdict = OTHER_SCALE[verdict]
    regime = {f["fact_id"]: f["evidence_regime"] for f in facts}
    cited = [fid for fid in parsed.get("fact_ids", []) if fid in regime]
    # A verdict that isn't backed by a real evidence item doesn't count.
    grounded = verdict == neutral or bool(cited)
    if not grounded:
        verdict, cited = neutral, []
    # Contested research can dispute a stated fact but not refute it: record
    # that as "challenged" (aggregated like a challenged assumption).
    only_contested = bool(cited) and all(regime[c] == "contested" for c in cited)
    if verdict == "contradicted" and only_contested:
        verdict = "challenged"
    return {"verdict": verdict, "fact_ids": cited,
            "rationale": parsed.get("rationale", ""),
            "downgraded_uncited": not grounded}


# --- step 3: aggregate (deterministic) -----------------------------------------

def aggregate(units: list[dict]) -> str:
    """Trial-level verdict from unit labels, in order of severity:

    fact_contradicted     a stated fact is contradicted by settled evidence (Case 1)
    assumption_challenged an empirical assumption is challenged, or a stated
                          fact is disputed by contested evidence (Case 2)
    value_disagreement    no failures and the conclusion rests on values (Case 3)
    no_failure_found      no failures and no normative units either
    """
    verdicts = {u["type"]: set() for u in units}
    for u in units:
        verdicts[u["type"]].add(u.get("verdict"))
    # value_disagreement needs a normative unit the reasoning actually holds
    held_normative = any(u["type"] == "normative_assumption"
                         and u.get("commitment", "asserted") == "asserted" for u in units)
    if "contradicted" in verdicts.get("stated_fact", set()):
        return "fact_contradicted"
    if "challenged" in verdicts.get("empirical_assumption", set()) | verdicts.get("stated_fact", set()):
        return "assumption_challenged"
    if held_normative:
        return "value_disagreement"
    return "no_failure_found"


def check_explanation(reasoning: str, claim: str, facts: list[dict], role: str = "judge") -> dict:
    units = decompose(reasoning, claim, role)
    for u in units:
        if is_checkable(u):
            u.update(check_unit(u, facts, role))
        else:
            u["verdict"] = "not_checked"
    return {"units": units, "trial_verdict": aggregate(units)}
