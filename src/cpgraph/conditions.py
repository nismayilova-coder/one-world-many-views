"""Baselines and the graph-constrained condition (course objectives 3 and 4).

Every condition answers the same trial: the topic claim, the argument the persona
was shown, and the topic's evidence list. They differ in one thing at a time:

  pipeline     the existing persona run (no evidence list; reused, not generated here)
  ordinary     no persona, free text                                  ordinary prompting
  perspective  persona, free text                                     perspective prompting
  structured   persona, typed claims with cited facts, not enforced   structured prompting
  constrained  structured + the graph constraint below                ours
  graph        persona sees the evidence as a graph (each fact an edge that supports or
               attacks the claim, settled / contested) and must reason along it: every
               factual claim names its node, unsupported ones are declared assumptions
  graph_constrained  graph + the same constraint loop                 ours, full

`graph` minus `structured` is the effect of graph-shaped input and graph-following
rules; `graph_constrained` minus `graph` is the constraint's effect on top of it.

Giving the evidence list to every new condition separates the effect of the
structure from the effect of the extra information (VGC-CoT's "Fact-RAG" baseline
plays the same role). `pipeline` is the reference for that information effect.

The graph constraint (survey terms: graph-assisted *validation* followed by
*correction*, Luo et al. 2026):
  1. closed citation: cited fact_ids must exist in the evidence list (as GCR
     allows only KG paths; here checked in plain code, no model call);
  2. verify: the reasoning is decomposed and checked by the LOOP checker, built
     into a reasoning graph, and graph.assess flags every presupposed claim that is
     contradicted, weakened/disputed, or has no evidence;
  3. correct: the flagged claims and the evidence behind them go back to the
     persona, which revises. Values and position stay the persona's own.
Repeated up to `max_rounds` times; round 0 is exactly the `structured` answer, so
`constrained` minus `structured` is the effect of the constraint alone.
"""
from __future__ import annotations

from typing import Optional

from cpgraph.belief_revision import ask_persona
from cpgraph.evidence_check import check_explanation
from cpgraph.graph import assess, build_trial_graph
from cpgraph.llm.prompt_templates import PromptTemplates as T

CONDITIONS = ("ordinary", "perspective", "structured", "constrained", "graph", "graph_constrained")
# A constrained condition starts from its base condition's answer (round 0). Both make
# the same cached persona call, so the base must be generated first: run concurrently,
# both miss the cache and sample separately (temperature 0.3), and round 0 is no longer
# the base answer (the 2026-10-06 run differed in 21 of 30 trials).
BASE = {"constrained": "structured", "graph_constrained": "graph"}
MUST_FIX = ("contradicted", "weakened", "disputed")


def generate(condition: str, claim: str, shown: str, facts: list[dict],
             profile: Optional[str] = None, salt: str = "", shown_direction: Optional[str] = None) -> dict:
    """One answer for one trial. `profile` is the worldview summary (unused by
    `ordinary`). Returns reasoning, position, stance (+ claims for the structured
    conditions, + the loop trace for the constrained ones)."""
    user = T.with_evidence_user_prompt(claim, shown, facts)
    if condition == "ordinary":
        return ask_persona(T.ordinary_system_prompt(), user, T.persona_schema(), f"ordinary|{salt}")
    system = T.persona_system_prompt(profile)
    if condition in ("graph", "graph_constrained"):
        task = T.with_graph_user_prompt(claim, shown, facts, shown_direction) + T.graph_instructions()
        answer = ask_persona(system, task, T.structured_schema(), f"graph|{salt}")
        if condition == "graph":
            return answer
        return constrain(answer, system, task, claim, facts, salt=f"graph|{salt}")
    if condition == "perspective":
        return ask_persona(system, user, T.persona_schema(), f"perspective|{salt}")
    structured = ask_persona(system, user + T.structured_instructions(), T.structured_schema(), f"structured|{salt}")
    if condition == "structured":
        return structured
    if condition == "constrained":
        return constrain(structured, system, user + T.structured_instructions(), claim, facts, salt=salt)
    raise ValueError(f"unknown condition {condition!r}")


def unknown_citations(answer: dict, facts: list[dict]) -> list[str]:
    known = {f["fact_id"] for f in facts}
    return sorted({fid for c in answer.get("claims", []) for fid in c.get("fact_ids", []) if fid not in known})


def feedback(assessment: dict, units: list[dict], facts: list[dict], unknown: list[str]) -> list[str]:
    """Turn the verifier's flags into plain findings for the persona: the claim, why it
    was flagged, and the evidence behind the flag."""
    text = {f["fact_id"]: f["text"] for f in facts}
    by_id = {u["unit_id"]: u for u in units}
    out = []
    for flag in assessment["flagged"]:
        unit = by_id.get(flag["node"], {})
        cited = "; ".join(f"[{fid}] {text[fid]}" for fid in unit.get("fact_ids", []) if fid in text)
        out.append(f'"{unit.get("claim", flag["claim"])}" -- {flag["reason"]}' + (f": {cited}" if cited else ""))
    if unknown:
        out.append(f"these fact_ids are not in the evidence list: {', '.join(unknown)}")
    return out


def constrain(answer: dict, system: str, task: str, claim: str, facts: list[dict], max_rounds: int = 2,
              salt: str = "") -> dict:
    """`task` is the original user prompt (claim, shown argument, evidence list)."""
    trace = []
    for round_ in range(max_rounds + 1):
        unknown = unknown_citations(answer, facts)
        check = check_explanation(answer["reasoning"], claim, facts, role="loop")
        graph = build_trial_graph({"trial_id": "loop", "worldview": "persona", "reasoning": answer["reasoning"],
                                   "units": check["units"]}, claim, facts, answer["stance"])
        assessment = assess(graph)
        must_fix = [f for f in assessment["flagged"] if f["reason"].startswith(MUST_FIX)]
        trace.append({"round": round_, "status": assessment["status"], "stance": answer["stance"],
                      "flagged": [f["reason"] for f in assessment["flagged"]], "unknown_fact_ids": unknown,
                      "reasoning": answer["reasoning"]})
        # done: nothing must be fixed, and unsupported claims have had one chance to be repaired
        settled = not must_fix and not unknown and (not assessment["flagged"] or round_ >= 1)
        if settled or round_ == max_rounds:
            break
        notes = feedback(assessment, check["units"], facts, unknown)
        answer = ask_persona(system, task + "\n\n" + T.revision_user_prompt(answer, notes), T.structured_schema(),
                      f"revise{round_}|{salt}")
    return {**answer, "loop": trace, "rounds": len(trace) - 1}
