"""Reasoning graph: one persona explanation as typed nodes and labelled edges.

Course objective 1 asks for a formal graph of facts, evidence, values and
perspectives. This module is that representation. Graph instances are not
annotated by hand: they are generated from what the pipeline already produces
(topic-pack evidence, persona outputs, the evidence check's typed units and the
fact_ids each verdict cites).

Nodes
  claim                  the topic claim the persona answers
  perspective            the worldview persona (carries its fixed leaning)
  evidence               a sourced fact from the topic pack (settled | contested)
  stated_fact            a claim about the world the persona states
  empirical_assumption   an unstated causal/predictive/descriptive link
  value_judgment         a normative assumption (never fact-checked)
  conclusion             the persona's position, with its numeric stance (and its change)
  presented_evidence     the argument the persona was shown in this condition

Edges (source -> target)
  supports     evidence -> stated_fact | empirical_assumption   (verdict supported/consistent)
               value_judgment -> conclusion
               conclusion -> claim                              (stance in favour of the claim)
  attacks      evidence -> stated_fact | empirical_assumption   (settled evidence weakens it)
               conclusion -> claim                              (stance against the claim)
  contradicts  evidence -> stated_fact                          (settled evidence refutes it)
  qualifies    evidence -> stated_fact | empirical_assumption   (contested evidence disputes it)
  presupposes  conclusion -> stated_fact | empirical_assumption (the conclusion relies on it)
  prioritizes  perspective -> value_judgment
  supports / attacks  presented_evidence -> claim          (the direction the shown argument points)
  attacks      unit -> presented_evidence                  (the persona rejects what it was shown)
  qualifies    unit -> presented_evidence                  (the persona comments on / limits it)

Units about the presented argument are not world claims, so they are not
fact-checked; they are linked to the presented_evidence node instead. That makes
visible what the persona did with the evidence it was given -- ignore it, respond
to it, or update -- next to how well its own claims are grounded.

"No evidence" and "not covered" verdicts create no edge, so a claim with no
relevant evidence is visibly different from a supported one.

`assess` is the structural verifier. It reads the subgraph a conclusion rests on
and returns a graph-level status, the grounded reasoning paths (evidence -> claim ->
conclusion -> topic claim; GCR's "faithful reasoning path", Luo et al. 2025) with
the share of presupposed claims that have one, and how the persona engaged with
the evidence it was shown. It is a new view on top of the evidence
check's own `trial_verdict` (which is kept unchanged) and is not yet validated
against human judgement.
"""
from __future__ import annotations

from typing import Optional

from cpgraph.evidence_check import is_checkable
from cpgraph.stance_audit import position_from_stance

NODE_TYPES = ("claim", "perspective", "evidence", "presented_evidence", "stated_fact",
              "empirical_assumption", "value_judgment", "conclusion")
UNIT_TYPES = ("stated_fact", "empirical_assumption", "value_judgment")
MOVE_THRESHOLD = 0.1  # |stance change| that counts as an update

EDGE_RULES: dict[str, set[tuple[str, str]]] = {
    "supports": {("evidence", "stated_fact"), ("evidence", "empirical_assumption"),
                 ("value_judgment", "conclusion"), ("conclusion", "claim"),
                 ("presented_evidence", "claim")},
    "attacks": {("evidence", "stated_fact"), ("evidence", "empirical_assumption"),
                ("conclusion", "claim"), ("presented_evidence", "claim")}
               | {(u, "presented_evidence") for u in UNIT_TYPES},
    "contradicts": {("evidence", "stated_fact")},
    "qualifies": {("evidence", "stated_fact"), ("evidence", "empirical_assumption")}
                 | {(u, "presented_evidence") for u in UNIT_TYPES},
    "presupposes": {("conclusion", "stated_fact"), ("conclusion", "empirical_assumption")},
    "prioritizes": {("perspective", "value_judgment")},
}

UNIT_NODE_TYPE = {"stated_fact": "stated_fact", "empirical_assumption": "empirical_assumption",
                  "normative_assumption": "value_judgment"}


def validate(graph: dict) -> None:
    """Raise ValueError unless every node type, edge endpoint and edge relation
    obeys the schema above."""
    ids: dict[str, str] = {}
    for node in graph["nodes"]:
        if node["type"] not in NODE_TYPES:
            raise ValueError(f"unknown node type {node['type']!r} on {node['id']!r}")
        if node["id"] in ids:
            raise ValueError(f"duplicate node id {node['id']!r}")
        ids[node["id"]] = node["type"]
    for edge in graph["edges"]:
        for end in ("source", "target"):
            if edge[end] not in ids:
                raise ValueError(f"edge {edge} points at missing node {edge[end]!r}")
        pair = (ids[edge["source"]], ids[edge["target"]])
        if pair not in EDGE_RULES.get(edge["relation"], set()):
            raise ValueError(f"{edge['relation']!r} is not allowed from {pair[0]} to {pair[1]}")


def _short(text: str, limit: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _evidence_relation(unit: dict, cited: list[dict]) -> Optional[str]:
    """Edge relation implied by a unit's verdict and the regime of the evidence it cites."""
    verdict = unit.get("verdict")
    if verdict in ("supported", "consistent"):
        return "supports"
    if verdict == "contradicted":
        return "contradicts"
    if verdict == "challenged":
        only_contested = all(f["evidence_regime"] == "contested" for f in cited)
        return "qualifies" if only_contested else "attacks"
    return None  # no_evidence / not_covered / not_checked


def build_trial_graph(trial: dict, claim: str, facts: list[dict], stance: float,
                      leaning: Optional[float] = None, evidence_direction: Optional[str] = None) -> dict:
    """Turn one checked trial (output of evidence_check.check_explanation plus its
    worldview/condition) into a validated graph. When the trial carries the
    evidence_text it was shown, `evidence_direction` (favor_claim / against_claim)
    says which way that evidence points."""
    facts_by_id = {f["fact_id"]: f for f in facts}
    nodes: list[dict] = [
        {"id": "claim", "type": "claim", "label": _short(claim), "text": claim},
        {"id": "perspective", "type": "perspective", "label": trial["worldview"],
         "leaning": leaning},
    ]
    edges: list[dict] = []
    position = position_from_stance(stance)
    delta = trial.get("delta_stance")
    change = f", from {stance - delta:+.2f}" if delta is not None else ""
    nodes.append({"id": "conclusion", "type": "conclusion", "stance": stance, "delta_stance": delta,
                  "position": position, "label": f"{position.replace('_', ' ')} (stance {stance:+.2f}{change})",
                  "text": trial["reasoning"]})
    presented = bool(trial.get("evidence_text"))
    if presented:
        nodes.append({"id": "presented", "type": "presented_evidence", "label": _short(trial["evidence_text"]),
                      "text": trial["evidence_text"], "direction": evidence_direction,
                      "condition": trial.get("condition")})
        if evidence_direction in ("favor_claim", "against_claim"):
            edges.append({"source": "presented", "target": "claim",
                          "relation": "supports" if evidence_direction == "favor_claim" else "attacks"})
    if position == "favor_claim":
        edges.append({"source": "conclusion", "target": "claim", "relation": "supports"})
    elif position == "oppose_claim":
        edges.append({"source": "conclusion", "target": "claim", "relation": "attacks"})

    evidence_ids: set[str] = set()
    for unit in trial["units"]:
        node_type = UNIT_NODE_TYPE[unit["type"]]
        normative = node_type == "value_judgment"
        held = (unit.get("commitment", "asserted") == "asserted") if normative else is_checkable(unit)
        nodes.append({"id": unit["unit_id"], "type": node_type, "label": _short(unit["claim"]),
                      "text": unit["claim"], "quote": unit.get("quote", ""),
                      "commitment": unit.get("commitment"), "about": unit.get("about"),
                      "held": held, "verdict": unit.get("verdict"),
                      "rationale": unit.get("rationale", "")})
        if presented and unit.get("about") == "presented_argument":
            commitment = unit.get("commitment", "asserted")
            if commitment in ("rejected", "asserted"):
                edges.append({"source": unit["unit_id"], "target": "presented",
                              "relation": "attacks" if commitment == "rejected" else "qualifies"})
        if not held:
            continue
        if normative:
            edges.append({"source": unit["unit_id"], "target": "conclusion", "relation": "supports"})
            edges.append({"source": "perspective", "target": unit["unit_id"], "relation": "prioritizes"})
            continue
        edges.append({"source": "conclusion", "target": unit["unit_id"], "relation": "presupposes"})
        cited = [facts_by_id[fid] for fid in unit.get("fact_ids", []) if fid in facts_by_id]
        relation = _evidence_relation(unit, cited)
        for fact in cited:
            if relation is None:
                continue
            if fact["fact_id"] not in evidence_ids:
                evidence_ids.add(fact["fact_id"])
                nodes.append({"id": fact["fact_id"], "type": "evidence", "label": _short(fact["text"], 110),
                              "text": fact["text"], "regime": fact["evidence_regime"],
                              "source": fact.get("source", ""), "source_url": fact.get("source_url", "")})
            edges.append({"source": fact["fact_id"], "target": unit["unit_id"], "relation": relation})

    graph = {"trial_id": trial["trial_id"], "claim": claim, "worldview": trial["worldview"],
             "condition": trial.get("condition"), "trial_verdict": trial.get("trial_verdict"),
             "nodes": nodes, "edges": edges}
    validate(graph)
    return graph


def presupposed(graph: dict) -> set[str]:
    """Claims the conclusion relies on."""
    return {e["target"] for e in graph["edges"] if e["relation"] == "presupposes"}


def evidence_edges(graph: dict) -> dict[tuple[str, str], str]:
    """(fact_id, unit_id) -> relation, for every edge leaving an evidence node."""
    types = {n["id"]: n["type"] for n in graph["nodes"]}
    return {(e["source"], e["target"]): e["relation"] for e in graph["edges"]
            if types[e["source"]] == "evidence"}


def linked_claims(graph: dict) -> tuple[set[str], set[str]]:
    """(presupposed claims, the ones among them linked to any evidence item, whatever
    the relation). Traceability in condition_eval, unsupported ratio in graph_compare."""
    claims = presupposed(graph)
    return claims, claims & {t for _, t in evidence_edges(graph)}


def supporting_subgraph(graph: dict, conclusion_id: str = "conclusion") -> dict:
    """Everything the conclusion rests on: the claims it presupposes, the values that
    support it, and the evidence linked to those claims."""
    by_id = {n["id"]: n for n in graph["nodes"]}
    keep = {conclusion_id}
    for e in graph["edges"]:
        if e["source"] == conclusion_id and e["relation"] == "presupposes":
            keep.add(e["target"])
        if e["target"] == conclusion_id and e["relation"] == "supports":
            keep.add(e["source"])
    for e in graph["edges"]:
        if e["target"] in keep and by_id[e["source"]]["type"] == "evidence":
            keep.add(e["source"])
    return {"nodes": [n for n in graph["nodes"] if n["id"] in keep],
            "edges": [e for e in graph["edges"] if e["source"] in keep and e["target"] in keep]}


def assess(graph: dict) -> dict:
    """Structural verifier: judge the conclusion from its supporting subgraph.

      rejected             a presupposed stated fact is contradicted by settled evidence
      qualified            a presupposed claim is attacked, or disputed by contested evidence
      ungrounded           nothing is refuted, but some presupposed claim has no supporting
                           evidence (absence of contradiction is not support)
      grounded             every presupposed claim has supporting evidence
      no_checkable_claims  the conclusion presupposes no checkable claim

    `rests_on_values` is reported separately: values stay open to legitimate
    disagreement and never lower the status."""
    sub = supporting_subgraph(graph)
    by_id = {n["id"]: n for n in sub["nodes"]}
    presupposed = [e["target"] for e in sub["edges"] if e["relation"] == "presupposes"]
    incoming: dict[str, set[str]] = {pid: set() for pid in presupposed}
    for e in sub["edges"]:
        if e["target"] in incoming and by_id[e["source"]]["type"] == "evidence":
            incoming[e["target"]].add(e["relation"])

    flagged = []
    for pid in presupposed:
        relations = incoming[pid]
        if "contradicts" in relations:
            reason = "contradicted by settled evidence"
        elif relations & {"attacks", "qualifies"}:
            reason = "weakened by evidence" if "attacks" in relations else "disputed by contested evidence"
        elif "supports" in relations:
            continue
        else:
            reason = "no relevant evidence (not the same as supported)"
        flagged.append({"node": pid, "claim": by_id[pid]["label"], "reason": reason})

    reasons = [f["reason"] for f in flagged]
    if any(r.startswith("contradicted") for r in reasons):
        status = "rejected"
    elif any(r.startswith(("weakened", "disputed")) for r in reasons):
        status = "qualified"
    elif flagged:
        status = "ungrounded"
    elif presupposed:
        status = "grounded"
    else:
        status = "no_checkable_claims"
    rests_on_values = any(n["type"] == "value_judgment" for n in sub["nodes"])
    flagged_ids = {f["node"] for f in flagged}
    grounded = [pid for pid in presupposed if pid not in flagged_ids]
    paths = [[e["source"], e["target"], "conclusion", "claim"] for e in sub["edges"]
             if e["target"] in grounded and e["relation"] == "supports" and by_id[e["source"]]["type"] == "evidence"]
    return {"status": status, "rests_on_values": rests_on_values, "flagged": flagged,
            "presupposed": len(presupposed), "grounded_claims": grounded,
            "grounded_ratio": round(len(grounded) / len(presupposed), 3) if presupposed else None,
            "grounded_paths": paths, "engagement": engagement(graph),
            "supporting_nodes": [n["id"] for n in sub["nodes"]]}


def engagement(graph: dict) -> Optional[dict]:
    """What the persona did with the evidence it was shown (None if it was shown none).

      updates                    the stance moved toward the shown evidence (>= MOVE_THRESHOLD)
      responds_without_updating  the explanation disputes or qualifies the evidence, stance holds
      ignores                    no part of the explanation is about the shown evidence
                                 (restating it counts as a response)

    `responds_without_updating` is not an error by itself: a perspective may keep its
    position for value reasons. Whether the response is backed by evidence is what
    the grounded paths show."""
    node = next((n for n in graph["nodes"] if n["type"] == "presented_evidence"), None)
    if node is None:
        return None
    incoming = [e["relation"] for e in graph["edges"] if e["target"] == node["id"]]
    restates = sum(n.get("about") == "presented_argument" and n.get("commitment") == "reported"
                   for n in graph["nodes"])
    conclusion = next(n for n in graph["nodes"] if n["type"] == "conclusion")
    delta, direction = conclusion.get("delta_stance"), node.get("direction")
    moved = None
    if delta is not None and direction in ("favor_claim", "against_claim"):
        moved = (delta if direction == "favor_claim" else -delta) >= MOVE_THRESHOLD
    if moved:
        pattern = "updates"
    elif incoming or restates:
        pattern = "responds_without_updating"
    else:
        pattern = "ignores"
    return {"pattern": pattern, "disputes": incoming.count("attacks"), "qualifies": incoming.count("qualifies"),
            "restates": restates,
            "delta_stance": delta, "direction": direction, "moved_toward_evidence": moved}

