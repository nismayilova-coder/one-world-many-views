"""Graph-level comparison of two reasoning graphs for the same explanation.

Used to validate the graph and its structural verifier against human labels: the
same trial is built once from the annotator's unit labels and once from the
checker's, and the two graphs are compared layer by layer. The units themselves
(the segmentation) come from the checker and are shared, so unit ids align.

Layers and where each measure comes from
  segmentation  share of units both sides treat as claims. Kept apart from the rest
                so a split disagreement is not penalised twice (CASS, Duthie et al. 2016).
  nodes         node type per unit, and whether the conclusion presupposes it
                (agreement decomposed per level, as in Peldszus & Stede 2013).
  edges         evidence -> claim relation over EVERY (fact, claim) pair both sides
                hold, "none" included, so agreeing that a fact is irrelevant counts
                (CASS confusion matrix over all node pairs); plus attachment and
                labelled F1 for the edges that exist.
  graph         normalised graph edit distance on the aligned graphs (ExplaGraphs,
                Saha et al. 2021); verifier status (graph.assess); unsupported ratio,
                the share of presupposed claims with no evidence edge, correlated
                across trials (as VGC-CoT validate their Unsupported Ratio, Zhao et
                al. 2026); cross-perspective factual consistency, the Jaccard overlap
                of the evidence the worldviews' graphs rest on (VGC-CoT's CPFC).
                How the persona handled the evidence it was shown (graph.engagement),
                read from each side's commitment / about labels.
  attribution   the checker graph's labels are replaced by the human's one layer at
                a time in pipeline order (type -> commitment/about -> verdict ->
                cited facts); the layer at which the verifier status changes is where
                the two readings diverge (cf. TruthSplit's convergence flow, which
                locates the stage at which perspectives diverge).

Uncertainty: with a dozen trials, kappas get a leave-one-trial-out jackknife
standard error (the bootstrap covers poorly at small n; Hughes 2022).
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations
from typing import Callable, Optional

from cpgraph.graph import assess, build_trial_graph, evidence_edges, linked_claims, presupposed

FAILING_STATUS = {"rejected", "qualified"}
NO_EDGE = "none"
# pipeline order: decomposition decides type, then holding, then the check, then citation
LAYERS = (("type", ("type",)), ("commitment_about", ("commitment", "about")),
          ("verdict", ("verdict",)), ("fact_ids", ("fact_ids",)))
ALL_FIELDS = {f for _, fs in LAYERS for f in fs}


# --- statistics ----------------------------------------------------------------

def kappa(pairs: list[tuple]) -> Optional[float]:
    """Cohen's kappa; None when undefined (no items, or chance agreement is 1)."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def agreement(pairs: list[tuple]) -> dict:
    return {"n": len(pairs), "agree": sum(a == b for a, b in pairs), "kappa": kappa(pairs),
            "confusions": {f"{a} -> {b}": c for (a, b), c in
                           sorted(Counter(p for p in pairs if p[0] != p[1]).items(), key=str)}}


def jackknife_se(groups: list, stat: Callable[[list], Optional[float]]) -> Optional[float]:
    """Leave-one-group-out standard error of stat(groups)."""
    n = len(groups)
    if n < 3:
        return None
    values = [stat(groups[:i] + groups[i + 1:]) for i in range(n)]
    values = [v for v in values if v is not None]
    if len(values) < 3:
        return None
    mean = sum(values) / len(values)
    return round(math.sqrt((len(values) - 1) / len(values) * sum((v - mean) ** 2 for v in values)), 3)


def pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if not sx or not sy:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sx / sy, 3)


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> Optional[float]:
    return pearson(_ranks(xs), _ranks(ys))


def prf(reference: set, candidate: set) -> dict:
    tp = len(reference & candidate)
    p = tp / len(candidate) if candidate else None
    r = tp / len(reference) if reference else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"reference": len(reference), "candidate": len(candidate), "both": tp,
            "precision": None if p is None else round(p, 3),
            "recall": None if r is None else round(r, 3),
            "f1": None if f is None else round(f, 3)}


# --- per-graph features --------------------------------------------------------

def _types(graph: dict) -> dict[str, str]:
    return {n["id"]: n["type"] for n in graph["nodes"]}


def unsupported_ratio(graph: dict) -> Optional[float]:
    """Share of presupposed claims with no evidence edge at all."""
    claims, linked = linked_claims(graph)
    return round(len(claims - linked) / len(claims), 3) if claims else None


def grounding_facts(graph: dict) -> set[str]:
    """Evidence the conclusion's presupposed claims are linked to (any relation)."""
    claims = presupposed(graph)
    return {f for f, t in evidence_edges(graph) if t in claims}


def graph_edit_distance(a: dict, b: dict) -> float:
    """Normalised edit distance between two graphs whose node ids align: a node or
    edge present in one only costs 1, a node whose type or an edge whose relation
    differs costs 1 (relabel). Divided by the size of the union, so 0 = identical,
    1 = nothing shared."""
    ta, tb = _types(a), _types(b)
    ea = {(e["source"], e["target"]): e["relation"] for e in a["edges"]}
    eb = {(e["source"], e["target"]): e["relation"] for e in b["edges"]}
    nodes, edges = set(ta) | set(tb), set(ea) | set(eb)
    cost = sum(ta.get(n) != tb.get(n) for n in nodes) + sum(ea.get(e) != eb.get(e) for e in edges)
    return round(cost / (len(nodes) + len(edges)), 3) if nodes or edges else 0.0


# --- per-trial comparison ------------------------------------------------------

def hybrid_units(checker_units: list[dict], human_units: dict[str, dict], fields: set[str]) -> list[dict]:
    """Checker units with the given fields taken from the human labels. A unit the
    human calls not_a_claim is dropped once "type" is taken over."""
    out = []
    for unit in checker_units:
        h = human_units.get(unit["unit_id"])
        if h is None:
            out.append(unit)
            continue
        if "type" in fields and h["type"] == "not_a_claim":
            continue
        new = dict(unit)
        for f in fields:
            new[f] = h[f]
        out.append(new)
    return out


def compare_trial(trial: dict, human_units: dict[str, dict], claim: str, facts: list[dict],
                  stance: float, evidence_direction: Optional[str] = None) -> dict:
    """trial: checker output for one explanation (units with type, commitment, about,
    verdict, fact_ids). human_units: unit_id -> the same fields from the annotator."""
    checker = trial["units"]

    def graph(units):
        return build_trial_graph({**trial, "units": units}, claim, facts, stance,
                                 evidence_direction=evidence_direction)

    g_m, g_h = graph(checker), graph(hybrid_units(checker, human_units, ALL_FIELDS))
    s_m, s_h = assess(g_m), assess(g_h)

    # attribution: swap layers in cumulative pipeline order
    path, taken, previous = [], set(), s_m["status"]
    for name, fields in LAYERS:
        taken |= set(fields)
        status = assess(graph(hybrid_units(checker, human_units, taken)))["status"]
        path.append({"layer": name, "status": status, "changed": status != previous})
        previous = status

    pres_m, pres_h = presupposed(g_m), presupposed(g_h)
    both_held = pres_m & pres_h
    e_m, e_h = evidence_edges(g_m), evidence_edges(g_h)
    fact_ids = [f["fact_id"] for f in facts]
    edge_pairs = [(e_h.get((f, u), NO_EDGE), e_m.get((f, u), NO_EDGE))
                  for u in sorted(both_held) for f in fact_ids]
    units = [u["unit_id"] for u in checker]
    return {
        "trial_id": trial["trial_id"], "example_id": trial.get("example_id"),
        "graphs": {"human": g_h, "checker": g_m},
        "segmentation": {"units": len(units),
                         "human_not_a_claim": sum(human_units.get(u, {}).get("type") == "not_a_claim"
                                                  for u in units)},
        "type_pairs": [(human_units[u]["type"], next(c["type"] for c in checker if c["unit_id"] == u))
                       for u in units if u in human_units],
        "held_pairs": [(u in pres_h, u in pres_m) for u in units],
        "edge_pairs": edge_pairs,
        "attachment": (set(e_h), set(e_m)),
        "labelled": (set(e_h.items()), set(e_m.items())),
        "ged": graph_edit_distance(g_h, g_m),
        "status": (s_h["status"], s_m["status"]),
        "failure": (s_h["status"] in FAILING_STATUS, s_m["status"] in FAILING_STATUS),
        "rests_on_values": (s_h["rests_on_values"], s_m["rests_on_values"]),
        "unsupported_ratio": (unsupported_ratio(g_h), unsupported_ratio(g_m)),
        "engagement": tuple((s["engagement"] or {}).get("pattern", "no_evidence_shown") for s in (s_h, s_m)),
        "attribution": path,
    }


# --- across trials -------------------------------------------------------------

def _pairs(rows: list[dict], key: str) -> list[tuple]:
    return [p for r in rows for p in r[key]]


def cpfc(rows: list[dict], side: str) -> dict:
    """Cross-perspective factual consistency per example: mean pairwise Jaccard of
    the evidence the worldviews' conclusions rest on. Pairs where neither graph
    uses any evidence are skipped."""
    by_example: dict[str, list[set]] = {}
    for r in rows:
        by_example.setdefault(r["example_id"], []).append(grounding_facts(r["graphs"][side]))
    out = {}
    for ex, sets in sorted(by_example.items()):
        scores = [len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a | b]
        out[ex] = round(sum(scores) / len(scores), 3) if scores else None
    return out


def summarise(rows: list[dict]) -> dict:
    def stat_kappa(key):
        return lambda rs: kappa(_pairs(rs, key))

    def with_se(key):
        return {**agreement(_pairs(rows, key)), "jackknife_se": jackknife_se(rows, stat_kappa(key))}

    def scalar_pairs(key):
        return [r[key] for r in rows]

    status_pairs = scalar_pairs("status")
    failure_pairs = [tuple(map(str, p)) for p in scalar_pairs("failure")]
    attach_h = {(r["trial_id"],) + e for r in rows for e in r["attachment"][0]}
    attach_m = {(r["trial_id"],) + e for r in rows for e in r["attachment"][1]}
    label_h = {(r["trial_id"],) + e for r in rows for e in r["labelled"][0]}
    label_m = {(r["trial_id"],) + e for r in rows for e in r["labelled"][1]}
    unsup = [r["unsupported_ratio"] for r in rows if None not in r["unsupported_ratio"]]
    seg_units = sum(r["segmentation"]["units"] for r in rows)
    seg_drop = sum(r["segmentation"]["human_not_a_claim"] for r in rows)
    changed = Counter(step["layer"] for r in rows for step in r["attribution"] if step["changed"])
    first_change = Counter(next((s["layer"] for s in r["attribution"] if s["changed"]), "no_change")
                           for r in rows if r["status"][0] != r["status"][1])
    cp_h, cp_m = cpfc(rows, "human"), cpfc(rows, "checker")
    return {
        "trials": len(rows),
        "segmentation": {"units": seg_units, "kept_as_claims_by_human": seg_units - seg_drop,
                         "score": round((seg_units - seg_drop) / seg_units, 3) if seg_units else None},
        "nodes": {"type": with_se("type_pairs"), "presupposed_by_conclusion": with_se("held_pairs")},
        "edges": {"all_fact_claim_pairs_where_both_hold_claim": with_se("edge_pairs"),
                  "attachment": prf(attach_h, attach_m),
                  "labelled": prf(label_h, label_m)},
        "graph": {
            "edit_distance_mean": round(sum(r["ged"] for r in rows) / len(rows), 3) if rows else None,
            "status": {**agreement(status_pairs),
                       "jackknife_se": jackknife_se(rows, lambda rs: kappa([r["status"] for r in rs])),
                       "human": dict(Counter(a for a, _ in status_pairs)),
                       "checker": dict(Counter(b for _, b in status_pairs))},
            "failure_vs_not": agreement(failure_pairs),
            "rests_on_values": agreement([tuple(map(str, p)) for p in scalar_pairs("rests_on_values")]),
            "response_to_shown_evidence": agreement(scalar_pairs("engagement")),
            "unsupported_ratio": {"n": len(unsup),
                                  "mean_human": round(sum(a for a, _ in unsup) / len(unsup), 3) if unsup else None,
                                  "mean_checker": round(sum(b for _, b in unsup) / len(unsup), 3) if unsup else None,
                                  "pearson": pearson([a for a, _ in unsup], [b for _, b in unsup]),
                                  "spearman": spearman([a for a, _ in unsup], [b for _, b in unsup])},
            "cpfc_per_example": {"human": cp_h, "checker": cp_m},
        },
        "attribution": {"status_changed_at_layer": dict(changed),
                        "first_divergent_layer_where_status_differs": dict(first_change)},
        "per_trial": {r["trial_id"]: {"status_human_vs_checker": list(r["status"]), "ged": r["ged"],
                                      "unsupported_ratio_human_vs_checker": list(r["unsupported_ratio"]),
                                      "attribution": [f"{s['layer']}:{s['status']}" for s in r["attribution"]]}
                      for r in rows},
    }


def suspected_fill_down(human_units: dict[str, dict], min_units: int = 3) -> Optional[str]:
    """A trial where every factual unit with a citation cites the same single fact
    looks like an Excel fill-down rather than a judgement per unit. Value
    judgements are skipped: they never become evidence edges."""
    cited = [tuple(h["fact_ids"]) for h in human_units.values()
             if h["fact_ids"] and h.get("type") not in ("normative_assumption", "not_a_claim")]
    if len(cited) >= min_units and len(set(cited)) == 1 and len(cited[0]) == 1:
        return f"{len(cited)} units all cite {cited[0][0]}"
    return None
