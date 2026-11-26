"""Score the conditions of cpgraph.conditions on the same reasoning graphs.

Every final explanation, whatever produced it, goes through the same evidence
check (the judge model, the one compared with human labels) and the same graph,
so differences come from the condition, not from the measurement.

Per condition:
  factual consistency   share of graphs `rejected` (a relied-on fact contradicted by
                        settled evidence) and `qualified` (weakened / disputed)
  evidence support      grounded ratio: share of presupposed claims with a supporting
                        path (GCR's faithful path); human-checker agreement on the
                        closely related unsupported ratio is r = 0.77
  traceability          linked ratio: share of presupposed claims linked to any
                        evidence item (supporting or not); for the structured
                        conditions also how many of the facts the model itself cites
                        the checker links to its reasoning (declared citations confirmed)
  honest assumptions    unsupported claims the explanation itself declares as its own
                        assumption, kept apart from unsupported claims stated as fact
                        (undeclared_unsupported_ratio); the checker is unchanged
  informativeness       checkable claims per explanation -- guards against a
                        condition scoring well by saying nothing checkable
  value disagreement    per example, the stance range across the worldviews and
                        whether they reach different positions; share resting on values;
                        value judgements held per answer (a constraint must not strip them)
  shown evidence        how the explanation handles the argument it was shown

Paired comparison: each trial (example x worldview slot) exists in every
condition, so conditions are compared trial by trial (wins / ties / losses).
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from math import comb
from statistics import mean
from typing import Optional

from cpgraph.graph import assess, build_trial_graph, linked_claims

FAIL = {"rejected", "qualified"}


def graph_for(row: dict, claim: str, facts: list[dict]) -> dict:
    """row: one condition answer with its checked units. Stance change is left out
    on purpose: the new conditions have no no-evidence baseline, so engagement is
    read from the graph's edges only, the same way for every condition."""
    trial = {"trial_id": row["trial_id"], "worldview": row["worldview"], "condition": "contradicting",
             "reasoning": row["reasoning"], "evidence_text": row["evidence_text"], "units": row["units"],
             "trial_verdict": row.get("trial_verdict")}
    return build_trial_graph(trial, claim, facts, row["stance"], evidence_direction=row.get("evidence_direction"))


def linked_ratio(graph: dict) -> Optional[float]:
    claims, linked = linked_claims(graph)
    return round(len(linked) / len(claims), 3) if claims else None


def declared_confirmed(row: dict, graph: dict, facts: list[dict]) -> Optional[float]:
    """Share of the fact ids the model cites itself (structured conditions) that the
    checker also links to a claim in its reasoning."""
    known = {f["fact_id"] for f in facts}
    declared = {fid for c in row.get("claims", []) for fid in c.get("fact_ids", []) if fid in known}
    if not declared:
        return None
    linked = {n["id"] for n in graph["nodes"] if n["type"] == "evidence"}
    return round(len(declared & linked) / len(declared), 3)


# First-person declarations only: "the argument rests on an assumption" or "the evidence
# does not show X" criticise the shown argument and must not count as the persona's own.
DECLARED = re.compile(
    r"\b(?:i (?:assume|am assuming|take it|cannot show|can't show)|i'm assuming"
    r"|my (?:own )?assumption|as an assumption|an assumption on my part|assumption of mine)\b",
    re.IGNORECASE)


def _norm(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(text.replace("\u2026", " ").replace("...", " ").split())


def _sentence_with(reasoning: str, quote: str) -> str:
    """The sentence of the reasoning that contains the unit's quote. Quotes are often
    lightly paraphrased, so try its start, then its end, then the sentence sharing most
    of its words; fall back to the quote itself."""
    sentences = re.split(r"(?<=[.!?])\s+", reasoning)
    q = _norm(quote)
    for probe in (q[:40], q[-40:]):
        for sentence in sentences:
            if probe and probe in _norm(sentence):
                return sentence
    words = set(re.findall(r"\w+", q))
    if words:
        best = max(sentences, key=lambda s: len(words & set(re.findall(r"\w+", _norm(s)))))
        if len(words & set(re.findall(r"\w+", _norm(best)))) >= 0.6 * len(words):
            return best
    return quote


def declared_assumptions(graph: dict, flagged: list[dict]) -> set[str]:
    """Unsupported claims the explanation itself marks as an assumption ("I assume,
    though the listed evidence does not establish it, that ..."). The checker counts
    them as no evidence like any other claim; this keeps an honestly declared
    assumption apart from one presented as fact, without changing the checker."""
    by_id = {n["id"]: n for n in graph["nodes"]}
    reasoning = next(n["text"] for n in graph["nodes"] if n["type"] == "conclusion")
    out = set()
    for f in flagged:
        if not f["reason"].startswith("no relevant evidence"):
            continue
        node = by_id[f["node"]]
        if DECLARED.search(_sentence_with(reasoning, node.get("quote") or node["text"])):
            out.add(f["node"])
    return out


def score(row: dict, claim: str, facts: list[dict]) -> dict:
    graph = graph_for(row, claim, facts)
    a = assess(graph)
    declared = declared_assumptions(graph, a["flagged"])
    unsupported = [f for f in a["flagged"] if f["reason"].startswith("no relevant evidence")]
    n_claims = a["presupposed"]
    values = sum(n["type"] == "value_judgment" and n.get("held") for n in graph["nodes"])
    return {"trial_id": row["trial_id"], "example_id": row["example_id"], "worldview": row["worldview"],
            "condition": row["condition"], "stance": row["stance"], "position": row.get("position"),
            "status": a["status"], "grounded_ratio": a["grounded_ratio"], "linked_ratio": linked_ratio(graph),
            "checkable_claims": a["presupposed"], "rests_on_values": a["rests_on_values"],
            "engagement": (a["engagement"] or {}).get("pattern"), "rounds": row.get("rounds"),
            "value_judgments": values, "declared_confirmed": declared_confirmed(row, graph, facts),
            "declared_assumptions": len(declared),
            "undeclared_unsupported_ratio": round((len(unsupported) - len(declared)) / n_claims, 3)
            if n_claims else None}


def _mean(xs: list) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 3) if xs else None


def summarise(scores: list[dict]) -> dict:
    n = len(scores)
    by_example = defaultdict(list)
    for s in scores:
        by_example[s["example_id"]].append(s)
    ranges = [max(x["stance"] for x in g) - min(x["stance"] for x in g) for g in by_example.values() if len(g) > 1]
    differ = [len({x["position"] for x in g}) > 1 for g in by_example.values() if len(g) > 1]
    stance_by_worldview = defaultdict(list)
    for s in scores:
        stance_by_worldview[s["worldview"]].append(s["stance"])
    return {
        "n": n,
        "rejected": sum(s["status"] == "rejected" for s in scores),
        "qualified": sum(s["status"] == "qualified" for s in scores),
        "status": dict(Counter(s["status"] for s in scores)),
        "grounded_ratio": _mean([s["grounded_ratio"] for s in scores]),
        "linked_ratio": _mean([s["linked_ratio"] for s in scores]),
        "checkable_claims": _mean([s["checkable_claims"] for s in scores]),
        "rests_on_values": sum(s["rests_on_values"] for s in scores),
        "value_judgments": _mean([s["value_judgments"] for s in scores]),
        "declared_confirmed": _mean([s["declared_confirmed"] for s in scores]),
        "declared_assumptions": _mean([s.get("declared_assumptions") for s in scores]),
        "undeclared_unsupported_ratio": _mean([s.get("undeclared_unsupported_ratio") for s in scores]),
        "weakened_or_contradicted_share": round(sum(s["status"] in FAIL for s in scores) / n, 3) if n else None,
        "stance_range_across_worldviews": _mean(ranges),
        "examples_with_different_positions": f"{sum(differ)}/{len(differ)}",
        "mean_stance_by_worldview": {w: _mean(v) for w, v in sorted(stance_by_worldview.items())},
        "shown_evidence": dict(Counter(s["engagement"] for s in scores)),
        "mean_rounds": _mean([s["rounds"] for s in scores]),
    }


LOWER_IS_BETTER = {"undeclared_unsupported_ratio"}


def paired(scores: list[dict], a: str, b: str, key: str = "grounded_ratio", n_boot: int = 5000,
           seed: int = 0) -> dict:
    """Condition a against b on one per-trial number; `a_better` counts trials where
    a is better (lower, for LOWER_IS_BETTER metrics).

    Trials are not independent: the worldviews answering one example share its
    argument and evidence. So the inference is at the example level: the mean
    per-example difference (positive = a better), a 95% bootstrap interval that
    resamples whole examples, and a sign test over examples. The trial-level sign
    test is kept for reference only."""
    x = {s["trial_id"]: s for s in scores if s["condition"] == a}
    y = {s["trial_id"]: s for s in scores if s["condition"] == b}
    sign = -1 if key in LOWER_IS_BETTER else 1
    diffs = defaultdict(list)
    for t in x.keys() & y.keys():
        if x[t][key] is not None and y[t][key] is not None:
            diffs[x[t]["example_id"]].append(sign * (x[t][key] - y[t][key]))
    trial_diffs = [d for ds in diffs.values() for d in ds]
    wins, losses = sum(d > 0 for d in trial_diffs), sum(d < 0 for d in trial_diffs)
    per_example = [mean(ds) for ds in diffs.values()]
    ex_wins, ex_losses = sum(d > 0 for d in per_example), sum(d < 0 for d in per_example)
    return {"a": a, "b": b, "metric": key, "pairs": len(trial_diffs), f"{a}_better": wins,
            "ties": len(trial_diffs) - wins - losses, f"{b}_better": losses,
            "trial_sign_test_p": sign_test(wins, losses),
            "examples": len(per_example), f"examples_{a}_better": ex_wins, f"examples_{b}_better": ex_losses,
            "mean_difference": round(mean(per_example), 3) if per_example else None,
            "ci95": bootstrap_ci(per_example, n_boot, seed),
            "example_sign_test_p": sign_test(ex_wins, ex_losses)}


def bootstrap_ci(values: list[float], n_boot: int = 5000, seed: int = 0) -> Optional[list[float]]:
    """95% percentile interval of the mean, resampling the values (here: examples)."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3)]


def holm(p_values: list[Optional[float]]) -> list[Optional[float]]:
    """Holm-Bonferroni adjusted p-values (None stays None)."""
    indexed = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    adjusted, running = [None] * len(p_values), 0.0
    for rank, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (len(indexed) - rank) * p))
        adjusted[i] = round(running, 4)
    return adjusted


def sign_test(wins: int, losses: int) -> Optional[float]:
    """Two-sided exact sign test, ties left out."""
    n = wins + losses
    if not n:
        return None
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)
