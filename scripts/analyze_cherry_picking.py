"""Cherry-picking check: does each worldview lean on the evidence that suits it?

Every worldview gets the same evidence. Answers cite almost all of it, so selective
*citation* is not the question; *emphasis* is: how often an answer's claims cite each item.
Two measures, both by example (trials = examples x worldviews are averaged per example
first, then a bootstrap over examples):

  side tilt   share of an answer's citations (to items that lean one way) that go to items
              leaning toward the answer's own position, minus the share such items have in
              the evidence list. 0 = cites in proportion to what is there; > 0 = leans on
              its own side. Item direction = curated `leans_toward` (a source annotation);
              position = sign of the answer's stance.
  value tilt  embedding similarity (all-MiniLM-L6-v2, local, no API) between the worldview
              profile text the persona saw and each item: citation-weighted mean similarity
              minus the plain mean over the list. > 0 = leans on items closest to its values.
              Embeddings measure topical closeness, not support; this is descriptive only.

Inputs are the frozen v2 answers (persona-model citations = inferred, not annotations).
No LLM calls. Output: data/graph/cherry_picking_v2.json (never overwritten).

Usage: .venv/bin/python scripts/analyze_cherry_picking.py [--examples 20]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cpgraph.condition_eval import bootstrap_ci  # noqa: E402
from cpgraph.topic import load_evidence, load_profile, load_topic, profile_summary  # noqa: E402

TOPICS = ["capital_punishment", "compulsory_voting"]
CONDITIONS = ["structured", "constrained", "graph", "graph_constrained"]
OUT = ROOT / "data/graph/cherry_picking_v2.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OWN = {1: "favor_claim", -1: "against_claim"}


def citations(row: dict) -> list[str]:
    return [fid for c in row.get("claims") or [] for fid in c.get("fact_ids", [])]


def embed_sims(topic, facts) -> dict[str, dict[str, float]]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    paths = {p.split("/")[-1]: p for p in topic.worldviews}
    fv = model.encode([f["text"] for f in facts], normalize_embeddings=True)
    out = {}
    for wv, path in paths.items():
        pv = model.encode([profile_summary(load_profile(path))], normalize_embeddings=True)[0]
        out[wv] = {f["fact_id"]: round(float(fv[i] @ pv), 4) for i, f in enumerate(facts)}
    return out


def summarise(by_example: dict[str, list[float]]) -> dict:
    vals = [mean(v) for v in by_example.values() if v]
    return {"mean": round(mean(vals), 3) if vals else None, "examples": len(vals),
            "ci95_over_examples": bootstrap_ci(vals) if len(vals) > 1 else None,
            "examples_above_0": sum(v > 0 for v in vals), "examples_below_0": sum(v < 0 for v in vals)}


def topic_analysis(topic_id: str, n_examples: int) -> dict:
    topic = load_topic(topic_id)
    facts = load_evidence(topic)
    lean = {f["fact_id"]: f.get("leans_toward") for f in facts}
    directional = [f for f in facts if lean[f["fact_id"]] in OWN.values()]
    available = {side: sum(lean[f["fact_id"]] == side for f in directional) / len(directional)
                 for side in OWN.values()}
    sims = embed_sims(topic, facts)
    rows = json.loads((topic.graph_dir / "conditions_v2.json").read_text())["rows"]
    keep = {f"ex{i:02d}" for i in range(1, n_examples + 1)}

    result = {"evidence_items": len(facts), "leans_toward": dict(Counter(lean.values())),
              "available_share": {k: round(v, 3) for k, v in available.items()},
              "profile_similarity": sims, "conditions": {}}
    for cond in CONDITIONS:
        side, value, skipped = defaultdict(list), defaultdict(list), 0
        coverage, per_wv = [], defaultdict(Counter)
        for r in rows:
            if r["condition"] != cond or r["example_id"] not in keep:
                continue
            cites = [c for c in citations(r) if c in lean]
            coverage.append(len(set(cites)) / len(facts))
            per_wv[r["worldview"]].update(cites)
            if cites:
                s = sims[r["worldview"]]
                value[r["example_id"]].append(mean(s[c] for c in cites) - mean(s.values()))
            sign = (r["stance"] > 0) - (r["stance"] < 0)
            dcites = [c for c in cites if lean[c] in OWN.values()]
            if sign == 0 or not dcites:
                skipped += 1
                continue
            own = OWN[sign]
            side[r["example_id"]].append(sum(lean[c] == own for c in dcites) / len(dcites) - available[own])
        result["conditions"][cond] = {
            "answers": len(coverage), "mean_distinct_items_cited_share": round(mean(coverage), 3),
            "side_tilt": summarise(side) | {"answers_skipped_neutral_or_no_directional_citation": skipped},
            "value_tilt": summarise(value),
            "most_cited_by_worldview": {w: c.most_common(3) for w, c in sorted(per_wv.items())}}
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--examples", type=int, default=20, help="ex01..exN, as in the main results")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten -- use --out <new name>")
    res = {"task": "cherry-picking check", "date": dt.date.today().isoformat(),
           "inputs": "conditions_v2.json per topic (frozen 2026-11-15)", "embedding_model": MODEL,
           "llm_calls": 0, "topics": {t: topic_analysis(t, args.examples) for t in TOPICS}}
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")
    for t, r in res["topics"].items():
        print(t, "available", r["available_share"])
        for c, x in r["conditions"].items():
            print(f"  {c:18s} cited {x['mean_distinct_items_cited_share']}  side tilt {x['side_tilt']['mean']} "
                  f"{x['side_tilt']['ci95_over_examples']}  value tilt {x['value_tilt']['mean']} "
                  f"{x['value_tilt']['ci95_over_examples']}")


if __name__ == "__main__":
    main()
