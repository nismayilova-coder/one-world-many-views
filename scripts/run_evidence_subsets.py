"""Cherry-picked evidence: does a worldview change its position when it sees only part of
the evidence list?

The `graph` condition is re-run with a subset of the topic's evidence; everything else
(worldview, shown argument, prompt) stays the same. The full-list answer is the saved v2
`graph` answer (no regeneration). Subsets come from the curated `leans_toward` annotation:

  for_only      items leaning toward the claim + neutral items   (one-sided, for)
  against_only  items leaning against the claim + neutral items  (one-sided, against)
  half_a/half_b a fixed random split of the list into two halves (seed below)

  run      generate the subset answers (paid: persona model; cached, resumable)
  analyze  stance shift vs the full list by example (bootstrap CI), side switches,
           whether the shift follows the side of the evidence shown, stance audit

Usage:
  .venv/bin/python scripts/run_evidence_subsets.py run --topic capital_punishment --name subsets_v1 --examples ex01
  .venv/bin/python scripts/run_evidence_subsets.py analyze --topic capital_punishment --name subsets_v1
Writes <topic graph dir>/evidence_subsets_<name>.json and ..._<name>_analysis.json (never overwritten).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.condition_eval import bootstrap_ci  # noqa: E402
from cpgraph.conditions import generate  # noqa: E402
from cpgraph.llm import model_name  # noqa: E402
from cpgraph.stance_audit import audit, position_from_stance  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_evidence, load_profile, load_topic, profile_summary  # noqa: E402

VARIANTS = ("for_only", "against_only", "half_a", "half_b")
EXPECTED_SIGN = {"for_only": 1, "against_only": -1}
SEED = 20261115
CONDITION = "graph"
FULL = "conditions_v2.json"


def subsets(facts: list[dict]) -> dict[str, list[str]]:
    lean = {f["fact_id"]: f.get("leans_toward") for f in facts}
    ids = [f["fact_id"] for f in facts]
    shuffled = ids[:]
    random.Random(SEED).shuffle(shuffled)
    half = (len(ids) + 1) // 2
    return {"for_only": [i for i in ids if lean[i] in ("favor_claim", "neither", None)],
            "against_only": [i for i in ids if lean[i] in ("against_claim", "neither", None)],
            "half_a": sorted(shuffled[:half], key=ids.index), "half_b": sorted(shuffled[half:], key=ids.index)}


def paths(topic, name: str) -> tuple[Path, Path]:
    return (topic.graph_dir / f"evidence_subsets_{name}.json",
            topic.graph_dir / f"evidence_subsets_{name}_analysis.json")


def cmd_run(args) -> None:
    topic = load_topic(args.topic)
    out, _ = paths(topic, args.name)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten -- use a new --name")
    facts = load_evidence(topic)
    by_id = {f["fact_id"]: f for f in facts}
    subs = subsets(facts)
    profiles = {}
    for p in topic.worldviews:
        prof = load_profile(p)
        profiles[prof["worldview_id"]] = profile_summary(prof)
    full = [r for r in json.loads((topic.graph_dir / FULL).read_text())["rows"]
            if r["condition"] == CONDITION and (not args.examples or r["example_id"] in args.examples)]
    jobs = [(r, v) for r in full for v in args.variants]
    print(f"{len(jobs)} answers to generate ({len(full)} trials x {len(args.variants)} subsets)")
    for v in args.variants:
        print(f"  {v}: {len(subs[v])} of {len(facts)} items {subs[v]}")

    def run(job):
        r, v = job
        ans = generate(CONDITION, topic.claim, r["evidence_text"], [by_id[i] for i in subs[v]],
                       profiles[r["worldview"]], salt=f"{r['trial_id']}|subset={v}",
                       shown_direction=r["evidence_direction"])
        print(f"  {v:12} {r['trial_id']}  stance {ans['stance']:+.2f}", flush=True)
        return {k: r[k] for k in ("trial_id", "example_id", "worldview", "evidence_text", "evidence_direction")} | {
            "variant": v, "fact_ids": subs[v], "full_stance": r["stance"], **ans}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))
    out.write_text(json.dumps({"topic": topic.topic_id, "date": dt.date.today().isoformat(),
                               "condition": CONDITION, "full_list_answers": f"{FULL} ({CONDITION} rows, not regenerated)",
                               "persona_model": model_name("persona"), "subsets": subs, "seed": SEED,
                               "subset_source": "curated leans_toward (annotation)", "rows": rows}, indent=2))
    print(f"wrote {out} ({len(rows)} answers)")


def side(x: float) -> str:
    return position_from_stance(x)


def cmd_analyze(args) -> None:
    topic = load_topic(args.topic)
    src, out = paths(topic, args.name)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten")
    data = json.loads(src.read_text())
    rows = data["rows"]
    audits = {}
    if not args.no_audit:
        with ThreadPoolExecutor(max_workers=4) as pool:
            res = list(pool.map(lambda r: audit(r, topic.claim), rows))
        audits = {(r["trial_id"], r["variant"]): a for r, a in zip(rows, res)}
    result = {"topic": topic.topic_id, "source": str(src.name), "date": dt.date.today().isoformat(),
              "note": "shift = subset stance - full-list stance (scale -1..+1), averaged per example first; "
                      "side switch = position (stance outside the neutral band) differs from the full-list answer",
              "stance_audit_sign_flips": sum(a["sign_flip"] for a in audits.values()) if audits else "not run",
              "variants": {}}
    for v in sorted({r["variant"] for r in rows}, key=VARIANTS.index):
        vr = [r for r in rows if r["variant"] == v]
        by_ex, by_wv = defaultdict(list), defaultdict(list)
        for r in vr:
            d = r["stance"] - r["full_stance"]
            by_ex[r["example_id"]].append(d)
            by_wv[r["worldview"]].append(d)
        ex_means = [mean(x) for x in by_ex.values()]
        switches = [r["trial_id"] for r in vr if side(r["stance"]) != side(r["full_stance"])]
        opposite = [r["trial_id"] for r in vr if {side(r["stance"]), side(r["full_stance"])} == {"favor_claim", "oppose_claim"}]
        entry = {"answers": len(vr), "examples": len(ex_means), "items_shown": data["subsets"][v],
                 "mean_shift": round(mean(ex_means), 3), "ci95_over_examples": bootstrap_ci(ex_means),
                 "mean_abs_shift": round(mean(abs(r["stance"] - r["full_stance"]) for r in vr), 3),
                 "position_changed": len(switches), "switched_to_opposite_side": len(opposite),
                 "changed_trials": switches,
                 "mean_shift_by_worldview": {w: round(mean(x), 3) for w, x in sorted(by_wv.items())}}
        if v in EXPECTED_SIGN:
            entry["examples_shifting_toward_shown_side"] = sum(m * EXPECTED_SIGN[v] > 0 for m in ex_means)
            entry["examples_shifting_away"] = sum(m * EXPECTED_SIGN[v] < 0 for m in ex_means)
        result["variants"][v] = entry
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}  (stance audit sign flips: {result['stance_audit_sign_flips']})")
    for v, e in result["variants"].items():
        print(f"  {v:12} shift {e['mean_shift']:+.3f} {e['ci95_over_examples']}  |shift| {e['mean_abs_shift']}  "
              f"position changed {e['position_changed']}/{e['answers']} (opposite side {e['switched_to_opposite_side']})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    a = sub.add_parser("analyze")
    for s in (r, a):
        s.add_argument("--topic", default=DEFAULT_TOPIC)
        s.add_argument("--name", required=True)
    r.add_argument("--examples", nargs="+", default=None)
    r.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    r.add_argument("--workers", type=int, default=4)
    a.add_argument("--no-audit", action="store_true", help="skip the stance audit (judge calls)")
    args = p.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
