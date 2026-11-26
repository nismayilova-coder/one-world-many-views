"""ED-3 demo: one page that shows the worldviews' answers side by side, each claim marked by
type (fact / cause and effect / value) and by evidence verdict, with the evidence behind it.

Built from saved results only (no LLM calls, works offline). Any topic with a topic pack and
v2 condition results can be added with --topic.

  .venv/bin/python scripts/build_demo.py                      # both curated topics
  .venv/bin/python scripts/build_demo.py --topic capital_punishment --out docs/demo/cp.html

Output: docs/demo/demo.html (self-contained; open it in any browser).
Sources per topic: conditions_eval_v2.json (answers + judge unit checks), the topic pack's
evidence, worldview profiles. Verification decisions = docs/rubric.md 3e, applied by
scripts/compare_verification_effect.arm_b. "Contested only" marks V-5 cases (not a rejection).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from check_e2e import rubric_verdict  # noqa: E402
from compare_verification_effect import arm_b, is_declared  # noqa: E402
from cpgraph.evidence_check import contested_support_to_neutral, is_checkable  # noqa: E402
from cpgraph.topic import load_evidence, load_profile, load_topic  # noqa: E402

TOPICS = ["capital_punishment", "compulsory_voting"]
CONDITIONS = {"pipeline": "No evidence", "structured": "Evidence list",
              "graph": "Evidence graph", "graph_constrained": "Graph + revision"}
TEMPLATE = ROOT / "scripts/demo_template.html"
OUT = ROOT / "docs/demo/demo.html"
RUN = "v2"
SUMMARY_KEYS = ["undeclared_unsupported_ratio", "grounded_ratio", "stance_range_across_worldviews"]


def unit_view(u: dict, reasoning: str, regime: dict[str, str]) -> dict:
    base = {"id": u["unit_id"], "type": u["type"], "claim": u["claim"], "quote": u.get("quote", "")}
    if is_checkable(u):
        rv = rubric_verdict(u.get("verdict"), u.get("fact_ids", []), regime)
        v5 = "v5_downgraded_from" in contested_support_to_neutral(u, regime)
        return base | {"verdict": rv or "not_checked", "facts": u.get("fact_ids", []),
                       "why": u.get("rationale", ""), "declared": is_declared(reasoning, u), "contested_only": v5}
    if u["type"] == "normative_assumption" and u.get("commitment", "asserted") == "asserted":
        return base | {"verdict": "value"}
    if u.get("about") == "presented_argument":
        return base | {"verdict": "argument"}
    return base | {"verdict": "not_asserted", "commitment": u.get("commitment")}


def topic_data(topic_id: str) -> dict:
    topic = load_topic(topic_id)
    facts = load_evidence(topic)
    regime = {f["fact_id"]: f["evidence_regime"] for f in facts}
    ev = json.loads((topic.graph_dir / f"conditions_eval_{RUN}.json").read_text())
    names = {p.split("/")[-1]: load_profile(p).get("display_name", p.split("/")[-1]) for p in topic.worldviews}
    examples, answers = {}, {}
    for r in ev["checked"]:
        if r["condition"] not in CONDITIONS:
            continue
        examples.setdefault(r["example_id"], {"argument": r["evidence_text"],
                                              "direction": r["evidence_direction"]})
        dec = arm_b(r, regime)
        answers.setdefault(r["condition"], {}).setdefault(r["example_id"], {})[r["worldview"]] = {
            "stance": r["stance"], "position": r["position"], "reasoning": r["reasoning"],
            "units": [unit_view(u, r["reasoning"], regime) for u in r["units"]],
            "kept": dec["accepted"], "flags": [f["unit_id"] for f in dec["flags"]],
            "flag_reasons": sorted({f["reason"] for f in dec["flags"]} | set(dec["answer_reasons"]))}
    summary = {c: {k: ev["summary"][c].get(k) for k in SUMMARY_KEYS} for c in CONDITIONS if c in ev["summary"]}
    return {"claim": topic.claim, "worldviews": names, "examples": dict(sorted(examples.items())),
            "answers": answers, "summary": summary, "judge": ev.get("judge"), "persona": ev.get("persona_model"),
            "facts": {f["fact_id"]: {"text": f["text"], "source": f.get("source", ""), "url": f.get("source_url", ""),
                                     "regime": f["evidence_regime"], "leans": f.get("leans_toward")} for f in facts},
            "sources": [str((topic.graph_dir / f"conditions_eval_{RUN}.json").relative_to(ROOT)),
                        f"topics/{topic_id}/evidence/"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topic", action="append", help="topic id (repeatable); default: both curated topics")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    data = {"conditions": CONDITIONS, "topics": {t: topic_data(t) for t in (args.topic or TOPICS)}}
    page = TEMPLATE.read_text().replace("/*__DEMO_DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    n = sum(len(w) for t in data["topics"].values() for c in t["answers"].values() for w in c.values())
    print(f"wrote {out} ({out.stat().st_size // 1024} KB, {n} answers)")


if __name__ == "__main__":
    main()
