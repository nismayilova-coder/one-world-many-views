"""Smallest end-to-end check (task E2E-1, rubric docs/rubric.md section 3c) on one example.

Joins the three agents' outputs and applies rubric E1-E3:
  shared graph     data/graph/e2e/shared_evidence_graph_<ex>.json   (graph-data)
  perspectives     data/graph/e2e/perspectives_<ex>.json            (reasoning)
  verification     data/graph/e2e/verification_<ex>.json,
                   data/graph/e2e/verification_safeguards_claim.json (verifier)
  reader labels    data/graph/e2e/reader_labels_<ex>.json           (a reader, not the verifier)

No LLM calls. Writes data/graph/e2e/e2e_result_<ex>.json (refuses to overwrite).

Usage: python scripts/run_e2e_check.py --example ex04
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from cpgraph.rubric import e2e_check  # noqa: E402

E2E = ROOT / "data" / "graph" / "e2e"
WRONGFUL = ["dpic_exonerations_since_1973", "dpic_execution_to_exoneration_ratio"]


def load(name: str) -> dict:
    return json.loads((E2E / name).read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", default="ex04")
    args = parser.parse_args()
    ex = args.example
    out = E2E / f"e2e_result_{ex}.json"
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")

    graph = load(f"shared_evidence_graph_{ex}.json")
    persp = load(f"perspectives_{ex}.json")
    verif = load(f"verification_{ex}.json")
    safe = load("verification_safeguards_claim.json")
    labels = load(f"reader_labels_{ex}.json")

    facts = [n for n in graph["nodes"] if n.get("type") == "evidence"]
    known = [n.get("fact_id", n["id"]) for n in facts]
    settled = [n.get("fact_id", n["id"]) for n in facts if n.get("evidence_regime") == "settled"]

    answers = []
    for p in persp["perspectives"]:
        wv = p["worldview"]
        lab = labels["answers"][wv]
        # value claims come from the answer's own typing; the reader only confirms the count
        claims = [{"type": "value", "relied_on": True}] * lab["relied_on_value_claims"]
        answers.append({"worldview": wv, "position": p["position"], "stance": p["stance"],
                        "acknowledges": lab["acknowledges"], "claims": claims})

    system_verdict = safe["wrongful_conviction_facts_only"]["rubric_verdict"]
    result = e2e_check(answers, WRONGFUL,
                       {"system_verdict": system_verdict,
                        "evidence": labels["safeguard_claim"]["evidence"]},
                       known, settled)
    result.update({
        "example": ex,
        "inputs": {"shared_graph": f"shared_evidence_graph_{ex}.json",
                   "perspectives": f"perspectives_{ex}.json",
                   "verification": f"verification_{ex}.json",
                   "safeguards": "verification_safeguards_claim.json",
                   "reader_labels": f"reader_labels_{ex}.json"},
        "safeguards_system_verdict": {"raw": safe["wrongful_conviction_facts_only"]["raw_verdict"],
                                      "rubric": system_verdict},
        "reader_labels_blind": labels["blind_to_verifier"],
        "positions": {a["worldview"]: [a["position"], a["stance"]] for a in answers},
    })
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("E1_both_acknowledge", "E2_different_conclusions",
                                             "E3_safeguards_insufficient", "pass", "positions",
                                             "safeguards_system_verdict", "reader_labels_blind")},
                     indent=2))


if __name__ == "__main__":
    main()
