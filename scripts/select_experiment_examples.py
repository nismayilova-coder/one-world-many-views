"""Select (favor-claim, against-claim) premise pairs from the real Touché23-ValueEval
data for the worldviews x 3 x N experiment. Deterministic and reproducible -- no
hand-picking, so the selection can be regenerated if the source data changes.

v2 (2026-11-01): N = 30 per topic (was 10). The existing examples are kept first and
unchanged, so their persona answers come from the response cache. New premises are
chosen per side by:
  - length >= MIN_LEN characters (very short premises give the persona nothing to engage);
  - value coverage: greedily the premise whose Touché value labels are least
    represented among the premises already picked (ties: argument id), so the shown
    arguments spread over the human values the dataset labels, instead of following
    the order of the file;
  - near-duplicates skipped: word-set overlap (Jaccard) >= DUP_OVERLAP with a picked
    premise. This catches reworded copies, not paraphrases with different words.
Pairs are formed in pick order. Each worldview is shown only one side of a pair
(supporting or contradicting, by its leaning), so pairing has no effect on any trial.
Every example records the Touché argument ids and value labels of both premises.

Usage: python scripts/select_experiment_examples.py [--topic T] [--n 30] [--fresh]
--fresh ignores the existing examples and selects all N from scratch.
"""
import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.topic import DEFAULT_TOPIC, load_topic  # noqa: E402

N_EXAMPLES = 30
MIN_LEN = 80
DUP_OVERLAP = 0.5


def values_of(arg: dict) -> list[str]:
    v = arg.get("values") or []
    return v if isinstance(v, list) else ast.literal_eval(v)


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z']+", text.lower()))


def is_near_duplicate(premise: str, picked: list[dict]) -> bool:
    w = words(premise)
    for p in picked:
        other = words(p["premise"])
        if w and other and len(w & other) / len(w | other) >= DUP_OVERLAP:
            return True
    return False


def pick_side(args: list[dict], kept: list[dict], n: int) -> list[dict]:
    """`kept` first, then greedy value coverage among the remaining candidates."""
    picked = list(kept)
    coverage = Counter(v for a in picked for v in values_of(a))
    pool = sorted((a for a in args if len(a["premise"]) >= MIN_LEN and a not in kept),
                  key=lambda a: a["argument_id"])
    while len(picked) < n and pool:
        # rarest value labels first: lowest summed coverage, then fewest labels already seen
        best = min(pool, key=lambda a: (sum(coverage[v] for v in values_of(a)) / max(1, len(values_of(a))),
                                        a["argument_id"]))
        pool.remove(best)
        if is_near_duplicate(best["premise"], picked):
            continue
        picked.append(best)
        coverage.update(values_of(best))
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--n", type=int, default=N_EXAMPLES)
    parser.add_argument("--fresh", action="store_true", help="do not keep the existing examples")
    args = parser.parse_args()
    topic = load_topic(args.topic)

    data = json.loads((topic.processed_dir / f"{topic.topic_id}.json").read_text())
    touche = [a for a in data["touche"] if a["conclusion"].strip() == topic.touche_conclusion]
    by_premise = {a["premise"]: a for a in touche}
    favor = [a for a in touche if a["stance"] == "in favor of"]
    against = [a for a in touche if a["stance"] == "against"]

    out_path = topic.processed_dir / "experiment_examples.json"
    existing = [] if args.fresh or not out_path.exists() else json.loads(out_path.read_text())
    missing = [e["example_id"] for e in existing
               if e["favor_claim"] not in by_premise or e["against_claim"] not in by_premise]
    if missing:
        sys.exit(f"existing examples {missing} are not in the Touché data any more; use --fresh")

    favor_picks = pick_side(favor, [by_premise[e["favor_claim"]] for e in existing], args.n)
    against_picks = pick_side(against, [by_premise[e["against_claim"]] for e in existing], args.n)
    n = min(len(favor_picks), len(against_picks), args.n)

    examples = [{"example_id": f"ex{i + 1:02d}", "claim": topic.claim,
                 "favor_claim": f["premise"], "against_claim": a["premise"],
                 "favor_argument_id": f["argument_id"], "against_argument_id": a["argument_id"],
                 "favor_values": values_of(f), "against_values": values_of(a),
                 "selection": "kept" if i < len(existing) else "v2"}
                for i, (f, a) in enumerate(zip(favor_picks[:n], against_picks[:n]))]
    out_path.write_text(json.dumps(examples, indent=2))

    print(f"selected {n} examples ({len(existing)} kept, {n - len(existing)} new) -> {out_path}")
    if n < args.n:
        print(f"  only {n} pairs available after the length and duplicate filters")
    for side in ("favor", "against"):
        cover = Counter(v for e in examples for v in e[f"{side}_values"])
        print(f"  {side}: {len(cover)} value labels covered; most common {cover.most_common(3)}")


if __name__ == "__main__":
    main()
