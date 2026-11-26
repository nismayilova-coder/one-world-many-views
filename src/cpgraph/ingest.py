"""Load PERSPECTRUM and Touché23-ValueEval, filtered down to a topic.

Keyword-based filtering (rather than hardcoded claim/argument IDs) so the same
functions work if we ever add a second topic later.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable

VALUE_COLUMNS_TOUCHE = [
    "Self-direction: thought", "Self-direction: action", "Stimulation", "Hedonism",
    "Achievement", "Power: dominance", "Power: resources", "Face",
    "Security: personal", "Security: societal", "Tradition", "Conformity: rules",
    "Conformity: interpersonal", "Humility", "Benevolence: caring",
    "Benevolence: dependability", "Universalism: concern", "Universalism: nature",
    "Universalism: tolerance", "Universalism: objectivity",
]


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _matches(text: str, keywords: Iterable[str]) -> bool:
    """A keyword matches when all its words occur, in any order, so "compulsory
    voting" also finds "Voting should be compulsory"."""
    words = _words(text)
    return any(_words(kw) <= words for kw in keywords)


def load_perspectrum(raw_dir: Path, keywords: Iterable[str]) -> list[dict]:
    base = raw_dir / "perspectrum"
    claims = json.loads((base / "perspectrum_with_answers_v1.0.json").read_text())
    perspective_pool = {
        p["pId"]: p for p in json.loads((base / "perspective_pool_v1.0.json").read_text())
    }
    evidence_pool = {
        e["eId"]: e for e in json.loads((base / "evidence_pool_v1.0.json").read_text())
    }

    out = []
    for claim in claims:
        if not _matches(claim["text"], keywords):
            continue
        perspectives = []
        for persp in claim["perspectives"]:
            pid = persp["pids"][0]
            ptext = perspective_pool.get(pid, {}).get("text", "")
            evidence_texts = [
                evidence_pool[eid]["text"]
                for eid in persp["evidence"]
                if eid in evidence_pool
            ]
            perspectives.append({
                "pid": pid,
                "text": ptext,
                "stance": persp["stance_label_3"],
                "evidence": evidence_texts,
            })
        out.append({
            "source": "perspectrum",
            "claim_id": claim["cId"],
            "claim": claim["text"],
            "topics": claim.get("topics", []),
            "perspectives": perspectives,
        })
    return out


def load_touche(raw_dir: Path, keywords: Iterable[str]) -> list[dict]:
    base = raw_dir / "touche23-valueeval"
    out = []
    for split in ["training", "validation", "test"]:
        args_path = base / f"arguments-{split}.tsv"
        labels_path = base / f"labels-{split}.tsv"
        if not args_path.exists():
            continue

        labels_by_id = {}
        if labels_path.exists():
            with labels_path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    arg_id = row["Argument ID"]
                    labels_by_id[arg_id] = [
                        col for col in VALUE_COLUMNS_TOUCHE if row.get(col) == "1"
                    ]

        with args_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if not _matches(row["Conclusion"], keywords):
                    continue
                out.append({
                    "source": "touche23-valueeval",
                    "argument_id": row["Argument ID"],
                    "conclusion": row["Conclusion"],
                    "stance": row["Stance"],
                    "premise": row["Premise"],
                    "split": split,
                    "values": labels_by_id.get(row["Argument ID"], []),
                })
    return out

