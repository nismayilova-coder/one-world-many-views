"""Topic packs: everything topic-specific lives in topics/<topic_id>/.

  topic.json   claim, Touché conclusion + keywords, worldviews, output dir, and the
               current persona run + its evidence check (the scripts' default inputs)
  evidence/    sourced facts in one shared schema (fact_id, text, source,
               evidence_regime = settled | contested, ...)
  gold/        optional hand-written test cases for the evidence check

Worldviews are TruthSplit-format profiles under worldviews/. Adding a topic
means adding a folder here; no code changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent.parent
TOPICS_DIR = ROOT / "topics"
WORLDVIEWS_DIR = ROOT / "worldviews"
DEFAULT_TOPIC = "capital_punishment"


@dataclass(frozen=True)
class Topic:
    topic_id: str
    claim: str
    keywords: list[str]
    touche_conclusion: str
    worldviews: dict[str, Optional[float]]  # profile path -> fixed leaning or None
    data_dir: Path
    results: str  # current persona run, e.g. full_experiment_results_opus55.json
    checks: str   # current evidence check of that run

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def graph_dir(self) -> Path:
        return self.data_dir / "graph"

    @property
    def pack_dir(self) -> Path:
        return TOPICS_DIR / self.topic_id


def list_topics() -> list[str]:
    return sorted(p.name for p in TOPICS_DIR.iterdir() if (p / "topic.json").exists())


def load_topic(topic_id: str = DEFAULT_TOPIC) -> Topic:
    path = TOPICS_DIR / topic_id / "topic.json"
    if not path.exists():
        raise FileNotFoundError(f"no topic pack {topic_id!r}; available: {list_topics()}")
    cfg = json.loads(path.read_text())
    topic = Topic(cfg["topic_id"], cfg["claim"], cfg["keywords"], cfg["touche_conclusion"],
                  cfg["worldviews"], ROOT / cfg["data_dir"],
                  cfg.get("results", "full_experiment_results.json"),
                  cfg.get("checks", "evidence_check_trials_main.json"))
    topic.processed_dir.mkdir(parents=True, exist_ok=True)
    topic.graph_dir.mkdir(parents=True, exist_ok=True)
    return topic


def load_evidence(topic: Topic) -> list[dict]:
    facts = []
    for path in sorted((topic.pack_dir / "evidence").glob("*.json")):
        for f in json.loads(path.read_text()):
            facts.append({**f, "evidence_regime": f.get("evidence_regime", "settled")})
    ids = [f["fact_id"] for f in facts]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate fact_id in {topic.topic_id} evidence")
    return facts


def load_gold(topic: Topic) -> list[dict]:
    path = topic.pack_dir / "gold" / "evidence_check_gold.json"
    return json.loads(path.read_text()) if path.exists() else []


def load_profile(profile_path: str) -> dict:
    return json.loads((WORLDVIEWS_DIR / f"{profile_path}.json").read_text())


def profile_summary(profile: dict) -> str:
    """Text the persona is conditioned on. Profiles with a 'description'
    (our own) use it verbatim so earlier runs stay comparable; TruthSplit's
    profiles are summarised the way TruthSplit's ProfileLoader does it."""
    if profile.get("description"):
        return f"Worldview: {profile['worldview_id']}\nDescription: {profile['description']}"

    def weighted(items, key):
        return "\n".join(f"• {i['name']} ({i.get(key, 0):.2f}): {i.get('desc', '')}" for i in items)

    defs = "\n".join(f"• {d['term']}: {d['definition']}" for d in profile.get("key_definitions", []))
    return (f"Worldview: {profile.get('display_name', profile['worldview_id'])}\n\n"
            f"Core Values:\n{weighted(profile.get('core_values', []), 'weight')}\n\n"
            f"Key Definitions:\n{defs}\n\n"
            f"Assumed Principles:\n{weighted(profile.get('assumed_principles', []), 'priority')}")
