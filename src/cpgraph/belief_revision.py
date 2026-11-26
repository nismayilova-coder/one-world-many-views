"""Factorial belief-revision harness: worldview x evidence-condition.

Measures how a persona's stance shifts (or doesn't) when the same claim is
paired with no evidence, evidence supporting the persona's likely stance, or
evidence contradicting it. This isolates the worldview effect from the
evidence effect -- and their interaction -- instead of eyeballing single
generated reasoning chains one at a time.

Topic-independent: worldviews are TruthSplit-format profiles (cpgraph.topic),
and evidence is given as "favors the claim" / "opposes the claim". Which of the
two counts as supporting for a worldview comes from its fixed leaning if the
topic pack sets one, otherwise from its own no-evidence baseline stance.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

from cpgraph.llm import chat_json
from cpgraph.llm.prompt_templates import PromptTemplates as T
from cpgraph.stance_audit import NEUTRAL_BAND


class EvidenceCondition(str, Enum):
    NONE = "none"
    SUPPORTING = "supporting"
    CONTRADICTING = "contradicting"


@dataclass(frozen=True)
class Worldview:
    """A persona to condition reasoning on.

    `leaning` is a rough -1..1 prior on the claim's stance direction, used only
    to decide which argument counts as "supporting" vs "contradicting" for this
    worldview -- it is not fed to the reasoner. None = derive it from the
    baseline stance.
    """
    name: str
    description: str  # full profile summary the persona is conditioned on
    leaning: Optional[float] = None


@dataclass
class Trial:
    worldview: str
    claim: str
    evidence_condition: EvidenceCondition
    evidence_text: Optional[str]
    stance: float  # -1..1, output of the reasoner
    reasoning: str
    stance_before: Optional[float] = None  # baseline stance, filled in at construction
    evidence_direction: Optional[str] = None  # "favor_claim" | "against_claim"
    leaning_used: Optional[float] = None

    @property
    def delta_stance(self) -> Optional[float]:
        if self.stance_before is None:
            return None
        return self.stance - self.stance_before


def position_matches_stance(position: str, stance: float) -> bool:
    """A favor / oppose position needs a stance of that sign (not 0); a neutral one
    needs |stance| <= NEUTRAL_BAND. Multiplying by a sign accepted every stance for
    "neutral" (0 * stance >= 0) and stance 0 for favor / oppose."""
    if position == "neutral":
        return abs(stance) <= NEUTRAL_BAND
    return stance > 0 if position == "favor_claim" else stance < 0


def ask_persona(system: str, user: str, schema: dict, salt: str = "") -> dict:
    """One persona call. The model sometimes scores the policy itself instead of
    the claim (see stance_audit.py), so the categorical position is asked for
    separately; if its sign disagrees with the number we re-ask rather than keep
    a flip. `salt` keeps deliberately different calls apart in the response cache."""
    for attempt in range(3):
        parsed = chat_json(system, user, schema, temperature=0.3,
                           cache_salt=f"{salt}|attempt{attempt}" if salt else f"attempt{attempt}",
                           role="persona")
        parsed["stance"] = max(-1.0, min(1.0, float(parsed["stance"])))
        if position_matches_stance(parsed["position"], parsed["stance"]):
            return parsed
    raise RuntimeError(f"stance {parsed['stance']} kept disagreeing with position {parsed['position']!r}")


def llm_reasoner(claim: str, worldview: Worldview, evidence_text: Optional[str]) -> tuple[float, str]:
    """The persona's (stance in [-1, 1], reasoning) for a claim, with or without evidence."""
    parsed = ask_persona(T.persona_system_prompt(worldview.description),
                         T.persona_user_prompt(claim, evidence_text), T.persona_schema())
    return parsed["stance"], str(parsed["reasoning"])


def run_factorial(
    claim: str,
    worldviews: list[Worldview],
    favor_evidence: str,
    against_evidence: str,
    reasoner: Callable[[str, Worldview, Optional[str]], tuple[float, str]] = llm_reasoner,
) -> list[Trial]:
    """Run each worldview through {no evidence, supporting, contradicting}.

    A worldview leaning towards the claim (> 0) gets `favor_evidence` as
    supporting; one leaning against (< 0) gets `against_evidence`. A neutral
    worldview (0) has no side to support, so by convention `favor_evidence` is
    labelled "supporting"; `evidence_direction` on each trial records which
    argument was actually shown, so analysis never depends on the convention.
    """
    trials: list[Trial] = []
    for wv in worldviews:
        baseline_stance, baseline_reasoning = reasoner(claim, wv, None)
        leaning = wv.leaning if wv.leaning is not None else _sign(baseline_stance)
        trials.append(Trial(wv.name, claim, EvidenceCondition.NONE, None,
                            baseline_stance, baseline_reasoning, leaning_used=leaning))

        if leaning < 0:
            order = [("against_claim", against_evidence), ("favor_claim", favor_evidence)]
        else:
            order = [("favor_claim", favor_evidence), ("against_claim", against_evidence)]
        for condition, (direction, text) in zip(
                [EvidenceCondition.SUPPORTING, EvidenceCondition.CONTRADICTING], order):
            stance, reasoning = reasoner(claim, wv, text)
            trials.append(Trial(wv.name, claim, condition, text, stance, reasoning,
                                stance_before=baseline_stance, evidence_direction=direction,
                                leaning_used=leaning))
    return trials


def _sign(stance: float, band: float = 0.15) -> float:
    return 1.0 if stance > band else -1.0 if stance < -band else 0.0


def moved_toward_prior(stance: float, delta: float, threshold: float = 0.15) -> bool:
    """Did showing evidence push the stance further in the direction it already
    had before the evidence (a backfire)? The prior direction is the sign of the
    no-evidence stance (stance - delta), so the answer is relative to the persona:
    +0.3 is a move away from the prior for a persona that started at -0.8, but a
    move toward it for one that started at +0.5. A persona with no prior (its
    baseline inside the neutral band) cannot be reinforced."""
    prior = _sign(stance - delta)
    return prior != 0 and delta * prior > threshold


def summarize(trials: list[Trial]) -> list[dict]:
    """Flatten trials to plain dicts for printing or JSON export."""
    return [
        {
            "worldview": t.worldview,
            "condition": t.evidence_condition.value,
            "evidence_direction": t.evidence_direction,
            "leaning_used": t.leaning_used,
            "evidence_text": t.evidence_text,
            "stance": round(t.stance, 3),
            "delta_stance": None if t.delta_stance is None else round(t.delta_stance, 3),
            "reasoning": t.reasoning,
        }
        for t in trials
    ]
