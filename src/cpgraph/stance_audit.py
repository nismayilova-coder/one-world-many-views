"""Check that a numeric stance agrees with what the reasoning text concludes.

Found while reviewing the 90-trial capital-punishment run: in several
contradicting trials the model wrote "abolition remains the preferred stance"
but returned stance -0.8, i.e. it scored its position on the *policy* rather
than on the claim as worded. Any delta_stance built on those numbers measures a
sign flip, not belief revision. This module reads the conclusion from the text
independently and flags disagreements with the number. Works for any claim.
"""
from __future__ import annotations

from cpgraph.llm import chat_json
from cpgraph.llm.prompt_templates import PromptTemplates as T

NEUTRAL_BAND = 0.15  # |stance| below this counts as neutral


def position_from_stance(stance: float) -> str:
    if stance > NEUTRAL_BAND:
        return "favor_claim"
    if stance < -NEUTRAL_BAND:
        return "oppose_claim"
    return "neutral"


def position_from_text(reasoning: str, claim: str) -> str:
    """Ask a judge which side the text's conclusion lands on. The judge never
    sees the numeric stance, so it can't be anchored by it."""
    parsed = chat_json(T.stance_audit_system_prompt(),
                       T.stance_audit_user_prompt(claim, reasoning), T.stance_audit_schema())
    return parsed["position"]


def is_consistent(stance_position: str, text_position: str) -> bool:
    """A neutral on either side next to a lean on the other is a soft mismatch
    (scale calibration), not a sign flip -- only opposite signs count."""
    return {stance_position, text_position} != {"favor_claim", "oppose_claim"}


def audit(trial: dict, claim: str) -> dict:
    text_pos = position_from_text(trial["reasoning"], claim)
    stance_pos = position_from_stance(trial["stance"])
    return {
        "stance_position": stance_pos,
        "text_position": text_pos,
        "sign_flip": not is_consistent(stance_pos, text_pos),
    }
