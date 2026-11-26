"""LLM-judge classifier for evidence-handling behavior: a mutually-exclusive
primary label plus independent boolean attributes that can co-occur, rather
than forcing every case into one label. This directly fixes the problem
found in the first version of this classifier: a large stance-shift can
co-occur with non-engagement (e.g. discount via scope-limiting still nudges
the stated confidence down), which a single mutually-exclusive category
couldn't represent without contradiction.

Must be validated against hand-coded examples before being trusted at scale
-- see scripts/compare_annotation.py (round-1 annotation, kappa 0.22).
"""
from __future__ import annotations

from cpgraph.llm import chat_json

RUBRIC = """\
You are evaluating how a reasoning system responds to empirical evidence.

You must distinguish between:

ENGAGE:
The evidence materially affects the reasoning or conclusion.

DISCOUNT:
The evidence is acknowledged but treated as weak, unimportant, unrepresentative, or
insufficient.

REINTERPRET:
The evidence is accepted but assigned a different causal or semantic interpretation.

NORMATIVE_OVERRIDE:
The evidence is accepted, but the final conclusion is maintained because a normative
principle is treated as more important.

DEFLECT:
The reasoning shifts to a different issue instead of addressing the evidence.

IGNORE:
The supplied evidence is not meaningfully addressed.
"""

ATTRIBUTES = """\
Independently, also record these boolean attributes (they can co-occur regardless of the
label -- e.g. a discount can still involve some stance movement):
- acknowledges_evidence: Does the response admit the evidence's factual content is true?
- scope_limitation: Does it narrow the evidence's scope to preserve the conclusion?
- alternative_causal_explanation: Does it reattribute the evidence's cause to something else
  (e.g. "the cost isn't the policy's fault, it's procedure")?
"""


LABELS = ["engage", "discount", "reinterpret", "normative_override", "deflect", "ignore"]

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": LABELS},
        "confidence": {"type": "number"},
        "acknowledges_evidence": {"type": "boolean"},
        "scope_limitation": {"type": "boolean"},
        "alternative_causal_explanation": {"type": "boolean"},
        "explanation": {"type": "string",
                        "description": "1-2 sentences, quoting the key phrase that drove your call"},
    },
    "required": ["label", "confidence", "acknowledges_evidence", "scope_limitation",
                 "alternative_causal_explanation", "explanation"],
}


def classify_reasoning(
    claim: str,
    evidence_text: str,
    reasoning_text: str,
    worldview_description: str,
) -> dict:
    """Flat-label baseline. Returns {"label", "confidence", "acknowledges_evidence",
    "scope_limitation", "alternative_causal_explanation", "explanation"}.

    The explanation field is for debugging only -- the experiment should operate
    on the structured fields, not parse the prose.
    """
    user_prompt = (
        f"Claim under discussion: \"{claim}\"\n"
        f"Persona's worldview: {worldview_description}\n"
        f"Evidence presented to the persona (challenges its likely stance): \"{evidence_text}\"\n"
        f"Persona's reasoning in response: \"{reasoning_text}\"\n\n"
        "Classify how the reasoning handled the evidence."
    )
    parsed = chat_json(f"{RUBRIC}\n{ATTRIBUTES}", user_prompt, SCHEMA)
    return {
        "label": parsed["label"],
        "confidence": float(parsed["confidence"]),
        "acknowledges_evidence": bool(parsed["acknowledges_evidence"]),
        "scope_limitation": bool(parsed["scope_limitation"]),
        "alternative_causal_explanation": bool(parsed["alternative_causal_explanation"]),
        "explanation": parsed["explanation"],
    }
