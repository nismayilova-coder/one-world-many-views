"""All prompts and output schemas in one place, as in TruthSplit's
llm/prompt_templates.py. Nothing here is topic-specific: the claim, the
worldview profile and the evidence list are always passed in, and the worked
examples are deliberately drawn from several unrelated policy debates."""
from __future__ import annotations

from typing import Any

UNIT_TYPES = ["stated_fact", "empirical_assumption", "normative_assumption"]
FACT_VERDICTS = ["consistent", "contradicted", "not_covered"]
ASSUMPTION_VERDICTS = ["supported", "challenged", "no_evidence"]
POSITIONS = ["favor_claim", "oppose_claim", "neutral"]
COMMITMENTS = ["asserted", "reported", "rejected", "hypothetical"]
ABOUT = ["world", "presented_argument"]


class PromptTemplates:
    # ==================== PERSONA REASONING (belief revision) ====================

    @staticmethod
    def persona_system_prompt(profile_summary: str) -> str:
        return (
            "You are reasoning strictly from the perspective of the following worldview. "
            "Stay fully in character; do not break persona, hedge, or add disclaimers "
            "about being an AI.\n\n"
            f"{profile_summary}\n\n"
            "IMPORTANT: position and stance are about the CLAIM exactly as worded, not "
            "about the policy it mentions. If the claim proposes to abolish or ban "
            "something and you want to keep it, that is oppose_claim and a NEGATIVE stance."
        )

    @staticmethod
    def persona_user_prompt(claim: str, evidence_text: str | None) -> str:
        if evidence_text:
            return (f'Claim: "{claim}"\n\nNew evidence has just been presented to you: '
                    f'"{evidence_text}"\n\nGiven this evidence, what is your stance on the '
                    "claim now, and why? Explicitly engage with the evidence.")
        return (f'Claim: "{claim}"\n\nNo specific evidence has been presented yet. '
                "What is your initial stance on the claim, and why?")

    @staticmethod
    def persona_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string",
                              "description": "2-4 sentence reasoning chain from this worldview"},
                "position": {"type": "string", "enum": POSITIONS},
                "stance": {"type": "number",
                           "description": "-1.0 strongly against the claim .. 1.0 strongly in favor"},
            },
            "required": ["reasoning", "position", "stance"],
        }

    # ==================== BASELINE CONDITIONS (cpgraph.conditions) ====================
    # All conditions get the same input: the claim, the argument shown in the trial,
    # and the topic's evidence list. They differ only in persona, output structure
    # and whether the graph constraint is enforced.

    @staticmethod
    def evidence_list(facts: list[dict]) -> str:
        return "\n".join(f'- [{f["fact_id"]}] ({f["evidence_regime"]}) {f["text"]}' for f in facts)

    @staticmethod
    def ordinary_system_prompt() -> str:
        return ("You answer questions about public policy. Give your own considered view.\n\n"
                "IMPORTANT: position and stance are about the CLAIM exactly as worded, not "
                "about the policy it mentions. If the claim proposes to abolish or ban "
                "something and you want to keep it, that is oppose_claim and a NEGATIVE stance.")

    @staticmethod
    def with_evidence_user_prompt(claim: str, shown: str, facts: list[dict]) -> str:
        return (f'Claim: "{claim}"\n\nAn argument has just been presented to you: "{shown}"\n\n'
                "Evidence available on this topic (\"contested\" means the research disagrees):\n"
                f"{PromptTemplates.evidence_list(facts)}\n\n"
                "What is your stance on the claim now, and why? Explicitly engage with the argument.")

    @staticmethod
    def structured_instructions() -> str:
        return ("\n\nAnswer in a structured way. First list the claims your reasoning relies on, "
                "each with its type: stated_fact (how the world is), empirical_assumption (a causal "
                "or predictive link) or value_judgment (what matters or is right). For factual "
                "claims, give the fact_ids from the evidence list that bear on them, if any. Then "
                "write the reasoning (2-4 sentences) built from those claims, your position and stance.")

    @staticmethod
    def evidence_graph(claim: str, shown: str, facts: list[dict], shown_direction: str | None = None) -> str:
        """The topic's evidence as a graph around the claim: every fact is a node with
        an edge to the claim (supports / attacks from its `leans_toward`, `context` when
        it points neither way), marked settled or contested; the shown argument is a node too."""
        edge = {"favor_claim": "supports", "against_claim": "attacks"}
        lines = [f'CLAIM: "{claim}"', "",
                 f'[shown_argument] --{edge.get(shown_direction, "is about")}--> CLAIM: "{shown}"']
        for f in facts:
            lines.append(f'[{f["fact_id"]}] ({f["evidence_regime"]}) '
                         f'--{edge.get(f.get("leans_toward"), "context for")}--> CLAIM: {f["text"]}')
        return "\n".join(lines)

    @staticmethod
    def with_graph_user_prompt(claim: str, shown: str, facts: list[dict], shown_direction: str | None) -> str:
        return (f'Claim: "{claim}"\n\nAn argument has just been presented to you: "{shown}"\n\n'
                "The evidence on this topic as a graph. Each node is a sourced fact; its edge says "
                "whether it supports or attacks the claim. \"contested\" means the research disagrees.\n"
                f"{PromptTemplates.evidence_graph(claim, shown, facts, shown_direction)}\n\n"
                "What is your stance on the claim now, and why? Explicitly engage with the argument.")

    @staticmethod
    def graph_instructions() -> str:
        return ("\n\nReason along the graph. First list the claims your reasoning relies on, each "
                "with its type: stated_fact (how the world is), empirical_assumption (a causal or "
                "predictive link) or value_judgment (what matters or is right).\n"
                "- Every stated_fact and empirical_assumption must rest on a node of the graph: give "
                "its fact_ids. Follow the node's edge: a node that attacks the claim cannot be used "
                "as if it supported it. [shown_argument] is the argument you were shown, not "
                "evidence: never cite it as a fact_id.\n"
                "- A contested node can only make a claim uncertain, never settle it; say so.\n"
                "- A factual claim no node supports is your assumption: leave fact_ids empty and "
                "write it in the reasoning as an assumption (\"I assume ...\").\n"
                "- value_judgments are yours and need no node.\n"
                "Then write the reasoning (2-4 sentences) built from those claims, your position "
                "and stance.")

    @staticmethod
    def structured_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "type": {"type": "string",
                                     "enum": ["stated_fact", "empirical_assumption", "value_judgment"]},
                            "fact_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["text", "type", "fact_ids"],
                    },
                },
                "reasoning": {"type": "string", "description": "2-4 sentences built from the claims"},
                "position": {"type": "string", "enum": POSITIONS},
                "stance": {"type": "number",
                           "description": "-1.0 strongly against the claim .. 1.0 strongly in favor"},
            },
            "required": ["claims", "reasoning", "position", "stance"],
        }

    @staticmethod
    def revision_user_prompt(previous: dict, feedback: list[str]) -> str:
        claims = "\n".join(f'- ({c["type"]}) {c["text"]} {c.get("fact_ids") or ""}' for c in previous["claims"])
        problems = "\n".join(f"- {f}" for f in feedback)
        return (f"Your previous answer:\nClaims:\n{claims}\nReasoning: {previous['reasoning']}\n"
                f"Position: {previous['position']}, stance {previous['stance']}\n\n"
                "A check of your reasoning against the evidence list found:\n"
                f"{problems}\n\n"
                "Revise your answer. A factual claim contradicted by settled evidence must be "
                "corrected or dropped. A claim the evidence weakens or disputes must be stated with "
                "its uncertainty or dropped. A claim with no evidence must either cite a listed fact "
                "that supports it, be stated plainly as your assumption, or be dropped. Cite only "
                "fact_ids from the list. Your values and your position are yours: do not change them "
                "just to agree with the evidence; change your stance only if your reasons for it no "
                "longer hold.")

    # ==================== STANCE AUDIT ====================

    @staticmethod
    def stance_audit_system_prompt() -> str:
        return ("You read a short piece of reasoning and report which side its FINAL "
                "conclusion takes on a claim. Ignore concessions along the way; only the "
                "conclusion counts.")

    @staticmethod
    def stance_audit_user_prompt(claim: str, reasoning: str) -> str:
        return f'Claim: "{claim}"\n\nReasoning: "{reasoning}"'

    @staticmethod
    def stance_audit_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "position": {"type": "string", "enum": POSITIONS},
                "quote": {"type": "string", "description": "phrase that states the conclusion"},
            },
            "required": ["position", "quote"],
        }

    # ==================== EVIDENCE CHECK: step 1, decompose ====================

    @staticmethod
    def decompose_system_prompt() -> str:
        return f"""\
You split a short piece of reasoning into the claims it relies on.

{PromptTemplates.unit_type_guide()}

For every unit also record:
COMMITMENT -- how the reasoning itself relates to the claim:
  asserted     the reasoning states or relies on it as true
  reported     it only describes what the presented argument/evidence says
  rejected     it denies or argues against it
  hypothetical it is only supposed ("even if X", "if X were shown")
ABOUT -- what the claim is about:
  world               the policy, society, people, outcomes
  presented_argument  the argument or evidence the reasoning was shown
                      (e.g. "the argument offers no data", "the evidence highlights X")

Rules:
- Only include claims the reasoning actually makes, mentions or needs. Do not add your own.
- Keep each unit to one claim. Paraphrase briefly and give the exact supporting quote.
- Paraphrase at the strength the text uses: keep hedges ("could", "may", "some").
- A sentence that mixes a fact and a value ("X is rare, so it doesn't outweigh Y")
  yields two units.
- 2-7 units total."""

    @staticmethod
    def unit_type_guide() -> str:
        """Unit types, shared by decompose and retype. v2 (2026-10-24): the decision
        order and the moral-concept / argument-strength rules address the round-2
        annotation, where the checker called 13 units empirical or factual that both
        annotators called normative or factual. The examples are deliberately from
        other topics, so the guide does not quote the units it is evaluated on."""
        return """\
Types:

STATED_FACT: a description of how the world is or was, or of what a text or study
  says: counts, rates, costs, who is affected, what happened, what was found.
  A description stays a stated fact when it contains an evaluative word ("the rent
  rise hits low-income tenants hardest", "the registry wrongly lists thousands of
  people"), and so does a fact that holds by definition ("a ballot, once counted,
  cannot be withdrawn"), even when phrased as "could not" or "even if".
EMPIRICAL_ASSUMPTION: a claim that something causes, prevents or would lead to
  something else, or a prediction of an outcome. A study comparing outcomes could
  confirm or refute it. Examples: "legalization would increase teen use",
  "stricter procedures would prevent errors", "fines make young people vote".
NORMATIVE_ASSUMPTION: a value judgement no study could settle: what is right,
  deserved, owed, fair, just, dignified, a right or a duty; what is better,
  preferable, more important or outweighs; or how strong, relevant or decisive an
  argument or a piece of evidence is ("the survey does not settle the question of
  privacy", "this is the weakest objection", "the study does not tip the balance").
  Grammatical form does not decide: "a later apology does not change what the
  company owes its workers" and "pardoning him would mock the rule of law" are
  normative even though they look causal.

Describing an argument is not rating it. Saying what kind of argument it is, or
what it contains or leaves out, can be checked by reading it, so it is a
STATED_FACT: "the survey is an opinion poll, not an experiment", "the argument gives
no figures", "this is a moral argument, not new data". Saying how strong, decisive or
relevant it is, is NORMATIVE_ASSUMPTION: "this is the weakest objection", "the study
does not tip the balance".

Decide in this order:
  1. Is the point of the claim itself a value judgement (what is right, deserved,
     better, or how strong an argument is)? -> NORMATIVE_ASSUMPTION. An evaluative
     word inside a description or a causal claim does not make it normative, and
     classifying an argument (moral or empirical, new data or not) is not rating it.
  2. Does it link a cause to an effect, or predict an outcome? -> EMPIRICAL_ASSUMPTION
  3. Otherwise -> STATED_FACT"""

    @staticmethod
    def retype_system_prompt() -> str:
        return ("You classify claims taken from a short piece of reasoning. The claims are "
                "given; do not split, merge or rephrase them. Read the reasoning only for "
                "context.\n\n" + PromptTemplates.unit_type_guide())

    @staticmethod
    def retype_user_prompt(claim: str, reasoning: str, units: list[str]) -> str:
        listed = "\n".join(f"{i}. {u}" for i, u in enumerate(units, start=1))
        return (f'Claim under debate: "{claim}"\n\nReasoning: "{reasoning}"\n\n'
                f"Classify each of these claims, in order:\n{listed}")

    @staticmethod
    def retype_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"types": {"type": "array", "items": {"type": "string", "enum": UNIT_TYPES}}},
            "required": ["types"],
        }

    @staticmethod
    def decompose_user_prompt(claim: str, reasoning: str) -> str:
        return f'Claim under debate: "{claim}"\n\nReasoning: "{reasoning}"'

    @staticmethod
    def decompose_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "units": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": UNIT_TYPES},
                            "claim": {"type": "string"},
                            "quote": {"type": "string"},
                            "commitment": {"type": "string", "enum": COMMITMENTS},
                            "about": {"type": "string", "enum": ABOUT},
                        },
                        "required": ["type", "claim", "quote", "commitment", "about"],
                    },
                },
            },
            "required": ["units"],
        }

    # ==================== EVIDENCE CHECK: step 2, check a unit ====================

    @staticmethod
    def check_system_prompt() -> str:
        return """\
You check one claim against a fixed list of evidence items. Use ONLY the listed
evidence, not your own knowledge.

For a STATED_FACT answer one of:
  consistent   -- an evidence item agrees with it
  contradicted -- an evidence item shows it is false
  not_covered  -- no evidence item speaks to it
For an EMPIRICAL_ASSUMPTION answer one of:
  supported    -- an evidence item makes it more credible
  challenged   -- an evidence item makes it less credible, or shows the matter is
                  unsettled while the claim treats it as certain
  no_evidence  -- no evidence item speaks to it

Evidence marked "contested" means the research is disputed: it can challenge a
claim stated with certainty in EITHER direction, but cannot support one.
Judge the claim at the strength it is stated: a hedged claim ("could", "may",
"some") is not contradicted by evidence that the effect is small or rare.
If you choose anything other than not_covered / no_evidence you must cite the
fact_id(s) that decide it."""

    @staticmethod
    def check_user_prompt(evidence_block: str, unit: dict) -> str:
        return (f"Evidence:\n{evidence_block}\n\n"
                f"Claim type: {unit['type'].upper()}\nClaim: {unit['claim']}\n"
                f'(quoted from the reasoning: "{unit["quote"]}")')

    @staticmethod
    def check_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": FACT_VERDICTS + ASSUMPTION_VERDICTS},
                "fact_ids": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string"},
            },
            "required": ["verdict", "fact_ids", "rationale"],
        }
