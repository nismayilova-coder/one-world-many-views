"""LLM layer, structured like TruthSplit's llm/ package: a provider interface,
a factory, and all prompts + JSON schemas in prompt_templates.py.

Three roles: "persona" (the reasoner being studied), "judge" (stance audit,
evidence check, flat baseline) and "loop" (the checker inside the graph
correction loop, cpgraph.conditions). All use LLM_MODEL by default; set
CHECKER_MODEL for the judge and LOOP_CHECKER_MODEL for the loop. Keeping the loop's
checker different from the judge that evaluates the result stops the constrained
condition from being graded by the same model it was revised against."""
from __future__ import annotations

import os
from typing import Any

from cpgraph.llm.provider_factory import create_provider


def _provider(role: str):
    if role == "judge" and os.environ.get("CHECKER_MODEL"):
        return create_provider(model_name=os.environ["CHECKER_MODEL"])
    if role == "loop" and os.environ.get("LOOP_CHECKER_MODEL"):
        return create_provider(model_name=os.environ["LOOP_CHECKER_MODEL"])
    return create_provider()


def chat_json(system: str, user: str, schema: dict[str, Any], temperature: float = 0.0,
              cache_salt: str = "", role: str = "judge") -> dict:
    response = _provider(role).chat_completion(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        schema=schema, temperature=temperature, cache_salt=cache_salt)
    return response["parsed"]


def model_name(role: str = "judge") -> str:
    return _provider(role).get_model_name()
