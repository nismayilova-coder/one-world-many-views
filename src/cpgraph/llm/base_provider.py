"""LLM provider interface, following TruthSplit's llm/base_provider.py
(github.com/unisg-ics-dsnlp/truthsplit, MIT). Every provider takes chat
messages plus an optional JSON schema and returns {"content", "parsed"}."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Optional


class LLMProvider(ABC):
    def __init__(self, api_key: str, model_name: str):
        self.api_key = api_key
        self.model_name = model_name

    @abstractmethod
    def chat_completion(
        self,
        messages: list[dict[str, str]],
        schema: Optional[dict[str, Any]] = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> dict[str, Any]:
        """Returns {"content": str, "parsed": dict | None}."""

    def get_model_name(self) -> str:
        return self.model_name

    def schema_to_prompt_instructions(self, schema: dict[str, Any]) -> str:
        """Same prompt-side schema enforcement TruthSplit uses for providers
        without native structured output."""
        return (
            "\n\nYou must respond with valid JSON matching this exact structure:\n"
            + json.dumps(schema, indent=2)
            + "\n\nRequirements:\n- All required fields must be present"
            "\n- Use exact field names and types\n- Follow enum constraints where specified"
            "\n- Do not add additional fields beyond those specified"
        )
