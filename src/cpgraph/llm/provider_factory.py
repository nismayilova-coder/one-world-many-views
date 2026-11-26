"""Create the configured provider (mirrors TruthSplit's llm/provider_factory.py).

Env vars: LLM_PROVIDER = groq (default) | openrouter, LLM_MODEL (optional).
GROQ_MODEL is still honoured for backwards compatibility."""
from __future__ import annotations

import os
from functools import lru_cache

from cpgraph.llm.base_provider import LLMProvider
from cpgraph.llm.openai_compatible_provider import OpenAICompatibleProvider

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "default_model": "openai/gpt-oss-120b"},
    # Same model as on Groq by default, so results stay comparable with earlier
    # runs. TruthSplit's own default is "anthropic/claude-opus-4.5" (set LLM_MODEL).
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "default_model": "openai/gpt-oss-120b"},
}


@lru_cache(maxsize=None)
def create_provider(provider_name: str | None = None, model_name: str | None = None) -> LLMProvider:
    from dotenv import load_dotenv

    load_dotenv()
    provider_name = provider_name or os.environ.get("LLM_PROVIDER", "groq")
    if provider_name not in PROVIDERS:
        raise ValueError(f"unknown provider {provider_name!r}; choose from {list(PROVIDERS)}")
    cfg = PROVIDERS[provider_name]
    api_key = os.environ.get(cfg["key_env"])
    if not api_key:
        raise RuntimeError(f"{cfg['key_env']} not set -- add it to .env.")
    model = (model_name or os.environ.get("LLM_MODEL")
             or (os.environ.get("GROQ_MODEL") if provider_name == "groq" else None)
             or cfg["default_model"])
    return OpenAICompatibleProvider(api_key, model, cfg["base_url"])
