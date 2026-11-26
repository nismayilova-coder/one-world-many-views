"""One provider for every OpenAI-compatible endpoint. TruthSplit routes all
models through OpenRouter; we default to Groq (free tier) but OpenRouter works
by switching LLM_PROVIDER, so results can be reproduced on TruthSplit's setup.

Responses are cached on disk (data/.llm_cache/), keyed by model + messages +
schema + settings. An interrupted run therefore resumes for free, and re-running
an analysis reproduces the exact same model outputs. To draw fresh samples on
purpose (e.g. to measure run-to-run stability), set LLM_CACHE_SALT to any new
value: it becomes part of the cache key.

The provider's endpoint is part of the key too, so the same model name on Groq and
on OpenRouter never shares an answer, and every cached answer records the provider
and model that produced it. Entries written before that (the "legacy" key, without
the endpoint) are still read, so earlier runs reproduce exactly; their provider is
unknown (openai/gpt-oss-120b was used on both Groq and OpenRouter). Set
LLM_CACHE_LEGACY=0 to ignore them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI

from cpgraph.llm.base_provider import LLMProvider


CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / ".llm_cache"
MAX_TOKENS_CEILING = 32000


class DailyLimitError(RuntimeError):
    """The provider's per-day token quota is used up; retrying won't help."""


class TruncatedResponseError(RuntimeError):
    """The model hit max_tokens before finishing. An identical retry fails the
    same way (and costs money on paid providers), so _call never retries it;
    chat_completion retries with a larger budget, up to MAX_TOKENS_CEILING."""


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, api_key: str, model_name: str, base_url: str, max_retries: int = 6):
        super().__init__(api_key, model_name)
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self.base_url = base_url
        self.max_retries = max_retries

    def chat_completion(self, messages, schema: Optional[dict[str, Any]] = None,
                        temperature: float = 0.0, max_tokens: int = 2000,
                        cache_salt: str = "") -> dict[str, Any]:
        """`cache_salt` distinguishes deliberate repeat calls (e.g. a re-ask
        after an inconsistent answer) that would otherwise share a cache key."""
        if schema is not None:
            messages = [*messages]
            messages[0] = {**messages[0],
                           "content": messages[0]["content"] + self.schema_to_prompt_instructions(schema)}
        parts = [self.model_name, messages, schema, temperature, max_tokens, cache_salt,
                 os.environ.get("LLM_CACHE_SALT", "")]
        cache_file = CACHE_DIR / f"{_key([self.base_url, *parts])}.json"
        candidates = [cache_file]
        if os.environ.get("LLM_CACHE_LEGACY", "1") != "0":
            candidates.append(CACHE_DIR / f"{_key(parts)}.json")
        for path in candidates:
            if not path.exists():
                continue
            try:
                cached = json.loads(path.read_text())
            except json.JSONDecodeError:
                path.unlink(missing_ok=True)  # half-written by a crashed or racing writer
                continue
            try:
                if schema is not None:
                    _check_required(cached["parsed"], schema)
                return cached
            except ValueError:
                path.unlink()  # cached before validation was strict enough
        # A reasoning model's thinking counts against max_tokens and its length is
        # unpredictable, so on truncation retry with a bigger budget (billing is per
        # token generated, so a higher limit costs nothing unless it is needed).
        budget, result = max_tokens, None
        while result is None:
            try:
                result = self._call(messages, schema, temperature, budget)
            except TruncatedResponseError:
                if budget >= MAX_TOKENS_CEILING:
                    raise
                budget = min(budget * 2, MAX_TOKENS_CEILING)
        result = {**result, "provider": self.base_url, "model": self.model_name}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Write to a private temp file and rename: parallel workers can request the
        # same key, and two plain writes to one file interleave into invalid JSON.
        tmp = cache_file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(result))
        os.replace(tmp, cache_file)
        return result

    def _call(self, messages, schema, temperature, max_tokens) -> dict[str, Any]:
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model_name, messages=messages, temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"} if schema is not None else None,
                )
                choice = completion.choices[0]
                if choice.finish_reason == "length":
                    raise TruncatedResponseError(
                        f"response cut off at max_tokens={max_tokens} for {self.model_name}. "
                        "Reasoning models spend tokens on thinking, so raise max_tokens. "
                        "Not retried or cached.")
                content = choice.message.content
                if not content:
                    raise ValueError("provider returned an empty response")
                parsed = _parse_json(content) if schema is not None else None
                if parsed is not None:
                    _check_required(parsed, schema)
                return {"content": content, "parsed": parsed}
            except Exception as err:  # noqa: BLE001 -- API, JSON and schema errors all retried
                if isinstance(err, TruncatedResponseError):
                    raise
                if "tokens per day" in str(err) or "requests per day" in str(err):
                    wait = re.search(r"try again in ([\w.]+)", str(err))
                    raise DailyLimitError(
                        f"daily token quota used up for {self.model_name}"
                        f"{' (resets in ' + wait.group(1) + ')' if wait else ''}. "
                        "Re-run the same command later: finished calls are cached.") from None
                if re.search(r"Error code: (401|402|403|404)\b", str(err)):
                    raise RuntimeError(
                        "provider refused the request (401 = bad/missing key, 402 = out of "
                        "credit or key spending limit reached, 403/404 = model or endpoint not "
                        "available, e.g. blocked by OpenRouter privacy / data-policy settings "
                        f"or a wrong model name): {str(err)[:300]}") from None
                last_err = err
                # Groq free tier is 8k tokens/min; honour its "try again in Xs" hint.
                hint = re.search(r"try again in ([\d.]+)s", str(err))
                time.sleep(float(hint.group(1)) + 1 if hint else 2 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after {self.max_retries + 1} attempts: {last_err}")


def _key(parts: list) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _parse_json(content: str) -> Any:
    """json.loads, tolerating how Claude wraps JSON replies: in a ```json code
    fence, or with a sentence before/after the object. Anything else still fails."""
    try:
        return json.loads(content)
    except json.JSONDecodeError as err:
        fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
        candidate = fenced.group(1) if fenced else content[content.find("{"):content.rfind("}") + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            raise err from None


def _check_required(parsed: Any, schema: dict) -> None:
    """Minimal recursive validation: required keys, value types, enums and
    array items. Enough to catch the malformed outputs we have actually seen
    (a unit without its "claim", a stance given as text), without a
    jsonschema dependency."""
    if schema.get("type") == "object":
        if not isinstance(parsed, dict):
            raise ValueError(f"expected object, got {type(parsed).__name__}")
        for key in schema.get("required", []):
            if key not in parsed:
                raise ValueError(f"response missing required field {key!r}")
        for key, spec in schema.get("properties", {}).items():
            if key in parsed:
                _check_required(parsed[key], spec)
    elif schema.get("type") == "array":
        if not isinstance(parsed, list):
            raise ValueError(f"expected array, got {type(parsed).__name__}")
        for item in parsed:
            _check_required(item, schema.get("items", {}))
    elif schema.get("type") == "number" and (isinstance(parsed, bool)
                                             or not isinstance(parsed, (int, float))):
        raise ValueError(f"expected number, got {parsed!r}")
    elif schema.get("type") == "string" and not isinstance(parsed, str):
        raise ValueError(f"expected string, got {parsed!r}")
    elif schema.get("type") == "boolean" and not isinstance(parsed, bool):
        raise ValueError(f"expected boolean, got {parsed!r}")
    if "enum" in schema and parsed not in schema["enum"]:
        raise ValueError(f"{parsed!r} not in {schema['enum']}")
