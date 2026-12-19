"""Provider-agnostic LLM client with disk caching, retries, and strict JSON parsing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

from src.config import load_config, resolve_path


class LLMError(RuntimeError):
    """Raised when an LLM call fails after retries."""


class LLMResponseError(ValueError):
    """Raised when an LLM response cannot be parsed into expected JSON."""


def parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from an LLM response, stripping markdown fences if present."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMResponseError("Empty response from LLM.")

    text = raw_text.strip()
    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    elif not text.startswith("{"):
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"Invalid JSON from LLM: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMResponseError(f"Expected JSON object, got {type(parsed).__name__}.")
    return parsed


class _MockProvider:
    """Deterministic offline mock provider for testing and zero-cost dry runs."""

    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        sys_lower = system_prompt.lower()
        # 1. LLM-as-judge prompt
        if "relevance" in sys_lower and "groundedness" in sys_lower and "helpfulness" in sys_lower:
            return json.dumps(
                {
                    "relevance": 4,
                    "groundedness": 4,
                    "tone": 4,
                    "helpfulness": 4,
                    "short_reason": "Mock judge: reply addresses the customer query using retrieved context.",
                }
            )

        # 2. Intent classification prompt
        if "classify the customer" in sys_lower or "short_reason" in sys_lower:
            msg_match = re.search(r"Customer message:\s*(.+)", user_prompt, re.DOTALL | re.IGNORECASE)
            msg = (msg_match.group(1) if msg_match else user_prompt).lower()

            if any(k in msg for k in ["refund", "charged", "charge", "billing", "money back", "credit card"]):
                intent, conf, reason = "refund_billing", 0.88, "Mentions billing, charge, or refund."
            elif any(k in msg for k in ["package", "deliver", "tracking", "ship", "arrived", "order", "late"]):
                intent, conf, reason = "order_delivery", 0.86, "Mentions order, package, or delivery status."
            elif any(k in msg for k in ["login", "sign in", "password", "locked", "account", "otp", "2fa"]):
                intent, conf, reason = "account_login", 0.85, "Mentions account access or login issue."
            elif any(k in msg for k in ["crash", "error", "bug", "app", "kindle", "fire tv", "alexa", "stream", "freeze"]):
                intent, conf, reason = "technical_problem", 0.84, "Mentions app, device, or technical error."
            elif any(k in msg for k in ["compatible", "warranty", "in stock", "does it", "specs", "support"]):
                intent, conf, reason = "product_question", 0.80, "Asks a product specification or availability question."
            elif any(k in msg for k in ["worst", "terrible", "unacceptable", "rude", "hung up", "disappointed"]):
                intent, conf, reason = "complaint_feedback", 0.82, "Expresses dissatisfaction or service complaint."
            else:
                intent, conf, reason = "other", 0.55, "Ambiguous or general inquiry."

            return json.dumps({"intent": intent, "confidence": conf, "short_reason": reason})

        # 3. Grounded reply drafting prompt
        return (
            "Thanks for reaching out! We'd be glad to look into this for you. "
            "Could you please send us a DM with your order or account details (without sharing passwords or payment info) "
            "so our team can check this right away?"
        )


DEFAULT_PROVIDER_MODELS: Dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.1-8b-instant",
    "mock": "mock-deterministic-v1",
}

PROVIDER_MODEL_ENV_VARS: Dict[str, str] = {
    "gemini": "GEMINI_MODEL",
    "openai": "OPENAI_MODEL",
    "groq": "GROQ_MODEL",
}


class LLMClient:
    """Unified LLM client supporting mock, openai, gemini, and groq with caching and retries."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cfg = config or load_config()
        llm_cfg = self.cfg.get("llm", {})

        self.provider = (
            provider or os.getenv("LLM_PROVIDER") or llm_cfg.get("default_provider", "mock")
        ).strip().lower()
        self.model = self._resolve_model(model=model, llm_cfg=llm_cfg)
        self.temperature = float(llm_cfg.get("temperature", 0.1))
        self.max_tokens = int(llm_cfg.get("max_tokens", 400))
        self.max_retries = int(llm_cfg.get("max_retries", 3))
        self.retry_base_delay = float(llm_cfg.get("retry_base_delay", 1.0))

        cache_dir_cfg = llm_cfg.get("cache_dir", ".cache/llm")
        self.cache_dir = resolve_path(cache_dir_cfg)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._client = self._init_provider_client()

    def _resolve_model(self, model: Optional[str], llm_cfg: Dict[str, Any]) -> str:
        """Resolve model from explicit arg -> provider env var -> LLM_MODEL -> config.yaml -> default."""
        if model and model.strip():
            return model.strip()
        env_var = PROVIDER_MODEL_ENV_VARS.get(self.provider)
        if env_var:
            env_val = os.getenv(env_var, "").strip()
            if env_val:
                return env_val
        global_env = os.getenv("LLM_MODEL", "").strip()
        if global_env:
            return global_env
        cfg_key = f"{self.provider}_model"
        cfg_val = str(llm_cfg.get(cfg_key, "")).strip()
        if cfg_val:
            return cfg_val
        return DEFAULT_PROVIDER_MODELS.get(self.provider, "")

    def _init_provider_client(self) -> Any:
        if self.provider == "mock":
            return _MockProvider()

        if self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise ValueError("OPENAI_API_KEY is not set in environment/.env.")
            from openai import OpenAI

            return OpenAI(api_key=api_key)

        if self.provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise ValueError("GEMINI_API_KEY is not set in environment/.env.")
            from google import genai

            return genai.Client(api_key=api_key)

        if self.provider == "groq":
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                raise ValueError("GROQ_API_KEY is not set in environment/.env.")
            from groq import Groq

            return Groq(api_key=api_key)

        raise ValueError(f"Unsupported LLM_PROVIDER: '{self.provider}'. Choose from mock, openai, gemini, groq.")

    def _cache_key(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        payload = json.dumps(
            {
                "provider": self.provider,
                "model": self.model,
                "temperature": self.temperature,
                "json_mode": json_mode,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> Optional[str]:
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f).get("response")
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _write_cache(self, key: str, response: str) -> None:
        path = self.cache_dir / f"{key}.json"
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"provider": self.provider, "model": self.model, "response": response}, f)
        except OSError:
            pass

    def _call_provider(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if self.provider == "mock":
            return self._client.generate(system_prompt, user_prompt, json_mode=json_mode)

        if self.provider == "openai":
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = self._client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""

        if self.provider == "groq":
            kwargs = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = self._client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""

        if self.provider == "gemini":
            from google.genai import types

            cfg_kwargs: Dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens,
            }
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"
            resp = self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return resp.text or ""

        raise LLMError(f"Unhandled provider: {self.provider}")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        use_cache: bool = True,
    ) -> str:
        """Generate text from the configured LLM with disk cache and exponential backoff retries."""
        key = self._cache_key(system_prompt, user_prompt, json_mode)
        if use_cache:
            cached = self._read_cache(key)
            if cached is not None:
                return cached

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                text = self._call_provider(system_prompt, user_prompt, json_mode=json_mode)
                if use_cache:
                    self._write_cache(key, text)
                return text
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_base_delay * (2**attempt))

        raise LLMError(f"LLM call failed after {self.max_retries} attempts ({self.provider}): {last_exc}")

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Generate and parse a strict JSON object from the LLM."""
        raw = self.generate(system_prompt, user_prompt, json_mode=True, use_cache=use_cache)
        return parse_json_response(raw)
