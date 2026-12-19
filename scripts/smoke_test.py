"""Step 4: Smoke test that sends one short message to the configured LLM provider."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.intents import INTENT_SYSTEM_PROMPT, validate_intent_json
from src.llm_client import LLMClient, LLMError, LLMResponseError


def main() -> None:
    client = LLMClient()
    message = "My package is late and tracking has not updated since Tuesday."
    user_prompt = f"Customer message: {message}"

    start = time.perf_counter()
    try:
        parsed = client.generate_json(INTENT_SYSTEM_PROMPT, user_prompt, use_cache=False)
        pred = validate_intent_json(parsed)
    except (LLMError, LLMResponseError) as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        print(f"Provider : {client.provider}")
        print(f"Model    : {client.model}")
        print(f"Latency  : {latency_ms:.1f} ms")
        print(f"Status   : llm_error")
        print(f"Error    : {exc}", file=sys.stderr)
        sys.exit(1)

    latency_ms = (time.perf_counter() - start) * 1000.0
    print(f"Provider : {client.provider}")
    print(f"Model    : {client.model}")
    print(f"Latency  : {latency_ms:.1f} ms")
    print("Parsed JSON:")
    print(
        json.dumps(
            {
                "intent": pred.intent,
                "confidence": pred.confidence,
                "short_reason": pred.short_reason,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
