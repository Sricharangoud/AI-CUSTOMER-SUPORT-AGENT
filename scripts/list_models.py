"""Step 2: List available Gemini models supporting generateContent for the configured API key."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google import genai
from src.config import load_config


def main() -> None:
    cfg = load_config()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY is not set in .env or environment.", file=sys.stderr)
        sys.exit(1)

    configured_model = (
        os.getenv("GEMINI_MODEL", "").strip()
        or str(cfg.get("llm", {}).get("gemini_model", "gemini-3.5-flash-lite")).strip()
    )

    client = genai.Client(api_key=api_key)
    available: List[str] = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            name = str(m.name)
            short_name = name.removeprefix("models/")
            available.append(short_name)

    print(f"Configured Gemini model: {configured_model}")
    print(f"Found {len(available)} model(s) supporting generateContent:")
    for name in available:
        marker = " <-- CONFIGURED" if name == configured_model else ""
        print(f"  - {name}{marker}")

    if configured_model not in available:
        flash_candidates = [n for n in available if "flash" in n.lower()]
        suggestions = (flash_candidates[:3] if len(flash_candidates) >= 3 else available[:3])
        print(
            f"\nWARNING: Configured model '{configured_model}' is NOT in the available generateContent list."
        )
        print("Top 3 suggested models for your API key:")
        for i, s in enumerate(suggestions, start=1):
            print(f"  {i}. {s}")
        sys.exit(2)


if __name__ == "__main__":
    main()
