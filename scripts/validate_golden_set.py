"""Step 6: Validate that the hand-labelled golden CSV is complete and well-formed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path
from src.intents import INTENT_LABELS


def validate_golden_dataframe(df: pd.DataFrame, min_rows: int = 200) -> Tuple[bool, List[str]]:
    """Validate required columns, completeness, and allowed values in a labelled golden DataFrame."""
    errors: List[str] = []
    required_cols = {"pair_id", "customer_text", "true_intent", "should_escalate"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        return False, [f"Missing required columns: {sorted(missing_cols)}"]

    if len(df) < min_rows:
        errors.append(f"Expected at least {min_rows} rows, found {len(df)}.")

    # Check true_intent
    intents = df["true_intent"].fillna("").astype(str).str.strip()
    blank_intent = int((intents == "").sum())
    if blank_intent > 0:
        errors.append(f"{blank_intent} row(s) have empty 'true_intent'.")

    invalid_intents = sorted(set(intents[intents != ""]) - set(INTENT_LABELS))
    if invalid_intents:
        errors.append(f"Invalid 'true_intent' values: {invalid_intents}. Allowed: {INTENT_LABELS}")

    # Check should_escalate
    esc = df["should_escalate"].fillna("").astype(str).str.strip().str.lower()
    blank_esc = int((esc == "").sum())
    if blank_esc > 0:
        errors.append(f"{blank_esc} row(s) have empty 'should_escalate'.")

    invalid_esc = sorted(set(esc[esc != ""]) - {"yes", "no"})
    if invalid_esc:
        errors.append(f"Invalid 'should_escalate' values: {invalid_esc}. Allowed: ['yes', 'no']")

    # Optional manual_reply_rating check (if provided, must be 1..5)
    if "manual_reply_rating" in df.columns:
        ratings = df["manual_reply_rating"].dropna()
        ratings = ratings[ratings.astype(str).str.strip() != ""]
        for val in ratings:
            try:
                num = float(val)
                if not (1.0 <= num <= 5.0):
                    errors.append(f"manual_reply_rating out of [1, 5]: {val}")
            except ValueError:
                errors.append(f"Non-numeric manual_reply_rating: {val}")

    return len(errors) == 0, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate completed golden evaluation CSV.")
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to completed golden CSV (defaults to data/golden/golden_labeled.csv)",
    )
    parser.add_argument("--min-rows", type=int, default=200, help="Minimum expected rows")
    args = parser.parse_args()

    cfg = load_config()
    path = Path(args.file) if args.file else resolve_path(cfg["data"]["golden_dir"]) / "golden_labeled.csv"
    if not path.exists():
        print(f"Error: Golden file not found at {path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(path)
    ok, errors = validate_golden_dataframe(df, min_rows=args.min_rows)
    if not ok:
        print("Golden set validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    print(f"Golden set validation PASSED ({len(df)} rows).")
    print("Intent distribution:")
    print(df["true_intent"].str.strip().value_counts().to_string())
    print("\nEscalation distribution:")
    print(df["should_escalate"].str.strip().str.lower().value_counts().to_string())


if __name__ == "__main__":
    main()
