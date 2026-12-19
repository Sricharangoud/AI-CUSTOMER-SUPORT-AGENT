"""CLI script for Step 7: Run full evaluation harness on the completed golden set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.validate_golden_set import validate_golden_dataframe
from src.config import load_config, resolve_path
from src.evaluate import run_full_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation harness on completed golden set.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--golden",
        type=str,
        default=None,
        help="Path to completed golden CSV (defaults to data/golden/golden_labeled.csv)",
    )
    parser.add_argument("--min-rows", type=int, default=200, help="Minimum golden rows required")
    args = parser.parse_args()

    cfg = load_config(args.config)
    golden_path = Path(args.golden) if args.golden else resolve_path(cfg["data"]["golden_dir"]) / "golden_labeled.csv"
    train_path = resolve_path(cfg["data"]["processed_dir"]) / "train.csv"
    results_dir = resolve_path(cfg["data"]["results_dir"])

    if not golden_path.exists():
        print(f"Error: Golden file not found at {golden_path}", file=sys.stderr)
        sys.exit(1)
    if not train_path.exists():
        print(f"Error: Training split not found at {train_path}. Run scripts/prepare_data.py first.", file=sys.stderr)
        sys.exit(1)

    golden_df = pd.read_csv(golden_path)
    ok, errors = validate_golden_dataframe(golden_df, min_rows=args.min_rows)
    if not ok:
        print("Golden file validation failed before evaluation:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)

    train_df = pd.read_csv(train_path)
    metrics = run_full_evaluation(
        golden_df=golden_df,
        train_df=train_df,
        results_dir=results_dir,
        config=cfg,
    )
    print("Evaluation complete! Summary:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
