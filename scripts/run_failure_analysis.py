"""CLI script for Step 8: Generate docs/failure_analysis.md from evaluation predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path
from src.failure_analysis import generate_failure_analysis_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate failure analysis report from evaluation results.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--threshold", type=float, default=2.5, help="Low judge score threshold")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pred_path = resolve_path(cfg["data"]["results_dir"]) / "per_row_predictions.csv"
    if not pred_path.exists():
        print(f"Error: {pred_path} not found. Run scripts/run_evaluation.py first.", file=sys.stderr)
        sys.exit(1)

    per_row_df = pd.read_csv(pred_path)
    out_path = Path(__file__).resolve().parent.parent / "docs" / "failure_analysis.md"
    counts = generate_failure_analysis_md(per_row_df, out_path=out_path, low_judge_threshold=args.threshold)
    print(f"Wrote failure analysis to {out_path}")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
