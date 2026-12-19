"""Step 8: Collect worst cases, group into failure categories, and write docs/failure_analysis.md."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd


def categorize_failures(per_row_df: pd.DataFrame, low_judge_threshold: float = 2.5) -> Dict[str, pd.DataFrame]:
    """Group evaluation errors into structured failure categories."""
    wrong_intent = per_row_df[per_row_df["true_intent"] != per_row_df["pred_main"]].copy()

    missed_escalation = per_row_df[
        (per_row_df["true_escalate"].astype(bool)) & (~per_row_df["pred_escalate"].astype(bool))
    ].copy()

    false_escalation = per_row_df[
        (~per_row_df["true_escalate"].astype(bool)) & (per_row_df["pred_escalate"].astype(bool))
    ].copy()

    low_reply_quality = per_row_df[per_row_df["judge_avg"] <= low_judge_threshold].copy()

    return {
        "wrong_intent": wrong_intent,
        "missed_escalation_fn": missed_escalation,
        "false_escalation_fp": false_escalation,
        "low_reply_quality": low_reply_quality,
    }


def generate_failure_analysis_md(
    per_row_df: pd.DataFrame,
    out_path: Path,
    low_judge_threshold: float = 2.5,
    max_examples_per_category: int = 5,
) -> Dict[str, int]:
    """Write docs/failure_analysis.md with real counts and examples from per_row_predictions.csv."""
    categories = categorize_failures(per_row_df, low_judge_threshold=low_judge_threshold)
    counts = {name: int(len(df)) for name, df in categories.items()}

    lines: List[str] = [
        "# Failure Analysis",
        "",
        f"Generated from `results/per_row_predictions.csv` ({len(per_row_df)} evaluated messages).",
        "",
        "## Summary Counts",
        "",
        "| Failure Category | Count | Share of Golden Set |",
        "|---|---:|---:|",
    ]

    total = max(1, len(per_row_df))
    titles = {
        "wrong_intent": "Wrong Intent Classification",
        "missed_escalation_fn": "Missed Escalation (False Negative — should have escalated)",
        "false_escalation_fp": "Unnecessary Escalation (False Positive — could auto-handle)",
        "low_reply_quality": f"Low Reply Quality (Judge avg <= {low_judge_threshold})",
    }
    for key, title in titles.items():
        c = counts[key]
        lines.append(f"| {title} | {c} | {c / total:.1%} |")

    for key, title in titles.items():
        df_cat = categories[key]
        lines.extend(["", f"## {title} ({len(df_cat)} cases)", ""])
        if df_cat.empty:
            lines.append("_No failures in this category._")
            continue

        sample = df_cat.head(max_examples_per_category)
        for _, row in sample.iterrows():
            lines.append(f"- **`{row['pair_id']}`**: \"{row['customer_text']}\"")
            lines.append(
                f"  - True intent: `{row['true_intent']}` | Pred intent: `{row['pred_main']}` (conf={row['main_confidence']})"
            )
            lines.append(
                f"  - Escalate true/pred: `{row['true_escalate']}` / `{row['pred_escalate']}` | Reasons: `{row['reason_codes']}`"
            )
            lines.append(
                f"  - Judge avg: `{row['judge_avg']}` | Reason: {row['judge_reason']}"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts
