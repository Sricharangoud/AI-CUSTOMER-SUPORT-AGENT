"""Step 6: Sample 200 diverse messages into data/golden/golden_template.csv for human labelling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path
from src.decision import EscalationDecider
from src.intents import INTENT_LABELS, KeywordIntentClassifier


def sample_golden_template(
    eval_pool_df: pd.DataFrame,
    sample_size: int = 200,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Stratified + hard/ambiguous sampling from eval_pool without filling human labels."""
    df = eval_pool_df.copy().reset_index(drop=True)
    kw = KeywordIntentClassifier()
    decider = EscalationDecider()

    preds = kw.predict(df["customer_text"].fillna("").tolist())
    df["_stratum"] = [p.intent for p in preds]
    df["_is_hard"] = [
        (p.confidence < 0.65)
        or (len(str(t).split()) <= 5)
        or bool(decider._check_sensitive_topics(str(t)))
        for t, p in zip(df["customer_text"].fillna(""), preds)
    ]

    selected_indices: List[int] = []

    # 1. Reserve ~25% of sample for hard/ambiguous/sensitive messages
    hard_quota = min(int(sample_size * 0.25), int(df["_is_hard"].sum()))
    if hard_quota > 0:
        hard_sample = df[df["_is_hard"]].sample(n=hard_quota, random_state=random_seed)
        selected_indices.extend(hard_sample.index.tolist())

    # 2. Stratified sample across intents from remaining pool
    remaining_df = df.drop(index=selected_indices)
    remaining_quota = min(sample_size - len(selected_indices), len(remaining_df))

    if remaining_quota > 0:
        per_intent = max(1, remaining_quota // len(INTENT_LABELS))
        for intent in INTENT_LABELS:
            bucket = remaining_df[remaining_df["_stratum"] == intent]
            take = min(per_intent, len(bucket))
            if take > 0:
                picked = bucket.sample(n=take, random_state=random_seed)
                selected_indices.extend(picked.index.tolist())

    # 3. Top up if any bucket was smaller than per_intent
    still_needed = min(sample_size, len(df)) - len(selected_indices)
    if still_needed > 0:
        leftover = df.drop(index=selected_indices)
        top_up = leftover.sample(n=min(still_needed, len(leftover)), random_state=random_seed)
        selected_indices.extend(top_up.index.tolist())

    golden = df.loc[selected_indices].sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    out = pd.DataFrame(
        {
            "pair_id": golden["pair_id"],
            "customer_tweet_id": golden["customer_tweet_id"],
            "customer_text": golden["customer_text"],
            "reference_brand_reply": golden["brand_reply"],
            "sampling_stratum": golden["_stratum"],
            "is_hard_or_sensitive": golden["_is_hard"],
            "true_intent": "",
            "should_escalate": "",
            "ideal_reply_notes": "",
            "manual_reply_rating": "",
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Create 200-row golden template CSV for manual labelling.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--size", type=int, default=None, help="Override golden_sample_size")
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_pool_path = resolve_path(cfg["data"]["processed_dir"]) / "eval_pool.csv"
    if not eval_pool_path.exists():
        print(f"Error: {eval_pool_path} not found. Run scripts/prepare_data.py first.", file=sys.stderr)
        sys.exit(1)

    eval_pool_df = pd.read_csv(eval_pool_path)
    sample_size = args.size or int(cfg["evaluation"]["golden_sample_size"])
    golden_df = sample_golden_template(
        eval_pool_df=eval_pool_df,
        sample_size=sample_size,
        random_seed=int(cfg["project"]["random_seed"]),
    )

    out_path = resolve_path(cfg["data"]["golden_dir"]) / "golden_template.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    golden_df.to_csv(out_path, index=False)
    print(f"Created golden template with {len(golden_df)} rows at {out_path}")
    print("Note: true_intent, should_escalate, and ideal_reply_notes are intentionally blank for manual labelling.")


if __name__ == "__main__":
    main()
