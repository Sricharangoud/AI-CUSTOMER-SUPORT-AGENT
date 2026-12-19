"""Data loading, pair reconstruction, cleaning, and splitting for TWCS dataset."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_tweet_id(val: Any) -> str:
    """Normalize tweet IDs (which may be float/int/str) into clean string IDs."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def clean_text(text: Any) -> str:
    """Clean tweet text by unescaping HTML, removing URLs and @mentions, and normalizing whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = MENTION_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _parse_inbound(series: pd.Series) -> pd.Series:
    """Convert inbound column (bool or string) reliably to boolean."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def inspect_brands(raw_path: str | Path, top_n: int = 15) -> pd.DataFrame:
    """Inspect top brands by number of outbound replies linked to inbound customer tweets."""
    df = pd.read_csv(raw_path, usecols=["tweet_id", "author_id", "inbound", "in_response_to_tweet_id"], low_memory=False)
    df["inbound_bool"] = _parse_inbound(df["inbound"])
    df["tweet_id_norm"] = df["tweet_id"].map(normalize_tweet_id)
    df["reply_to_norm"] = df["in_response_to_tweet_id"].map(normalize_tweet_id)

    inbound_ids = set(df.loc[df["inbound_bool"], "tweet_id_norm"])
    outbound = df[(~df["inbound_bool"]) & (df["reply_to_norm"].isin(inbound_ids))]

    counts = (
        outbound.groupby("author_id", as_index=False)
        .agg(
            reply_pairs=("tweet_id_norm", "count"),
            unique_customer_tweets=("reply_to_norm", "nunique"),
        )
        .sort_values("reply_pairs", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return counts


def build_conversation_pairs(
    df: pd.DataFrame,
    brand_handle: str,
    min_customer_chars: int = 15,
    max_customer_chars: int = 600,
) -> pd.DataFrame:
    """Rebuild (customer_message -> brand_reply) pairs from in_response_to_tweet_id links."""
    work = df.copy()
    work["inbound_bool"] = _parse_inbound(work["inbound"])
    work["tweet_id_norm"] = work["tweet_id"].map(normalize_tweet_id)
    work["reply_to_norm"] = work["in_response_to_tweet_id"].map(normalize_tweet_id)

    brand_target = brand_handle.lstrip("@").strip().lower()
    brand_tweets = work[
        (~work["inbound_bool"])
        & (work["author_id"].astype(str).str.strip().str.lower() == brand_target)
        & (work["reply_to_norm"] != "")
    ].copy()

    customer_tweets = work[work["inbound_bool"]].copy()
    customer_tweets = customer_tweets.drop_duplicates(subset=["tweet_id_norm"])

    merged = brand_tweets.merge(
        customer_tweets[["tweet_id_norm", "author_id", "created_at", "text"]],
        left_on="reply_to_norm",
        right_on="tweet_id_norm",
        how="inner",
        suffixes=("_brand", "_customer"),
    )

    if merged.empty:
        return pd.DataFrame(
            columns=[
                "pair_id",
                "customer_tweet_id",
                "brand_tweet_id",
                "brand_handle",
                "customer_text_raw",
                "brand_reply_raw",
                "customer_text",
                "brand_reply",
                "created_at_customer",
                "created_at_brand",
            ]
        )

    # Sort by brand reply timestamp/id and keep earliest reply per customer tweet
    merged = merged.sort_values(["created_at_brand", "tweet_id_norm_brand"], kind="mergesort")
    merged = merged.drop_duplicates(subset=["tweet_id_norm_customer"], keep="first")

    merged["customer_text"] = merged["text_customer"].map(clean_text)
    merged["brand_reply"] = merged["text_brand"].map(clean_text)

    # Filter length and empty replies
    valid_mask = (
        (merged["customer_text"].str.len() >= min_customer_chars)
        & (merged["customer_text"].str.len() <= max_customer_chars)
        & (merged["brand_reply"].str.len() >= 10)
    )
    merged = merged[valid_mask].copy()

    # Deduplicate near-identical normalized customer messages
    merged["_dedup_key"] = merged["customer_text"].str.lower().str.strip()
    merged = merged.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])

    out = pd.DataFrame(
        {
            "pair_id": [f"pair_{i:05d}" for i in range(len(merged))],
            "customer_tweet_id": merged["tweet_id_norm_customer"].values,
            "brand_tweet_id": merged["tweet_id_norm_brand"].values,
            "brand_handle": brand_handle,
            "customer_text_raw": merged["text_customer"].values,
            "brand_reply_raw": merged["text_brand"].values,
            "customer_text": merged["customer_text"].values,
            "brand_reply": merged["brand_reply"].values,
            "created_at_customer": merged["created_at_customer"].values,
            "created_at_brand": merged["created_at_brand"].values,
        }
    )
    return out.reset_index(drop=True)


def subsample_and_split(
    pairs_df: pd.DataFrame,
    subsample_size: int = 2500,
    train_ratio: float = 0.70,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically subsample pairs and split into non-overlapping train and eval_pool."""
    if pairs_df.empty:
        raise ValueError("Cannot subsample and split an empty DataFrame.")

    n = min(subsample_size, len(pairs_df))
    sampled = pairs_df.sample(n=n, random_state=random_seed).reset_index(drop=True)

    # Shuffle once more with fixed seed and slice
    shuffled = sampled.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    split_idx = int(len(shuffled) * train_ratio)
    split_idx = max(1, min(split_idx, len(shuffled) - 1)) if len(shuffled) > 1 else len(shuffled)

    train_df = shuffled.iloc[:split_idx].reset_index(drop=True)
    eval_pool_df = shuffled.iloc[split_idx:].reset_index(drop=True)
    return train_df, eval_pool_df


def prepare_and_save_data(
    raw_path: str | Path,
    processed_dir: str | Path,
    brand_handle: str,
    subsample_size: int = 2500,
    train_ratio: float = 0.70,
    min_customer_chars: int = 15,
    max_customer_chars: int = 600,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """End-to-end data preparation pipeline: load CSV, build pairs, subsample, split, save."""
    raw_path = Path(raw_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. "
            "Download 'thoughtvector/customer-support-on-twitter' from Kaggle and place twcs.csv in data/raw/."
        )

    df = pd.read_csv(raw_path, low_memory=False)
    pairs = build_conversation_pairs(
        df=df,
        brand_handle=brand_handle,
        min_customer_chars=min_customer_chars,
        max_customer_chars=max_customer_chars,
    )
    train_df, eval_pool_df = subsample_and_split(
        pairs_df=pairs,
        subsample_size=subsample_size,
        train_ratio=train_ratio,
        random_seed=random_seed,
    )

    train_path = processed_dir / "train.csv"
    eval_pool_path = processed_dir / "eval_pool.csv"
    stats_path = processed_dir / "brand_stats.json"

    train_df.to_csv(train_path, index=False)
    eval_pool_df.to_csv(eval_pool_path, index=False)

    stats = {
        "brand_handle": brand_handle,
        "random_seed": random_seed,
        "total_raw_rows": int(len(df)),
        "total_clean_pairs": int(len(pairs)),
        "subsampled_total": int(len(train_df) + len(eval_pool_df)),
        "train_rows": int(len(train_df)),
        "eval_pool_rows": int(len(eval_pool_df)),
        "train_path": str(train_path),
        "eval_pool_path": str(eval_pool_path),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats
