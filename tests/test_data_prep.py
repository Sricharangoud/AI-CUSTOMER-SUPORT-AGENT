"""Tests for data_prep.py: text cleaning, pair rebuilding, deduplication, and no-leakage splits."""

import pandas as pd

from src.data_prep import (
    build_conversation_pairs,
    clean_text,
    normalize_tweet_id,
    subsample_and_split,
)


def test_normalize_tweet_id():
    assert normalize_tweet_id(12345.0) == "12345"
    assert normalize_tweet_id("67890") == "67890"
    assert normalize_tweet_id(None) == ""


def test_clean_text_removes_mentions_urls_and_html():
    raw = "@AmazonHelp My order &amp; package is late! Check https://t.co/abc123   please."
    cleaned = clean_text(raw)
    assert "@AmazonHelp" not in cleaned
    assert "https://t.co/abc123" not in cleaned
    assert "&amp;" not in cleaned
    assert "My order & package is late! Check please." == cleaned


def test_build_conversation_pairs_and_no_leakage_split():
    raw_df = pd.DataFrame(
        [
            # Customer 1 -> Brand reply 1
            {
                "tweet_id": 1001,
                "author_id": "cust_1",
                "inbound": True,
                "created_at": "2017-10-01 10:00:00",
                "text": "@AmazonHelp My Prime package has not arrived yet and tracking stopped.",
                "in_response_to_tweet_id": None,
            },
            {
                "tweet_id": 1002,
                "author_id": "AmazonHelp",
                "inbound": False,
                "created_at": "2017-10-01 10:05:00",
                "text": "@cust_1 Sorry about that! Please DM us your order number so we can check.",
                "in_response_to_tweet_id": 1001.0,
            },
            # Duplicate customer message text (should be deduplicated)
            {
                "tweet_id": 1003,
                "author_id": "cust_2",
                "inbound": True,
                "created_at": "2017-10-01 11:00:00",
                "text": "@AmazonHelp My Prime package has not arrived yet and tracking stopped.",
                "in_response_to_tweet_id": None,
            },
            {
                "tweet_id": 1004,
                "author_id": "AmazonHelp",
                "inbound": False,
                "created_at": "2017-10-01 11:05:00",
                "text": "@cust_2 Please send us a DM with your details.",
                "in_response_to_tweet_id": 1003.0,
            },
            # Customer 3 -> Brand reply 3 (different brand should be ignored)
            {
                "tweet_id": 1005,
                "author_id": "cust_3",
                "inbound": True,
                "created_at": "2017-10-01 12:00:00",
                "text": "@OtherBrand Why was I charged twice for my subscription?",
                "in_response_to_tweet_id": None,
            },
            {
                "tweet_id": 1006,
                "author_id": "OtherBrand",
                "inbound": False,
                "created_at": "2017-10-01 12:05:00",
                "text": "@cust_3 We can help with billing.",
                "in_response_to_tweet_id": 1005.0,
            },
            # Customer 4 -> Brand reply 4 (AmazonHelp)
            {
                "tweet_id": 1007,
                "author_id": "cust_4",
                "inbound": True,
                "created_at": "2017-10-01 13:00:00",
                "text": "@AmazonHelp Prime Video keeps crashing on my Fire TV with error 1060.",
                "in_response_to_tweet_id": None,
            },
            {
                "tweet_id": 1008,
                "author_id": "AmazonHelp",
                "inbound": False,
                "created_at": "2017-10-01 13:05:00",
                "text": "@cust_4 Please restart your Fire TV and check for app updates.",
                "in_response_to_tweet_id": 1007.0,
            },
        ]
    )

    pairs = build_conversation_pairs(raw_df, brand_handle="AmazonHelp")
    assert len(pairs) == 2
    assert set(pairs["customer_tweet_id"]) == {"1001", "1007"}

    train_df, eval_pool_df = subsample_and_split(pairs, subsample_size=10, train_ratio=0.5, random_seed=42)
    assert len(train_df) == 1
    assert len(eval_pool_df) == 1
    assert set(train_df["pair_id"]).isdisjoint(set(eval_pool_df["pair_id"]))
