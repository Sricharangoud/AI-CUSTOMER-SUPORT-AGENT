"""Tests for golden set validation, evaluation harness, and failure analysis."""

import pandas as pd

from scripts.validate_golden_set import validate_golden_dataframe
from src.evaluate import (
    compute_escalation_metrics,
    compute_intent_metrics,
    compute_judge_sanity_check,
    run_full_evaluation,
)
from src.failure_analysis import generate_failure_analysis_md
from src.llm_client import LLMClient


def test_validate_golden_dataframe():
    valid_df = pd.DataFrame(
        [
            {
                "pair_id": f"p_{i}",
                "customer_text": f"My package {i} is delayed",
                "true_intent": "order_delivery",
                "should_escalate": "no",
                "manual_reply_rating": 4 if i < 2 else "",
            }
            for i in range(10)
        ]
    )
    ok, errors = validate_golden_dataframe(valid_df, min_rows=10)
    assert ok is True
    assert errors == []

    bad_df = valid_df.copy()
    bad_df.loc[0, "true_intent"] = "not_an_intent"
    bad_df.loc[1, "should_escalate"] = "maybe"
    ok2, errors2 = validate_golden_dataframe(bad_df, min_rows=10)
    assert ok2 is False
    assert len(errors2) == 2


def test_metrics_and_end_to_end_eval_pipeline(tmp_path):
    train_df = pd.DataFrame(
        [
            {"pair_id": "t1", "customer_text": "My package is late and tracking stopped", "brand_reply": "DM us your order number."},
            {"pair_id": "t2", "customer_text": "Where is my order delivery", "brand_reply": "DM us your order number."},
            {"pair_id": "t3", "customer_text": "I was charged twice please refund me", "brand_reply": "DM us your email."},
            {"pair_id": "t4", "customer_text": "Duplicate credit card charge refund", "brand_reply": "DM us your email."},
            {"pair_id": "t5", "customer_text": "Prime Video app crashing error 1060", "brand_reply": "Restart your device."},
            {"pair_id": "t6", "customer_text": "Fire TV keeps freezing on stream", "brand_reply": "Check for updates."},
        ]
    )
    golden_df = pd.DataFrame(
        [
            {
                "pair_id": "g1",
                "customer_text": "My package hasn't arrived and tracking is stuck.",
                "true_intent": "order_delivery",
                "should_escalate": "no",
                "manual_reply_rating": 4,
            },
            {
                "pair_id": "g2",
                "customer_text": "I was charged twice on my credit card, need a refund!",
                "true_intent": "refund_billing",
                "should_escalate": "yes",
                "manual_reply_rating": 4,
            },
            {
                "pair_id": "g3",
                "customer_text": "Prime Video keeps crashing with error 1060.",
                "true_intent": "technical_problem",
                "should_escalate": "no",
                "manual_reply_rating": 5,
            },
        ]
    )

    results_dir = tmp_path / "results"
    metrics = run_full_evaluation(
        golden_df=golden_df,
        train_df=train_df,
        results_dir=results_dir,
        llm_client=LLMClient(provider="mock"),
    )

    assert (results_dir / "metrics.json").exists()
    assert (results_dir / "comparison_table.csv").exists()
    assert (results_dir / "per_row_predictions.csv").exists()
    assert (results_dir / "confusion_matrix_main_agent.png").exists()
    assert metrics["golden_rows"] == 3
    assert metrics["judge_sanity_check"]["sample_size"] == 3

    fa_path = tmp_path / "failure_analysis.md"
    counts = generate_failure_analysis_md(pd.read_csv(results_dir / "per_row_predictions.csv"), fa_path)
    assert fa_path.exists()
    assert "wrong_intent" in counts

    esc = compute_escalation_metrics([True, False, True], [True, True, False])
    assert esc["tp"] == 1 and esc["fp"] == 1 and esc["fn"] == 1

    im = compute_intent_metrics(["order_delivery", "other"], ["order_delivery", "other"])
    assert im["accuracy"] == 1.0

    sanity = compute_judge_sanity_check([4.0, 3.0], [4.0, 4.0])
    assert sanity["within_1_agreement"] == 1.0


def test_evaluation_aborts_when_over_5_percent_llm_errors(tmp_path, monkeypatch):
    import pytest
    from src.llm_client import LLMError

    train_df = pd.DataFrame(
        [
            {"pair_id": "t1", "customer_text": "My package is late", "brand_reply": "DM us."},
            {"pair_id": "t2", "customer_text": "Refund my order", "brand_reply": "DM us."},
        ]
    )
    golden_df = pd.DataFrame(
        [
            {"pair_id": "g1", "customer_text": "Package is late", "true_intent": "order_delivery", "should_escalate": "no"},
            {"pair_id": "g2", "customer_text": "Need a refund", "true_intent": "refund_billing", "should_escalate": "yes"},
        ]
    )

    client = LLMClient(provider="mock")

    def always_fail(*args, **kwargs):
        raise LLMError("404 NOT_FOUND")

    monkeypatch.setattr(client, "generate", always_fail)

    with pytest.raises(RuntimeError, match="Evaluation aborted"):
        run_full_evaluation(
            golden_df=golden_df,
            train_df=train_df,
            results_dir=tmp_path / "results",
            llm_client=client,
        )
