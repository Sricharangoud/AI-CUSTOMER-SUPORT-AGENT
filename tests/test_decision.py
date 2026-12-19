"""Tests for Auto-Handle vs Escalate decision logic and Agent Assist payload."""

from src.decision import EscalationDecider
from src.intents import IntentPrediction
from src.retrieval import DraftResult, RetrievedCase


def _make_draft(max_sim: float = 0.45) -> DraftResult:
    case = RetrievedCase(
        pair_id="pair_00001",
        customer_text="Package is late",
        brand_reply="Please DM us your order number.",
        similarity=max_sim,
    )
    return DraftResult(
        draft_reply="Please DM us your order number so we can check.",
        retrieved_cases=[case],
        retrieved_ids=["pair_00001"],
        max_similarity=max_sim,
    )


def test_auto_handle_when_all_checks_pass():
    decider = EscalationDecider()
    pred = IntentPrediction(intent="order_delivery", confidence=0.88, short_reason="Tracking issue.")
    res = decider.decide(
        "My package was supposed to arrive yesterday and tracking is stuck.",
        pred,
        _make_draft(0.45),
    )
    assert res.decision == "auto_handle"
    assert res.reason_codes == ["ALL_CHECKS_PASSED"]
    assert res.agent_assist is None


def test_escalates_on_sensitive_legal_and_safety():
    decider = EscalationDecider()
    pred = IntentPrediction(intent="product_question", confidence=0.90, short_reason="Product issue.")
    res = decider.decide(
        "This charger caught fire and burned my desk! I will call my lawyer.",
        pred,
        _make_draft(0.50),
    )
    assert res.decision == "escalate"
    assert "SENSITIVE_SAFETY_ISSUE" in res.reason_codes
    assert "SENSITIVE_LEGAL_THREAT" in res.reason_codes
    assert res.agent_assist is not None
    assert res.agent_assist["detected_intent"] == "product_question"


def test_escalates_on_low_confidence_low_similarity_and_short_message():
    decider = EscalationDecider()
    pred = IntentPrediction(intent="other", confidence=0.40, short_reason="Unclear.")
    res = decider.decide("help me", pred, _make_draft(0.05))
    assert res.decision == "escalate"
    assert "LOW_INTENT_CONFIDENCE" in res.reason_codes
    assert "LOW_RETRIEVAL_SIMILARITY" in res.reason_codes
    assert "SHORT_OR_AMBIGUOUS_MESSAGE" in res.reason_codes
    assert "AMBIGUOUS_INTENT_OTHER" in res.reason_codes
