"""Tests for JSON parsing, intent schema validation, and all 3 intent classifiers."""

import pytest

from src.intents import (
    INTENT_LABELS,
    KeywordIntentClassifier,
    LLMIntentClassifier,
    TfidfLogRegIntentClassifier,
    validate_intent_json,
)
from src.llm_client import LLMClient, LLMResponseError, parse_json_response


def test_parse_json_response_variants():
    assert parse_json_response('{"a": 1}') == {"a": 1}
    assert parse_json_response('```json\n{"intent": "other", "confidence": 0.5}\n```')["intent"] == "other"
    assert parse_json_response('Here is the result: {"k": "v"} thanks') == {"k": "v"}

    with pytest.raises(LLMResponseError):
        parse_json_response("not json at all")

    with pytest.raises(LLMResponseError):
        parse_json_response("")


def test_validate_intent_json_schema():
    pred = validate_intent_json(
        {"intent": "order_delivery", "confidence": 1.4, "short_reason": "Mentions late package."}
    )
    assert pred.intent == "order_delivery"
    assert pred.confidence == 1.0  # clamped

    with pytest.raises(LLMResponseError):
        validate_intent_json({"intent": "unknown_label", "confidence": 0.8, "short_reason": "x"})

    with pytest.raises(LLMResponseError):
        validate_intent_json({"intent": "other", "confidence": 0.5, "short_reason": ""})


def test_keyword_and_tfidf_classifiers(tmp_path):
    kw = KeywordIntentClassifier()
    assert kw.predict_one("Where is my package? Tracking hasn't moved.").intent == "order_delivery"
    assert kw.predict_one("I want a refund for this duplicate charge.").intent == "refund_billing"

    texts = [
        "My package is late and tracking is stuck",
        "Where is my delayed order delivery",
        "I was charged twice please issue a refund",
        "Credit card billing error need refund",
        "Cannot log in to my locked account password reset",
        "2FA OTP code not working for sign in",
    ]
    labels = [
        "order_delivery",
        "order_delivery",
        "refund_billing",
        "refund_billing",
        "account_login",
        "account_login",
    ]
    clf = TfidfLogRegIntentClassifier(random_seed=42).fit(texts, labels)
    pred = clf.predict_one("My order delivery tracking is stuck")
    assert pred.intent in INTENT_LABELS
    assert 0.0 <= pred.confidence <= 1.0

    model_file = tmp_path / "baseline_b.joblib"
    clf.save(model_file)
    loaded = TfidfLogRegIntentClassifier.load(model_file)
    assert loaded.predict_one("I need a refund on my credit card").intent == "refund_billing"


def test_llm_intent_classifier_mock():
    client = LLMClient(provider="mock")
    clf = LLMIntentClassifier(llm_client=client)
    pred = clf.predict_one("Prime Video keeps crashing with error 1060 on my Fire TV.")
    assert pred.status == "ok"
    assert pred.intent == "technical_problem"
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.short_reason) > 0


def test_agent_fails_loudly_on_404_error(monkeypatch):
    import pandas as pd
    from src.agent import SupportAgent
    from src.llm_client import LLMError

    client = LLMClient(provider="mock")

    def raise_404(*args, **kwargs):
        raise LLMError("404 NOT_FOUND. Model models/gemini-2.5-flash is not available.")

    monkeypatch.setattr(client, "generate", raise_404)

    train_df = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "customer_text": "My package is late",
                "brand_reply": "Please DM us your order number.",
            }
        ]
    )
    agent = SupportAgent(train_df=train_df, llm_client=client)
    out = agent.handle("Where is my package?")

    assert out.status == "llm_error"
    assert out.intent_prediction.status == "llm_error"
    assert out.intent_prediction.intent != "other"
    assert out.intent_prediction.intent == ""
    assert out.draft_result.status == "llm_error"
    assert out.decision_result.decision == "escalate"
    assert "LLM_ERROR" in out.decision_result.reason_codes
    assert "404 NOT_FOUND" in (out.error or "")
