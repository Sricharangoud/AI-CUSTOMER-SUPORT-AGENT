"""Auto-handle vs Escalate decision engine and Agent Assist payload builder."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config import load_config
from src.intents import IntentPrediction
from src.retrieval import DraftResult


@dataclass
class DecisionResult:
    """Decision output combining auto_handle/escalate, reason codes, draft, and Agent Assist."""

    decision: str  # "auto_handle" or "escalate"
    reason_codes: List[str] = field(default_factory=list)
    draft_reply: str = ""
    agent_assist: Optional[Dict[str, Any]] = None
    status: str = "ok"
    error: Optional[str] = None


CATEGORY_REASON_MAP = {
    "legal": "SENSITIVE_LEGAL_THREAT",
    "safety": "SENSITIVE_SAFETY_ISSUE",
    "fraud_payment": "SENSITIVE_PAYMENT_FRAUD",
    "abusive": "ABUSIVE_LANGUAGE",
    "very_negative": "VERY_NEGATIVE_SENTIMENT",
}


class EscalationDecider:
    """Rule + threshold-based decision logic driven entirely by config.yaml."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or load_config()
        d_cfg = cfg.get("decision", {})

        self.min_intent_confidence = float(d_cfg.get("min_intent_confidence", 0.70))
        self.min_retrieval_similarity = float(d_cfg.get("min_retrieval_similarity", 0.18))
        self.min_message_chars = int(d_cfg.get("min_message_chars", 20))
        self.max_ambiguity_words = int(d_cfg.get("max_ambiguity_words", 3))
        self.escalate_intents = set(d_cfg.get("escalate_intents", []))
        self.sensitive_keywords: Dict[str, List[str]] = d_cfg.get("sensitive_keywords", {})

    def _check_sensitive_topics(self, text: str) -> List[str]:
        reasons: List[str] = []
        lowered = text.lower()
        for category, keywords in self.sensitive_keywords.items():
            for kw in keywords:
                if re.search(rf"\b{re.escape(kw.lower())}\b", lowered):
                    reason_code = CATEGORY_REASON_MAP.get(category, f"SENSITIVE_{category.upper()}")
                    if reason_code not in reasons:
                        reasons.append(reason_code)
                    break
        return reasons

    def decide(
        self,
        customer_message: str,
        intent_pred: IntentPrediction,
        draft_result: DraftResult,
    ) -> DecisionResult:
        """Evaluate whether to auto_handle or escalate to a human agent."""
        if intent_pred.status == "llm_error" or draft_result.status == "llm_error":
            errors = [e for e in (intent_pred.error, draft_result.error) if e]
            err_msg = " | ".join(errors) if errors else "Unknown LLM error."
            return DecisionResult(
                decision="escalate",
                reason_codes=["LLM_ERROR"],
                draft_reply=draft_result.draft_reply,
                status="llm_error",
                error=err_msg,
                agent_assist={
                    "detected_intent": intent_pred.intent or "llm_error",
                    "confidence": intent_pred.confidence,
                    "intent_reason": err_msg,
                    "suggested_reply": draft_result.draft_reply,
                    "reason_codes": ["LLM_ERROR"],
                    "retrieved_cases": [
                        {
                            "pair_id": c.pair_id,
                            "customer_text": c.customer_text,
                            "brand_reply": c.brand_reply,
                            "similarity": c.similarity,
                        }
                        for c in draft_result.retrieved_cases
                    ],
                },
            )

        reasons: List[str] = []
        clean_msg = (customer_message or "").strip()

        # 1. Sensitive-topic rules
        reasons.extend(self._check_sensitive_topics(clean_msg))

        # 2. High-risk intents
        if intent_pred.intent in self.escalate_intents:
            reasons.append(f"HIGH_RISK_INTENT_{intent_pred.intent.upper()}")

        # 3. Intent confidence threshold
        if intent_pred.confidence < self.min_intent_confidence:
            reasons.append("LOW_INTENT_CONFIDENCE")

        # 4. Retrieval similarity threshold
        if draft_result.max_similarity < self.min_retrieval_similarity:
            reasons.append("LOW_RETRIEVAL_SIMILARITY")

        # 5. Message length / ambiguity
        word_count = len(clean_msg.split())
        if len(clean_msg) < self.min_message_chars or word_count <= self.max_ambiguity_words:
            reasons.append("SHORT_OR_AMBIGUOUS_MESSAGE")

        if intent_pred.intent == "other":
            reasons.append("AMBIGUOUS_INTENT_OTHER")

        decision = "escalate" if reasons else "auto_handle"
        if not reasons:
            reasons = ["ALL_CHECKS_PASSED"]

        agent_assist: Optional[Dict[str, Any]] = None
        if decision == "escalate":
            agent_assist = {
                "detected_intent": intent_pred.intent,
                "confidence": intent_pred.confidence,
                "intent_reason": intent_pred.short_reason,
                "suggested_reply": draft_result.draft_reply,
                "reason_codes": reasons,
                "retrieved_cases": [
                    {
                        "pair_id": c.pair_id,
                        "customer_text": c.customer_text,
                        "brand_reply": c.brand_reply,
                        "similarity": c.similarity,
                    }
                    for c in draft_result.retrieved_cases
                ],
            }

        return DecisionResult(
            decision=decision,
            reason_codes=reasons,
            draft_reply=draft_result.draft_reply,
            agent_assist=agent_assist,
        )
