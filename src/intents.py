"""Intent taxonomy, Baseline A (rules), Baseline B (TF-IDF + LogReg), and LLM classifier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.llm_client import LLMClient, LLMError, LLMResponseError

INTENT_LABELS: List[str] = [
    "order_delivery",
    "refund_billing",
    "account_login",
    "technical_problem",
    "product_question",
    "complaint_feedback",
    "other",
]


@dataclass
class IntentPrediction:
    """Structured intent prediction returned by all three classifiers."""

    intent: str
    confidence: float
    short_reason: str


class KeywordIntentClassifier:
    """Baseline A: deterministic keyword/regex rule-based intent classifier."""

    RULES: Dict[str, List[str]] = {
        "refund_billing": [
            r"\brefund\b",
            r"\bcharged?\b",
            r"\bbilling\b",
            r"\binvoice\b",
            r"\bmoney back\b",
            r"\bcredit card\b",
            r"\bovercharged\b",
            r"\bgift card\b",
            r"\breturn(?:ed|ing)?\b",
            r"\breimbursement\b",
        ],
        "order_delivery": [
            r"\bpackage\b",
            r"\bdeliver(?:y|ed|ing)?\b",
            r"\btracking\b",
            r"\bship(?:ped|ping|ment)?\b",
            r"\barrived?\b",
            r"\bdelayed?\b",
            r"\bmissing order\b",
            r"\border\b",
            r"\bcarrier\b",
            r"\bprime\b.*\bday\b",
            r"\bwrong item\b",
        ],
        "account_login": [
            r"\blog\s?in\b",
            r"\bsign\s?in\b",
            r"\bpassword\b",
            r"\blocked out\b",
            r"\baccount\b.*\b(?:locked|suspended|hacked|closed)\b",
            r"\b2fa\b",
            r"\botp\b",
            r"\bverification code\b",
            r"\breset\b",
        ],
        "technical_problem": [
            r"\berror\b",
            r"\bcrash(?:ed|ing|es)?\b",
            r"\bbug\b",
            r"\bfreez(?:e|ing|es)\b",
            r"\bnot working\b",
            r"\bwon'?t load\b",
            r"\bapp\b",
            r"\bkindle\b",
            r"\bfire\s?tv\b",
            r"\balexa\b",
            r"\becho\b",
            r"\bprime video\b",
            r"\bstreaming\b",
        ],
        "product_question": [
            r"\bcompatible\b",
            r"\bwarranty\b",
            r"\bin stock\b",
            r"\bavailab(?:le|ility)\b",
            r"\bdoes (?:it|this)\b",
            r"\bwhat size\b",
            r"\bspecs?\b",
            r"\bhow (?:do|does) (?:it|this)\b",
            r"\bcan i use\b",
        ],
        "complaint_feedback": [
            r"\bunacceptable\b",
            r"\bterrible\b",
            r"\bworst\b",
            r"\brude\b",
            r"\bhung up\b",
            r"\bdisappointed\b",
            r"\buseless\b",
            r"\bhorrible\b",
            r"\bpathetic\b",
            r"\bfurious\b",
            r"\bpackaging\b",
        ],
    }

    def __init__(self) -> None:
        self._compiled: Dict[str, List[re.Pattern[str]]] = {
            intent: [re.compile(pat, re.IGNORECASE) for pat in patterns]
            for intent, patterns in self.RULES.items()
        }

    def predict_one(self, text: str) -> IntentPrediction:
        """Classify a single customer message using keyword rules."""
        if not text or not text.strip():
            return IntentPrediction(intent="other", confidence=0.40, short_reason="Empty message.")

        scores: Dict[str, int] = {}
        matched_terms: Dict[str, List[str]] = {}
        for intent, patterns in self._compiled.items():
            hits = [p.pattern for p in patterns if p.search(text)]
            if hits:
                scores[intent] = len(hits)
                matched_terms[intent] = hits

        if not scores:
            return IntentPrediction(
                intent="other",
                confidence=0.45,
                short_reason="No domain keywords matched.",
            )

        best_intent = max(scores, key=lambda k: scores[k])
        hit_count = scores[best_intent]
        confidence = min(0.95, 0.55 + 0.12 * hit_count)
        return IntentPrediction(
            intent=best_intent,
            confidence=round(confidence, 3),
            short_reason=f"Matched {hit_count} keyword rule(s) for {best_intent}.",
        )

    def predict(self, texts: Sequence[str]) -> List[IntentPrediction]:
        return [self.predict_one(t) for t in texts]


class TfidfLogRegIntentClassifier:
    """Baseline B: TF-IDF + Logistic Regression trained on weakly labelled data."""

    def __init__(self, random_seed: int = 42, max_features: int = 10000) -> None:
        self.random_seed = random_seed
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, min_df=2)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_seed,
                    ),
                ),
            ]
        )
        self.is_fitted = False

    def fit(self, texts: Sequence[str], labels: Optional[Sequence[str]] = None) -> "TfidfLogRegIntentClassifier":
        """Fit classifier; if labels are omitted, generate weak labels using Baseline A."""
        if labels is None:
            weak = KeywordIntentClassifier().predict(texts)
            labels = [p.intent for p in weak]

        unique_labels = set(labels)
        if len(unique_labels) < 2:
            raise ValueError("Need at least 2 distinct intent classes to train Baseline B.")

        self.pipeline.fit(list(texts), list(labels))
        self.is_fitted = True
        return self

    def predict_one(self, text: str) -> IntentPrediction:
        if not self.is_fitted:
            raise RuntimeError("TfidfLogRegIntentClassifier must be fitted before calling predict_one.")
        probs = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        best_idx = int(np.argmax(probs))
        best_intent = str(classes[best_idx])
        conf = float(probs[best_idx])
        return IntentPrediction(
            intent=best_intent,
            confidence=round(conf, 3),
            short_reason=f"TF-IDF + LogReg probability {conf:.2f}.",
        )

    def predict(self, texts: Sequence[str]) -> List[IntentPrediction]:
        if not self.is_fitted:
            raise RuntimeError("TfidfLogRegIntentClassifier must be fitted before calling predict.")
        probs_matrix = self.pipeline.predict_proba(list(texts))
        classes = list(self.pipeline.classes_)
        results: List[IntentPrediction] = []
        for probs in probs_matrix:
            best_idx = int(np.argmax(probs))
            conf = float(probs[best_idx])
            results.append(
                IntentPrediction(
                    intent=str(classes[best_idx]),
                    confidence=round(conf, 3),
                    short_reason=f"TF-IDF + LogReg probability {conf:.2f}.",
                )
            )
        return results

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "random_seed": self.random_seed}, path)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfLogRegIntentClassifier":
        payload = joblib.load(path)
        obj = cls(random_seed=payload.get("random_seed", 42))
        obj.pipeline = payload["pipeline"]
        obj.is_fitted = True
        return obj


INTENT_SYSTEM_PROMPT = """You are an expert customer support intent classifier for AmazonHelp.
Classify the customer's message into EXACTLY ONE of the following intents:
- order_delivery: package tracking, late/missing delivery, wrong item, shipping, order cancellation
- refund_billing: refunds, return credits, duplicate/unexpected charges, gift card/billing issues
- account_login: sign-in trouble, locked/suspended account, password reset, 2FA/OTP
- technical_problem: website/app bugs, crashes, errors, Kindle/Fire TV/Alexa/Prime Video issues
- product_question: product specs, compatibility, stock/availability, warranty, how-to questions
- complaint_feedback: general dissatisfaction, service criticism, driver/agent/packaging complaints
- other: greetings, spam, unclear/ambiguous messages, or anything not fitting the above

Return ONLY a valid JSON object matching this exact schema:
{
  "intent": "<one of the 7 labels above>",
  "confidence": <float between 0.0 and 1.0>,
  "short_reason": "<1 concise sentence explaining the classification>"
}"""


def validate_intent_json(data: Dict[str, Any]) -> IntentPrediction:
    """Validate and normalize the strict JSON schema returned by the LLM intent classifier."""
    intent = str(data.get("intent", "")).strip()
    if intent not in INTENT_LABELS:
        raise LLMResponseError(f"Invalid intent '{intent}'. Must be one of {INTENT_LABELS}.")

    raw_conf = data.get("confidence")
    if raw_conf is None:
        raise LLMResponseError("Missing 'confidence' field in intent JSON.")
    try:
        conf = float(raw_conf)
    except (TypeError, ValueError) as exc:
        raise LLMResponseError(f"Invalid confidence value: {raw_conf}") from exc
    conf = max(0.0, min(1.0, conf))

    short_reason = str(data.get("short_reason", "")).strip()
    if not short_reason:
        raise LLMResponseError("Missing or empty 'short_reason' field in intent JSON.")

    return IntentPrediction(intent=intent, confidence=round(conf, 3), short_reason=short_reason)


class LLMIntentClassifier:
    """Main agent intent classifier using an LLM with strict JSON output validation."""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm = llm_client or LLMClient()

    def predict_one(self, text: str) -> IntentPrediction:
        user_prompt = f"Customer message: {text}"
        try:
            raw_json = self.llm.generate_json(INTENT_SYSTEM_PROMPT, user_prompt)
            return validate_intent_json(raw_json)
        except (LLMError, LLMResponseError) as exc:
            # Safe fallback so pipeline never crashes on malformed LLM output
            return IntentPrediction(
                intent="other",
                confidence=0.0,
                short_reason=f"Fallback to other due to LLM error: {exc}",
            )

    def predict(self, texts: Sequence[str]) -> List[IntentPrediction]:
        return [self.predict_one(t) for t in texts]
