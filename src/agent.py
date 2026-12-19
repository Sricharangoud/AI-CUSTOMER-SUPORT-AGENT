"""End-to-end AI Customer Support Agent pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from src.config import load_config, resolve_path
from src.decision import DecisionResult, EscalationDecider
from src.intents import IntentPrediction, LLMIntentClassifier
from src.llm_client import LLMClient
from src.retrieval import ConversationRetriever, DraftResult, ReplyDrafter


@dataclass
class AgentOutput:
    """Complete structured output from SupportAgent.handle()."""

    customer_message: str
    intent_prediction: IntentPrediction
    draft_result: DraftResult
    decision_result: DecisionResult
    status: str = "ok"
    error: Optional[str] = None


class SupportAgent:
    """Orchestrates intent classification, retrieval-grounded drafting, and escalation."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self.cfg = config or load_config()
        self.llm = llm_client or LLMClient(config=self.cfg)

        r_cfg = self.cfg.get("retrieval", {})
        ngram = tuple(r_cfg.get("ngram_range", [1, 2]))
        max_feat = int(r_cfg.get("max_features", 15000))
        top_k = int(r_cfg.get("top_k", 4))

        self.retriever = ConversationRetriever(ngram_range=(ngram[0], ngram[1]), max_features=max_feat)
        self.retriever.fit(train_df)

        self.intent_classifier = LLMIntentClassifier(llm_client=self.llm)
        self.drafter = ReplyDrafter(retriever=self.retriever, llm_client=self.llm, top_k=top_k)
        self.decider = EscalationDecider(config=self.cfg)

    @classmethod
    def from_processed_dir(
        cls,
        processed_dir: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> "SupportAgent":
        cfg = config or load_config()
        p_dir = resolve_path(processed_dir or cfg["data"]["processed_dir"])
        train_path = p_dir / "train.csv"
        if not train_path.exists():
            raise FileNotFoundError(f"Training split not found at {train_path}. Run scripts/prepare_data.py first.")
        train_df = pd.read_csv(train_path)
        return cls(train_df=train_df, config=cfg, llm_client=llm_client)

    def handle(self, customer_message: str) -> AgentOutput:
        """Process a single incoming customer message."""
        intent_pred = self.intent_classifier.predict_one(customer_message)
        draft_res = self.drafter.draft(customer_message, intent_pred.intent or "other")
        dec_res = self.decider.decide(customer_message, intent_pred, draft_res)
        return AgentOutput(
            customer_message=customer_message,
            intent_prediction=intent_pred,
            draft_result=draft_res,
            decision_result=dec_res,
            status=dec_res.status,
            error=dec_res.error,
        )
