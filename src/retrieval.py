"""TF-IDF conversation retrieval and grounded reply drafting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.llm_client import LLMClient, LLMError


@dataclass
class RetrievedCase:
    """A past resolved customer-brand conversation retrieved for grounding."""

    pair_id: str
    customer_text: str
    brand_reply: str
    similarity: float


@dataclass
class DraftResult:
    """Grounded reply draft and provenance metadata."""

    draft_reply: str
    retrieved_cases: List[RetrievedCase]
    retrieved_ids: List[str]
    max_similarity: float
    status: str = "ok"
    error: Optional[str] = None


class ConversationRetriever:
    """TF-IDF + cosine similarity retriever over past resolved training conversations."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: int = 15000,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            stop_words="english",
        )
        self._records: List[Dict[str, str]] = []
        self._matrix: Any = None

    def fit(self, train_df: pd.DataFrame) -> "ConversationRetriever":
        """Build the retrieval index strictly from the training split."""
        required = {"pair_id", "customer_text", "brand_reply"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"train_df missing required columns: {missing}")

        clean_df = train_df.dropna(subset=["customer_text", "brand_reply"]).copy()
        self._records = [
            {
                "pair_id": str(row["pair_id"]),
                "customer_text": str(row["customer_text"]),
                "brand_reply": str(row["brand_reply"]),
            }
            for _, row in clean_df.iterrows()
        ]
        if not self._records:
            raise ValueError("Cannot fit ConversationRetriever on empty training data.")

        texts = [r["customer_text"] for r in self._records]
        self._matrix = self.vectorizer.fit_transform(texts)
        return self

    def retrieve(self, query: str, top_k: int = 4) -> List[RetrievedCase]:
        """Retrieve top_k most similar past conversations."""
        if self._matrix is None or not self._records:
            raise RuntimeError("ConversationRetriever must be fitted before calling retrieve.")

        if not query or not query.strip():
            return []

        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix).flatten()
        k = min(top_k, len(self._records))
        top_indices = np.argsort(sims)[::-1][:k]

        cases: List[RetrievedCase] = []
        for idx in top_indices:
            rec = self._records[int(idx)]
            cases.append(
                RetrievedCase(
                    pair_id=rec["pair_id"],
                    customer_text=rec["customer_text"],
                    brand_reply=rec["brand_reply"],
                    similarity=round(float(sims[int(idx)]), 4),
                )
            )
        return cases


DRAFT_SYSTEM_PROMPT = """You are a helpful, concise customer support agent for AmazonHelp.
Draft a reply to the customer using ONLY the retrieved past resolved conversations and the customer's message below.

Strict grounding rules:
1. Match the brand's polite, empathetic, concise support tone.
2. NEVER invent or promise refunds, dollar amounts, prices, compensation, or delivery dates that are not explicitly stated in the context.
3. When account, order, or tracking details are missing, politely ask the customer to send a DM or share their details (without asking for passwords or full payment card numbers).
4. Do not mention internal IDs or say "according to retrieved examples". Write a ready-to-send customer reply."""


def build_draft_user_prompt(
    customer_message: str,
    intent: str,
    retrieved_cases: Sequence[RetrievedCase],
) -> str:
    """Format the retrieved cases and customer message into the drafting prompt."""
    examples_block = []
    for i, case in enumerate(retrieved_cases, start=1):
        examples_block.append(
            f"[Example {i} | id={case.pair_id} | sim={case.similarity:.3f}]\n"
            f"Customer: {case.customer_text}\n"
            f"Brand Reply: {case.brand_reply}"
        )
    context_str = "\n\n".join(examples_block) if examples_block else "No similar past examples found."
    return (
        f"Detected Intent: {intent}\n\n"
        f"Retrieved Past Conversations:\n{context_str}\n\n"
        f"Current Customer Message:\n{customer_message}\n\n"
        "Draft Reply:"
    )


class ReplyDrafter:
    """Drafts grounded customer support replies using retrieved examples and an LLM."""

    def __init__(
        self,
        retriever: ConversationRetriever,
        llm_client: Optional[LLMClient] = None,
        top_k: int = 4,
    ) -> None:
        self.retriever = retriever
        self.llm = llm_client or LLMClient()
        self.top_k = top_k

    def draft(self, customer_message: str, intent: str) -> DraftResult:
        """Retrieve similar cases and draft a grounded reply."""
        cases = self.retriever.retrieve(customer_message, top_k=self.top_k)
        retrieved_ids = [c.pair_id for c in cases]
        max_sim = max((c.similarity for c in cases), default=0.0)

        user_prompt = build_draft_user_prompt(customer_message, intent, cases)
        try:
            reply_text = self.llm.generate(DRAFT_SYSTEM_PROMPT, user_prompt, json_mode=False).strip()
        except LLMError as exc:
            return DraftResult(
                draft_reply="",
                retrieved_cases=cases,
                retrieved_ids=retrieved_ids,
                max_similarity=round(max_sim, 4),
                status="llm_error",
                error=str(exc),
            )

        return DraftResult(
            draft_reply=reply_text,
            retrieved_cases=cases,
            retrieved_ids=retrieved_ids,
            max_similarity=round(max_sim, 4),
            status="ok",
        )
