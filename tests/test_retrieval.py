"""Tests for TF-IDF conversation retrieval and grounded reply drafting."""

import pandas as pd

from src.llm_client import LLMClient
from src.retrieval import ConversationRetriever, ReplyDrafter, build_draft_user_prompt


def test_retriever_and_drafter():
    train_df = pd.DataFrame(
        [
            {
                "pair_id": "pair_00001",
                "customer_text": "My Prime package is delayed and tracking has not updated.",
                "brand_reply": "Sorry for the delay! Please DM us your order number so we can check tracking.",
            },
            {
                "pair_id": "pair_00002",
                "customer_text": "Prime Video app keeps crashing on my Fire TV.",
                "brand_reply": "Please restart your Fire TV and check for app updates.",
            },
            {
                "pair_id": "pair_00003",
                "customer_text": "I cannot reset my account password.",
                "brand_reply": "Please DM us your email address so we can help with account recovery.",
            },
        ]
    )

    retriever = ConversationRetriever(ngram_range=(1, 2), max_features=5000).fit(train_df)
    cases = retriever.retrieve("My package tracking is delayed", top_k=2)
    assert len(cases) == 2
    assert cases[0].pair_id == "pair_00001"
    assert cases[0].similarity > cases[1].similarity

    prompt = build_draft_user_prompt("My package tracking is delayed", "order_delivery", cases)
    assert "pair_00001" in prompt
    assert "My package tracking is delayed" in prompt

    drafter = ReplyDrafter(retriever=retriever, llm_client=LLMClient(provider="mock"), top_k=2)
    draft = drafter.draft("My package tracking is delayed", "order_delivery")
    assert len(draft.draft_reply) > 0
    assert draft.retrieved_ids == [c.pair_id for c in cases]
    assert draft.max_similarity == cases[0].similarity
