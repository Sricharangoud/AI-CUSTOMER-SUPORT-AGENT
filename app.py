"""Step 9: Streamlit Demo UI with Agent Assist mode and 5 example messages."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agent import SupportAgent
from src.config import load_config, resolve_path

EXAMPLE_MESSAGES = {
    "Select an example...": "",
    "1. Late Prime package (Order / Delivery)": (
        "My Prime package was supposed to arrive yesterday and tracking hasn't updated in 3 days. "
        "Can you check what happened to my order?"
    ),
    "2. Duplicate charge (Refund / Billing - Escalates)": (
        "I was charged $14.99 twice on my credit card this morning for Prime and I want a refund immediately."
    ),
    "3. Prime Video error (Technical Problem)": (
        "Prime Video keeps crashing with error 1060 every time I try to stream a movie on my Fire TV."
    ),
    "4. Locked account (Account / Login)": (
        "My account got locked after I signed in from a new phone and the 2FA verification code never arrives."
    ),
    "5. Safety & legal threat (Escalates)": (
        "The charger I bought started smoking and burned my table! I am contacting my lawyer if this isn't fixed."
    ),
}

DEMO_FALLBACK_TRAIN = pd.DataFrame(
    [
        {
            "pair_id": "demo_001",
            "customer_text": "My package is late and tracking has not updated since Tuesday.",
            "brand_reply": "We're sorry your package is delayed! Please send us a DM with your order number so we can check the tracking status for you.",
        },
        {
            "pair_id": "demo_002",
            "customer_text": "I was charged twice for my monthly subscription.",
            "brand_reply": "We'd be happy to look into that billing charge. Please DM us your account email (no payment details) so we can review it.",
        },
        {
            "pair_id": "demo_003",
            "customer_text": "Prime Video app keeps crashing on my TV.",
            "brand_reply": "Sorry for the trouble with Prime Video! Try restarting your device and checking for app updates. If it continues, DM us your device model.",
        },
        {
            "pair_id": "demo_004",
            "customer_text": "I am locked out of my account and cannot get the OTP.",
            "brand_reply": "We understand how frustrating it is to be locked out. Please send us a DM with your name and email address so we can help with account recovery.",
        },
    ]
)


@st.cache_resource
def load_agent(provider: str) -> tuple[SupportAgent, bool, bool]:
    cfg = load_config()
    os.environ["LLM_PROVIDER"] = provider
    train_path = resolve_path(cfg["data"]["processed_dir"]) / "train.csv"
    raw_path = resolve_path(cfg["data"]["raw_path"])
    using_real_data = train_path.exists()
    raw_exists = raw_path.exists()
    train_df = pd.read_csv(train_path) if using_real_data else DEMO_FALLBACK_TRAIN
    agent = SupportAgent(train_df=train_df, config=cfg)
    return agent, using_real_data, raw_exists


def main() -> None:
    st.set_page_config(page_title="AI Customer Support Agent", layout="wide")
    st.title("AI Customer Support Agent")
    st.caption("Intent Classification • Grounded Reply Drafting • Auto-Handle vs. Human Escalation")

    with st.sidebar:
        st.header("Settings")
        default_provider = os.getenv("LLM_PROVIDER", "mock")
        providers = ["mock", "openai", "gemini", "groq"]
        idx = providers.index(default_provider) if default_provider in providers else 0
        provider = st.selectbox("LLM Provider", providers, index=idx)
        agent, using_real_data, raw_exists = load_agent(provider)
        st.caption(f"Model: `{agent.llm.model}`")
        if using_real_data:
            st.success("Retrieval index: data/processed/train.csv")
        else:
            st.warning("Using 4-row demo corpus (`data/processed/train.csv` missing).")

    if not using_real_data:
        msg_lines = [
            "**`data/processed/train.csv` is missing** — currently falling back to the 4-row demo corpus.",
        ]
        if not raw_exists:
            msg_lines.append(
                "1. Download `twcs.csv` from Kaggle (`thoughtvector/customer-support-on-twitter`) "
                "and place it at `data/raw/twcs.csv`."
            )
        msg_lines.append(
            "2. Run the data preparation commands:\n"
            "```bash\n"
            "python scripts/prepare_data.py --inspect\n"
            "python scripts/prepare_data.py\n"
            "```"
        )
        st.warning("\n\n".join(msg_lines))

    selected_example = st.selectbox("Load an example customer message:", list(EXAMPLE_MESSAGES.keys()))
    default_text = EXAMPLE_MESSAGES[selected_example]
    customer_msg = st.text_area("Customer Message", value=default_text, height=110, placeholder="Paste a customer tweet/message here...")

    if st.button("Run Agent", type="primary"):
        if not customer_msg.strip():
            st.warning("Please enter a customer message.")
            return

        result = agent.handle(customer_msg.strip())
        if result.status == "llm_error" or result.decision_result.status == "llm_error":
            st.error(f"LLM unavailable: {result.error}")
            return

        intent_p = result.intent_prediction
        draft_r = result.draft_result
        dec_r = result.decision_result

        col1, col2, col3 = st.columns(3)
        col1.metric("Detected Intent", intent_p.intent)
        col2.metric("Intent Confidence", f"{intent_p.confidence:.2f}")
        col3.metric("Max Retrieval Similarity", f"{draft_r.max_similarity:.3f}")

        st.write(f"**Intent Reason:** {intent_p.short_reason}")

        if dec_r.decision == "auto_handle":
            st.success(f"**Decision: AUTO-HANDLE** | Reason codes: `{', '.join(dec_r.reason_codes)}`")
        else:
            st.error(f"**Decision: ESCALATE TO HUMAN** | Reason codes: `{', '.join(dec_r.reason_codes)}`")

        st.subheader("Draft Reply")
        st.info(dec_r.draft_reply)

        if dec_r.decision == "escalate" and dec_r.agent_assist:
            st.subheader("Agent Assist Panel (Human Handoff)")
            st.json(
                {
                    "detected_intent": dec_r.agent_assist["detected_intent"],
                    "confidence": dec_r.agent_assist["confidence"],
                    "reason_codes": dec_r.agent_assist["reason_codes"],
                    "suggested_reply": dec_r.agent_assist["suggested_reply"],
                }
            )

        st.subheader(f"Retrieved Similar Past Cases ({len(draft_r.retrieved_cases)})")
        for case in draft_r.retrieved_cases:
            with st.expander(f"{case.pair_id} | similarity={case.similarity:.3f}"):
                st.markdown(f"**Customer:** {case.customer_text}")
                st.markdown(f"**Brand Reply:** {case.brand_reply}")


if __name__ == "__main__":
    main()
