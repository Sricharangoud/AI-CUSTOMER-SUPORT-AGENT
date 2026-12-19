# AI Customer Support Agent

An end-to-end, laptop-runnable AI Customer Support Agent built on the Kaggle **Customer Support on Twitter** (`thoughtvector/customer-support-on-twitter`) dataset for **`AmazonHelp`**.

For each incoming customer message, the agent:
1. **Classifies intent** into 7 categories (comparing Keyword Rules, TF-IDF + Logistic Regression, and an LLM with strict JSON output).
2. **Drafts a grounded reply** using TF-IDF + cosine similarity retrieval over past resolved training conversations.
3. **Decides `auto_handle` vs `escalate`** using configurable thresholds and sensitive-topic rules, providing an **Agent Assist** handoff payload when escalated.
4. **Evaluates quality** on a 200-row human-labelled golden set with intent metrics, escalation metrics, LLM-as-judge scoring, and failure analysis.

---

## Architecture

```mermaid
flowchart LR
    A[Incoming Customer Message] --> B[Intent Classifier<br/>LLM + Strict JSON]
    A --> C[TF-IDF Retriever<br/>Top-K Past Resolved Cases]
    B --> D[Grounded Reply Drafter<br/>Prompted on Retrieved Cases Only]
    C --> D
    B --> E[Escalation Decider<br/>Thresholds + Sensitive Rules]
    C --> E
    D --> E
    E -->|All Checks Pass| F[AUTO-HANDLE<br/>Send Draft Reply]
    E -->|Triggered Rule/Threshold| G[ESCALATE TO HUMAN<br/>Agent Assist Payload]
```

---

## Setup & Reproduce in < 15 Minutes

### 1. Install dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables
```bash
cp .env.example .env
```
Edit `.env` and set `LLM_PROVIDER` (`mock`, `openai`, `gemini`, or `groq`) and the corresponding API key.
> **Note:** `LLM_PROVIDER=mock` runs completely offline with zero API cost for smoke-testing and unit tests.

### 3. Download the Kaggle dataset
1. Go to Kaggle: `https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter`
2. Download and unzip `twcs.csv`.
3. Place `twcs.csv` at `data/raw/twcs.csv`.

### 4. Prepare data & train Baseline B
```bash
# Optional: inspect top brands in twcs.csv
python scripts/prepare_data.py --inspect

# Build clean (customer -> brand) pairs and split into train.csv & eval_pool.csv
python scripts/prepare_data.py

# Train Baseline B (TF-IDF + Logistic Regression on weakly labelled train.csv)
python scripts/train_baseline.py
```

### 5. Create & label the 200-row Golden Set
```bash
python scripts/create_golden_set.py
```
This creates `data/golden/golden_template.csv` with empty `true_intent`, `should_escalate`, `ideal_reply_notes`, and `manual_reply_rating` columns.

#### How to Label `golden_template.csv`
1. Copy `data/golden/golden_template.csv` to `data/golden/golden_labeled.csv`.
2. Read the definitions in `docs/intents.md`.
3. For each of the 200 rows, fill in:
   - `true_intent`: one of `order_delivery`, `refund_billing`, `account_login`, `technical_problem`, `product_question`, `complaint_feedback`, `other`.
   - `should_escalate`: `yes` (legal/safety/fraud/abuse, refund disputes, or ambiguous/unresolvable without human intervention) or `no` (safe to auto-handle with a grounded reply/DM request).
   - `ideal_reply_notes`: short note on what a good reply must mention or avoid.
   - `manual_reply_rating` *(for at least 20 rows)*: integer `1`–`5` rating of reply quality for the LLM-as-judge sanity check.
4. Validate completeness:
```bash
python scripts/validate_golden_set.py
```

### 6. Run Evaluation & Failure Analysis
```bash
python scripts/run_evaluation.py
python scripts/run_failure_analysis.py
```
Outputs are saved to `results/metrics.json`, `results/comparison_table.csv`, `results/per_row_predictions.csv`, `results/confusion_matrix_*.png`, and `docs/failure_analysis.md`.

### 7. Launch the Demo UI & Run Tests
```bash
streamlit run app.py
pytest -v
```

---

## Project Structure

```
├── config.yaml                  # Central thresholds, brand, seed, LLM defaults
├── app.py                       # Streamlit Demo UI + Agent Assist mode
├── src/
│   ├── config.py                # YAML + .env loader
│   ├── data_prep.py             # Pair rebuilding, cleaning, deterministic split
│   ├── intents.py               # 7-intent taxonomy, Baseline A, Baseline B, LLM classifier
│   ├── retrieval.py             # TF-IDF retriever + grounded reply drafter
│   ├── llm_client.py            # Provider interface (mock/openai/gemini/groq) + cache + retries
│   ├── decision.py              # Auto-handle vs escalate logic + Agent Assist
│   ├── agent.py                 # End-to-end SupportAgent orchestrator
│   ├── evaluate.py              # Intent, escalation, LLM-as-judge, sanity check
│   └── failure_analysis.py      # Failure bucketing & markdown report generator
├── scripts/                     # CLI entrypoints for each pipeline step
├── tests/                       # pytest unit & integration tests
├── data/                        # raw/, processed/, golden/
├── results/                     # metrics.json, tables, confusion matrices
└── docs/                        # intents.md, decision_log.md, failure_analysis.md, report.md
```
