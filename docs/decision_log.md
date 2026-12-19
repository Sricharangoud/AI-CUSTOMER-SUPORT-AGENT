# Design Decision Log

## 1. Brand Selection: `AmazonHelp`
- **Decision:** Target `AmazonHelp` as the single brand.
- **Reason:** In the Kaggle *Customer Support on Twitter* (`twcs.csv`) dataset, `AmazonHelp` is one of the highest-volume support handles and spans all core support workflows (shipping/delivery, refunds/billing, account lockouts, Kindle/Fire TV/Prime Video technical issues, product questions, and general complaints). Focusing on one brand keeps the intent taxonomy coherent and prevents cross-brand policy leakage in retrieval.
- **Configurable:** `brand_handle` can be changed in `config.yaml` or via `--brand` in `scripts/prepare_data.py`.

## 2. Seven-Intent Taxonomy
- **Decision:** Use 7 mutually exclusive intents (`order_delivery`, `refund_billing`, `account_login`, `technical_problem`, `product_question`, `complaint_feedback`, `other`).
- **Reason:** Fewer than 6 conflates distinct routing queues (e.g., billing vs. delivery); more than 8 fragments a 200-row golden set (~25–30 examples per class) and hurts macro-F1 reliability.

## 3. Data Splitting & Zero Leakage
- **Decision:** Subsample ~2,500 clean `(customer -> brand)` pairs with `random_seed=42`, then split 70% (`train.csv`) / 30% (`eval_pool.csv`).
- **Reason:** Baseline B training and the TF-IDF retrieval index read **only** `train.csv`. The 200-row golden set is sampled **only** from `eval_pool.csv`, guaranteeing zero data leakage between retrieval/training and evaluation.

## 4. Retrieval Layer: TF-IDF + Cosine Similarity
- **Decision:** Use `TfidfVectorizer(ngram_range=(1, 2), max_features=15000)` + cosine similarity over `train.csv` rather than heavy neural embedding models.
- **Reason:** Runs in milliseconds on any laptop CPU with zero GPU/VRAM requirements, has deterministic behavior, and exposes exact similarity scores for threshold tuning in `config.yaml`.

## 5. Escalation Thresholds & Sensitive-Topic Rules
- **Decision:** Combine statistical thresholds (`min_intent_confidence=0.70`, `min_retrieval_similarity=0.18`, `min_message_chars=20`) with deterministic regex/keyword rules for `legal`, `safety`, `fraud_payment`, `abusive`, and `very_negative`, plus high-risk intents (`refund_billing`).
- **Reason:** Statistical confidence alone can miss high-liability messages (e.g., product fire/injury or legal threats). Externalizing all thresholds to `config.yaml` allows rapid tuning of the precision/recall trade-off for escalation.

## 6. Provider-Agnostic `LLMClient` with Caching & Retries
- **Decision:** Wrap `openai`, `gemini`, `groq`, and an offline `mock` provider behind `LLMClient` switched by `LLM_PROVIDER` in `.env`, with SHA256 disk caching and exponential backoff retries.
- **Reason:** Prevents vendor lock-in, avoids repeated API charges during iterative evaluation, and enables offline CI/pytest runs via `mock`.
