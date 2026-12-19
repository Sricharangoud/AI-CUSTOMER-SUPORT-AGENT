"""Train and save Baseline B (TF-IDF + Logistic Regression) on the processed training split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path
from src.intents import KeywordIntentClassifier, TfidfLogRegIntentClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Baseline B intent classifier on train.csv.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    train_path = processed_dir / "train.csv"
    if not train_path.exists():
        print(f"Error: {train_path} not found. Run scripts/prepare_data.py first.", file=sys.stderr)
        sys.exit(1)

    train_df = pd.read_csv(train_path)
    texts = train_df["customer_text"].fillna("").tolist()

    weak_preds = KeywordIntentClassifier().predict(texts)
    weak_labels = [p.intent for p in weak_preds]

    clf = TfidfLogRegIntentClassifier(random_seed=cfg["project"]["random_seed"])
    clf.fit(texts, weak_labels)

    model_path = processed_dir / "baseline_b.joblib"
    clf.save(model_path)

    dist = pd.Series(weak_labels).value_counts().to_dict()
    print(f"Saved Baseline B model to {model_path}")
    print(f"Weak-label training distribution ({len(texts)} rows): {dist}")


if __name__ == "__main__":
    main()
