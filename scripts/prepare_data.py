"""CLI script for Step 1: Inspect brands and prepare processed train/eval_pool splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path
from src.data_prep import inspect_brands, prepare_and_save_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Customer Support on Twitter dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--inspect", action="store_true", help="Print top brands in twcs.csv and exit")
    parser.add_argument("--top-n", type=int, default=15, help="Number of brands to display when inspecting")
    parser.add_argument("--brand", type=str, default=None, help="Override brand_handle from config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = resolve_path(cfg["data"]["raw_path"])

    if args.inspect:
        if not raw_path.exists():
            print(f"Error: {raw_path} not found. Place twcs.csv in data/raw/ first.", file=sys.stderr)
            sys.exit(1)
        top_brands = inspect_brands(raw_path, top_n=args.top_n)
        print(top_brands.to_string(index=False))
        return

    brand_handle = args.brand or cfg["data"]["brand_handle"]
    stats = prepare_and_save_data(
        raw_path=raw_path,
        processed_dir=resolve_path(cfg["data"]["processed_dir"]),
        brand_handle=brand_handle,
        subsample_size=cfg["data"]["subsample_size"],
        train_ratio=cfg["data"]["train_ratio"],
        min_customer_chars=cfg["data"]["min_customer_chars"],
        max_customer_chars=cfg["data"]["max_customer_chars"],
        random_seed=cfg["project"]["random_seed"],
    )
    print("Data preparation complete:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
