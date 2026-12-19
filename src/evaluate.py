"""Step 7: Evaluation harness for intents, escalation, LLM-as-judge, and sanity check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.agent import SupportAgent
from src.config import load_config
from src.intents import (
    INTENT_LABELS,
    KeywordIntentClassifier,
    TfidfLogRegIntentClassifier,
)
from src.llm_client import LLMClient, LLMError, LLMResponseError

JUDGE_SYSTEM_PROMPT = """You are an impartial QA evaluator for customer support replies.
Score the AI's draft reply on a 1-5 scale for each criterion:
- relevance (1-5): Does it directly address the customer's issue?
- groundedness (1-5): Does it avoid inventing refunds, prices, dates, or policies not supported by the retrieved context? (5 = completely grounded)
- tone (1-5): Is it polite, empathetic, and aligned with brand support voice?
- helpfulness (1-5): Does it move the issue toward resolution (e.g., asking for DM/order details when needed)?

Return ONLY a valid JSON object matching this exact schema:
{
  "relevance": <int 1-5>,
  "groundedness": <int 1-5>,
  "tone": <int 1-5>,
  "helpfulness": <int 1-5>,
  "short_reason": "<1 concise sentence>"
}"""


def validate_judge_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and clamp LLM-as-judge scores to 1..5."""
    keys = ["relevance", "groundedness", "tone", "helpfulness"]
    out: Dict[str, Any] = {}
    for k in keys:
        if k not in data:
            raise LLMResponseError(f"Judge JSON missing '{k}'.")
        val = int(round(float(data[k])))
        out[k] = max(1, min(5, val))
    out["short_reason"] = str(data.get("short_reason", "")).strip()
    out["avg_score"] = round(sum(out[k] for k in keys) / 4.0, 3)
    return out


def score_reply_with_judge(
    llm_client: LLMClient,
    customer_message: str,
    draft_reply: str,
    retrieved_context: str,
) -> Dict[str, Any]:
    """Score a single draft reply using the LLM-as-judge rubric."""
    user_prompt = (
        f"Customer Message:\n{customer_message}\n\n"
        f"Retrieved Context:\n{retrieved_context}\n\n"
        f"Draft Reply:\n{draft_reply}"
    )
    try:
        parsed = llm_client.generate_json(JUDGE_SYSTEM_PROMPT, user_prompt)
        res = validate_judge_json(parsed)
        res["status"] = "ok"
        res["error"] = None
        return res
    except (LLMError, LLMResponseError, ValueError, TypeError) as exc:
        return {
            "status": "llm_error",
            "error": str(exc),
            "relevance": None,
            "groundedness": None,
            "tone": None,
            "helpfulness": None,
            "avg_score": None,
            "short_reason": f"LLM_ERROR: {exc}",
        }


def compute_intent_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = INTENT_LABELS,
) -> Dict[str, Any]:
    """Compute accuracy, macro-F1, and per-intent precision/recall/F1."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    per_intent = {
        label: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_intent": per_intent,
    }


def compute_escalation_metrics(
    y_true_escalate: Sequence[bool],
    y_pred_escalate: Sequence[bool],
) -> Dict[str, Any]:
    """Compute escalation precision, recall, F1, and auto-handle rate."""
    yt = np.asarray(y_true_escalate, dtype=bool)
    yp = np.asarray(y_pred_escalate, dtype=bool)

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    auto_handle_rate = float(np.mean(~yp)) if len(yp) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "auto_handle_rate": round(auto_handle_rate, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def save_confusion_matrix_plot(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    title: str,
    out_path: Path,
    labels: Sequence[str] = INTENT_LABELS,
) -> None:
    """Render and save a confusion matrix PNG."""
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Intent",
        xlabel="Predicted Intent",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_judge_sanity_check(
    judge_scores: Sequence[float],
    manual_scores: Sequence[float],
) -> Dict[str, Any]:
    """Compare LLM-as-judge average scores with human manual ratings on a sample."""
    j = np.asarray(judge_scores, dtype=float)
    m = np.asarray(manual_scores, dtype=float)
    if len(j) == 0:
        return {"sample_size": 0, "status": "no_manual_ratings_provided"}

    mae = float(np.mean(np.abs(j - m)))
    within_1 = float(np.mean(np.abs(j - m) <= 1.0))
    exact = float(np.mean(np.round(j) == np.round(m)))
    corr = float(np.corrcoef(j, m)[0, 1]) if len(j) > 1 and np.std(j) > 0 and np.std(m) > 0 else 0.0

    return {
        "sample_size": int(len(j)),
        "mae": round(mae, 4),
        "within_1_agreement": round(within_1, 4),
        "exact_rounded_agreement": round(exact, 4),
        "pearson_r": round(corr, 4),
    }


def run_full_evaluation(
    golden_df: pd.DataFrame,
    train_df: pd.DataFrame,
    results_dir: Path,
    config: Optional[Dict[str, Any]] = None,
    llm_client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Run Baseline A, Baseline B, and Main Agent on golden_df and save all artifacts."""
    cfg = config or load_config()
    results_dir.mkdir(parents=True, exist_ok=True)
    llm = llm_client or LLMClient(config=cfg)

    texts = golden_df["customer_text"].fillna("").tolist()
    y_true_intent = golden_df["true_intent"].str.strip().tolist()
    y_true_esc = [str(v).strip().lower() == "yes" for v in golden_df["should_escalate"]]

    # 1. Baseline A
    base_a = KeywordIntentClassifier()
    preds_a = base_a.predict(texts)
    y_pred_a = [p.intent for p in preds_a]

    # 2. Baseline B (trained on train_df weak labels)
    base_b = TfidfLogRegIntentClassifier(random_seed=int(cfg["project"]["random_seed"]))
    base_b.fit(train_df["customer_text"].fillna("").tolist())
    preds_b = base_b.predict(texts)
    y_pred_b = [p.intent for p in preds_b]

    # 3. Main Agent (LLM + Retrieval + Decision + Judge)
    agent = SupportAgent(train_df=train_df, config=cfg, llm_client=llm)

    y_pred_main: List[str] = []
    main_statuses: List[str] = []
    main_confs: List[float] = []
    y_pred_esc: List[bool] = []
    reason_codes_list: List[str] = []
    draft_replies: List[str] = []
    draft_statuses: List[str] = []
    retrieved_ids_list: List[str] = []
    max_sims: List[float] = []
    judge_rows: List[Dict[str, Any]] = []

    for msg in texts:
        out = agent.handle(msg)
        y_pred_main.append(out.intent_prediction.intent)
        main_statuses.append(out.intent_prediction.status)
        main_confs.append(out.intent_prediction.confidence)
        y_pred_esc.append(out.decision_result.decision == "escalate")
        reason_codes_list.append(",".join(out.decision_result.reason_codes))
        draft_replies.append(out.draft_result.draft_reply)
        draft_statuses.append(out.draft_result.status)
        retrieved_ids_list.append(",".join(out.draft_result.retrieved_ids))
        max_sims.append(out.draft_result.max_similarity)

        if out.draft_result.status == "llm_error":
            j_score = {
                "status": "llm_error",
                "error": f"Skipped judge due to draft llm_error: {out.draft_result.error}",
                "relevance": None,
                "groundedness": None,
                "tone": None,
                "helpfulness": None,
                "avg_score": None,
                "short_reason": "Skipped due to draft llm_error.",
            }
        else:
            ctx_str = "\n".join(
                f"- {c.pair_id}: {c.brand_reply}" for c in out.draft_result.retrieved_cases
            )
            j_score = score_reply_with_judge(llm, msg, out.draft_result.draft_reply, ctx_str)
        judge_rows.append(j_score)

    intent_failed_indices = {i for i, st in enumerate(main_statuses) if st == "llm_error"}
    draft_failed_indices = {i for i, st in enumerate(draft_statuses) if st == "llm_error"}
    judge_failed_indices = {i for i, r in enumerate(judge_rows) if r.get("status") == "llm_error"}
    any_failed_indices = intent_failed_indices | draft_failed_indices | judge_failed_indices

    total_rows = len(golden_df)
    if total_rows > 0 and (len(any_failed_indices) / total_rows) > 0.05:
        raise RuntimeError(
            f"Evaluation aborted: {len(any_failed_indices)}/{total_rows} rows "
            f"({len(any_failed_indices) / total_rows:.1%}) failed with llm_error (> 5% threshold). "
            "Fix your LLM setup (API key, model name, or provider) before running evaluation."
        )

    # Compute metrics (excluding llm_error rows from Main Agent & Judge metrics)
    metrics_a = compute_intent_metrics(y_true_intent, y_pred_a)
    metrics_b = compute_intent_metrics(y_true_intent, y_pred_b)

    valid_intent_idxs = [i for i in range(total_rows) if i not in intent_failed_indices]
    y_true_main_valid = [y_true_intent[i] for i in valid_intent_idxs]
    y_pred_main_valid = [y_pred_main[i] for i in valid_intent_idxs]
    metrics_main = compute_intent_metrics(y_true_main_valid, y_pred_main_valid) if valid_intent_idxs else {
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "per_intent": {},
    }
    metrics_main["failed_rows"] = len(intent_failed_indices)
    metrics_main["evaluated_rows"] = len(valid_intent_idxs)

    esc_metrics = compute_escalation_metrics(y_true_esc, y_pred_esc)

    valid_judge_rows = [r for r in judge_rows if r.get("status") != "llm_error"]
    if valid_judge_rows:
        judge_summary = {
            "evaluated_rows": len(valid_judge_rows),
            "failed_rows": len(judge_failed_indices),
            "mean_relevance": round(float(np.mean([r["relevance"] for r in valid_judge_rows])), 3),
            "mean_groundedness": round(float(np.mean([r["groundedness"] for r in valid_judge_rows])), 3),
            "mean_tone": round(float(np.mean([r["tone"] for r in valid_judge_rows])), 3),
            "mean_helpfulness": round(float(np.mean([r["helpfulness"] for r in valid_judge_rows])), 3),
            "mean_overall": round(float(np.mean([r["avg_score"] for r in valid_judge_rows])), 3),
        }
    else:
        judge_summary = {
            "evaluated_rows": 0,
            "failed_rows": len(judge_failed_indices),
            "mean_relevance": None,
            "mean_groundedness": None,
            "mean_tone": None,
            "mean_helpfulness": None,
            "mean_overall": None,
        }

    # Judge sanity check against manual_reply_rating if present
    sanity = {"sample_size": 0, "status": "no_manual_ratings_provided"}
    if "manual_reply_rating" in golden_df.columns:
        valid_mask = golden_df["manual_reply_rating"].notna() & (
            golden_df["manual_reply_rating"].astype(str).str.strip() != ""
        )
        if valid_mask.any():
            max_n = int(cfg["evaluation"].get("judge_sanity_sample_size", 20))
            idxs = [i for i in golden_df[valid_mask].index.tolist() if i not in judge_failed_indices][:max_n]
            j_vals = [judge_rows[i]["avg_score"] for i in idxs]
            m_vals = [float(golden_df.loc[i, "manual_reply_rating"]) for i in idxs]
            sanity = compute_judge_sanity_check(j_vals, m_vals)

    # Save confusion matrices
    save_confusion_matrix_plot(
        y_true_intent, y_pred_a, "Baseline A (Keyword Rules) Confusion Matrix", results_dir / "confusion_matrix_baseline_a.png"
    )
    save_confusion_matrix_plot(
        y_true_intent, y_pred_b, "Baseline B (TF-IDF + LogReg) Confusion Matrix", results_dir / "confusion_matrix_baseline_b.png"
    )
    if valid_intent_idxs:
        save_confusion_matrix_plot(
            y_true_main_valid, y_pred_main_valid, "Main Agent (LLM) Confusion Matrix", results_dir / "confusion_matrix_main_agent.png"
        )

    # Save comparison table
    comp_df = pd.DataFrame(
        [
            {"system": "Baseline A (Keyword Rules)", "accuracy": metrics_a["accuracy"], "macro_f1": metrics_a["macro_f1"]},
            {"system": "Baseline B (TF-IDF + LogReg)", "accuracy": metrics_b["accuracy"], "macro_f1": metrics_b["macro_f1"]},
            {"system": f"Main Agent ({llm.provider})", "accuracy": metrics_main["accuracy"], "macro_f1": metrics_main["macro_f1"]},
        ]
    )
    comp_df.to_csv(results_dir / "comparison_table.csv", index=False)

    # Save per-row predictions for failure analysis
    per_row = pd.DataFrame(
        {
            "pair_id": golden_df["pair_id"],
            "customer_text": texts,
            "true_intent": y_true_intent,
            "pred_baseline_a": y_pred_a,
            "pred_baseline_b": y_pred_b,
            "pred_main": y_pred_main,
            "main_status": main_statuses,
            "draft_status": draft_statuses,
            "judge_status": [r.get("status", "ok") for r in judge_rows],
            "main_confidence": main_confs,
            "true_escalate": y_true_esc,
            "pred_escalate": y_pred_esc,
            "reason_codes": reason_codes_list,
            "max_similarity": max_sims,
            "retrieved_ids": retrieved_ids_list,
            "draft_reply": draft_replies,
            "judge_relevance": [r["relevance"] for r in judge_rows],
            "judge_groundedness": [r["groundedness"] for r in judge_rows],
            "judge_tone": [r["tone"] for r in judge_rows],
            "judge_helpfulness": [r["helpfulness"] for r in judge_rows],
            "judge_avg": [r["avg_score"] for r in judge_rows],
            "judge_reason": [r["short_reason"] for r in judge_rows],
        }
    )
    per_row.to_csv(results_dir / "per_row_predictions.csv", index=False)

    full_metrics = {
        "provider": llm.provider,
        "model": llm.model,
        "golden_rows": int(len(golden_df)),
        "total_llm_failed_rows": len(any_failed_indices),
        "reply_drafting": {
            "evaluated_rows": total_rows - len(draft_failed_indices),
            "failed_rows": len(draft_failed_indices),
        },
        "intent_classification": {
            "baseline_a": metrics_a,
            "baseline_b": metrics_b,
            "main_agent": metrics_main,
        },
        "escalation": esc_metrics,
        "reply_quality_judge": judge_summary,
        "judge_sanity_check": sanity,
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    return full_metrics
