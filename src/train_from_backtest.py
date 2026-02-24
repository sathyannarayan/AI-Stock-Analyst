"""
Train (fine-tune) the AI sentiment model from backtest outcomes and validation.
Uses BacktestReport trades: headline + net_pnl -> label (positive/negative/neutral),
then fine-tunes FinBERT-India with Hugging Face Trainer.
"""

import logging
from pathlib import Path
from typing import Any

from src.backtest import BacktestReport, BacktestTrade
from src.config_loader import load_config

logger = logging.getLogger(__name__)

# Label names must match FinBERT-India: negative, neutral, positive
LABEL_NAMES = ["negative", "neutral", "positive"]


def _get_config() -> dict[str, Any]:
    return load_config()


def trades_to_training_data(
    trades: list[BacktestTrade],
    pnl_positive_threshold: float = 0.0,
    pnl_negative_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Convert backtest trades with headlines into (text, label) for training.

    Args:
        trades: List of BacktestTrade; only those with headline are used.
        pnl_positive_threshold: net_pnl > this -> positive.
        pnl_negative_threshold: net_pnl < this -> negative; else neutral.

    Returns:
        List of {"text": str, "label": str} with label in ("negative", "neutral", "positive").
    """
    rows: list[dict[str, Any]] = []
    for t in trades:
        if not (t.headline and t.headline.strip()):
            continue
        if t.net_pnl > pnl_positive_threshold:
            label = "positive"
        elif t.net_pnl < pnl_negative_threshold:
            label = "negative"
        else:
            label = "neutral"
        rows.append({"text": t.headline.strip(), "label": label})
    return rows


def run_finetune(
    train_data: list[dict[str, Any]],
    output_dir: str | Path,
    base_model_id: str = "Vansh180/FinBERT-India-v1",
    val_ratio: float = 0.15,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    device: str | None = None,
) -> Path:
    """
    Fine-tune the sentiment model on (text, label) data. Saves to output_dir.

    Args:
        train_data: List of {"text": str, "label": str}; label in negative/neutral/positive.
        output_dir: Directory to save the fine-tuned model and tokenizer.
        base_model_id: Pretrained model to fine-tune.
        val_ratio: Fraction of data used for validation.
        epochs: Training epochs.
        batch_size: Per-device batch size.
        learning_rate: Peak learning rate.
        device: "mps", "cpu", or None for auto.

    Returns:
        Path to output_dir.
    """
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    if not train_data:
        raise ValueError("train_data is empty; need trades with headlines")

    if device is None:
        device = "mps" if (torch.backends.mps.is_available()) else "cpu"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Label id from name (FinBERT-India uses these)
    label2id = {n: i for i, n in enumerate(LABEL_NAMES)}
    id2label = {i: n for n, i in label2id.items()}

    # Split train/val
    n = len(train_data)
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_val
    train_rows = train_data[:n_train]
    val_rows = train_data[n_train:]

    train_ds = Dataset.from_list(
        [{"text": r["text"], "label": label2id[r["label"]]} for r in train_rows]
    val_ds = Dataset.from_list(
        [{"text": r["text"], "label": label2id[r["label"]]} for r in val_rows]
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)

    def tokenize(examples: dict) -> dict:
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=512,
            padding="max_length",
        )

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])
    train_ds.set_format("torch")
    val_ds.set_format("torch")

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_id,
        num_labels=len(LABEL_NAMES),
        id2label=id2label,
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        use_cpu=(device == "cpu"),
    )
    if device == "mps":
        training_args.use_cpu = False

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    trainer.train()
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    logger.info("Fine-tuned model saved to %s", output_path)
    return output_path


def train_from_report(
    report: BacktestReport,
    output_dir: str | Path | None = None,
    pnl_positive_threshold: float | None = None,
    pnl_negative_threshold: float | None = None,
    **train_kw: Any,
) -> Path:
    """
    Build training data from BacktestReport and run fine-tune.
    Uses config for output_dir and thresholds if not provided.
    """
    cfg = _get_config()
    out = output_dir or cfg.get("FINETUNED_MODEL_PATH", "models/finetuned_finbert")
    pos_th = pnl_positive_threshold if pnl_positive_threshold is not None else cfg.get("TRAIN_PNL_POSITIVE_THRESHOLD", 0.0)
    neg_th = pnl_negative_threshold if pnl_negative_threshold is not None else cfg.get("TRAIN_PNL_NEGATIVE_THRESHOLD", 0.0)

    data = trades_to_training_data(
        report.trades,
        pnl_positive_threshold=pos_th,
        pnl_negative_threshold=neg_th,
    )
    if not data:
        raise ValueError(
            "No trades with headlines in report; run backtest with signals that include 'headline'"
        )
    return run_finetune(data, output_dir=out, **train_kw)
