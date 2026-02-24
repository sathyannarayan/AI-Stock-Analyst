"""
AI Sentiment Engine using FinBERT-India for Indian financial news.
Uses Apple Silicon (MPS) when available, else CPU.
Maps model labels to 1 (Buy), -1 (Sell), 0 (Hold).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import pipeline

from src.config_loader import load_config

# Model output labels (FinBERT-India): positive, negative, neutral
LABEL_TO_SIGNAL = {
    "positive": 1,   # Buy
    "negative": -1,  # Sell
    "neutral": 0,    # Hold
}


@dataclass
class SentimentResult:
    """Per-text sentiment output."""

    signal: int   # 1 = Buy, -1 = Sell, 0 = Hold
    label: str    # Raw label from model (e.g. "positive")
    score: float  # Confidence in [0, 1]


def _get_device() -> str:
    """Use MPS on Apple Silicon if available, else CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_config() -> dict[str, Any]:
    return load_config()


def get_sentiment_pipeline(
    model_id: str | None = None,
    device: str | None = None,
) -> Any:
    """
    Create and return a transformers text-classification pipeline.
    Uses fine-tuned model from config FINETUNED_MODEL_PATH if set and path exists,
    else Vansh180/FinBERT-India-v1.

    Args:
        model_id: Hugging Face model id or local path. Overrides config if provided.
        device: Override device ("mps", "cpu", or None for auto).

    Returns:
        Pipeline instance.
    """
    if device is None:
        device = _get_device()
    if model_id is None:
        cfg = _get_config()
        finetuned = (cfg.get("FINETUNED_MODEL_PATH") or "").strip()
        if finetuned and Path(finetuned).exists():
            model_id = finetuned
        else:
            model_id = "Vansh180/FinBERT-India-v1"
    pipeline_device: int | torch.device = (
        torch.device("mps") if device == "mps" else -1
    )
    return pipeline(
        "text-classification",
        model=model_id,
        device=pipeline_device,
        top_k=1,
    )


def _normalize_label(label: str) -> str:
    """Map model label to our known keys (lowercase)."""
    return (label or "").strip().lower()


def _score_from_output(out: list[dict[str, Any]]) -> float:
    """Extract single-label confidence from pipeline output."""
    if not out:
        return 0.0
    first = out[0]
    return float(first.get("score", 0.0))


def _label_from_output(out: list[dict[str, Any]]) -> str:
    """Extract label string from pipeline output."""
    if not out:
        return "neutral"
    return _normalize_label(str(out[0].get("label", "neutral")))


def analyze_sentiment(
    texts: list[str],
    pipe: Any | None = None,
    device: str | None = None,
) -> list[SentimentResult]:
    """
    Run sentiment on a list of texts. Labels mapped to 1 (Buy), -1 (Sell), 0 (Hold).

    Args:
        texts: List of headline (or any) strings.
        pipe: Reuse existing pipeline; if None, creates one.
        device: Device for new pipeline; ignored if pipe is provided.

    Returns:
        List of SentimentResult in same order as texts.
    """
    if not texts:
        return []

    if pipe is None:
        pipe = get_sentiment_pipeline(device=device)

    raw_outputs = pipe(texts, truncation=True, max_length=512)
    results: list[SentimentResult] = []

    for out in raw_outputs:
        # Pipeline may return list of dicts per input when top_k>1; we use top_k=1
        if isinstance(out, list):
            item = out[0] if out else {}
        else:
            item = out
        label_raw = _normalize_label(str(item.get("label", "neutral")))
        score = float(item.get("score", 0.0))
        signal = LABEL_TO_SIGNAL.get(label_raw, 0)
        results.append(
            SentimentResult(signal=signal, label=label_raw, score=score)
        )

    return results


def filter_by_confidence(
    results: list[SentimentResult],
    threshold: float | None = None,
) -> list[tuple[int, SentimentResult]]:
    """
    Return (index, result) pairs where result.score >= threshold.
    Uses CONFIDENCE_THRESHOLD from config if threshold is None.
    """
    cfg = _get_config()
    min_score = threshold if threshold is not None else cfg["CONFIDENCE_THRESHOLD"]
    return [(i, r) for i, r in enumerate(results) if r.score >= min_score]
