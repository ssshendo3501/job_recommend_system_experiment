"""Evaluation module for recommendation metrics."""

from .metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    coverage,
    METRICS_REGISTRY,
)
from .evaluator import Evaluator, EvaluationResult

__all__ = [
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
    "map_at_k",
    "coverage",
    "METRICS_REGISTRY",
    "Evaluator",
    "EvaluationResult",
]
