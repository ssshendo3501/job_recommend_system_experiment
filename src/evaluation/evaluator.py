"""Evaluator for recommendation systems."""

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING, Protocol

import numpy as np

from src.data.models import Dataset

from .metrics import METRICS_REGISTRY

if TYPE_CHECKING:
    from src.pipeline.recommender import RecommendPipeline


class RecommenderProtocol(Protocol):
    """Protocol for recommender objects."""

    def recommend_batch(
        self,
        user_ids: list[str],
        n: int,
        exclude_seen: bool,
    ) -> dict[str, list[str]]:
        ...


@dataclass
class EvaluationResult:
    """Container for evaluation results."""

    pipeline_name: str
    metrics: dict[str, float]
    k_values: list[int]
    detailed_results: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "pipeline_name": self.pipeline_name,
            "metrics": self.metrics,
            "k_values": self.k_values,
            "detailed_results": self.detailed_results,
        }

    def summary(self) -> str:
        """Generate summary string."""
        lines = [f"Evaluation Results for: {self.pipeline_name}"]
        lines.append("-" * 50)

        for metric, value in sorted(self.metrics.items()):
            lines.append(f"  {metric}: {value:.4f}")

        return "\n".join(lines)


class Evaluator:
    """
    Evaluator for recommendation pipelines.

    Calculates various metrics at different K values.
    """

    def __init__(
        self,
        metrics: list[str] | None = None,
        k_values: list[int] | None = None,
    ):
        """
        Initialize evaluator.

        Args:
            metrics: List of metrics to compute (default: precision, recall, ndcg)
            k_values: List of K values to evaluate at (default: [5, 10, 20])
        """
        self.metrics = metrics or ["precision", "recall", "ndcg"]
        self.k_values = k_values or [5, 10, 20]

        # Validate metrics
        for metric in self.metrics:
            if metric not in METRICS_REGISTRY:
                raise ValueError(
                    f"Unknown metric: {metric}. "
                    f"Available: {list(METRICS_REGISTRY.keys())}"
                )

    def evaluate(
        self,
        pipeline: RecommenderProtocol,
        test_dataset: Dataset,
        ground_truth: dict[str, list[str]],
        pipeline_name: str = "pipeline",
    ) -> EvaluationResult:
        """
        Evaluate a pipeline on test data.

        Args:
            pipeline: Fitted recommendation pipeline
            test_dataset: Test dataset
            ground_truth: Dict mapping user_id to relevant job_ids
            pipeline_name: Name for this pipeline (for reporting)

        Returns:
            EvaluationResult containing all metrics
        """
        # Get all test users
        user_ids = list(ground_truth.keys())

        # Generate recommendations for all test users
        max_k = max(self.k_values)
        recommendations = pipeline.recommend_batch(
            user_ids,
            n=max_k,
            exclude_seen=False,  # Don't exclude seen for fair evaluation
        )

        # Calculate metrics
        results: dict[str, float] = {}
        detailed: dict[str, Any] = {}

        all_job_ids = test_dataset.get_all_job_ids()

        for metric_name in self.metrics:
            metric_fn = METRICS_REGISTRY[metric_name]

            for k in self.k_values:
                key = f"{metric_name}@{k}"

                if metric_name in ("map", "coverage", "hit_rate", "mrr"):
                    # Aggregate metrics
                    if metric_name == "coverage":
                        value = metric_fn(recommendations, all_job_ids, k)
                    else:
                        value = metric_fn(recommendations, ground_truth, k)
                else:
                    # Per-user metrics (average across users)
                    scores = []
                    for user_id in user_ids:
                        rec = recommendations.get(user_id, [])
                        rel = ground_truth.get(user_id, [])
                        if rel:  # Only include users with relevant items
                            score = metric_fn(rec, rel, k)
                            scores.append(score)

                    value = float(np.mean(scores)) if scores else 0.0

                results[key] = value

        # Store detailed per-user results
        detailed["n_users"] = len(user_ids)
        detailed["n_users_with_relevants"] = sum(
            1 for uid in user_ids if ground_truth.get(uid)
        )

        return EvaluationResult(
            pipeline_name=pipeline_name,
            metrics=results,
            k_values=self.k_values,
            detailed_results=detailed,
        )

    def compare(
        self,
        results: list[EvaluationResult],
    ) -> str:
        """
        Generate comparison table for multiple evaluation results.

        Args:
            results: List of EvaluationResult objects

        Returns:
            Formatted comparison string
        """
        if not results:
            return "No results to compare"

        lines = ["Comparison Results"]
        lines.append("=" * 70)

        # Get all metrics
        all_metrics = set()
        for r in results:
            all_metrics.update(r.metrics.keys())

        all_metrics = sorted(all_metrics)

        # Header
        header = "Metric".ljust(20)
        for r in results:
            header += r.pipeline_name[:15].center(15)
        lines.append(header)
        lines.append("-" * 70)

        # Rows
        for metric in all_metrics:
            row = metric.ljust(20)
            for r in results:
                value = r.metrics.get(metric, 0.0)
                row += f"{value:.4f}".center(15)
            lines.append(row)

        return "\n".join(lines)
