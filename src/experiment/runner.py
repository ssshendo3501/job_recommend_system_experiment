"""Experiment runner for end-to-end experiments."""

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.data.generator import DataGenerator
from src.data.io import DatasetIO
from src.data.kaggle_loader import KaggleDataLoader
from src.data.models import Dataset
from src.data.splitter import DataSplitter, create_ground_truth
from src.evaluation.evaluator import Evaluator, EvaluationResult
from src.pipeline.config import PipelineConfig
from src.pipeline.recommender import RecommendPipeline

from .tracker import ExperimentTracker


@dataclass
class ExperimentResult:
    """Container for experiment results."""

    experiment_id: str
    config: dict[str, Any]
    metrics: dict[str, float]
    runtime_seconds: float
    timestamp: str
    feature_importance: dict[str, float] | None = None
    detailed_results: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "experiment_id": self.experiment_id,
            "config": self.config,
            "metrics": self.metrics,
            "runtime_seconds": self.runtime_seconds,
            "timestamp": self.timestamp,
            "feature_importance": self.feature_importance,
            "detailed_results": self.detailed_results,
        }

    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            f"Experiment: {self.experiment_id}",
            f"Timestamp: {self.timestamp}",
            f"Runtime: {self.runtime_seconds:.2f}s",
            "",
            "Metrics:",
        ]

        for metric, value in sorted(self.metrics.items()):
            lines.append(f"  {metric}: {value:.4f}")

        if self.feature_importance:
            lines.append("")
            lines.append("Top 10 Feature Importance:")
            sorted_fi = sorted(
                self.feature_importance.items(),
                key=lambda x: -x[1],
            )[:10]
            for name, importance in sorted_fi:
                lines.append(f"  {name}: {importance:.4f}")

        return "\n".join(lines)


class ExperimentRunner:
    """
    Run recommendation experiments from configuration files.

    Handles:
    - Data generation or loading
    - Train/val/test splitting
    - Pipeline training
    - Evaluation
    - Result tracking
    """

    def __init__(
        self,
        output_dir: str = "outputs/experiments",
        seed: int = 42,
    ):
        """
        Initialize experiment runner.

        Args:
            output_dir: Directory for experiment outputs
            seed: Random seed for reproducibility
        """
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.tracker = ExperimentTracker(output_dir)

    def run(self, config_path: str) -> ExperimentResult:
        """
        Run experiment from configuration file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            ExperimentResult containing metrics and metadata
        """
        start_time = time.time()

        # Load configuration
        config = self._load_config(config_path)
        experiment_id = self._generate_experiment_id(config)

        print(f"Starting experiment: {experiment_id}")

        # Set random seed
        seed = config.get("experiment", {}).get("seed", self.seed)
        np.random.seed(seed)

        # Prepare data
        dataset = self._prepare_data(config.get("data", {}), seed)

        # Split data
        split_config = config.get("data", {}).get("split", {})
        splitter = DataSplitter(seed=seed)
        split = splitter.split(
            dataset,
            train_ratio=split_config.get("train", 0.7),
            val_ratio=split_config.get("val", 0.15),
            test_ratio=split_config.get("test", 0.15),
            strategy=split_config.get("strategy", "random"),
        )

        print(f"Data split: {split.summary()}")

        # Build pipeline
        pipeline_config = PipelineConfig.from_dict(config)
        pipeline = RecommendPipeline.from_config(pipeline_config)

        # Train pipeline
        print("Training pipeline...")
        pipeline.fit(split.train, split.val)

        # Prepare ground truth
        gt_config = config.get("evaluation", {}).get("ground_truth", {})
        ground_truth = create_ground_truth(
            split.test,
            interaction_types=gt_config.get("interaction_types", ["apply"]),
        )

        print(f"Ground truth: {len(ground_truth)} users with relevants")

        # Evaluate
        eval_config = config.get("evaluation", {})
        evaluator = Evaluator(
            metrics=eval_config.get("metrics", ["precision", "recall", "ndcg"]),
            k_values=eval_config.get("k_values", [5, 10, 20]),
        )

        print("Evaluating...")
        eval_result = evaluator.evaluate(
            pipeline,
            split.test,
            ground_truth,
            pipeline_name=experiment_id,
        )

        runtime = time.time() - start_time

        # Get feature importance
        feature_importance = pipeline.get_feature_importance()

        # Create result
        result = ExperimentResult(
            experiment_id=experiment_id,
            config=config,
            metrics=eval_result.metrics,
            runtime_seconds=runtime,
            timestamp=datetime.now().isoformat(),
            feature_importance=feature_importance,
            detailed_results=eval_result.detailed_results,
        )

        # Save results
        self._save_result(result, config.get("output", {}))

        print(f"\nExperiment completed in {runtime:.2f}s")
        print(result.summary())

        return result

    def run_comparison(
        self,
        config_paths: list[str],
    ) -> dict[str, ExperimentResult]:
        """
        Run multiple experiments and compare results.

        Args:
            config_paths: List of configuration file paths

        Returns:
            Dictionary mapping experiment_id to ExperimentResult
        """
        results = {}

        for path in config_paths:
            try:
                result = self.run(path)
                results[result.experiment_id] = result
            except Exception as e:
                print(f"Error running {path}: {e}")
                continue

        # Print comparison
        if len(results) > 1:
            print("\n" + "=" * 70)
            print("COMPARISON")
            print("=" * 70)

            evaluator = Evaluator()
            eval_results = [
                EvaluationResult(
                    pipeline_name=r.experiment_id,
                    metrics=r.metrics,
                    k_values=[5, 10, 20],
                )
                for r in results.values()
            ]
            print(evaluator.compare(eval_results))

        return results

    def _load_config(self, config_path: str) -> dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path) as f:
            return yaml.safe_load(f)

    def _generate_experiment_id(self, config: dict[str, Any]) -> str:
        """Generate unique experiment ID."""
        base_name = config.get("experiment", {}).get("name", "experiment")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{timestamp}"

    def _prepare_data(
        self,
        data_config: dict[str, Any],
        seed: int,
    ) -> Dataset:
        """Prepare dataset based on configuration."""
        source = data_config.get("source", "generated")

        if source == "generated":
            gen_config = data_config.get("generation", {})
            generator = DataGenerator(seed=seed)
            return generator.generate(
                n_users=gen_config.get("n_users", data_config.get("n_users", 1000)),
                n_jobs=gen_config.get("n_jobs", data_config.get("n_jobs", 500)),
                n_interactions=gen_config.get(
                    "n_interactions", data_config.get("n_interactions", 10000)
                ),
            )
        elif source == "kaggle":
            kaggle_config = data_config.get("kaggle", {})
            kaggle_type = kaggle_config.get("type", "job_recommendation_challenge")

            if kaggle_type == "job_recommendation_challenge":
                return KaggleDataLoader.load_job_recommendation_challenge(
                    data_dir=kaggle_config.get("path", "data/raw/job-recommendation"),
                    max_users=kaggle_config.get("max_users"),
                    max_jobs=kaggle_config.get("max_jobs"),
                    seed=seed,
                )
            elif kaggle_type == "csv":
                return KaggleDataLoader.load_from_csv(
                    users_path=kaggle_config["users_path"],
                    jobs_path=kaggle_config["jobs_path"],
                    interactions_path=kaggle_config["interactions_path"],
                    user_id_col=kaggle_config.get("user_id_col", "user_id"),
                    job_id_col=kaggle_config.get("job_id_col", "job_id"),
                    label_col=kaggle_config.get("label_col"),
                    max_users=kaggle_config.get("max_users"),
                    max_jobs=kaggle_config.get("max_jobs"),
                    seed=seed,
                )
            else:
                raise ValueError(f"Unknown kaggle type: {kaggle_type}")
        elif source == "processed":
            processed_config = data_config.get("processed", {})
            return DatasetIO.load(
                data_dir=processed_config.get("path", "data/processed"),
                format=processed_config.get("format", "parquet"),
            )
        else:
            raise ValueError(f"Unknown data source: {source}")

    def _save_result(
        self,
        result: ExperimentResult,
        output_config: dict[str, Any],
    ) -> None:
        """Save experiment result."""
        # Save config
        self.tracker.save_config(result.experiment_id, result.config)

        # Save metrics
        self.tracker.save_metrics(
            result.experiment_id,
            result.metrics,
            result.runtime_seconds,
        )

        # Save feature importance if available
        if result.feature_importance:
            self.tracker.save_feature_importance(
                result.experiment_id,
                result.feature_importance,
            )

        exp_dir = self.tracker.output_dir / result.experiment_id
        print(f"Results saved to: {exp_dir}")
