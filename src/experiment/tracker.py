"""Experiment tracking utilities."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


class ExperimentTracker:
    """
    Track experiment results and save to files.

    Supports local file storage with JSON/YAML output.
    Designed for future extension to MLflow or other backends.
    """

    def __init__(
        self,
        output_dir: str = "outputs/experiments",
        backend: str = "local",
    ):
        """
        Initialize experiment tracker.

        Args:
            output_dir: Directory to save experiment outputs
            backend: Storage backend ('local' or 'mlflow' in future)
        """
        self.output_dir = Path(output_dir)
        self.backend = backend
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_experiment_dir(self, experiment_id: str) -> Path:
        """Create and return experiment directory."""
        exp_dir = self.output_dir / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        return exp_dir

    def save_config(self, experiment_id: str, config: dict[str, Any]) -> None:
        """Save experiment configuration."""
        exp_dir = self.create_experiment_dir(experiment_id)
        config_path = exp_dir / "config.yaml"

        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    def save_metrics(
        self,
        experiment_id: str,
        metrics: dict[str, float],
        runtime_seconds: float | None = None,
    ) -> None:
        """Save experiment metrics."""
        exp_dir = self.create_experiment_dir(experiment_id)
        metrics_path = exp_dir / "metrics.json"

        data = {
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }
        if runtime_seconds is not None:
            data["runtime_seconds"] = runtime_seconds

        with open(metrics_path, "w") as f:
            json.dump(data, f, indent=2)

    def save_predictions(
        self,
        experiment_id: str,
        predictions: dict[str, list[str]],
    ) -> None:
        """Save recommendation predictions."""
        exp_dir = self.create_experiment_dir(experiment_id)
        predictions_path = exp_dir / "predictions.json"

        with open(predictions_path, "w") as f:
            json.dump(predictions, f, indent=2)

    def save_feature_importance(
        self,
        experiment_id: str,
        importance: dict[str, float],
    ) -> None:
        """Save feature importance."""
        exp_dir = self.create_experiment_dir(experiment_id)
        importance_path = exp_dir / "feature_importance.json"

        # Convert numpy types to Python native types and sort by importance
        sorted_importance = dict(
            sorted(
                ((k, float(v)) for k, v in importance.items()),
                key=lambda x: -x[1],
            )
        )

        with open(importance_path, "w") as f:
            json.dump(sorted_importance, f, indent=2)

    def load_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Load experiment data."""
        exp_dir = self.output_dir / experiment_id

        if not exp_dir.exists():
            raise ValueError(f"Experiment not found: {experiment_id}")

        result: dict[str, Any] = {"experiment_id": experiment_id}

        # Load config
        config_path = exp_dir / "config.yaml"
        if config_path.exists():
            with open(config_path) as f:
                result["config"] = yaml.safe_load(f)

        # Load metrics
        metrics_path = exp_dir / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                result["metrics"] = json.load(f)

        # Load feature importance
        importance_path = exp_dir / "feature_importance.json"
        if importance_path.exists():
            with open(importance_path) as f:
                result["feature_importance"] = json.load(f)

        return result

    def list_experiments(self) -> list[str]:
        """List all experiment IDs."""
        if not self.output_dir.exists():
            return []

        return [
            d.name
            for d in self.output_dir.iterdir()
            if d.is_dir() and (d / "config.yaml").exists()
        ]
