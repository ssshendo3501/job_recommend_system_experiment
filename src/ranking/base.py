"""Base class for ranking algorithms."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BaseRanker(ABC):
    """
    Abstract base class for ranking models.

    Ranking is the second stage of the recommendation pipeline,
    responsible for scoring and ordering candidates retrieved
    in the first stage.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize ranker.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.is_fitted = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of this ranker."""
        pass

    @abstractmethod
    def fit(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        val_features: pd.DataFrame | None = None,
        val_labels: pd.Series | None = None,
    ) -> "BaseRanker":
        """
        Fit the ranker on training data.

        Args:
            features: Training features (may include user_id, job_id columns)
            labels: Training labels (0 or 1)
            val_features: Validation features (optional)
            val_labels: Validation labels (optional)

        Returns:
            self for method chaining
        """
        pass

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Predict scores for user-job pairs.

        Args:
            features: Features for prediction

        Returns:
            Array of scores (higher = more relevant)
        """
        pass

    def rank(
        self,
        features: pd.DataFrame,
        job_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """
        Rank jobs by predicted score.

        Args:
            features: Features for each user-job pair
            job_ids: List of job IDs (if not in features)

        Returns:
            List of (job_id, score) tuples, sorted by score descending
        """
        scores = self.predict(features)

        if job_ids is None:
            if "job_id" in features.columns:
                job_ids = features["job_id"].tolist()
            else:
                raise ValueError("job_ids must be provided or present in features")

        ranked = sorted(zip(job_ids, scores), key=lambda x: -x[1])
        return ranked

    def get_feature_importance(self) -> dict[str, float] | None:
        """
        Get feature importance if available.

        Returns:
            Dictionary mapping feature names to importance scores, or None
        """
        return None
