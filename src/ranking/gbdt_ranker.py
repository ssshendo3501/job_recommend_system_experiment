"""GBDT-based ranker using LightGBM."""

from typing import Any

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from .base import BaseRanker
from .registry import RankerRegistry


@RankerRegistry.register("gbdt")
class GBDTRanker(BaseRanker):
    """
    GBDT ranker using LightGBM for binary classification.

    Features:
    - Binary classification objective (positive = apply)
    - Early stopping with validation set
    - Feature importance extraction
    """

    @property
    def name(self) -> str:
        return "gbdt"

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize GBDT ranker.

        Config options:
            num_leaves: int - Number of leaves per tree (default: 31)
            learning_rate: float - Learning rate (default: 0.1)
            n_estimators: int - Number of boosting iterations (default: 100)
            max_depth: int - Max tree depth (default: -1, no limit)
            min_child_samples: int - Min samples per leaf (default: 20)
            subsample: float - Row subsample ratio (default: 0.8)
            colsample_bytree: float - Column subsample ratio (default: 0.8)
            reg_alpha: float - L1 regularization (default: 0.0)
            reg_lambda: float - L2 regularization (default: 0.0)
            early_stopping_rounds: int - Early stopping patience (default: 10)
            verbose: int - Verbosity level (default: -1)
        """
        super().__init__(config)

        if not HAS_LIGHTGBM:
            raise ImportError(
                "LightGBM is required for GBDTRanker. "
                "Install with: pip install lightgbm"
            )

        self._model: lgb.LGBMClassifier | None = None
        self._feature_names: list[str] = []

        # Extract LightGBM parameters
        self._lgb_params = {
            "num_leaves": self.config.get("num_leaves", 31),
            "learning_rate": self.config.get("learning_rate", 0.1),
            "n_estimators": self.config.get("n_estimators", 100),
            "max_depth": self.config.get("max_depth", -1),
            "min_child_samples": self.config.get("min_child_samples", 20),
            "subsample": self.config.get("subsample", 0.8),
            "colsample_bytree": self.config.get("colsample_bytree", 0.8),
            "reg_alpha": self.config.get("reg_alpha", 0.0),
            "reg_lambda": self.config.get("reg_lambda", 0.0),
            "random_state": self.config.get("random_state", 42),
            "verbose": self.config.get("verbose", -1),
            "n_jobs": self.config.get("n_jobs", -1),
        }

        self._early_stopping_rounds = self.config.get("early_stopping_rounds", 10)

    def fit(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        val_features: pd.DataFrame | None = None,
        val_labels: pd.Series | None = None,
    ) -> "GBDTRanker":
        """
        Fit GBDT model on training data.
        """
        # Remove ID columns if present
        train_cols = [c for c in features.columns if c not in ("user_id", "job_id")]
        X_train = features[train_cols]
        y_train = labels

        self._feature_names = train_cols

        # Initialize model
        self._model = lgb.LGBMClassifier(**self._lgb_params)

        # Prepare validation data
        eval_set = None
        callbacks = None

        if val_features is not None and val_labels is not None:
            X_val = val_features[train_cols]
            eval_set = [(X_val, val_labels)]
            callbacks = [
                lgb.early_stopping(
                    stopping_rounds=self._early_stopping_rounds,
                    verbose=self._lgb_params.get("verbose", -1) >= 0,
                ),
            ]

        # Fit model
        self._model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            callbacks=callbacks,
        )

        self.is_fitted = True
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Predict probability of positive class (apply).
        """
        if not self.is_fitted or self._model is None:
            raise ValueError("Ranker not fitted. Call fit() first.")

        # Use only training columns
        X = features[self._feature_names]

        # Return probability of positive class
        probs = self._model.predict_proba(X)
        return probs[:, 1]

    def get_feature_importance(self) -> dict[str, float] | None:
        """
        Get feature importance from trained model.
        """
        if not self.is_fitted or self._model is None:
            return None

        importance = self._model.feature_importances_
        return dict(zip(self._feature_names, importance))

    def get_best_iteration(self) -> int | None:
        """Get best iteration from early stopping."""
        if self._model is None:
            return None
        return getattr(self._model, "best_iteration_", None)
