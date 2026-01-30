"""Tests for ranking module."""

import pytest
import pandas as pd
import numpy as np

from src.data.generator import DataGenerator
from src.data.features import FeatureBuilder
from src.ranking.gbdt_ranker import GBDTRanker
from src.ranking.registry import RankerRegistry


class TestGBDTRanker:
    """Tests for GBDTRanker."""

    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        generator = DataGenerator(seed=42)
        dataset = generator.generate(n_users=50, n_jobs=30, n_interactions=500)

        builder = FeatureBuilder(dataset)
        features, labels = builder.build_training_data()

        return features, labels

    def test_fit_and_predict(self, sample_data):
        """Test basic fit and predict."""
        features, labels = sample_data

        ranker = GBDTRanker(
            config={
                "n_estimators": 10,
                "num_leaves": 8,
            }
        )

        # Remove ID columns
        train_cols = [c for c in features.columns if c not in ("user_id", "job_id")]
        X = features[train_cols]

        ranker.fit(X, labels)

        predictions = ranker.predict(X)

        assert len(predictions) == len(labels)
        assert all(0 <= p <= 1 for p in predictions)

    def test_feature_importance(self, sample_data):
        """Test feature importance extraction."""
        features, labels = sample_data

        ranker = GBDTRanker(
            config={
                "n_estimators": 10,
                "num_leaves": 8,
            }
        )

        train_cols = [c for c in features.columns if c not in ("user_id", "job_id")]
        X = features[train_cols]

        ranker.fit(X, labels)

        importance = ranker.get_feature_importance()

        assert importance is not None
        assert len(importance) == len(train_cols)
        assert all(v >= 0 for v in importance.values())

    def test_rank(self, sample_data):
        """Test ranking functionality."""
        features, labels = sample_data

        ranker = GBDTRanker(
            config={
                "n_estimators": 10,
                "num_leaves": 8,
            }
        )

        train_cols = [c for c in features.columns if c not in ("user_id", "job_id")]
        X = features[train_cols]

        ranker.fit(X, labels)

        # Create job IDs for ranking
        job_ids = [f"job_{i}" for i in range(len(X))]

        ranked = ranker.rank(X, job_ids)

        assert len(ranked) == len(job_ids)
        # Check sorted by score descending
        scores = [score for _, score in ranked]
        assert scores == sorted(scores, reverse=True)


class TestRankerRegistry:
    """Tests for RankerRegistry."""

    def test_list_available(self):
        """Test listing available rankers."""
        available = RankerRegistry.list_available()
        assert "gbdt" in available

    def test_get_ranker(self):
        """Test getting ranker by name."""
        ranker = RankerRegistry.get("gbdt")
        assert isinstance(ranker, GBDTRanker)

    def test_get_unknown_ranker(self):
        """Test getting unknown ranker raises error."""
        with pytest.raises(ValueError):
            RankerRegistry.get("unknown_ranker")
