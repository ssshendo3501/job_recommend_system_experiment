"""Tests for pipeline module."""

import pytest

from src.data.generator import DataGenerator
from src.data.splitter import DataSplitter, create_ground_truth
from src.pipeline.config import PipelineConfig
from src.pipeline.recommender import RecommendPipeline
from src.retrieval.cross_join import CrossJoinRetriever
from src.ranking.gbdt_ranker import GBDTRanker


class TestRecommendPipeline:
    """Tests for RecommendPipeline."""

    @pytest.fixture
    def sample_data(self):
        """Create sample train and test data."""
        generator = DataGenerator(seed=42)
        dataset = generator.generate(n_users=50, n_jobs=30, n_interactions=500)

        splitter = DataSplitter(seed=42)
        split = splitter.split(dataset, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)

        return split.train, split.val, split.test

    def test_fit_and_recommend(self, sample_data):
        """Test basic pipeline fit and recommend."""
        train, val, test = sample_data

        retriever = CrossJoinRetriever()
        ranker = GBDTRanker(config={"n_estimators": 10, "num_leaves": 8})

        pipeline = RecommendPipeline(
            retriever=retriever,
            ranker=ranker,
            postprocessors=[],
            retrieval_k=50,
        )

        pipeline.fit(train, val)

        # Recommend for a test user
        test_user_id = test.users[0].user_id
        recommendations = pipeline.recommend(test_user_id, n=5)

        assert len(recommendations) <= 5
        assert all(isinstance(r, str) for r in recommendations)

    def test_recommend_batch(self, sample_data):
        """Test batch recommendations."""
        train, val, test = sample_data

        retriever = CrossJoinRetriever()
        ranker = GBDTRanker(config={"n_estimators": 10, "num_leaves": 8})

        pipeline = RecommendPipeline(
            retriever=retriever,
            ranker=ranker,
            postprocessors=[],
            retrieval_k=50,
        )

        pipeline.fit(train, val)

        user_ids = [u.user_id for u in test.users[:5]]
        results = pipeline.recommend_batch(user_ids, n=5)

        assert len(results) == len(user_ids)
        for user_id in user_ids:
            assert user_id in results
            assert len(results[user_id]) <= 5

    def test_from_config(self, sample_data):
        """Test creating pipeline from config."""
        train, val, test = sample_data

        config = PipelineConfig(
            retrieval_method="cross_join",
            retrieval_k=50,
            ranking_method="gbdt",
            ranking_params={"n_estimators": 10, "num_leaves": 8},
        )

        pipeline = RecommendPipeline.from_config(config)
        pipeline.fit(train, val)

        test_user_id = test.users[0].user_id
        recommendations = pipeline.recommend(test_user_id, n=5)

        assert len(recommendations) <= 5

    def test_feature_importance(self, sample_data):
        """Test feature importance extraction from pipeline."""
        train, val, test = sample_data

        retriever = CrossJoinRetriever()
        ranker = GBDTRanker(config={"n_estimators": 10, "num_leaves": 8})

        pipeline = RecommendPipeline(
            retriever=retriever,
            ranker=ranker,
            postprocessors=[],
            retrieval_k=50,
        )

        pipeline.fit(train, val)

        importance = pipeline.get_feature_importance()

        assert importance is not None
        assert len(importance) > 0


class TestPipelineConfig:
    """Tests for PipelineConfig."""

    def test_from_dict(self):
        """Test creating config from dictionary."""
        config_dict = {
            "retrieval": {
                "method": "two_tower",
                "k": 100,
                "params": {"embedding_dim": 32},
            },
            "ranking": {
                "method": "gbdt",
                "params": {"n_estimators": 50},
            },
            "postprocess": [
                {"method": "diversity", "params": {"max_per_category": 2}},
            ],
        }

        config = PipelineConfig.from_dict(config_dict)

        assert config.retrieval_method == "two_tower"
        assert config.retrieval_k == 100
        assert config.retrieval_params["embedding_dim"] == 32
        assert config.ranking_method == "gbdt"
        assert config.ranking_params["n_estimators"] == 50
        assert len(config.postprocessors) == 1

    def test_default_values(self):
        """Test default config values."""
        config = PipelineConfig()

        assert config.retrieval_method == "cross_join"
        assert config.retrieval_k == 100
        assert config.ranking_method == "gbdt"
        assert config.exclude_seen is True
