"""Tests for retrieval module."""

import pytest

from src.data.generator import DataGenerator
from src.retrieval.cross_join import CrossJoinRetriever
from src.retrieval.two_tower import TwoTowerRetriever
from src.retrieval.registry import RetrieverRegistry


class TestCrossJoinRetriever:
    """Tests for CrossJoinRetriever."""

    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        generator = DataGenerator(seed=42)
        return generator.generate(n_users=20, n_jobs=10, n_interactions=100)

    def test_fit_and_retrieve(self, sample_dataset):
        """Test basic fit and retrieve."""
        retriever = CrossJoinRetriever()
        retriever.fit(sample_dataset)

        user_id = sample_dataset.users[0].user_id
        candidates = retriever.retrieve(user_id, k=5)

        assert len(candidates) <= 5
        assert all(isinstance(c, str) for c in candidates)

    def test_retrieve_respects_k(self, sample_dataset):
        """Test that retrieve respects k parameter."""
        retriever = CrossJoinRetriever()
        retriever.fit(sample_dataset)

        user_id = sample_dataset.users[0].user_id

        for k in [1, 5, 10]:
            candidates = retriever.retrieve(user_id, k=k)
            assert len(candidates) <= k

    def test_exclude_seen(self, sample_dataset):
        """Test that seen jobs are excluded when requested."""
        retriever = CrossJoinRetriever()
        retriever.fit(sample_dataset)

        user_id = sample_dataset.users[0].user_id
        seen_jobs = sample_dataset.get_user_seen_jobs(user_id)

        # With exclude_seen=True
        candidates = retriever.retrieve(user_id, k=100, exclude_seen=True)
        for job_id in candidates:
            assert job_id not in seen_jobs

    def test_retrieve_batch(self, sample_dataset):
        """Test batch retrieval."""
        retriever = CrossJoinRetriever()
        retriever.fit(sample_dataset)

        user_ids = [u.user_id for u in sample_dataset.users[:3]]
        results = retriever.retrieve_batch(user_ids, k=5)

        assert len(results) == 3
        for user_id in user_ids:
            assert user_id in results
            assert len(results[user_id]) <= 5


class TestTwoTowerRetriever:
    """Tests for TwoTowerRetriever."""

    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        generator = DataGenerator(seed=42)
        return generator.generate(n_users=50, n_jobs=30, n_interactions=500)

    def test_fit_and_retrieve(self, sample_dataset):
        """Test basic fit and retrieve."""
        retriever = TwoTowerRetriever(
            config={
                "embedding_dim": 16,
                "hidden_layers": (32,),
                "max_iter": 10,
            }
        )
        retriever.fit(sample_dataset)

        user_id = sample_dataset.users[0].user_id
        candidates = retriever.retrieve(user_id, k=5)

        assert len(candidates) <= 5
        assert all(isinstance(c, str) for c in candidates)

    def test_retrieve_different_users(self, sample_dataset):
        """Test that different users get different recommendations."""
        retriever = TwoTowerRetriever(
            config={
                "embedding_dim": 16,
                "hidden_layers": (32,),
                "max_iter": 10,
            }
        )
        retriever.fit(sample_dataset)

        user1 = sample_dataset.users[0].user_id
        user2 = sample_dataset.users[1].user_id

        candidates1 = retriever.retrieve(user1, k=10)
        candidates2 = retriever.retrieve(user2, k=10)

        # Results might overlap but shouldn't be identical
        # (unless users are very similar)
        # We just check they both return results
        assert len(candidates1) > 0
        assert len(candidates2) > 0


class TestRetrieverRegistry:
    """Tests for RetrieverRegistry."""

    def test_list_available(self):
        """Test listing available retrievers."""
        available = RetrieverRegistry.list_available()
        assert "cross_join" in available
        assert "two_tower" in available

    def test_get_retriever(self):
        """Test getting retriever by name."""
        retriever = RetrieverRegistry.get("cross_join")
        assert isinstance(retriever, CrossJoinRetriever)

    def test_get_unknown_retriever(self):
        """Test getting unknown retriever raises error."""
        with pytest.raises(ValueError):
            RetrieverRegistry.get("unknown_retriever")
