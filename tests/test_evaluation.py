"""Tests for evaluation module."""

import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    coverage,
)


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_precision_at_k_perfect(self):
        """Test precision@k with perfect recommendations."""
        recommended = ["a", "b", "c", "d", "e"]
        relevant = ["a", "b", "c"]

        p5 = precision_at_k(recommended, relevant, k=5)
        assert p5 == 3 / 5

        p3 = precision_at_k(recommended, relevant, k=3)
        assert p3 == 1.0

    def test_precision_at_k_empty(self):
        """Test precision@k with empty lists."""
        assert precision_at_k([], ["a", "b"], k=5) == 0.0
        assert precision_at_k(["a", "b"], [], k=5) == 0.0

    def test_recall_at_k_perfect(self):
        """Test recall@k with perfect recommendations."""
        recommended = ["a", "b", "c", "d", "e"]
        relevant = ["a", "b", "c"]

        r5 = recall_at_k(recommended, relevant, k=5)
        assert r5 == 1.0

        r2 = recall_at_k(recommended, relevant, k=2)
        assert r2 == 2 / 3

    def test_recall_at_k_empty(self):
        """Test recall@k with empty relevant list."""
        assert recall_at_k(["a", "b"], [], k=5) == 0.0

    def test_ndcg_at_k_perfect(self):
        """Test NDCG@k with perfect ordering."""
        recommended = ["a", "b", "c"]
        relevant = ["a", "b", "c"]

        ndcg = ndcg_at_k(recommended, relevant, k=3)
        assert ndcg == 1.0

    def test_ndcg_at_k_reversed(self):
        """Test NDCG@k with reversed ordering."""
        recommended = ["c", "b", "a"]
        relevant = ["a", "b", "c"]

        ndcg = ndcg_at_k(recommended, relevant, k=3)
        assert ndcg == 1.0  # All items still found

    def test_ndcg_at_k_partial(self):
        """Test NDCG@k with partial hits."""
        recommended = ["x", "a", "y", "b", "z"]
        relevant = ["a", "b", "c"]

        ndcg = ndcg_at_k(recommended, relevant, k=5)
        assert 0 < ndcg < 1  # Some hits but not perfect

    def test_map_at_k(self):
        """Test MAP@k calculation."""
        recommendations = {
            "user1": ["a", "b", "c"],
            "user2": ["d", "e", "f"],
        }
        relevants = {
            "user1": ["a", "c"],
            "user2": ["e"],
        }

        map_score = map_at_k(recommendations, relevants, k=3)
        assert 0 < map_score <= 1

    def test_coverage(self):
        """Test coverage calculation."""
        recommendations = {
            "user1": ["a", "b", "c"],
            "user2": ["b", "c", "d"],
        }
        all_items = ["a", "b", "c", "d", "e"]

        cov = coverage(recommendations, all_items)
        assert cov == 4 / 5  # a, b, c, d covered


class TestEdgeCases:
    """Tests for edge cases in metrics."""

    def test_empty_recommendations(self):
        """Test metrics with empty recommendations."""
        assert precision_at_k([], ["a"], k=5) == 0.0
        assert recall_at_k([], ["a"], k=5) == 0.0
        assert ndcg_at_k([], ["a"], k=5) == 0.0

    def test_k_larger_than_list(self):
        """Test metrics when k > len(recommended)."""
        recommended = ["a", "b"]
        relevant = ["a", "b", "c"]

        p5 = precision_at_k(recommended, relevant, k=5)
        # Only 2 items, so 2/5 = 0.4
        assert p5 == 0.4

    def test_no_overlap(self):
        """Test metrics when there's no overlap."""
        recommended = ["a", "b", "c"]
        relevant = ["x", "y", "z"]

        assert precision_at_k(recommended, relevant, k=3) == 0.0
        assert recall_at_k(recommended, relevant, k=3) == 0.0
        assert ndcg_at_k(recommended, relevant, k=3) == 0.0
