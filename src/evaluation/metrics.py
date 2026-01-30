"""Evaluation metrics for recommendation systems."""

from typing import Callable

import numpy as np


def precision_at_k(
    recommended: list[str],
    relevant: list[str],
    k: int,
) -> float:
    """
    Precision@K: Fraction of recommended items in top-k that are relevant.

    Args:
        recommended: List of recommended item IDs (in ranked order)
        relevant: List of relevant item IDs
        k: Number of top items to consider

    Returns:
        Precision@K score (0.0 to 1.0)
    """
    recommended_k = recommended[:k]
    if not recommended_k:
        return 0.0

    hits = len(set(recommended_k) & set(relevant))
    return hits / k


def recall_at_k(
    recommended: list[str],
    relevant: list[str],
    k: int,
) -> float:
    """
    Recall@K: Fraction of relevant items that appear in top-k.

    Args:
        recommended: List of recommended item IDs (in ranked order)
        relevant: List of relevant item IDs
        k: Number of top items to consider

    Returns:
        Recall@K score (0.0 to 1.0)
    """
    if not relevant:
        return 0.0

    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(relevant))
    return hits / len(relevant)


def ndcg_at_k(
    recommended: list[str],
    relevant: list[str],
    k: int,
) -> float:
    """
    NDCG@K: Normalized Discounted Cumulative Gain at K.

    Measures ranking quality with position-based discounting.

    Args:
        recommended: List of recommended item IDs (in ranked order)
        relevant: List of relevant item IDs
        k: Number of top items to consider

    Returns:
        NDCG@K score (0.0 to 1.0)
    """
    recommended_k = recommended[:k]
    relevant_set = set(relevant)

    # Calculate DCG
    dcg = 0.0
    for i, item in enumerate(recommended_k):
        if item in relevant_set:
            # Using binary relevance (1 if relevant, 0 otherwise)
            dcg += 1.0 / np.log2(i + 2)  # i+2 because position starts at 1

    # Calculate ideal DCG
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))

    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(
    recommendations: dict[str, list[str]],
    relevants: dict[str, list[str]],
    k: int,
) -> float:
    """
    MAP@K: Mean Average Precision at K.

    Args:
        recommendations: Dict mapping user_id to list of recommended items
        relevants: Dict mapping user_id to list of relevant items
        k: Number of top items to consider

    Returns:
        MAP@K score (0.0 to 1.0)
    """
    average_precisions = []

    for user_id, recommended in recommendations.items():
        relevant = relevants.get(user_id, [])
        if not relevant:
            continue

        relevant_set = set(relevant)
        recommended_k = recommended[:k]

        # Calculate average precision for this user
        ap = 0.0
        hits = 0
        for i, item in enumerate(recommended_k):
            if item in relevant_set:
                hits += 1
                precision_at_i = hits / (i + 1)
                ap += precision_at_i

        # Normalize by min(k, |relevant|)
        ap /= min(k, len(relevant))
        average_precisions.append(ap)

    return np.mean(average_precisions) if average_precisions else 0.0


def coverage(
    recommendations: dict[str, list[str]],
    all_items: list[str],
    k: int | None = None,
) -> float:
    """
    Coverage: Fraction of items that were recommended at least once.

    Args:
        recommendations: Dict mapping user_id to list of recommended items
        all_items: List of all available items
        k: If provided, only consider top-k items per user

    Returns:
        Coverage score (0.0 to 1.0)
    """
    if not all_items:
        return 0.0

    recommended_items = set()
    for items in recommendations.values():
        if k is not None:
            items = items[:k]
        recommended_items.update(items)

    return len(recommended_items) / len(all_items)


def hit_rate_at_k(
    recommendations: dict[str, list[str]],
    relevants: dict[str, list[str]],
    k: int,
) -> float:
    """
    Hit Rate@K: Fraction of users with at least one hit in top-k.

    Args:
        recommendations: Dict mapping user_id to list of recommended items
        relevants: Dict mapping user_id to list of relevant items
        k: Number of top items to consider

    Returns:
        Hit Rate@K score (0.0 to 1.0)
    """
    if not recommendations:
        return 0.0

    hits = 0
    for user_id, recommended in recommendations.items():
        relevant = relevants.get(user_id, [])
        if not relevant:
            continue

        recommended_k = set(recommended[:k])
        if recommended_k & set(relevant):
            hits += 1

    return hits / len(recommendations)


def mrr_at_k(
    recommendations: dict[str, list[str]],
    relevants: dict[str, list[str]],
    k: int,
) -> float:
    """
    MRR@K: Mean Reciprocal Rank at K.

    Args:
        recommendations: Dict mapping user_id to list of recommended items
        relevants: Dict mapping user_id to list of relevant items
        k: Number of top items to consider

    Returns:
        MRR@K score (0.0 to 1.0)
    """
    reciprocal_ranks = []

    for user_id, recommended in recommendations.items():
        relevant = relevants.get(user_id, [])
        if not relevant:
            continue

        relevant_set = set(relevant)
        recommended_k = recommended[:k]

        # Find rank of first relevant item
        for i, item in enumerate(recommended_k):
            if item in relevant_set:
                reciprocal_ranks.append(1.0 / (i + 1))
                break
        else:
            reciprocal_ranks.append(0.0)

    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0


# Registry of metric functions
METRICS_REGISTRY: dict[str, Callable] = {
    "precision": precision_at_k,
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
    "map": map_at_k,
    "coverage": coverage,
    "hit_rate": hit_rate_at_k,
    "mrr": mrr_at_k,
}
