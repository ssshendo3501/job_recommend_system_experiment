"""CrossJoin retriever - returns all jobs as candidates."""

from typing import Any

from src.data.models import Dataset

from .base import BaseRetriever
from .registry import RetrieverRegistry


@RetrieverRegistry.register("cross_join")
class CrossJoinRetriever(BaseRetriever):
    """
    CrossJoin retriever - baseline that returns all jobs.

    This is the simplest retrieval strategy that returns all jobs
    as candidates. Suitable for small-scale experiments where
    the job catalog is manageable.

    The ranking stage will then score and rank these candidates.
    """

    @property
    def name(self) -> str:
        return "cross_join"

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize CrossJoin retriever.

        Config options:
            shuffle: bool - Whether to shuffle the job order (default: False)
        """
        super().__init__(config)
        self._all_job_ids: list[str] = []
        self._user_seen: dict[str, set[str]] = {}

    def fit(self, dataset: Dataset) -> "CrossJoinRetriever":
        """
        Fit retriever on dataset.

        Simply stores all job IDs and user interaction history.
        """
        self._dataset = dataset
        self._all_job_ids = dataset.get_all_job_ids()

        # Build user seen map
        self._user_seen = {}
        for interaction in dataset.interactions:
            if interaction.user_id not in self._user_seen:
                self._user_seen[interaction.user_id] = set()
            self._user_seen[interaction.user_id].add(interaction.job_id)

        self.is_fitted = True
        return self

    def retrieve(
        self,
        user_id: str,
        k: int = 100,
        exclude_seen: bool = True,
    ) -> list[str]:
        """
        Retrieve candidates for a user.

        Returns all jobs (up to k), optionally excluding seen jobs.
        """
        if not self.is_fitted:
            raise ValueError("Retriever not fitted. Call fit() first.")

        candidates = self._all_job_ids.copy()

        if exclude_seen and user_id in self._user_seen:
            seen = self._user_seen[user_id]
            candidates = [j for j in candidates if j not in seen]

        if self.config.get("shuffle", False):
            import numpy as np

            np.random.shuffle(candidates)

        return candidates[:k]

    def retrieve_batch(
        self,
        user_ids: list[str],
        k: int = 100,
        exclude_seen: bool = True,
    ) -> dict[str, list[str]]:
        """Retrieve candidates for multiple users."""
        return {
            user_id: self.retrieve(user_id, k, exclude_seen)
            for user_id in user_ids
        }
