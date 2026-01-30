"""Base class for retrieval (candidate generation) algorithms."""

from abc import ABC, abstractmethod
from typing import Any

from src.data.models import Dataset


class BaseRetriever(ABC):
    """
    Abstract base class for candidate retrieval.

    Retrieval is the first stage of the recommendation pipeline,
    responsible for quickly narrowing down candidates from potentially
    millions of items to a manageable set (e.g., 100-1000).
    """

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize retriever.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.is_fitted = False
        self._dataset: Dataset | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of this retriever."""
        pass

    @abstractmethod
    def fit(self, dataset: Dataset) -> "BaseRetriever":
        """
        Fit the retriever on training data.

        Args:
            dataset: Training dataset

        Returns:
            self for method chaining
        """
        pass

    @abstractmethod
    def retrieve(
        self,
        user_id: str,
        k: int = 100,
        exclude_seen: bool = True,
    ) -> list[str]:
        """
        Retrieve top-k candidate job IDs for a user.

        Args:
            user_id: Target user ID
            k: Number of candidates to retrieve
            exclude_seen: Whether to exclude jobs the user has already seen

        Returns:
            List of job IDs (up to k)
        """
        pass

    def retrieve_batch(
        self,
        user_ids: list[str],
        k: int = 100,
        exclude_seen: bool = True,
    ) -> dict[str, list[str]]:
        """
        Retrieve candidates for multiple users.

        Default implementation calls retrieve() for each user.
        Override for more efficient batch processing.

        Args:
            user_ids: List of user IDs
            k: Number of candidates per user
            exclude_seen: Whether to exclude seen jobs

        Returns:
            Dictionary mapping user_id to list of job_ids
        """
        return {
            user_id: self.retrieve(user_id, k, exclude_seen)
            for user_id in user_ids
        }

    def get_all_job_ids(self) -> list[str]:
        """Get all job IDs from the fitted dataset."""
        if self._dataset is None:
            raise ValueError("Retriever not fitted. Call fit() first.")
        return self._dataset.get_all_job_ids()

    def get_user_seen_jobs(self, user_id: str) -> set[str]:
        """Get jobs that a user has already seen."""
        if self._dataset is None:
            raise ValueError("Retriever not fitted. Call fit() first.")
        return self._dataset.get_user_seen_jobs(user_id)
