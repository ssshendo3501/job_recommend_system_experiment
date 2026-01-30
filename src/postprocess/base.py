"""Base class for post-processing algorithms."""

from abc import ABC, abstractmethod
from typing import Any

from src.data.models import Dataset


class BasePostProcessor(ABC):
    """
    Abstract base class for post-processing.

    Post-processing is the third stage of the recommendation pipeline,
    responsible for refining the ranked list based on business rules,
    diversity requirements, or other constraints.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize post-processor.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self._dataset: Dataset | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of this post-processor."""
        pass

    def set_dataset(self, dataset: Dataset) -> None:
        """Set dataset reference for accessing job metadata."""
        self._dataset = dataset

    @abstractmethod
    def process(
        self,
        ranked_items: list[tuple[str, float]],
        user_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """
        Process ranked items and return refined list.

        Args:
            ranked_items: List of (job_id, score) tuples, sorted by score
            user_id: Optional user ID for user-specific processing

        Returns:
            Processed list of (job_id, score) tuples
        """
        pass
