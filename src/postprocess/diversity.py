"""Diversity-based post-processing."""

from collections import defaultdict
from typing import Any

from .base import BasePostProcessor
from .registry import PostProcessorRegistry


@PostProcessorRegistry.register("diversity")
class DiversityFilter(BasePostProcessor):
    """
    Diversity filter to limit items per category.

    Ensures the final recommendation list has diverse categories
    by limiting the number of items from each category.
    """

    @property
    def name(self) -> str:
        return "diversity"

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize diversity filter.

        Config options:
            max_per_category: int - Maximum items per category (default: 3)
            category_field: str - Field name for category (default: "category")
        """
        super().__init__(config)
        self.max_per_category = self.config.get("max_per_category", 3)
        self.category_field = self.config.get("category_field", "category")

    def process(
        self,
        ranked_items: list[tuple[str, float]],
        user_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """
        Filter items to ensure category diversity.

        Items are processed in score order, and items from categories
        that have reached the limit are skipped.
        """
        if self._dataset is None:
            # No dataset, return as-is
            return ranked_items

        category_counts: dict[str, int] = defaultdict(int)
        filtered_items: list[tuple[str, float]] = []

        for job_id, score in ranked_items:
            job = self._dataset.get_job(job_id)
            if job is None:
                continue

            category = getattr(job, self.category_field, "unknown")

            if category_counts[category] < self.max_per_category:
                filtered_items.append((job_id, score))
                category_counts[category] += 1

        return filtered_items
