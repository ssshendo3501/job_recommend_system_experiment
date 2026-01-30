"""Business rule-based post-processing."""

from typing import Any

from .base import BasePostProcessor
from .registry import PostProcessorRegistry


@PostProcessorRegistry.register("business_rules")
class BusinessRuleFilter(BasePostProcessor):
    """
    Business rule filter for applying various constraints.

    Supports:
    - Excluding already-seen jobs
    - Excluding specific companies
    - Minimum salary requirements
    - Experience requirements
    """

    @property
    def name(self) -> str:
        return "business_rules"

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize business rule filter.

        Config options:
            exclude_seen: bool - Exclude jobs user has seen (default: True)
            exclude_companies: list - Company IDs to exclude (default: [])
            min_salary: int - Minimum salary requirement (default: None)
            max_experience_gap: int - Max experience gap allowed (default: None)
        """
        super().__init__(config)
        self.exclude_seen = self.config.get("exclude_seen", True)
        self.exclude_companies = set(self.config.get("exclude_companies", []))
        self.min_salary = self.config.get("min_salary")
        self.max_experience_gap = self.config.get("max_experience_gap")

    def process(
        self,
        ranked_items: list[tuple[str, float]],
        user_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """
        Apply business rules to filter items.
        """
        if self._dataset is None:
            return ranked_items

        # Get user's seen jobs if needed
        seen_jobs: set[str] = set()
        user = None
        if user_id:
            if self.exclude_seen:
                seen_jobs = self._dataset.get_user_seen_jobs(user_id)
            user = self._dataset.get_user(user_id)

        filtered_items: list[tuple[str, float]] = []

        for job_id, score in ranked_items:
            job = self._dataset.get_job(job_id)
            if job is None:
                continue

            # Check exclusion rules
            if self.exclude_seen and job_id in seen_jobs:
                continue

            if job.company_id in self.exclude_companies:
                continue

            if self.min_salary is not None and job.salary_max < self.min_salary:
                continue

            if (
                self.max_experience_gap is not None
                and user is not None
                and user.experience_years < job.min_experience_years - self.max_experience_gap
            ):
                continue

            filtered_items.append((job_id, score))

        return filtered_items
