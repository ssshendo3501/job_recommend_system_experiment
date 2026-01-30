"""Feature engineering for ranking models."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .models import Dataset, Job, User


class FeatureBuilder:
    """
    Build features for user-job pairs.

    Features are designed for GBDT rankers and include:
    - Matching features (skill, salary, location, category)
    - User features (experience, skill count)
    - Job features (requirements, salary range)
    """

    def __init__(self, dataset: Dataset | None = None):
        """
        Initialize feature builder.

        Args:
            dataset: Optional dataset for fitting encoders
        """
        self.dataset = dataset
        self._category_encoder: LabelEncoder | None = None
        self._location_encoder: LabelEncoder | None = None
        self._all_skills: list[str] = []

        if dataset:
            self._fit_encoders(dataset)

    def _fit_encoders(self, dataset: Dataset) -> None:
        """Fit encoders on dataset."""
        # Category encoder
        categories = list({job.category for job in dataset.jobs})
        self._category_encoder = LabelEncoder()
        self._category_encoder.fit(categories)

        # Location encoder
        locations = list({job.location for job in dataset.jobs})
        for user in dataset.users:
            locations.extend(user.desired_locations)
        locations = list(set(locations))
        self._location_encoder = LabelEncoder()
        self._location_encoder.fit(locations)

        # All skills
        skills = set()
        for user in dataset.users:
            skills.update(user.skills)
        for job in dataset.jobs:
            skills.update(job.required_skills)
            skills.update(job.preferred_skills)
        self._all_skills = sorted(skills)

    def build(self, user: User, job: Job) -> dict[str, Any]:
        """
        Build feature dictionary for a user-job pair.

        Args:
            user: User object
            job: Job object

        Returns:
            Dictionary of feature name -> value
        """
        features: dict[str, Any] = {}

        # === Matching Features ===
        # Skill match ratio
        if job.required_skills:
            required_match = len(set(user.skills) & set(job.required_skills))
            features["skill_match_ratio"] = required_match / len(job.required_skills)
            features["skill_match_count"] = required_match
        else:
            features["skill_match_ratio"] = 0.0
            features["skill_match_count"] = 0

        # Preferred skill match
        if job.preferred_skills:
            preferred_match = len(set(user.skills) & set(job.preferred_skills))
            features["preferred_skill_match_ratio"] = preferred_match / len(
                job.preferred_skills
            )
            features["preferred_skill_match_count"] = preferred_match
        else:
            features["preferred_skill_match_ratio"] = 0.0
            features["preferred_skill_match_count"] = 0

        # Experience gap
        features["experience_gap"] = user.experience_years - job.min_experience_years
        features["experience_meets_requirement"] = int(
            user.experience_years >= job.min_experience_years
        )

        # Salary match
        features["salary_match"] = int(user.desired_salary_min <= job.salary_max)
        features["salary_overlap"] = max(
            0,
            min(user.desired_salary_max, job.salary_max)
            - max(user.desired_salary_min, job.salary_min),
        )
        features["salary_gap"] = job.salary_min - user.desired_salary_min

        # Location match
        features["location_match"] = int(job.location in user.desired_locations)
        features["remote_match"] = int(job.remote_ok)
        features["location_or_remote_match"] = int(
            job.location in user.desired_locations or job.remote_ok
        )

        # Category match
        features["category_match"] = int(job.category in user.desired_categories)

        # === User Features ===
        features["user_skill_count"] = len(user.skills)
        features["user_experience"] = user.experience_years
        features["user_salary_min"] = user.desired_salary_min
        features["user_salary_max"] = user.desired_salary_max
        features["user_salary_range"] = (
            user.desired_salary_max - user.desired_salary_min
        )
        features["user_location_count"] = len(user.desired_locations)
        features["user_category_count"] = len(user.desired_categories)

        # === Job Features ===
        features["job_required_skill_count"] = len(job.required_skills)
        features["job_preferred_skill_count"] = len(job.preferred_skills)
        features["job_total_skill_count"] = len(job.required_skills) + len(
            job.preferred_skills
        )
        features["job_min_experience"] = job.min_experience_years
        features["job_salary_min"] = job.salary_min
        features["job_salary_max"] = job.salary_max
        features["job_salary_mid"] = (job.salary_min + job.salary_max) / 2
        features["job_salary_range"] = job.salary_max - job.salary_min
        features["job_remote_ok"] = int(job.remote_ok)

        # Encoded categorical features
        if self._category_encoder is not None:
            try:
                features["job_category_encoded"] = self._category_encoder.transform(
                    [job.category]
                )[0]
            except ValueError:
                features["job_category_encoded"] = -1

        if self._location_encoder is not None:
            try:
                features["job_location_encoded"] = self._location_encoder.transform(
                    [job.location]
                )[0]
            except ValueError:
                features["job_location_encoded"] = -1

        return features

    def build_batch(
        self,
        user_id: str,
        job_ids: list[str],
        include_ids: bool = False,
    ) -> pd.DataFrame:
        """
        Build features for a user and multiple jobs.

        Args:
            user_id: User ID
            job_ids: List of job IDs
            include_ids: Whether to include user_id and job_id columns

        Returns:
            DataFrame with features for each user-job pair
        """
        if self.dataset is None:
            raise ValueError("Dataset not set. Initialize with dataset or call set_dataset()")

        user = self.dataset.get_user(user_id)
        if user is None:
            raise ValueError(f"User not found: {user_id}")

        rows = []
        for job_id in job_ids:
            job = self.dataset.get_job(job_id)
            if job is None:
                continue

            features = self.build(user, job)
            if include_ids:
                features["user_id"] = user_id
                features["job_id"] = job_id
            rows.append(features)

        return pd.DataFrame(rows)

    def build_training_data(
        self,
        dataset: Dataset | None = None,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Build training data from all interactions.

        Args:
            dataset: Dataset to use (defaults to self.dataset)

        Returns:
            features: DataFrame of features
            labels: Series of labels (0 or 1)
        """
        ds = dataset or self.dataset
        if ds is None:
            raise ValueError("No dataset available")

        rows = []
        labels = []

        for interaction in ds.interactions:
            user = ds.get_user(interaction.user_id)
            job = ds.get_job(interaction.job_id)

            if user is None or job is None:
                continue

            features = self.build(user, job)
            features["user_id"] = interaction.user_id
            features["job_id"] = interaction.job_id
            rows.append(features)
            labels.append(interaction.label)

        df = pd.DataFrame(rows)
        return df, pd.Series(labels, name="label")

    def set_dataset(self, dataset: Dataset) -> None:
        """Set dataset and fit encoders."""
        self.dataset = dataset
        self._fit_encoders(dataset)

    def get_feature_names(self) -> list[str]:
        """Get list of feature names (excluding IDs)."""
        # Create dummy features to get names
        if not self.dataset or not self.dataset.users or not self.dataset.jobs:
            return []

        features = self.build(self.dataset.users[0], self.dataset.jobs[0])
        return list(features.keys())
