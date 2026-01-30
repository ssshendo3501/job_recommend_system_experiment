"""Data models for job recommendation system."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class User:
    """User profile data."""

    user_id: str
    skills: list[str]
    experience_years: int
    desired_salary_min: int
    desired_salary_max: int
    desired_locations: list[str]
    desired_categories: list[str]
    feature_vector: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Convert to dictionary for feature building."""
        return {
            "user_id": self.user_id,
            "skills": self.skills,
            "experience_years": self.experience_years,
            "desired_salary_min": self.desired_salary_min,
            "desired_salary_max": self.desired_salary_max,
            "desired_locations": self.desired_locations,
            "desired_categories": self.desired_categories,
        }


@dataclass
class Job:
    """Job posting data."""

    job_id: str
    title: str
    company_id: str
    category: str
    required_skills: list[str]
    preferred_skills: list[str]
    min_experience_years: int
    salary_min: int
    salary_max: int
    location: str
    remote_ok: bool
    posted_at: str
    feature_vector: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Convert to dictionary for feature building."""
        return {
            "job_id": self.job_id,
            "title": self.title,
            "company_id": self.company_id,
            "category": self.category,
            "required_skills": self.required_skills,
            "preferred_skills": self.preferred_skills,
            "min_experience_years": self.min_experience_years,
            "salary_min": self.salary_min,
            "salary_max": self.salary_max,
            "location": self.location,
            "remote_ok": self.remote_ok,
            "posted_at": self.posted_at,
        }


@dataclass
class Interaction:
    """User-job interaction log."""

    user_id: str
    job_id: str
    interaction_type: str  # view, click, bookmark, apply
    timestamp: str
    label: float = 0.0  # 1.0 for positive (apply), 0.0 otherwise

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "user_id": self.user_id,
            "job_id": self.job_id,
            "interaction_type": self.interaction_type,
            "timestamp": self.timestamp,
            "label": self.label,
        }


@dataclass
class Dataset:
    """Complete dataset containing users, jobs, and interactions."""

    users: list[User]
    jobs: list[Job]
    interactions: list[Interaction]

    def __post_init__(self):
        """Build lookup dictionaries."""
        self._user_map: dict[str, User] = {u.user_id: u for u in self.users}
        self._job_map: dict[str, Job] = {j.job_id: j for j in self.jobs}

    def get_user(self, user_id: str) -> Optional[User]:
        """Get user by ID."""
        return self._user_map.get(user_id)

    def get_job(self, job_id: str) -> Optional[Job]:
        """Get job by ID."""
        return self._job_map.get(job_id)

    def get_user_interactions(self, user_id: str) -> list[Interaction]:
        """Get all interactions for a user."""
        return [i for i in self.interactions if i.user_id == user_id]

    def get_user_positive_jobs(self, user_id: str) -> list[str]:
        """Get job IDs that user applied to (positive labels)."""
        return [
            i.job_id
            for i in self.interactions
            if i.user_id == user_id and i.label > 0
        ]

    def get_user_seen_jobs(self, user_id: str) -> set[str]:
        """Get all job IDs that user has interacted with."""
        return {i.job_id for i in self.interactions if i.user_id == user_id}

    def get_all_user_ids(self) -> list[str]:
        """Get all user IDs."""
        return list(self._user_map.keys())

    def get_all_job_ids(self) -> list[str]:
        """Get all job IDs."""
        return list(self._job_map.keys())

    def to_interaction_matrix(self) -> tuple[np.ndarray, list[str], list[str]]:
        """
        Create user-job interaction matrix.

        Returns:
            matrix: (n_users, n_jobs) interaction matrix
            user_ids: list of user IDs (row order)
            job_ids: list of job IDs (column order)
        """
        user_ids = self.get_all_user_ids()
        job_ids = self.get_all_job_ids()
        user_idx = {uid: i for i, uid in enumerate(user_ids)}
        job_idx = {jid: i for i, jid in enumerate(job_ids)}

        matrix = np.zeros((len(user_ids), len(job_ids)))
        for interaction in self.interactions:
            ui = user_idx.get(interaction.user_id)
            ji = job_idx.get(interaction.job_id)
            if ui is not None and ji is not None:
                matrix[ui, ji] = max(matrix[ui, ji], interaction.label)

        return matrix, user_ids, job_ids

    def summary(self) -> dict:
        """Get dataset summary statistics."""
        positive_count = sum(1 for i in self.interactions if i.label > 0)
        return {
            "n_users": len(self.users),
            "n_jobs": len(self.jobs),
            "n_interactions": len(self.interactions),
            "n_positive": positive_count,
            "positive_ratio": positive_count / len(self.interactions)
            if self.interactions
            else 0,
        }
