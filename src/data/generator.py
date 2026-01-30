"""Dummy data generator for job recommendation experiments."""

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from .models import Dataset, Interaction, Job, User


class DataGenerator:
    """
    Generate realistic dummy data for job recommendation experiments.

    Features:
    - Skill clusters for realistic correlations
    - Log-normal distribution for experience years
    - Funnel-based interaction generation (view -> click -> bookmark -> apply)
    """

    SKILLS = [
        "python",
        "java",
        "javascript",
        "typescript",
        "go",
        "rust",
        "sql",
        "nosql",
        "aws",
        "gcp",
        "azure",
        "docker",
        "kubernetes",
        "machine_learning",
        "deep_learning",
        "data_analysis",
        "react",
        "vue",
        "angular",
        "nodejs",
        "project_management",
        "agile",
        "communication",
    ]

    LOCATIONS = ["東京", "大阪", "名古屋", "福岡", "札幌", "リモート"]

    CATEGORIES = [
        "backend",
        "frontend",
        "data_scientist",
        "devops",
        "manager",
        "fullstack",
    ]

    SKILL_CLUSTERS = {
        "backend": ["python", "java", "go", "sql", "docker", "aws"],
        "frontend": ["javascript", "typescript", "react", "vue", "angular"],
        "data": ["python", "sql", "machine_learning", "data_analysis", "aws"],
        "devops": ["docker", "kubernetes", "aws", "gcp", "go"],
    }

    INTERACTION_WEIGHTS = {
        "view": 0.0,
        "click": 0.0,
        "bookmark": 0.0,
        "apply": 1.0,
    }

    def __init__(self, config: dict[str, Any] | None = None, seed: int = 42):
        """
        Initialize data generator.

        Args:
            config: Optional configuration dictionary
            seed: Random seed for reproducibility
        """
        self.config = config or {}
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def generate(
        self,
        n_users: int = 1000,
        n_jobs: int = 500,
        n_interactions: int = 10000,
    ) -> Dataset:
        """
        Generate complete dataset.

        Args:
            n_users: Number of users to generate
            n_jobs: Number of jobs to generate
            n_interactions: Number of interactions to generate

        Returns:
            Dataset containing users, jobs, and interactions
        """
        users = self._generate_users(n_users)
        jobs = self._generate_jobs(n_jobs)
        interactions = self._generate_interactions(users, jobs, n_interactions)

        return Dataset(users=users, jobs=jobs, interactions=interactions)

    def _generate_users(self, n: int) -> list[User]:
        """Generate user profiles with realistic distributions."""
        users = []

        for i in range(n):
            # Experience years: log-normal distribution
            exp_years = int(np.clip(self.rng.lognormal(1.5, 0.8), 0, 30))

            # Number of skills correlates with experience
            n_skills = min(3 + exp_years // 2, len(self.SKILLS))

            # Select skills from a primary cluster
            primary_cluster = self.rng.choice(list(self.SKILL_CLUSTERS.keys()))
            cluster_skills = self.SKILL_CLUSTERS[primary_cluster]

            skills = list(
                self.rng.choice(
                    cluster_skills,
                    size=min(n_skills, len(cluster_skills)),
                    replace=False,
                )
            )

            # Add some skills from outside the cluster
            remaining = [s for s in self.SKILLS if s not in skills]
            if len(skills) < n_skills and remaining:
                additional = list(
                    self.rng.choice(
                        remaining,
                        size=min(n_skills - len(skills), len(remaining)),
                        replace=False,
                    )
                )
                skills.extend(additional)

            # Salary expectations correlate with experience
            base_salary = 300 + exp_years * 30 + self.rng.normal(0, 50)

            users.append(
                User(
                    user_id=f"user_{i:05d}",
                    skills=skills,
                    experience_years=exp_years,
                    desired_salary_min=int(max(300, base_salary - 100)),
                    desired_salary_max=int(base_salary + 200),
                    desired_locations=list(
                        self.rng.choice(
                            self.LOCATIONS,
                            size=self.rng.integers(1, 4),
                            replace=False,
                        )
                    ),
                    desired_categories=list(
                        self.rng.choice(
                            self.CATEGORIES,
                            size=self.rng.integers(1, 3),
                            replace=False,
                        )
                    ),
                )
            )

        return users

    def _generate_jobs(self, n: int) -> list[Job]:
        """Generate job postings with realistic distributions."""
        jobs = []

        for i in range(n):
            category = self.rng.choice(self.CATEGORIES)

            # Select required skills based on category
            if category in ["backend", "frontend", "devops"]:
                cluster_key = category
            elif category == "data_scientist":
                cluster_key = "data"
            else:
                cluster_key = self.rng.choice(list(self.SKILL_CLUSTERS.keys()))

            cluster_skills = self.SKILL_CLUSTERS[cluster_key]
            n_required = self.rng.integers(2, min(5, len(cluster_skills) + 1))
            required_skills = list(
                self.rng.choice(cluster_skills, size=n_required, replace=False)
            )

            # Preferred skills from remaining
            remaining = [s for s in self.SKILLS if s not in required_skills]
            n_preferred = self.rng.integers(0, 4)
            preferred_skills = (
                list(
                    self.rng.choice(
                        remaining,
                        size=min(n_preferred, len(remaining)),
                        replace=False,
                    )
                )
                if remaining and n_preferred > 0
                else []
            )

            # Experience requirement and salary correlation
            min_exp = int(self.rng.choice([0, 1, 3, 5, 7], p=[0.2, 0.3, 0.25, 0.15, 0.1]))
            salary_base = 350 + min_exp * 40 + self.rng.normal(0, 80)

            jobs.append(
                Job(
                    job_id=f"job_{i:05d}",
                    title=f"{category.replace('_', ' ').title()} Engineer #{i}",
                    company_id=f"company_{self.rng.integers(0, 100):03d}",
                    category=category,
                    required_skills=required_skills,
                    preferred_skills=preferred_skills,
                    min_experience_years=min_exp,
                    salary_min=int(max(300, salary_base - 50)),
                    salary_max=int(salary_base + 150),
                    location=str(self.rng.choice(self.LOCATIONS)),
                    remote_ok=bool(self.rng.random() > 0.4),
                    posted_at=(
                        datetime.now() - timedelta(days=int(self.rng.integers(0, 90)))
                    ).isoformat(),
                )
            )

        return jobs

    def _generate_interactions(
        self,
        users: list[User],
        jobs: list[Job],
        n: int,
    ) -> list[Interaction]:
        """
        Generate interaction logs with realistic patterns.

        - Higher match scores lead to more interactions
        - Funnel structure: view > click > bookmark > apply
        """
        interactions = []

        # Pre-calculate match scores
        match_scores = self._calculate_match_scores(users, jobs)

        for _ in range(n):
            # Select user randomly
            user_idx = self.rng.integers(len(users))

            # Select job based on match score probabilities
            probs = match_scores[user_idx]
            probs = probs / probs.sum()
            job_idx = self.rng.choice(len(jobs), p=probs)

            # Determine interaction type based on match score
            match_score = match_scores[user_idx, job_idx]
            normalized_score = match_score / match_scores.max()

            if self.rng.random() < 0.08 * normalized_score:
                interaction_type = "apply"
            elif self.rng.random() < 0.15 * normalized_score:
                interaction_type = "bookmark"
            elif self.rng.random() < 0.35 * normalized_score:
                interaction_type = "click"
            else:
                interaction_type = "view"

            interactions.append(
                Interaction(
                    user_id=users[user_idx].user_id,
                    job_id=jobs[job_idx].job_id,
                    interaction_type=interaction_type,
                    timestamp=(
                        datetime.now()
                        - timedelta(
                            days=int(self.rng.integers(0, 30)),
                            hours=int(self.rng.integers(0, 24)),
                        )
                    ).isoformat(),
                    label=self.INTERACTION_WEIGHTS[interaction_type],
                )
            )

        return interactions

    def _calculate_match_scores(
        self,
        users: list[User],
        jobs: list[Job],
    ) -> np.ndarray:
        """Calculate user-job match score matrix."""
        scores = np.zeros((len(users), len(jobs)))

        for i, user in enumerate(users):
            for j, job in enumerate(jobs):
                score = 0.0

                # Skill match
                required_match = len(
                    set(user.skills) & set(job.required_skills)
                )
                if job.required_skills:
                    score += required_match / len(job.required_skills) * 3

                # Preferred skill match
                preferred_match = len(
                    set(user.skills) & set(job.preferred_skills)
                )
                if job.preferred_skills:
                    score += preferred_match / len(job.preferred_skills) * 1

                # Experience match
                if user.experience_years >= job.min_experience_years:
                    score += 1.0

                # Salary match
                if user.desired_salary_min <= job.salary_max:
                    score += 1.0

                # Location match
                if job.location in user.desired_locations or job.remote_ok:
                    score += 1.0

                # Category match
                if job.category in user.desired_categories:
                    score += 2.0

                scores[i, j] = max(score, 0.1)  # Minimum score

        return scores
