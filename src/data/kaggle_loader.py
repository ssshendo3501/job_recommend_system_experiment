"""Kaggle dataset loader for job recommendation experiments.

Supported datasets:
1. Job Recommendation Challenge (https://www.kaggle.com/c/job-recommendation)
2. Job Recommendation Datasets (https://www.kaggle.com/datasets/kandij/job-recommendation-datasets)

Usage:
    # Download data first using Kaggle CLI
    kaggle competitions download -c job-recommendation

    # Then load
    from src.data.kaggle_loader import KaggleDataLoader
    dataset = KaggleDataLoader.load_job_recommendation_challenge("data/raw/job-recommendation")
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import Dataset, Interaction, Job, User


class KaggleDataLoader:
    """Load Kaggle datasets for job recommendation experiments."""

    @classmethod
    def load_job_recommendation_challenge(
        cls,
        data_dir: str,
        max_users: int | None = None,
        max_jobs: int | None = None,
        seed: int = 42,
    ) -> Dataset:
        """
        Load Job Recommendation Challenge dataset.

        Expected files:
        - users.tsv: UserID, WindowID, Split, City, State, Country, ZipCode, ...
        - jobs.tsv: JobID, WindowID, Title, Description, Requirements, ...
        - apps.tsv: UserID, WindowID, Split, ApplicationDate, JobID

        Args:
            data_dir: Directory containing the TSV files
            max_users: Maximum number of users to load (for testing)
            max_jobs: Maximum number of jobs to load (for testing)
            seed: Random seed for sampling

        Returns:
            Dataset object
        """
        data_path = Path(data_dir)
        rng = np.random.default_rng(seed)

        # Load users
        users_df = cls._load_users_tsv(data_path / "users.tsv")
        if max_users and len(users_df) > max_users:
            users_df = users_df.sample(n=max_users, random_state=seed)

        # Load jobs
        jobs_df = cls._load_jobs_tsv(data_path / "jobs.tsv")
        if max_jobs and len(jobs_df) > max_jobs:
            jobs_df = jobs_df.sample(n=max_jobs, random_state=seed)

        # Load applications (interactions)
        apps_df = cls._load_apps_tsv(data_path / "apps.tsv")

        # Filter to only include users and jobs we loaded
        user_ids = set(users_df["UserID"].astype(str))
        job_ids = set(jobs_df["JobID"].astype(str))
        apps_df = apps_df[
            (apps_df["UserID"].astype(str).isin(user_ids))
            & (apps_df["JobID"].astype(str).isin(job_ids))
        ]

        # Convert to our data models
        users = cls._convert_users(users_df)
        jobs = cls._convert_jobs(jobs_df)
        interactions = cls._convert_interactions(apps_df)

        return Dataset(users=users, jobs=jobs, interactions=interactions)

    @classmethod
    def load_from_csv(
        cls,
        users_path: str,
        jobs_path: str,
        interactions_path: str,
        user_id_col: str = "user_id",
        job_id_col: str = "job_id",
        label_col: str | None = None,
        max_users: int | None = None,
        max_jobs: int | None = None,
        seed: int = 42,
    ) -> Dataset:
        """
        Load dataset from generic CSV files.

        Args:
            users_path: Path to users CSV
            jobs_path: Path to jobs CSV
            interactions_path: Path to interactions CSV
            user_id_col: Column name for user ID
            job_id_col: Column name for job ID
            label_col: Column name for label (if None, all interactions are positive)
            max_users: Maximum users to load
            max_jobs: Maximum jobs to load
            seed: Random seed

        Returns:
            Dataset object
        """
        rng = np.random.default_rng(seed)

        # Load dataframes
        users_df = pd.read_csv(users_path)
        jobs_df = pd.read_csv(jobs_path)
        interactions_df = pd.read_csv(interactions_path)

        # Sample if needed
        if max_users and len(users_df) > max_users:
            users_df = users_df.sample(n=max_users, random_state=seed)
        if max_jobs and len(jobs_df) > max_jobs:
            jobs_df = jobs_df.sample(n=max_jobs, random_state=seed)

        # Filter interactions
        user_ids = set(users_df[user_id_col].astype(str))
        job_ids = set(jobs_df[job_id_col].astype(str))
        interactions_df = interactions_df[
            (interactions_df[user_id_col].astype(str).isin(user_ids))
            & (interactions_df[job_id_col].astype(str).isin(job_ids))
        ]

        # Convert to our models
        users = cls._convert_generic_users(users_df, user_id_col)
        jobs = cls._convert_generic_jobs(jobs_df, job_id_col)
        interactions = cls._convert_generic_interactions(
            interactions_df, user_id_col, job_id_col, label_col
        )

        return Dataset(users=users, jobs=jobs, interactions=interactions)

    @staticmethod
    def _load_users_tsv(path: Path) -> pd.DataFrame:
        """Load users TSV file."""
        if not path.exists():
            raise FileNotFoundError(f"Users file not found: {path}")
        return pd.read_csv(path, sep="\t", low_memory=False)

    @staticmethod
    def _load_jobs_tsv(path: Path) -> pd.DataFrame:
        """Load jobs TSV file."""
        if not path.exists():
            raise FileNotFoundError(f"Jobs file not found: {path}")
        return pd.read_csv(path, sep="\t", low_memory=False)

    @staticmethod
    def _load_apps_tsv(path: Path) -> pd.DataFrame:
        """Load applications TSV file."""
        if not path.exists():
            raise FileNotFoundError(f"Apps file not found: {path}")
        return pd.read_csv(path, sep="\t", low_memory=False)

    @staticmethod
    def _convert_users(df: pd.DataFrame) -> list[User]:
        """Convert users DataFrame to User objects."""
        users = []
        for _, row in df.iterrows():
            # Extract skills from various fields if available
            skills = []

            # Map categorical fields
            location = str(row.get("City", "")) or "Unknown"
            if pd.isna(location) or location == "nan":
                location = "Unknown"

            users.append(
                User(
                    user_id=str(row["UserID"]),
                    skills=skills,  # May need to extract from other data
                    experience_years=0,  # Not typically in this dataset
                    desired_salary_min=0,
                    desired_salary_max=0,
                    desired_locations=[location],
                    desired_categories=[],
                )
            )
        return users

    @staticmethod
    def _convert_jobs(df: pd.DataFrame) -> list[Job]:
        """Convert jobs DataFrame to Job objects."""
        jobs = []
        for _, row in df.iterrows():
            title = str(row.get("Title", "Unknown"))
            if pd.isna(title) or title == "nan":
                title = "Unknown"

            # Extract skills from requirements/description if available
            required_skills = []
            requirements = str(row.get("Requirements", ""))
            if requirements and requirements != "nan":
                # Simple extraction - could be enhanced with NLP
                skill_keywords = [
                    "python", "java", "javascript", "sql", "aws",
                    "machine learning", "data analysis", "excel"
                ]
                for skill in skill_keywords:
                    if skill.lower() in requirements.lower():
                        required_skills.append(skill)

            jobs.append(
                Job(
                    job_id=str(row["JobID"]),
                    title=title,
                    company_id=str(row.get("Company", "unknown")),
                    category=str(row.get("Industry", "general")),
                    required_skills=required_skills,
                    preferred_skills=[],
                    min_experience_years=0,
                    salary_min=0,
                    salary_max=0,
                    location=str(row.get("City", "Unknown")),
                    remote_ok=False,
                    posted_at=str(row.get("StartDate", "")),
                )
            )
        return jobs

    @staticmethod
    def _convert_interactions(df: pd.DataFrame) -> list[Interaction]:
        """Convert applications DataFrame to Interaction objects."""
        interactions = []
        for _, row in df.iterrows():
            interactions.append(
                Interaction(
                    user_id=str(row["UserID"]),
                    job_id=str(row["JobID"]),
                    interaction_type="apply",  # Applications are positive
                    timestamp=str(row.get("ApplicationDate", "")),
                    label=1.0,  # All applications are positive
                )
            )
        return interactions

    @staticmethod
    def _convert_generic_users(df: pd.DataFrame, id_col: str) -> list[User]:
        """Convert generic users DataFrame to User objects."""
        users = []
        for _, row in df.iterrows():
            # Try to find relevant columns
            skills = []
            if "skills" in df.columns:
                skills_val = row["skills"]
                if isinstance(skills_val, str):
                    skills = [s.strip() for s in skills_val.split(",")]

            experience = 0
            for col in ["experience", "experience_years", "years_experience"]:
                if col in df.columns:
                    try:
                        experience = int(row[col])
                    except (ValueError, TypeError):
                        pass
                    break

            users.append(
                User(
                    user_id=str(row[id_col]),
                    skills=skills,
                    experience_years=experience,
                    desired_salary_min=int(row.get("salary_min", 0) or 0),
                    desired_salary_max=int(row.get("salary_max", 0) or 0),
                    desired_locations=[str(row.get("location", "Unknown"))],
                    desired_categories=[str(row.get("category", ""))],
                )
            )
        return users

    @staticmethod
    def _convert_generic_jobs(df: pd.DataFrame, id_col: str) -> list[Job]:
        """Convert generic jobs DataFrame to Job objects."""
        jobs = []
        for _, row in df.iterrows():
            skills = []
            if "skills" in df.columns or "required_skills" in df.columns:
                skills_col = "required_skills" if "required_skills" in df.columns else "skills"
                skills_val = row[skills_col]
                if isinstance(skills_val, str):
                    skills = [s.strip() for s in skills_val.split(",")]

            jobs.append(
                Job(
                    job_id=str(row[id_col]),
                    title=str(row.get("title", "Unknown")),
                    company_id=str(row.get("company_id", row.get("company", "unknown"))),
                    category=str(row.get("category", row.get("industry", "general"))),
                    required_skills=skills,
                    preferred_skills=[],
                    min_experience_years=int(row.get("min_experience", 0) or 0),
                    salary_min=int(row.get("salary_min", 0) or 0),
                    salary_max=int(row.get("salary_max", 0) or 0),
                    location=str(row.get("location", "Unknown")),
                    remote_ok=bool(row.get("remote", False)),
                    posted_at=str(row.get("posted_at", row.get("date", ""))),
                )
            )
        return jobs

    @staticmethod
    def _convert_generic_interactions(
        df: pd.DataFrame,
        user_id_col: str,
        job_id_col: str,
        label_col: str | None,
    ) -> list[Interaction]:
        """Convert generic interactions DataFrame to Interaction objects."""
        interactions = []
        for _, row in df.iterrows():
            label = 1.0
            if label_col and label_col in df.columns:
                label = float(row[label_col])

            interaction_type = "apply"
            if "interaction_type" in df.columns:
                interaction_type = str(row["interaction_type"])
            elif "type" in df.columns:
                interaction_type = str(row["type"])

            interactions.append(
                Interaction(
                    user_id=str(row[user_id_col]),
                    job_id=str(row[job_id_col]),
                    interaction_type=interaction_type,
                    timestamp=str(row.get("timestamp", row.get("date", ""))),
                    label=label,
                )
            )
        return interactions


def download_kaggle_dataset(
    dataset: str,
    output_dir: str = "data/raw",
    competition: bool = False,
) -> Path:
    """
    Download a Kaggle dataset using the Kaggle CLI.

    Requires kaggle CLI to be installed and configured:
        pip install kaggle
        # Set up ~/.kaggle/kaggle.json with your API key

    Args:
        dataset: Dataset identifier (e.g., "kandij/job-recommendation-datasets")
                 or competition name (e.g., "job-recommendation")
        output_dir: Directory to save the downloaded files
        competition: If True, download competition data instead of dataset

    Returns:
        Path to the downloaded directory
    """
    import subprocess

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if competition:
        cmd = [
            "kaggle", "competitions", "download",
            "-c", dataset,
            "-p", str(output_path),
        ]
    else:
        cmd = [
            "kaggle", "datasets", "download",
            "-d", dataset,
            "-p", str(output_path),
            "--unzip",
        ]

    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    return output_path
