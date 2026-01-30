"""Dataset I/O utilities for saving and loading datasets."""

from pathlib import Path
from typing import Literal

import pandas as pd

from .models import Dataset, User, Job, Interaction


class DatasetIO:
    """Save and load Dataset objects to/from parquet or CSV format."""

    @classmethod
    def save(
        cls,
        dataset: Dataset,
        output_dir: str,
        format: Literal["parquet", "csv"] = "parquet",
    ) -> Path:
        """
        Save Dataset to parquet or CSV files.

        Creates three files:
        - users.{format}
        - jobs.{format}
        - interactions.{format}

        Args:
            dataset: Dataset to save
            output_dir: Directory to save files
            format: Output format ('parquet' or 'csv')

        Returns:
            Path to output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Convert to DataFrames
        users_df = cls._users_to_df(dataset.users)
        jobs_df = cls._jobs_to_df(dataset.jobs)
        interactions_df = cls._interactions_to_df(dataset.interactions)

        # Save
        if format == "parquet":
            users_df.to_parquet(output_path / "users.parquet", index=False)
            jobs_df.to_parquet(output_path / "jobs.parquet", index=False)
            interactions_df.to_parquet(output_path / "interactions.parquet", index=False)
        else:
            users_df.to_csv(output_path / "users.csv", index=False)
            jobs_df.to_csv(output_path / "jobs.csv", index=False)
            interactions_df.to_csv(output_path / "interactions.csv", index=False)

        print(f"Dataset saved to {output_path} ({format} format)")
        print(f"  - Users: {len(users_df)}")
        print(f"  - Jobs: {len(jobs_df)}")
        print(f"  - Interactions: {len(interactions_df)}")

        return output_path

    @classmethod
    def load(
        cls,
        data_dir: str,
        format: Literal["parquet", "csv"] = "parquet",
    ) -> Dataset:
        """
        Load Dataset from parquet or CSV files.

        Expects three files:
        - users.{format}
        - jobs.{format}
        - interactions.{format}

        Args:
            data_dir: Directory containing the files
            format: File format ('parquet' or 'csv')

        Returns:
            Dataset object
        """
        data_path = Path(data_dir)

        # Load DataFrames
        if format == "parquet":
            users_df = pd.read_parquet(data_path / "users.parquet")
            jobs_df = pd.read_parquet(data_path / "jobs.parquet")
            interactions_df = pd.read_parquet(data_path / "interactions.parquet")
        else:
            users_df = pd.read_csv(data_path / "users.csv")
            jobs_df = pd.read_csv(data_path / "jobs.csv")
            interactions_df = pd.read_csv(data_path / "interactions.csv")

        # Convert to objects
        users = cls._df_to_users(users_df)
        jobs = cls._df_to_jobs(jobs_df)
        interactions = cls._df_to_interactions(interactions_df)

        print(f"Dataset loaded from {data_path} ({format} format)")
        print(f"  - Users: {len(users)}")
        print(f"  - Jobs: {len(jobs)}")
        print(f"  - Interactions: {len(interactions)}")

        return Dataset(users=users, jobs=jobs, interactions=interactions)

    @staticmethod
    def _users_to_df(users: list[User]) -> pd.DataFrame:
        """Convert User objects to DataFrame."""
        records = []
        for user in users:
            records.append({
                "user_id": user.user_id,
                "skills": ",".join(user.skills) if user.skills else "",
                "experience_years": user.experience_years,
                "desired_salary_min": user.desired_salary_min,
                "desired_salary_max": user.desired_salary_max,
                "desired_locations": ",".join(user.desired_locations) if user.desired_locations else "",
                "desired_categories": ",".join(user.desired_categories) if user.desired_categories else "",
            })
        return pd.DataFrame(records)

    @staticmethod
    def _jobs_to_df(jobs: list[Job]) -> pd.DataFrame:
        """Convert Job objects to DataFrame."""
        records = []
        for job in jobs:
            records.append({
                "job_id": job.job_id,
                "title": job.title,
                "company_id": job.company_id,
                "category": job.category,
                "required_skills": ",".join(job.required_skills) if job.required_skills else "",
                "preferred_skills": ",".join(job.preferred_skills) if job.preferred_skills else "",
                "min_experience_years": job.min_experience_years,
                "salary_min": job.salary_min,
                "salary_max": job.salary_max,
                "location": job.location,
                "remote_ok": job.remote_ok,
                "posted_at": job.posted_at,
            })
        return pd.DataFrame(records)

    @staticmethod
    def _interactions_to_df(interactions: list[Interaction]) -> pd.DataFrame:
        """Convert Interaction objects to DataFrame."""
        records = []
        for interaction in interactions:
            records.append({
                "user_id": interaction.user_id,
                "job_id": interaction.job_id,
                "interaction_type": interaction.interaction_type,
                "timestamp": interaction.timestamp,
                "label": interaction.label,
            })
        return pd.DataFrame(records)

    @staticmethod
    def _df_to_users(df: pd.DataFrame) -> list[User]:
        """Convert DataFrame to User objects."""
        users = []
        for _, row in df.iterrows():
            skills = row["skills"].split(",") if row["skills"] else []
            desired_locations = row["desired_locations"].split(",") if row["desired_locations"] else []
            desired_categories = row["desired_categories"].split(",") if row["desired_categories"] else []

            users.append(User(
                user_id=str(row["user_id"]),
                skills=[s.strip() for s in skills if s.strip()],
                experience_years=int(row["experience_years"]),
                desired_salary_min=int(row["desired_salary_min"]),
                desired_salary_max=int(row["desired_salary_max"]),
                desired_locations=[l.strip() for l in desired_locations if l.strip()],
                desired_categories=[c.strip() for c in desired_categories if c.strip()],
            ))
        return users

    @staticmethod
    def _df_to_jobs(df: pd.DataFrame) -> list[Job]:
        """Convert DataFrame to Job objects."""
        jobs = []
        for _, row in df.iterrows():
            required_skills = row["required_skills"].split(",") if row["required_skills"] else []
            preferred_skills = row["preferred_skills"].split(",") if row["preferred_skills"] else []

            jobs.append(Job(
                job_id=str(row["job_id"]),
                title=str(row["title"]),
                company_id=str(row["company_id"]),
                category=str(row["category"]),
                required_skills=[s.strip() for s in required_skills if s.strip()],
                preferred_skills=[s.strip() for s in preferred_skills if s.strip()],
                min_experience_years=int(row["min_experience_years"]),
                salary_min=int(row["salary_min"]),
                salary_max=int(row["salary_max"]),
                location=str(row["location"]),
                remote_ok=bool(row["remote_ok"]),
                posted_at=str(row["posted_at"]),
            ))
        return jobs

    @staticmethod
    def _df_to_interactions(df: pd.DataFrame) -> list[Interaction]:
        """Convert DataFrame to Interaction objects."""
        interactions = []
        for _, row in df.iterrows():
            interactions.append(Interaction(
                user_id=str(row["user_id"]),
                job_id=str(row["job_id"]),
                interaction_type=str(row["interaction_type"]),
                timestamp=str(row["timestamp"]),
                label=float(row["label"]),
            ))
        return interactions
