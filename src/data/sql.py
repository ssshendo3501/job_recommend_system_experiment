"""SQL interface for Dataset using DuckDB."""

from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from .models import Dataset, User, Job, Interaction


class DatasetSQL:
    """
    SQL interface for querying Dataset objects using DuckDB.

    Allows SQL-based exploratory data analysis on users, jobs, and interactions.

    Usage:
        >>> from src.data import DataGenerator, DatasetSQL
        >>> dataset = DataGenerator(seed=42).generate(1000, 500, 10000)
        >>> ds = DatasetSQL(dataset)
        >>> ds("SELECT category, COUNT(*) FROM jobs GROUP BY category")

    Available tables:
        - users: User data (user_id, skills, experience_years, ...)
        - jobs: Job data (job_id, title, category, required_skills, ...)
        - interactions: Interaction data (user_id, job_id, interaction_type, label, ...)
    """

    def __init__(self, dataset: Optional[Dataset] = None):
        """
        Initialize SQL interface.

        Args:
            dataset: Dataset object to query. If None, use from_parquet() to load.
        """
        self.conn = duckdb.connect()
        self._dataset = dataset

        if dataset is not None:
            self._register_dataset(dataset)

    def _register_dataset(self, dataset: Dataset) -> None:
        """Register Dataset as DuckDB tables."""
        users_df = self._users_to_df(dataset.users)
        jobs_df = self._jobs_to_df(dataset.jobs)
        interactions_df = self._interactions_to_df(dataset.interactions)

        self.conn.register("users", users_df)
        self.conn.register("jobs", jobs_df)
        self.conn.register("interactions", interactions_df)

    @classmethod
    def from_parquet(cls, data_dir: str) -> "DatasetSQL":
        """
        Create DatasetSQL from Parquet files.

        Args:
            data_dir: Directory containing users.parquet, jobs.parquet, interactions.parquet

        Returns:
            DatasetSQL instance
        """
        instance = cls(dataset=None)
        data_path = Path(data_dir)

        # Register Parquet files directly (efficient, no copying)
        instance.conn.execute(f"""
            CREATE VIEW users AS
            SELECT * FROM read_parquet('{data_path / "users.parquet"}')
        """)
        instance.conn.execute(f"""
            CREATE VIEW jobs AS
            SELECT * FROM read_parquet('{data_path / "jobs.parquet"}')
        """)
        instance.conn.execute(f"""
            CREATE VIEW interactions AS
            SELECT * FROM read_parquet('{data_path / "interactions.parquet"}')
        """)

        return instance

    @classmethod
    def from_csv(cls, data_dir: str) -> "DatasetSQL":
        """
        Create DatasetSQL from CSV files.

        Args:
            data_dir: Directory containing users.csv, jobs.csv, interactions.csv

        Returns:
            DatasetSQL instance
        """
        instance = cls(dataset=None)
        data_path = Path(data_dir)

        instance.conn.execute(f"""
            CREATE VIEW users AS
            SELECT * FROM read_csv_auto('{data_path / "users.csv"}')
        """)
        instance.conn.execute(f"""
            CREATE VIEW jobs AS
            SELECT * FROM read_csv_auto('{data_path / "jobs.csv"}')
        """)
        instance.conn.execute(f"""
            CREATE VIEW interactions AS
            SELECT * FROM read_csv_auto('{data_path / "interactions.csv"}')
        """)

        return instance

    def query(self, sql: str) -> pd.DataFrame:
        """
        Execute SQL query and return result as DataFrame.

        Args:
            sql: SQL query string

        Returns:
            Query result as pandas DataFrame
        """
        return self.conn.execute(sql).df()

    def __call__(self, sql: str) -> pd.DataFrame:
        """
        Shortcut for query().

        Usage:
            >>> ds("SELECT * FROM users LIMIT 10")
        """
        return self.query(sql)

    def execute(self, sql: str) -> duckdb.DuckDBPyRelation:
        """
        Execute SQL and return DuckDB relation (for chaining).

        Args:
            sql: SQL query string

        Returns:
            DuckDB relation object
        """
        return self.conn.execute(sql)

    def tables(self) -> pd.DataFrame:
        """List all available tables."""
        return self.query("SHOW TABLES")

    def describe(self, table: str) -> pd.DataFrame:
        """
        Describe table schema.

        Args:
            table: Table name ('users', 'jobs', or 'interactions')
        """
        return self.query(f"DESCRIBE {table}")

    def sample(self, table: str, n: int = 5) -> pd.DataFrame:
        """
        Get sample rows from a table.

        Args:
            table: Table name
            n: Number of rows
        """
        return self.query(f"SELECT * FROM {table} LIMIT {n}")

    def count(self, table: str) -> int:
        """
        Count rows in a table.

        Args:
            table: Table name
        """
        result = self.query(f"SELECT COUNT(*) as cnt FROM {table}")
        return int(result.iloc[0]["cnt"])

    def __enter__(self) -> "DatasetSQL":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - close connection."""
        self.close()

    def close(self) -> None:
        """Close DuckDB connection."""
        self.conn.close()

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


# Convenience function for quick SQL queries
def sql_query(dataset: Dataset, query: str) -> pd.DataFrame:
    """
    Quick SQL query on a Dataset.

    Args:
        dataset: Dataset to query
        query: SQL query string

    Returns:
        Query result as DataFrame

    Example:
        >>> from src.data import DataGenerator, sql_query
        >>> dataset = DataGenerator(seed=42).generate(100, 50, 500)
        >>> sql_query(dataset, "SELECT COUNT(*) FROM users")
    """
    with DatasetSQL(dataset) as ds:
        return ds(query)
