"""Data splitting utilities for train/validation/test sets."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .models import Dataset, Interaction


@dataclass
class SplitResult:
    """Result of data splitting."""

    train: Dataset
    val: Dataset
    test: Dataset

    def summary(self) -> dict:
        """Get summary of split sizes."""
        return {
            "train": self.train.summary(),
            "val": self.val.summary(),
            "test": self.test.summary(),
        }


class DataSplitter:
    """
    Split dataset into train/validation/test sets.

    Supports:
    - Random split
    - Temporal split (by timestamp)
    - User-based split (ensure each user appears in only one split)
    """

    def __init__(self, seed: int = 42):
        """
        Initialize splitter.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def split(
        self,
        dataset: Dataset,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        strategy: Literal["random", "temporal", "user"] = "random",
    ) -> SplitResult:
        """
        Split dataset into train/validation/test sets.

        Args:
            dataset: Dataset to split
            train_ratio: Fraction for training set
            val_ratio: Fraction for validation set
            test_ratio: Fraction for test set
            strategy: Split strategy ('random', 'temporal', or 'user')

        Returns:
            SplitResult containing train, val, and test datasets
        """
        # Normalize ratios
        total = train_ratio + val_ratio + test_ratio
        train_ratio /= total
        val_ratio /= total

        if strategy == "random":
            return self._random_split(dataset, train_ratio, val_ratio)
        elif strategy == "temporal":
            return self._temporal_split(dataset, train_ratio, val_ratio)
        elif strategy == "user":
            return self._user_split(dataset, train_ratio, val_ratio)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _random_split(
        self,
        dataset: Dataset,
        train_ratio: float,
        val_ratio: float,
    ) -> SplitResult:
        """Random split of interactions."""
        interactions = dataset.interactions.copy()
        self.rng.shuffle(interactions)

        n = len(interactions)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_interactions = interactions[:train_end]
        val_interactions = interactions[train_end:val_end]
        test_interactions = interactions[val_end:]

        return SplitResult(
            train=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=train_interactions,
            ),
            val=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=val_interactions,
            ),
            test=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=test_interactions,
            ),
        )

    def _temporal_split(
        self,
        dataset: Dataset,
        train_ratio: float,
        val_ratio: float,
    ) -> SplitResult:
        """Split by timestamp (older data for training)."""
        # Sort by timestamp
        interactions = sorted(dataset.interactions, key=lambda x: x.timestamp)

        n = len(interactions)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_interactions = interactions[:train_end]
        val_interactions = interactions[train_end:val_end]
        test_interactions = interactions[val_end:]

        return SplitResult(
            train=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=train_interactions,
            ),
            val=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=val_interactions,
            ),
            test=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=test_interactions,
            ),
        )

    def _user_split(
        self,
        dataset: Dataset,
        train_ratio: float,
        val_ratio: float,
    ) -> SplitResult:
        """Split by user (each user in only one set)."""
        user_ids = list({i.user_id for i in dataset.interactions})
        self.rng.shuffle(user_ids)

        n = len(user_ids)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_users = set(user_ids[:train_end])
        val_users = set(user_ids[train_end:val_end])
        test_users = set(user_ids[val_end:])

        train_interactions = [
            i for i in dataset.interactions if i.user_id in train_users
        ]
        val_interactions = [i for i in dataset.interactions if i.user_id in val_users]
        test_interactions = [
            i for i in dataset.interactions if i.user_id in test_users
        ]

        return SplitResult(
            train=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=train_interactions,
            ),
            val=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=val_interactions,
            ),
            test=Dataset(
                users=dataset.users,
                jobs=dataset.jobs,
                interactions=test_interactions,
            ),
        )


def create_ground_truth(
    dataset: Dataset,
    interaction_types: list[str] | None = None,
) -> dict[str, list[str]]:
    """
    Create ground truth dictionary for evaluation.

    Args:
        dataset: Dataset containing interactions
        interaction_types: Types to consider as positive (default: ['apply'])

    Returns:
        Dictionary mapping user_id to list of relevant job_ids
    """
    if interaction_types is None:
        interaction_types = ["apply"]

    ground_truth: dict[str, list[str]] = {}

    for interaction in dataset.interactions:
        if interaction.interaction_type in interaction_types:
            if interaction.user_id not in ground_truth:
                ground_truth[interaction.user_id] = []
            if interaction.job_id not in ground_truth[interaction.user_id]:
                ground_truth[interaction.user_id].append(interaction.job_id)

    return ground_truth
