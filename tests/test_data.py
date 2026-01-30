"""Tests for data module."""

import pytest

from src.data.generator import DataGenerator
from src.data.models import Dataset, User, Job, Interaction
from src.data.features import FeatureBuilder
from src.data.splitter import DataSplitter, create_ground_truth


class TestDataGenerator:
    """Tests for DataGenerator."""

    def test_generate_creates_dataset(self):
        """Test that generate creates a valid dataset."""
        generator = DataGenerator(seed=42)
        dataset = generator.generate(n_users=10, n_jobs=5, n_interactions=20)

        assert isinstance(dataset, Dataset)
        assert len(dataset.users) == 10
        assert len(dataset.jobs) == 5
        assert len(dataset.interactions) == 20

    def test_users_have_required_fields(self):
        """Test that generated users have all required fields."""
        generator = DataGenerator(seed=42)
        dataset = generator.generate(n_users=5, n_jobs=3, n_interactions=10)

        for user in dataset.users:
            assert user.user_id.startswith("user_")
            assert isinstance(user.skills, list)
            assert len(user.skills) > 0
            assert user.experience_years >= 0
            assert user.desired_salary_min > 0
            assert user.desired_salary_max >= user.desired_salary_min
            assert len(user.desired_locations) > 0
            assert len(user.desired_categories) > 0

    def test_jobs_have_required_fields(self):
        """Test that generated jobs have all required fields."""
        generator = DataGenerator(seed=42)
        dataset = generator.generate(n_users=5, n_jobs=3, n_interactions=10)

        for job in dataset.jobs:
            assert job.job_id.startswith("job_")
            assert len(job.title) > 0
            assert job.company_id.startswith("company_")
            assert len(job.category) > 0
            assert len(job.required_skills) > 0
            assert job.min_experience_years >= 0
            assert job.salary_min > 0
            assert job.salary_max >= job.salary_min

    def test_interactions_reference_valid_entities(self):
        """Test that interactions reference valid users and jobs."""
        generator = DataGenerator(seed=42)
        dataset = generator.generate(n_users=5, n_jobs=3, n_interactions=10)

        user_ids = {u.user_id for u in dataset.users}
        job_ids = {j.job_id for j in dataset.jobs}

        for interaction in dataset.interactions:
            assert interaction.user_id in user_ids
            assert interaction.job_id in job_ids
            assert interaction.interaction_type in ("view", "click", "bookmark", "apply")

    def test_seed_reproducibility(self):
        """Test that same seed produces same results."""
        gen1 = DataGenerator(seed=123)
        gen2 = DataGenerator(seed=123)

        ds1 = gen1.generate(n_users=5, n_jobs=3, n_interactions=10)
        ds2 = gen2.generate(n_users=5, n_jobs=3, n_interactions=10)

        assert ds1.users[0].user_id == ds2.users[0].user_id
        assert ds1.jobs[0].job_id == ds2.jobs[0].job_id


class TestDataset:
    """Tests for Dataset class."""

    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        generator = DataGenerator(seed=42)
        return generator.generate(n_users=10, n_jobs=5, n_interactions=50)

    def test_get_user(self, sample_dataset):
        """Test user lookup by ID."""
        user = sample_dataset.users[0]
        retrieved = sample_dataset.get_user(user.user_id)
        assert retrieved == user

        # Non-existent user
        assert sample_dataset.get_user("nonexistent") is None

    def test_get_job(self, sample_dataset):
        """Test job lookup by ID."""
        job = sample_dataset.jobs[0]
        retrieved = sample_dataset.get_job(job.job_id)
        assert retrieved == job

        # Non-existent job
        assert sample_dataset.get_job("nonexistent") is None

    def test_get_user_interactions(self, sample_dataset):
        """Test getting user interactions."""
        user_id = sample_dataset.interactions[0].user_id
        interactions = sample_dataset.get_user_interactions(user_id)

        assert all(i.user_id == user_id for i in interactions)

    def test_to_interaction_matrix(self, sample_dataset):
        """Test interaction matrix creation."""
        matrix, user_ids, job_ids = sample_dataset.to_interaction_matrix()

        assert matrix.shape == (len(user_ids), len(job_ids))
        assert len(user_ids) == len(sample_dataset.users)
        assert len(job_ids) == len(sample_dataset.jobs)


class TestFeatureBuilder:
    """Tests for FeatureBuilder."""

    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        generator = DataGenerator(seed=42)
        return generator.generate(n_users=10, n_jobs=5, n_interactions=50)

    def test_build_single_pair(self, sample_dataset):
        """Test building features for a single user-job pair."""
        builder = FeatureBuilder(sample_dataset)

        user = sample_dataset.users[0]
        job = sample_dataset.jobs[0]

        features = builder.build(user, job)

        # Check required features exist
        assert "skill_match_ratio" in features
        assert "experience_gap" in features
        assert "salary_match" in features
        assert "location_match" in features
        assert "category_match" in features

    def test_build_batch(self, sample_dataset):
        """Test building features for multiple pairs."""
        builder = FeatureBuilder(sample_dataset)

        user_id = sample_dataset.users[0].user_id
        job_ids = [j.job_id for j in sample_dataset.jobs[:3]]

        df = builder.build_batch(user_id, job_ids)

        assert len(df) == 3
        assert "skill_match_ratio" in df.columns

    def test_build_training_data(self, sample_dataset):
        """Test building training data from dataset."""
        builder = FeatureBuilder(sample_dataset)

        features, labels = builder.build_training_data()

        assert len(features) == len(labels)
        assert len(features) == len(sample_dataset.interactions)


class TestDataSplitter:
    """Tests for DataSplitter."""

    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        generator = DataGenerator(seed=42)
        return generator.generate(n_users=100, n_jobs=50, n_interactions=500)

    def test_random_split(self, sample_dataset):
        """Test random splitting."""
        splitter = DataSplitter(seed=42)
        split = splitter.split(
            sample_dataset,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
        )

        total = (
            len(split.train.interactions)
            + len(split.val.interactions)
            + len(split.test.interactions)
        )
        assert total == len(sample_dataset.interactions)

    def test_split_ratios(self, sample_dataset):
        """Test that split ratios are approximately correct."""
        splitter = DataSplitter(seed=42)
        split = splitter.split(
            sample_dataset,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
        )

        n_total = len(sample_dataset.interactions)
        train_ratio = len(split.train.interactions) / n_total
        val_ratio = len(split.val.interactions) / n_total
        test_ratio = len(split.test.interactions) / n_total

        # Allow 5% tolerance
        assert abs(train_ratio - 0.7) < 0.05
        assert abs(val_ratio - 0.2) < 0.05
        assert abs(test_ratio - 0.1) < 0.05


class TestGroundTruth:
    """Tests for ground truth creation."""

    def test_create_ground_truth(self):
        """Test ground truth creation from interactions."""
        generator = DataGenerator(seed=42)
        dataset = generator.generate(n_users=10, n_jobs=5, n_interactions=50)

        ground_truth = create_ground_truth(dataset, interaction_types=["apply"])

        # Ground truth should only include apply interactions
        for user_id, job_ids in ground_truth.items():
            for job_id in job_ids:
                # Find the interaction
                found = False
                for i in dataset.interactions:
                    if (
                        i.user_id == user_id
                        and i.job_id == job_id
                        and i.interaction_type == "apply"
                    ):
                        found = True
                        break
                assert found, f"Job {job_id} not found as apply for user {user_id}"
