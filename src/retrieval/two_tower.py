"""Two-Tower retriever using embedding-based similarity."""

from typing import Any

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.data.models import Dataset

from .base import BaseRetriever
from .registry import RetrieverRegistry


@RetrieverRegistry.register("two_tower")
class TwoTowerRetriever(BaseRetriever):
    """
    Two-Tower retriever using separate user and job encoders.

    Architecture:
    - User tower: User features -> User embedding
    - Job tower: Job features -> Job embedding
    - Similarity: Dot product or cosine similarity

    Training:
    - Positive pairs: (user, job) where user applied
    - Negative pairs: Random sampling
    - Loss: BPR-style pairwise loss (approximated)

    This implementation uses sklearn MLPRegressor for simplicity.
    For production, consider PyTorch with proper contrastive loss.
    """

    @property
    def name(self) -> str:
        return "two_tower"

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize Two-Tower retriever.

        Config options:
            embedding_dim: int - Embedding dimension (default: 64)
            hidden_layers: tuple - Hidden layer sizes (default: (128, 64))
            n_negatives: int - Negative samples per positive (default: 4)
            learning_rate: float - Learning rate (default: 0.001)
            max_iter: int - Max training iterations (default: 200)
        """
        super().__init__(config)
        self.embedding_dim = self.config.get("embedding_dim", 64)
        self.hidden_layers = self.config.get("hidden_layers", (128, 64))
        self.n_negatives = self.config.get("n_negatives", 4)
        self.learning_rate = self.config.get("learning_rate", 0.001)
        self.max_iter = self.config.get("max_iter", 200)

        self._user_encoder: MLPRegressor | None = None
        self._job_encoder: MLPRegressor | None = None
        self._user_scaler: StandardScaler | None = None
        self._job_scaler: StandardScaler | None = None

        self._user_features: dict[str, np.ndarray] = {}
        self._job_features: dict[str, np.ndarray] = {}
        self._job_embeddings: np.ndarray | None = None
        self._job_ids: list[str] = []
        self._user_seen: dict[str, set[str]] = {}

        # Feature configuration
        self._all_skills: list[str] = []
        self._all_locations: list[str] = []
        self._all_categories: list[str] = []

    def fit(self, dataset: Dataset) -> "TwoTowerRetriever":
        """
        Fit Two-Tower model on dataset.

        1. Extract features for all users and jobs
        2. Create positive pairs from apply interactions
        3. Sample negative pairs
        4. Train user and job encoders
        5. Pre-compute job embeddings
        """
        self._dataset = dataset

        # Build vocabularies
        self._build_vocabularies(dataset)

        # Extract features
        self._extract_features(dataset)

        # Build user seen map
        self._build_user_seen_map(dataset)

        # Create training pairs
        X_user, X_job, y = self._create_training_pairs(dataset)

        if len(X_user) == 0:
            # No positive interactions, use simple fallback
            self._create_random_embeddings(dataset)
            self.is_fitted = True
            return self

        # Scale features
        self._user_scaler = StandardScaler()
        self._job_scaler = StandardScaler()

        X_user_scaled = self._user_scaler.fit_transform(X_user)
        X_job_scaled = self._job_scaler.fit_transform(X_job)

        # Train user encoder
        self._user_encoder = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers + (self.embedding_dim,),
            learning_rate_init=self.learning_rate,
            max_iter=self.max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
        )

        # Train with pseudo-targets (embedding learning approximation)
        # We use the job features as targets for user encoder
        # This is a simplified approach; proper implementation would use contrastive loss
        user_targets = X_job_scaled[:, : self.embedding_dim]
        if user_targets.shape[1] < self.embedding_dim:
            # Pad with zeros if needed
            padding = np.zeros((user_targets.shape[0], self.embedding_dim - user_targets.shape[1]))
            user_targets = np.hstack([user_targets, padding])

        self._user_encoder.fit(X_user_scaled, user_targets)

        # Train job encoder with same approach
        self._job_encoder = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers + (self.embedding_dim,),
            learning_rate_init=self.learning_rate,
            max_iter=self.max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
        )

        job_targets = X_user_scaled[:, : self.embedding_dim]
        if job_targets.shape[1] < self.embedding_dim:
            padding = np.zeros((job_targets.shape[0], self.embedding_dim - job_targets.shape[1]))
            job_targets = np.hstack([job_targets, padding])

        self._job_encoder.fit(X_job_scaled, job_targets)

        # Pre-compute job embeddings
        self._precompute_job_embeddings(dataset)

        self.is_fitted = True
        return self

    def retrieve(
        self,
        user_id: str,
        k: int = 100,
        exclude_seen: bool = True,
    ) -> list[str]:
        """
        Retrieve top-k candidates using embedding similarity.
        """
        if not self.is_fitted:
            raise ValueError("Retriever not fitted. Call fit() first.")

        if user_id not in self._user_features:
            # Unknown user, return random jobs
            candidates = self._job_ids.copy()
            np.random.shuffle(candidates)
            return candidates[:k]

        # Get user embedding
        user_feat = self._user_features[user_id].reshape(1, -1)
        user_feat_scaled = self._user_scaler.transform(user_feat)
        user_emb = self._user_encoder.predict(user_feat_scaled)[0]

        # Normalize for cosine similarity
        user_emb = user_emb / (np.linalg.norm(user_emb) + 1e-8)

        # Compute similarities with all jobs
        job_embs_normalized = self._job_embeddings / (
            np.linalg.norm(self._job_embeddings, axis=1, keepdims=True) + 1e-8
        )
        scores = job_embs_normalized @ user_emb

        # Rank jobs
        ranked_indices = np.argsort(scores)[::-1]
        candidates = [self._job_ids[i] for i in ranked_indices]

        # Exclude seen jobs
        if exclude_seen and user_id in self._user_seen:
            seen = self._user_seen[user_id]
            candidates = [j for j in candidates if j not in seen]

        return candidates[:k]

    def _build_vocabularies(self, dataset: Dataset) -> None:
        """Build skill, location, and category vocabularies."""
        skills = set()
        locations = set()
        categories = set()

        for user in dataset.users:
            skills.update(user.skills)
            locations.update(user.desired_locations)
            categories.update(user.desired_categories)

        for job in dataset.jobs:
            skills.update(job.required_skills)
            skills.update(job.preferred_skills)
            locations.add(job.location)
            categories.add(job.category)

        self._all_skills = sorted(skills)
        self._all_locations = sorted(locations)
        self._all_categories = sorted(categories)

    def _extract_features(self, dataset: Dataset) -> None:
        """Extract feature vectors for all users and jobs."""
        # User features
        for user in dataset.users:
            self._user_features[user.user_id] = self._user_to_features(user)

        # Job features
        for job in dataset.jobs:
            self._job_features[job.job_id] = self._job_to_features(job)

    def _user_to_features(self, user) -> np.ndarray:
        """Convert user to feature vector."""
        features = []

        # Skill multi-hot
        skill_vec = np.zeros(len(self._all_skills))
        for skill in user.skills:
            if skill in self._all_skills:
                skill_vec[self._all_skills.index(skill)] = 1
        features.extend(skill_vec)

        # Location multi-hot
        loc_vec = np.zeros(len(self._all_locations))
        for loc in user.desired_locations:
            if loc in self._all_locations:
                loc_vec[self._all_locations.index(loc)] = 1
        features.extend(loc_vec)

        # Category multi-hot
        cat_vec = np.zeros(len(self._all_categories))
        for cat in user.desired_categories:
            if cat in self._all_categories:
                cat_vec[self._all_categories.index(cat)] = 1
        features.extend(cat_vec)

        # Numerical features (normalized)
        features.append(user.experience_years / 30.0)
        features.append(user.desired_salary_min / 1000.0)
        features.append(user.desired_salary_max / 1000.0)

        return np.array(features, dtype=np.float32)

    def _job_to_features(self, job) -> np.ndarray:
        """Convert job to feature vector."""
        features = []

        # Required skills multi-hot
        skill_vec = np.zeros(len(self._all_skills))
        for skill in job.required_skills:
            if skill in self._all_skills:
                skill_vec[self._all_skills.index(skill)] = 1
        features.extend(skill_vec)

        # Location one-hot
        loc_vec = np.zeros(len(self._all_locations))
        if job.location in self._all_locations:
            loc_vec[self._all_locations.index(job.location)] = 1
        features.extend(loc_vec)

        # Category one-hot
        cat_vec = np.zeros(len(self._all_categories))
        if job.category in self._all_categories:
            cat_vec[self._all_categories.index(job.category)] = 1
        features.extend(cat_vec)

        # Numerical features (normalized)
        features.append(job.min_experience_years / 30.0)
        features.append(job.salary_min / 1000.0)
        features.append(job.salary_max / 1000.0)

        return np.array(features, dtype=np.float32)

    def _build_user_seen_map(self, dataset: Dataset) -> None:
        """Build map of jobs each user has seen."""
        self._user_seen = {}
        for interaction in dataset.interactions:
            if interaction.user_id not in self._user_seen:
                self._user_seen[interaction.user_id] = set()
            self._user_seen[interaction.user_id].add(interaction.job_id)

    def _create_training_pairs(
        self, dataset: Dataset
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create positive and negative training pairs."""
        X_user = []
        X_job = []
        y = []

        # Positive pairs from apply interactions
        positive_pairs = [
            (i.user_id, i.job_id)
            for i in dataset.interactions
            if i.label > 0
        ]

        if not positive_pairs:
            return np.array([]), np.array([]), np.array([])

        all_job_ids = dataset.get_all_job_ids()

        for user_id, job_id in positive_pairs:
            if user_id not in self._user_features:
                continue
            if job_id not in self._job_features:
                continue

            # Add positive pair
            X_user.append(self._user_features[user_id])
            X_job.append(self._job_features[job_id])
            y.append(1.0)

            # Add negative pairs
            for _ in range(self.n_negatives):
                neg_job_id = np.random.choice(all_job_ids)
                if neg_job_id != job_id and neg_job_id in self._job_features:
                    X_user.append(self._user_features[user_id])
                    X_job.append(self._job_features[neg_job_id])
                    y.append(0.0)

        return np.array(X_user), np.array(X_job), np.array(y)

    def _precompute_job_embeddings(self, dataset: Dataset) -> None:
        """Pre-compute embeddings for all jobs."""
        self._job_ids = dataset.get_all_job_ids()

        job_features = np.array([
            self._job_features[job_id] for job_id in self._job_ids
        ])

        job_features_scaled = self._job_scaler.transform(job_features)
        self._job_embeddings = self._job_encoder.predict(job_features_scaled)

    def _create_random_embeddings(self, dataset: Dataset) -> None:
        """Create random embeddings when no training data available."""
        # Initialize scalers with dummy data
        n_features = len(self._all_skills) + len(self._all_locations) + len(self._all_categories) + 3

        self._user_scaler = StandardScaler()
        self._job_scaler = StandardScaler()

        dummy_data = np.random.randn(10, n_features)
        self._user_scaler.fit(dummy_data)
        self._job_scaler.fit(dummy_data)

        # Create simple passthrough encoders
        self._user_encoder = MLPRegressor(
            hidden_layer_sizes=(self.embedding_dim,),
            max_iter=1,
            random_state=42,
        )
        self._job_encoder = MLPRegressor(
            hidden_layer_sizes=(self.embedding_dim,),
            max_iter=1,
            random_state=42,
        )

        # Fit with random targets
        dummy_targets = np.random.randn(10, self.embedding_dim)
        self._user_encoder.fit(dummy_data, dummy_targets)
        self._job_encoder.fit(dummy_data, dummy_targets)

        # Random job embeddings
        self._job_ids = dataset.get_all_job_ids()
        self._job_embeddings = np.random.randn(len(self._job_ids), self.embedding_dim)
