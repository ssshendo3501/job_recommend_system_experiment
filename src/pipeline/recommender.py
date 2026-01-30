"""Recommendation pipeline integrating all stages."""

from typing import Any

import pandas as pd

from src.data.features import FeatureBuilder
from src.data.models import Dataset
from src.postprocess.base import BasePostProcessor
from src.postprocess.registry import PostProcessorRegistry
from src.ranking.base import BaseRanker
from src.ranking.registry import RankerRegistry
from src.retrieval.base import BaseRetriever
from src.retrieval.registry import RetrieverRegistry

from .config import PipelineConfig


class RecommendPipeline:
    """
    End-to-end recommendation pipeline.

    Stages:
    1. Retrieval: Generate candidate set (e.g., CrossJoin, Two-Tower)
    2. Ranking: Score candidates with GBDT
    3. Post-processing: Apply diversity and business rules
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        ranker: BaseRanker,
        postprocessors: list[BasePostProcessor] | None = None,
        feature_builder: FeatureBuilder | None = None,
        retrieval_k: int = 100,
    ):
        """
        Initialize recommendation pipeline.

        Args:
            retriever: Candidate retrieval model
            ranker: Ranking model
            postprocessors: List of post-processors to apply
            feature_builder: Feature builder for ranking
            retrieval_k: Number of candidates to retrieve
        """
        self.retriever = retriever
        self.ranker = ranker
        self.postprocessors = postprocessors or []
        self.feature_builder = feature_builder
        self.retrieval_k = retrieval_k
        self._dataset: Dataset | None = None

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "RecommendPipeline":
        """
        Create pipeline from configuration.

        Args:
            config: Pipeline configuration

        Returns:
            RecommendPipeline instance
        """
        retriever = RetrieverRegistry.get(
            config.retrieval_method,
            config.retrieval_params,
        )
        ranker = RankerRegistry.get(
            config.ranking_method,
            config.ranking_params,
        )

        postprocessors = []
        for pp_config in config.postprocessors:
            pp = PostProcessorRegistry.get(
                pp_config["method"],
                pp_config.get("params", {}),
            )
            postprocessors.append(pp)

        return cls(
            retriever=retriever,
            ranker=ranker,
            postprocessors=postprocessors,
            retrieval_k=config.retrieval_k,
        )

    def fit(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset | None = None,
    ) -> "RecommendPipeline":
        """
        Fit the pipeline on training data.

        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset (optional, for early stopping)

        Returns:
            self for method chaining
        """
        self._dataset = train_dataset

        # Initialize feature builder
        self.feature_builder = FeatureBuilder(train_dataset)

        # Fit retriever
        self.retriever.fit(train_dataset)

        # Build training features for ranker
        train_features, train_labels = self.feature_builder.build_training_data(
            train_dataset
        )

        # Build validation features if provided
        val_features = None
        val_labels = None
        if val_dataset is not None:
            # Set dataset for feature builder temporarily
            orig_dataset = self.feature_builder.dataset
            self.feature_builder.set_dataset(val_dataset)
            val_features, val_labels = self.feature_builder.build_training_data(
                val_dataset
            )
            self.feature_builder.set_dataset(orig_dataset)

        # Fit ranker
        self.ranker.fit(train_features, train_labels, val_features, val_labels)

        # Set dataset for post-processors
        for pp in self.postprocessors:
            pp.set_dataset(train_dataset)

        return self

    def recommend(
        self,
        user_id: str,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> list[str]:
        """
        Generate recommendations for a user.

        Args:
            user_id: Target user ID
            n: Number of recommendations to return
            exclude_seen: Whether to exclude already-seen jobs

        Returns:
            List of recommended job IDs
        """
        if self._dataset is None or self.feature_builder is None:
            raise ValueError("Pipeline not fitted. Call fit() first.")

        # Stage 1: Retrieve candidates
        candidates = self.retriever.retrieve(
            user_id,
            k=self.retrieval_k,
            exclude_seen=exclude_seen,
        )

        if not candidates:
            return []

        # Stage 2: Build features and rank
        features = self.feature_builder.build_batch(
            user_id,
            candidates,
            include_ids=True,
        )

        if features.empty:
            return []

        ranked = self.ranker.rank(features, candidates)

        # Stage 3: Apply post-processors
        for pp in self.postprocessors:
            ranked = pp.process(ranked, user_id)

        # Extract top-n job IDs
        return [job_id for job_id, _ in ranked[:n]]

    def recommend_batch(
        self,
        user_ids: list[str],
        n: int = 10,
        exclude_seen: bool = True,
    ) -> dict[str, list[str]]:
        """
        Generate recommendations for multiple users.

        Args:
            user_ids: List of user IDs
            n: Number of recommendations per user
            exclude_seen: Whether to exclude seen jobs

        Returns:
            Dictionary mapping user_id to list of job_ids
        """
        return {
            user_id: self.recommend(user_id, n, exclude_seen)
            for user_id in user_ids
        }

    def get_scores(
        self,
        user_id: str,
        job_ids: list[str],
    ) -> dict[str, float]:
        """
        Get ranking scores for specific user-job pairs.

        Args:
            user_id: User ID
            job_ids: List of job IDs to score

        Returns:
            Dictionary mapping job_id to score
        """
        if self._dataset is None or self.feature_builder is None:
            raise ValueError("Pipeline not fitted. Call fit() first.")

        features = self.feature_builder.build_batch(
            user_id,
            job_ids,
            include_ids=True,
        )

        if features.empty:
            return {}

        scores = self.ranker.predict(features)
        return dict(zip(job_ids, scores))

    def get_feature_importance(self) -> dict[str, float] | None:
        """Get feature importance from the ranker."""
        return self.ranker.get_feature_importance()
