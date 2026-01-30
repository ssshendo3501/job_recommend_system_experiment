"""Pipeline module for integrating recommendation stages."""

from .recommender import RecommendPipeline
from .config import PipelineConfig

__all__ = [
    "RecommendPipeline",
    "PipelineConfig",
]
