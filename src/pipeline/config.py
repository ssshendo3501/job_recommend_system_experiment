"""Configuration utilities for pipeline."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineConfig:
    """Configuration for recommendation pipeline."""

    # Retrieval config
    retrieval_method: str = "cross_join"
    retrieval_k: int = 100
    retrieval_params: dict[str, Any] = field(default_factory=dict)

    # Ranking config
    ranking_method: str = "gbdt"
    ranking_params: dict[str, Any] = field(default_factory=dict)

    # Post-processing config
    postprocessors: list[dict[str, Any]] = field(default_factory=list)

    # General config
    exclude_seen: bool = True

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "PipelineConfig":
        """Create config from dictionary."""
        return cls(
            retrieval_method=config.get("retrieval", {}).get("method", "cross_join"),
            retrieval_k=config.get("retrieval", {}).get("k", 100),
            retrieval_params=config.get("retrieval", {}).get("params", {}),
            ranking_method=config.get("ranking", {}).get("method", "gbdt"),
            ranking_params=config.get("ranking", {}).get("params", {}),
            postprocessors=config.get("postprocess", []),
            exclude_seen=config.get("exclude_seen", True),
        )
