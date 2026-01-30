"""Registry for ranking algorithms."""

from typing import Any, Type

from .base import BaseRanker


class RankerRegistry:
    """
    Registry for ranker implementations.

    Allows registering and retrieving ranker classes by name.
    New rankers can be added using the @register decorator.
    """

    _registry: dict[str, Type[BaseRanker]] = {}

    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a ranker class.

        Usage:
            @RankerRegistry.register("my_ranker")
            class MyRanker(BaseRanker):
                ...
        """

        def decorator(ranker_class: Type[BaseRanker]):
            cls._registry[name] = ranker_class
            return ranker_class

        return decorator

    @classmethod
    def get(cls, name: str, config: dict[str, Any] | None = None) -> BaseRanker:
        """
        Get a ranker instance by name.

        Args:
            name: Registered name of the ranker
            config: Configuration dictionary

        Returns:
            Ranker instance

        Raises:
            ValueError: If name is not registered
        """
        if name not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(f"Unknown ranker: {name}. Available: {available}")
        return cls._registry[name](config)

    @classmethod
    def list_available(cls) -> list[str]:
        """List all registered ranker names."""
        return list(cls._registry.keys())
