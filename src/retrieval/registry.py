"""Registry for retrieval algorithms."""

from typing import Any, Type

from .base import BaseRetriever


class RetrieverRegistry:
    """
    Registry for retriever implementations.

    Allows registering and retrieving retriever classes by name.
    New retrievers can be added using the @register decorator.
    """

    _registry: dict[str, Type[BaseRetriever]] = {}

    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a retriever class.

        Usage:
            @RetrieverRegistry.register("my_retriever")
            class MyRetriever(BaseRetriever):
                ...
        """

        def decorator(retriever_class: Type[BaseRetriever]):
            cls._registry[name] = retriever_class
            return retriever_class

        return decorator

    @classmethod
    def get(cls, name: str, config: dict[str, Any] | None = None) -> BaseRetriever:
        """
        Get a retriever instance by name.

        Args:
            name: Registered name of the retriever
            config: Configuration dictionary

        Returns:
            Retriever instance

        Raises:
            ValueError: If name is not registered
        """
        if name not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(
                f"Unknown retriever: {name}. Available: {available}"
            )
        return cls._registry[name](config)

    @classmethod
    def list_available(cls) -> list[str]:
        """List all registered retriever names."""
        return list(cls._registry.keys())
