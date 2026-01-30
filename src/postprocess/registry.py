"""Registry for post-processing algorithms."""

from typing import Any, Type

from .base import BasePostProcessor


class PostProcessorRegistry:
    """
    Registry for post-processor implementations.

    Allows registering and retrieving post-processor classes by name.
    New post-processors can be added using the @register decorator.
    """

    _registry: dict[str, Type[BasePostProcessor]] = {}

    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a post-processor class.

        Usage:
            @PostProcessorRegistry.register("my_processor")
            class MyProcessor(BasePostProcessor):
                ...
        """

        def decorator(processor_class: Type[BasePostProcessor]):
            cls._registry[name] = processor_class
            return processor_class

        return decorator

    @classmethod
    def get(
        cls, name: str, config: dict[str, Any] | None = None
    ) -> BasePostProcessor:
        """
        Get a post-processor instance by name.

        Args:
            name: Registered name of the post-processor
            config: Configuration dictionary

        Returns:
            PostProcessor instance

        Raises:
            ValueError: If name is not registered
        """
        if name not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(
                f"Unknown post-processor: {name}. Available: {available}"
            )
        return cls._registry[name](config)

    @classmethod
    def list_available(cls) -> list[str]:
        """List all registered post-processor names."""
        return list(cls._registry.keys())
