"""A tiny, dependency-free component registry.

Every extension point in the toolkit (policies, environments, model adapters,
data formats, benchmarks) is registered here so that new components can be
plugged in by name — from user code or third-party packages.
"""
from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Name -> object registry with a decorator-friendly API."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """Decorator: ``@REGISTRY.register("name")``."""

        def deco(obj: T) -> T:
            if name in self._items:
                raise KeyError(f"{self.name!r} already registered: {name!r}")
            self._items[name] = obj
            return obj

        return deco

    def add(self, name: str, obj: T, *, override: bool = False) -> None:
        if name in self._items and not override:
            raise KeyError(f"{self.name!r} already registered: {name!r}")
        self._items[name] = obj

    def get(self, name: str) -> T:
        if name not in self._items:
            raise KeyError(f"unknown {self.name!r}: {name!r}; available: {self.list()}")
        return self._items[name]

    def list(self) -> list[str]:
        return sorted(self._items)

    def keys(self) -> list[str]:
        return self.list()

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __getitem__(self, name: str) -> T:
        return self.get(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self.list())

    def __len__(self) -> int:
        return len(self._items)
