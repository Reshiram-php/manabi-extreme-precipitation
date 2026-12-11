"""Core package for the Manabi extreme precipitation project."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .model import MLP02

__all__ = ["MLP02"]
__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name == "MLP02":
        from .model import MLP02

        return MLP02
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
