"""Mannequin package exports.

Keep importing lightweight geometry utilities independent from the HMR2 runtime.
The inference service is loaded only when Measurement_service is requested.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .main import Measurement_service


def __getattr__(name: str):
    if name == "Measurement_service":
        from .main import Measurement_service
        return Measurement_service
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Measurement_service",
]
