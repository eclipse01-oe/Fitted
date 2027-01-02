"""Semantic garment-to-mannequin registration."""
from .correspondence import (
    build_correspondence_report,
    place_pattern_panels_in_mannequin_plane,
    resolve_mannequin_target,
)

__all__ = [
    "build_correspondence_report",
    "place_pattern_panels_in_mannequin_plane",
    "resolve_mannequin_target",
]
