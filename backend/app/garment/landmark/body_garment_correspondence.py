"""Semantic body-to-garment landmark deformation.

The caller supplies explicitly paired garment/body anchors in one aligned
coordinate frame. Target anchors must already include the desired garment
ease; this module never snaps cloth directly onto the body surface.

The resulting anchor displacements are interpolated over garment vertices
using inverse-distance weighting. Exact anchor vertices land exactly on
their targets. Pattern topology and sewing constraints remain the
responsibility of the pattern/assembly stages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LandmarkPair:
    """A semantic garment landmark paired with an anatomical body landmark."""

    garment: str
    body: str
    region: str

    def __post_init__(self) -> None:
        if not self.garment.strip() or not self.body.strip() or not self.region.strip():
            raise ValueError("Landmark pair names and region must be non-empty.")


def _points(values: Mapping[str, object], label: str) -> tuple[list[str], FloatArray]:
    names = list(values)
    if not names:
        raise ValueError(f"{label} must contain at least one landmark.")
    points = np.asarray([values[name] for name in names], dtype=np.float64)
    if points.shape != (len(names), 3):
        raise ValueError(f"{label} coordinates must each contain exactly three values.")
    if not np.isfinite(points).all():
        raise ValueError(f"{label} coordinates must be finite.")
    return names, points


def deform_vertices_by_landmarks(
    vertices: object,
    source_landmarks: Mapping[str, object],
    target_landmarks: Mapping[str, object],
    *,
    power: float = 2.0,
    exact_tolerance: float = 1e-8,
) -> FloatArray:
    """Interpolate paired anchor displacements across a garment surface.

    Keys in source_landmarks and target_landmarks are garment semantic names.
    Each target coordinate is the desired fitted location of that garment
    landmark (body landmark plus any required ease offset).

    This is an initial placement/deformation field, not cloth simulation.
    """
    mesh = np.asarray(vertices, dtype=np.float64)
    if mesh.ndim != 2 or mesh.shape[1] != 3 or not np.isfinite(mesh).all():
        raise ValueError("vertices must be a finite array with shape (N, 3).")
    if not np.isfinite(power) or power <= 0:
        raise ValueError("power must be a positive finite number.")
    if not np.isfinite(exact_tolerance) or exact_tolerance < 0:
        raise ValueError("exact_tolerance must be finite and non-negative.")

    source_names, source = _points(source_landmarks, "source_landmarks")
    target_names, target = _points(target_landmarks, "target_landmarks")
    if set(source_names) != set(target_names):
        missing = sorted(set(source_names) - set(target_names))
        extra = sorted(set(target_names) - set(source_names))
        raise ValueError(f"Landmark keys differ; missing targets={missing}, extra targets={extra}.")
    # Keep source/target arrays in the same deterministic semantic order.
    target_by_name = dict(zip(target_names, target))
    target = np.asarray([target_by_name[name] for name in source_names])
    displacement = target - source

    if len(mesh) == 0:
        return mesh.copy()

    distances = np.linalg.norm(mesh[:, None, :] - source[None, :, :], axis=2)
    nearest = np.argmin(distances, axis=1)
    exact = distances <= exact_tolerance
    weights = 1.0 / np.maximum(distances, exact_tolerance or np.finfo(float).eps) ** power
    weights /= weights.sum(axis=1, keepdims=True)
    interpolated = weights @ displacement

    # Preserve exact anchor correspondence, even when multiple anchors coincide.
    for vertex_index in range(len(mesh)):
        exact_indices = np.flatnonzero(exact[vertex_index])
        if exact_indices.size:
            interpolated[vertex_index] = displacement[exact_indices].mean(axis=0)

    # The nearest array is deliberately computed above to make tie behaviour
    # deterministic for diagnostics/extensions; exact anchors are handled first.
    _ = nearest
    return mesh + interpolated


__all__ = ["LandmarkPair", "deform_vertices_by_landmarks"]
