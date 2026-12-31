"""Physical, metre-scaled mannequin geometry for Blender and fitting."""

from __future__ import annotations

import numpy as np
import trimesh

from app.utils.scale import height_scale


def create_physical_mannequin_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    height_cm: float,
) -> trimesh.Trimesh:
    """Convert HMR2 model-space geometry into FITTED's physical body space.

    The input vertices are not camera translated. The returned mesh uses
    metres, Y as its vertical axis, and the existing 180-degree X rotation:
    the head is at maximum Y and the feet are at minimum Y. The original
    HMR2 model origin is preserved.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("vertices must be a non-empty array with shape (N, 3).")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices contains non-finite coordinates.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("faces must be a non-empty triangular array with shape (F, 3).")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("faces contains an index outside the vertex array.")
    if not np.isfinite(height_cm) or height_cm <= 0:
        raise ValueError("height_cm must be a positive finite value.")

    # height_scale returns centimetres per HMR2 model unit.
    metres_per_model_unit = height_scale(vertices, height_cm) / 100.0

    mesh = trimesh.Trimesh(
        vertices=vertices.copy(),
        faces=faces.copy(),
        process=False,
    )

    rotation = trimesh.transformations.rotation_matrix(
        np.radians(180.0),
        [1.0, 0.0, 0.0],
    )
    mesh.apply_transform(rotation)
    mesh.apply_scale(metres_per_model_unit)

    expected_height_m = height_cm / 100.0
    actual_height_m = float(np.ptp(mesh.vertices[:, 1]))
    if not np.isclose(
        actual_height_m,
        expected_height_m,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Physical mannequin height validation failed: "
            f"expected {expected_height_m:.6f} m, "
            f"got {actual_height_m:.6f} m."
        )

    return mesh
