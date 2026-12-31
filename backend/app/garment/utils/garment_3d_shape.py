"""Map the sewn front/back image panels onto a measured 3D shirt shell.

This is a standalone garment-shape stage. It does not use a mannequin or
change any source measurements. The torso panels are wrapped as two measured
half-circumference surfaces; sleeve panels receive a separate tubular depth
profile derived from their own silhouette columns.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import numpy as np

from app.garment.utils.panel_sewing import PanelSewingError, SewnGarmentMesh


def _smoothstep(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def shape_garment_3d(
    mesh: SewnGarmentMesh,
    alpha_mask: np.ndarray,
    landmarks: Mapping[str, tuple[float, float]],
    *,
    chest_circumference_px: float,
    sleeve_depth_ratio: float = 0.28,
    sleeve_blend_px: float = 55.0,
) -> SewnGarmentMesh:
    """Curve sewn panels into a measured torso and sleeve shell."""
    mask = np.asarray(alpha_mask)
    if mask.ndim != 2 or not np.any(mask > 0):
        raise PanelSewingError("3D shaping requires a non-empty 2D garment alpha mask.")
    required = ("armpit_l", "armpit_r", "shoulder_l", "shoulder_r")
    missing = [name for name in required if name not in landmarks]
    if not ("cuff_l_center" in landmarks or ("cuff_l" in landmarks and "cuff_l_inner" in landmarks)):
        missing.append("cuff_l/cuff_l_inner")
    if not ("cuff_r_center" in landmarks or ("cuff_r" in landmarks and "cuff_r_inner" in landmarks)):
        missing.append("cuff_r/cuff_r_inner")
    if missing:
        raise PanelSewingError(f"3D shaping is missing torso landmarks: {', '.join(missing)}")
    if not np.isfinite(chest_circumference_px) or chest_circumference_px <= 0:
        raise PanelSewingError("Finished chest circumference must be positive and finite.")
    if not 0 < sleeve_depth_ratio < 1 or sleeve_blend_px <= 0:
        raise PanelSewingError("Sleeve depth ratio and blend width must be positive and valid.")

    left, right = float(landmarks["armpit_l"][0]), float(landmarks["armpit_r"][0])
    if right <= left:
        raise PanelSewingError("Torso armpit landmarks are not ordered left-to-right.")
    radius = chest_circumference_px / (2.0 * np.pi)
    center = (left + right) / 2.0
    original = np.asarray(mesh.vertices, dtype=np.float64)
    shaped = original.copy()
    x, y = original[:, 0], -original[:, 1]
    side = np.where(original[:, 2] >= 0.0, 1.0, -1.0)

    # Chest width is a measured half-circumference arc, not a front-view chord.
    # Map the torso to its curved chord while carrying the adjacent sleeve
    # landmarks through a monotonic piecewise map. This keeps the silhouette
    # connected and preserves each measured shoulder-to-cuff horizontal chord.
    shoulder_l = float(landmarks["shoulder_l"][0])
    shoulder_r = float(landmarks["shoulder_r"][0])
    cuff_l = float(landmarks["cuff_l_center"][0]) if "cuff_l_center" in landmarks else float((landmarks["cuff_l"][0] + landmarks["cuff_l_inner"][0]) / 2.0)
    cuff_r = float(landmarks["cuff_r_center"][0]) if "cuff_r_center" in landmarks else float((landmarks["cuff_r"][0] + landmarks["cuff_r_inner"][0]) / 2.0)
    height, width = mask.shape
    left_side_x, right_side_x = center - radius, center + radius
    left_shoulder_x = center - 0.97 * radius
    right_shoulder_x = center + 0.97 * radius
    left_cuff_x = left_shoulder_x - (shoulder_l - cuff_l)
    right_cuff_x = right_shoulder_x + (cuff_r - shoulder_r)
    source_anchors = np.asarray(
        [0.0, cuff_l, left, shoulder_l, center, shoulder_r, right, cuff_r, width - 1.0],
        dtype=np.float64,
    )
    target_anchors = np.asarray(
        [0.0, left_cuff_x, left_side_x, left_shoulder_x, center,
         right_shoulder_x, right_side_x, right_cuff_x, width - 1.0],
        dtype=np.float64,
    )
    if np.any(np.diff(source_anchors) <= 0) or np.any(np.diff(target_anchors) <= 0):
        raise PanelSewingError("3D torso/sleeve landmark mapping is not strictly monotonic.")
    shaped[:, 0] = np.interp(x, source_anchors, target_anchors)
    theta = np.clip((x - center) / radius, -np.pi / 2.0, np.pi / 2.0)
    torso_region = (x >= left) & (x <= right)
    shaped[:, 2] = np.where(torso_region, side * radius * np.cos(theta), 0.0)

    # Sleeve cross-sections come from the real normalized silhouette. The
    # front/back panel surfaces meet at the two silhouette edges and bulge
    # independently through the sleeve centre, tapering toward the cuff.
    height, width = mask.shape
    binary = mask > 0
    top = np.full(width, np.nan, dtype=np.float64)
    bottom = np.full(width, np.nan, dtype=np.float64)
    for column in np.flatnonzero(binary.any(axis=0)):
        rows = np.flatnonzero(binary[:, column])
        top[column], bottom[column] = float(rows[0]), float(rows[-1])
    valid = np.flatnonzero(np.isfinite(top) & np.isfinite(bottom))
    if len(valid) < 2:
        raise PanelSewingError("Could not derive sleeve cross-sections from the garment silhouette.")
    top = np.interp(np.arange(width), valid, top[valid])
    bottom = np.interp(np.arange(width), valid, bottom[valid])
    column = np.clip(np.rint(x).astype(np.int64), 0, width - 1)
    span = np.maximum(bottom[column] - top[column], 1e-6)
    v = np.clip(2.0 * (y - top[column]) / span - 1.0, -1.0, 1.0)
    sleeve_z = radius * sleeve_depth_ratio * np.sqrt(np.maximum(0.0, 1.0 - v * v))
    sleeve_region = (x < left) | (x > right)
    distance = np.where(x < left, left - x, np.where(x > right, x - right, 0.0))
    sleeve_z *= _smoothstep(distance / sleeve_blend_px)
    shaped[:, 2] = np.where(sleeve_region, side * sleeve_z, shaped[:, 2])

    # UVs retain original image coordinates. Back-panel U is reversed because
    # the back is reflected into the common garment coordinate frame.
    uv = np.column_stack((
        np.where(side > 0, x / max(width - 1, 1), 1.0 - x / max(width - 1, 1)),
        1.0 - y / max(height - 1, 1),
    ))
    if not np.isfinite(shaped).all() or not np.isfinite(uv).all():
        raise PanelSewingError("3D shaping produced non-finite vertices or texture coordinates.")
    return replace(mesh, vertices=shaped, uv_coordinates=uv)


__all__ = ["shape_garment_3d"]
