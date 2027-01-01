"""Map the sewn front/back image panels onto a measured 3D shirt shell.

This is a standalone garment-shape stage. It does not use a mannequin or
change any source measurements. The torso preserves its image-derived row widths and uses an explicit
profile depth prior rather than assuming a circular cross-section from one
circumference. Shoulder width controls shoulder span independently, and sleeve
panels receive a separate tubular depth profile derived from their silhouette.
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
    shoulder_width_px: float | None = None,
    sleeve_length_px: float | None = None,
    sleeve_depth_ratio: float = 0.28,
    torso_depth_ratio: float = 0.72,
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
    if shoulder_width_px is not None and (
        not np.isfinite(shoulder_width_px) or shoulder_width_px <= 0
    ):
        raise PanelSewingError("Finished shoulder width must be positive and finite.")
    if sleeve_length_px is not None and (
        not np.isfinite(sleeve_length_px) or sleeve_length_px <= 0
    ):
        raise PanelSewingError("Finished sleeve length must be positive and finite.")
    if not 0 < sleeve_depth_ratio < 1 or not 0 < torso_depth_ratio < 1.0 or sleeve_blend_px <= 0:
        raise PanelSewingError("Torso/sleeve depth ratios and blend width must be positive and valid.")

    # Armpits are internal torso/sleeve construction junctions, not cuff
    # landmarks and not necessarily between the shoulder x coordinates. They
    # must, however, lie on the normalized garment mask. Reject bad HRNet
    # detections instead of silently using sleeve-edge points as chest anchors.
    height, width = mask.shape
    for name in ("armpit_l", "armpit_r"):
        point = np.asarray(landmarks[name], dtype=np.float64)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise PanelSewingError(f"{name} must be a finite image-space point.")
        px, py = int(np.rint(point[0])), int(np.rint(point[1]))
        if not (0 <= px < width and 0 <= py < height):
            raise PanelSewingError(
                f"{name}={tuple(point)} falls outside the normalized garment image."
            )
        # HRNet junctions can land a few pixels just outside an antialiased
        # alpha edge. Allow a 5 px local tolerance, but reject points in the
        # empty background. The profile's sleeve-inner and cuff landmarks are
        # validated separately by the panel-boundary stage.
        y0, y1 = max(0, py - 5), min(height, py + 6)
        x0, x1 = max(0, px - 5), min(width, px + 6)
        if not np.any(mask[y0:y1, x0:x1] > 0):
            raise PanelSewingError(
                f"{name}={tuple(point)} is outside the normalized garment silhouette "
                "by more than the 5 px landmark tolerance."
            )

    left, right = float(landmarks["armpit_l"][0]), float(landmarks["armpit_r"][0])
    if right <= left:
        raise PanelSewingError("Torso armpit landmarks are not ordered left-to-right.")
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
    # Use shoulder-to-cuff anchors for the horizontal silhouette mapping.
    # Armpit and shoulder x coordinates can legitimately coincide (especially
    # in compact/test silhouettes), so they must not be separate 1-D anchors.
    # The torso's measured circumference controls its depth; its front-view
    # width is bounded by the shoulder anchors.
    # Shoulder span is an independent garment measurement. The torso radius
    # controls chest curvature only; it must not silently replace shoulder width.
    shoulder_span = (
        float(shoulder_width_px)
        if shoulder_width_px is not None
        else float(shoulder_r - shoulder_l)
    )
    left_shoulder_x = center - shoulder_span / 2.0
    right_shoulder_x = center + shoulder_span / 2.0
    left_cuff_y = (
        float(landmarks["cuff_l_center"][1])
        if "cuff_l_center" in landmarks
        else float((landmarks["cuff_l"][1] + landmarks["cuff_l_inner"][1]) / 2.0)
    )
    right_cuff_y = (
        float(landmarks["cuff_r_center"][1])
        if "cuff_r_center" in landmarks
        else float((landmarks["cuff_r"][1] + landmarks["cuff_r_inner"][1]) / 2.0)
    )
    left_shoulder_y = float(landmarks["shoulder_l"][1])
    right_shoulder_y = float(landmarks["shoulder_r"][1])
    left_sleeve_dx = shoulder_l - cuff_l
    right_sleeve_dx = cuff_r - shoulder_r
    if sleeve_length_px is not None:
        left_source_length = float(np.hypot(left_sleeve_dx, left_shoulder_y - left_cuff_y))
        right_source_length = float(np.hypot(right_sleeve_dx, right_cuff_y - right_shoulder_y))
        if left_source_length <= 1e-6 or right_source_length <= 1e-6:
            raise PanelSewingError("Sleeve shoulder-to-cuff chord is degenerate.")
        left_sleeve_dx = float(sleeve_length_px) * left_sleeve_dx / left_source_length
        right_sleeve_dx = float(sleeve_length_px) * right_sleeve_dx / right_source_length
    left_cuff_x = left_shoulder_x - left_sleeve_dx
    right_cuff_x = right_shoulder_x + right_sleeve_dx
    source_anchors = np.asarray(
        [cuff_l, shoulder_l, center, shoulder_r, cuff_r],
        dtype=np.float64,
    )
    target_anchors = np.asarray(
        [left_cuff_x, left_shoulder_x, center, right_shoulder_x, right_cuff_x],
        dtype=np.float64,
    )
    if np.any(np.diff(source_anchors) <= 0) or np.any(np.diff(target_anchors) <= 0):
        raise PanelSewingError(
            "3D shoulder-to-cuff landmark mapping is not strictly monotonic; "
            "check cuff and shoulder landmark ordering."
        )
    mapped_x = np.interp(x, source_anchors, target_anchors)
    left_extrapolation = x < source_anchors[0]
    right_extrapolation = x > source_anchors[-1]
    mapped_x[left_extrapolation] = (
        target_anchors[0]
        + (x[left_extrapolation] - source_anchors[0])
        * (target_anchors[1] - target_anchors[0])
        / (source_anchors[1] - source_anchors[0])
    )
    mapped_x[right_extrapolation] = (
        target_anchors[-1]
        + (x[right_extrapolation] - source_anchors[-1])
        * (target_anchors[-1] - target_anchors[-2])
        / (source_anchors[-1] - source_anchors[-2])
    )
    # Keep the measured/image-derived X silhouette. Do not force a circular
    # cross-section from chest circumference: one circumference does not
    # determine torso depth. Instead, derive each row's local half-width from
    # the garment mask and apply a profile-controlled, elliptical depth prior. The default is deliberately
    # configurable; it is a construction prior, not a value inferred from
    # circumference alone.
    # This preserves the actual taper from chest to hem while keeping the
    # front/back panels continuous at their shared side boundaries.
    binary = mask > 0
    row_left = np.full(height, np.nan, dtype=np.float64)
    row_right = np.full(height, np.nan, dtype=np.float64)
    # Restrict each row to the torso corridor between the two armpit
    # landmarks. The full silhouette row also contains sleeve pixels; using
    # that width here inflated torso depth by treating sleeve span as chest
    # width (the broad slab visible in the mannequin preview).
    torso_columns = np.arange(width, dtype=np.float64)
    torso_corridor = (torso_columns >= left) & (torso_columns <= right)
    for row_index in np.flatnonzero(binary.any(axis=1)):
        columns = np.flatnonzero(binary[row_index] & torso_corridor)
        if len(columns):
            row_left[row_index] = float(columns[0])
            row_right[row_index] = float(columns[-1])
    valid_rows = np.flatnonzero(np.isfinite(row_left) & np.isfinite(row_right))
    if len(valid_rows) < 2:
        raise PanelSewingError("Could not derive torso depth from garment silhouette rows.")
    row_left = np.interp(np.arange(height), valid_rows, row_left[valid_rows])
    row_right = np.interp(np.arange(height), valid_rows, row_right[valid_rows])
    row_index = np.clip(np.rint(y).astype(np.int64), 0, height - 1)
    local_left = row_left[row_index]
    local_width = np.maximum(row_right[row_index] - local_left, 1.0)
    across = np.clip(2.0 * (x - local_left) / local_width - 1.0, -1.0, 1.0)
    local_depth = local_width * 0.5 * float(torso_depth_ratio) * np.sqrt(
        np.maximum(0.0, 1.0 - across * across)
    )
    torso_region = (
        (x >= left) & (x <= right)
        & (y >= min(left_shoulder_y, right_shoulder_y))
    )
    shaped[:, 0] = mapped_x
    shaped[:, 2] = np.where(torso_region, side * local_depth, 0.0)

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
    sleeve_depth_base = float(chest_circumference_px) * 0.08
    sleeve_z = sleeve_depth_base * sleeve_depth_ratio * np.sqrt(np.maximum(0.0, 1.0 - v * v))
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
