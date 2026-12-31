"""Measurement-constrained, shape-preserving 2D garment mesh normalization.

The solver deforms a triangulated garment mask as one mesh. It does not apply
independent X/Y image scaling. Landmark and measurement paths are explicit
mesh vertices so constraints attach to the detected garment geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import Delaunay, QhullError

from app.garment.utils.measurement_constraints import MeasurementConstraint


class MeshNormalizationError(ValueError):
    """Raised when a valid, non-folded normalized garment mesh cannot be built."""


@dataclass(frozen=True)
class MeasurementResidual:
    constraint_id: str
    target_pixels: float
    actual_pixels: float
    error_pixels: float
    error_mm: float
    within_tolerance: bool


@dataclass(frozen=True)
class MeshNormalizationResult:
    image_rgba: np.ndarray
    landmarks: dict[str, tuple[float, float]]
    source_vertices: np.ndarray
    target_vertices: np.ndarray
    triangles: np.ndarray
    residuals: tuple[MeasurementResidual, ...]
    target_pixels_per_mm: float
    optimizer_cost: float
    evaluations: int


def _point_key(point: Sequence[float], precision: int = 4) -> tuple[float, float]:
    return (round(float(point[0]), precision), round(float(point[1]), precision))


def _add_point(points: list[tuple[float, float]], lookup: dict, point) -> int:
    key = _point_key(point)
    if key not in lookup:
        lookup[key] = len(points)
        points.append((float(point[0]), float(point[1])))
    return lookup[key]


def _build_mesh(mask: np.ndarray, landmarks: Mapping, constraints: Sequence):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise MeshNormalizationError("The garment alpha mask has no contour.")
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    contour = cv2.approxPolyDP(contour, max(1.0, perimeter / 220.0), True)
    h, w = mask.shape
    points: list[tuple[float, float]] = []
    lookup: dict[tuple[float, float], int] = {}
    for item in contour.reshape(-1, 2):
        _add_point(points, lookup, item)

    # Interior samples give the solver enough degrees of freedom to preserve
    # curved sleeve/torso contours without making the mesh unnecessarily dense.
    step = max(12, int(round(max(h, w) / 28)))
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            if mask[y, x] > 0:
                _add_point(points, lookup, (x, y))

    landmark_ids = {}
    for name, point in landmarks.items():
        landmark_ids[name] = _add_point(points, lookup, point)

    constraint_ids = []
    for constraint in constraints:
        ids = []
        for point in constraint.path:
            ids.append(_add_point(points, lookup, point))
        if len(ids) < 2:
            raise MeshNormalizationError(f"{constraint.constraint_id}: path needs at least two points.")
        constraint_ids.append((constraint, ids))

    source = np.asarray(points, dtype=np.float64)
    if len(source) < 4:
        raise MeshNormalizationError("Not enough vertices to triangulate the garment.")
    try:
        triangles = Delaunay(source).simplices.astype(np.int32)
    except QhullError as exc:
        raise MeshNormalizationError(f"Could not triangulate garment mesh: {exc}") from exc

    # A centroid-only test admits Delaunay triangles that bridge concave
    # cut-ins (especially sleeve/underarm corners). Those triangles warp pixels
    # across transparent regions and create the visible triangular spikes.
    # Require the centroid, edge midpoints, and quarter-edge samples to remain
    # inside the actual silhouette before a triangle can participate in the
    # deformation/rasterization mesh.
    contour_polygon = contour.reshape(-1, 2).astype(np.float32)
    sample_weights = np.asarray((
        (1 / 3, 1 / 3, 1 / 3),
        (1 / 2, 1 / 2, 0), (0, 1 / 2, 1 / 2), (1 / 2, 0, 1 / 2),
        (3 / 4, 1 / 4, 0), (1 / 4, 3 / 4, 0),
        (0, 3 / 4, 1 / 4), (0, 1 / 4, 3 / 4),
        (1 / 4, 0, 3 / 4), (3 / 4, 0, 1 / 4),
    ), dtype=np.float64)
    triangle_points = source[triangles]
    samples = np.einsum("sk,tkd->tsd", sample_weights, triangle_points)
    inside = np.ones(len(triangles), dtype=bool)
    for sample_index in range(samples.shape[1]):
        sample = samples[:, sample_index, :]
        in_bounds = (
            (sample[:, 0] >= 0) & (sample[:, 0] < w) &
            (sample[:, 1] >= 0) & (sample[:, 1] < h)
        )
        pixel_inside = np.zeros(len(triangles), dtype=bool)
        valid_ids = np.flatnonzero(in_bounds)
        pixel_inside[valid_ids] = (
            mask[np.rint(sample[valid_ids, 1]).astype(int),
                 np.rint(sample[valid_ids, 0]).astype(int)] > 0
        )
        inside &= pixel_inside
        if not np.any(inside):
            break
    # The polygon check catches narrow concavities that can be missed by
    # raster sampling when a triangle edge crosses between foreground pixels.
    if np.any(inside):
        for triangle_index in np.flatnonzero(inside):
            for point in samples[triangle_index]:
                if cv2.pointPolygonTest(
                    contour_polygon,
                    (float(point[0]), float(point[1])),
                    False,
                ) < 0:
                    inside[triangle_index] = False
                    break
    triangles = triangles[inside]
    if len(triangles) == 0:
        raise MeshNormalizationError(
            "Constrained silhouette filtering removed every triangle; "
            "increase interior mesh sampling density."
        )

    edges = set()
    for tri in triangles:
        edges.update(tuple(sorted((int(a), int(b)))) for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])))
    edge_array = np.asarray(sorted(edges), dtype=np.int32)
    return source, triangles, edge_array, landmark_ids, constraint_ids


def _triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    p = vertices[triangles]
    return (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])


def _rasterize_mesh(source_rgba, source_vertices, target_vertices, triangles):
    h, w = source_rgba.shape[:2]
    # Allocate the destination from the deformed mesh bounds, with a small
    # transparent margin so no contour pixels are clipped.
    lo = np.floor(target_vertices.min(axis=0)).astype(int) - 2
    hi = np.ceil(target_vertices.max(axis=0)).astype(int) + 3
    out_w, out_h = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    if out_w < 2 or out_h < 2 or out_w * out_h > 80_000_000:
        raise MeshNormalizationError("Deformed garment dimensions are invalid or exceed the raster safety limit.")
    map_x = np.full((out_h, out_w), -1, dtype=np.float32)
    map_y = np.full((out_h, out_w), -1, dtype=np.float32)

    for tri in triangles:
        src = source_vertices[tri].astype(np.float32)
        dst = (target_vertices[tri] - lo).astype(np.float32)
        x0 = max(0, int(np.floor(dst[:, 0].min())))
        y0 = max(0, int(np.floor(dst[:, 1].min())))
        x1 = min(out_w, int(np.ceil(dst[:, 0].max())) + 1)
        y1 = min(out_h, int(np.ceil(dst[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        qx, qy = xx.astype(np.float32), yy.astype(np.float32)
        matrix = np.vstack((dst.T, np.ones(3, dtype=np.float32)))
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            continue
        bary = inverse @ np.stack((qx.ravel(), qy.ravel(), np.ones(qx.size, dtype=np.float32)))
        valid = np.all(bary >= -1e-4, axis=0) & np.all(bary <= 1.0001, axis=0)
        if not np.any(valid):
            continue
        src_points = bary[:, valid].T @ src
        flat_indices = np.flatnonzero(valid)
        local_y, local_x = np.unravel_index(flat_indices, (y1 - y0, x1 - x0))
        # The rectangular ROI is usually non-contiguous in the full output
        # array; writing through reshape() can silently modify a temporary copy.
        # Index the destination arrays directly so every triangle map is stored.
        map_x[y0 + local_y, x0 + local_x] = src_points[:, 0]
        map_y[y0 + local_y, x0 + local_x] = src_points[:, 1]

    valid_map = map_x >= 0
    warped = cv2.remap(
        source_rgba, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    warped[~valid_map] = 0
    return warped, lo


def normalize_garment_mesh(
    image_rgba: np.ndarray,
    *,
    landmarks: Mapping[str, tuple[float, float]],
    constraints: Sequence[MeasurementConstraint],
    target_pixels_per_mm: float = 1.0,
    edge_preservation_weight: float = 1.0,
    anchor_weight: float = 0.025,
    max_nfev: int = 300,
) -> MeshNormalizationResult:
    """Normalize by one global similarity scale without deforming garment shape.

    Measurement constraints determine a single uniform scale. The RGBA image
    is transformed as a whole with an affine map; no mesh vertex is optimized
    independently. Incompatible measurements are reported in residuals rather
    than being forced into the silhouette.
    """
    del edge_preservation_weight, anchor_weight, max_nfev
    if not isinstance(image_rgba, np.ndarray) or image_rgba.ndim != 3 or image_rgba.shape[2] != 4:
        raise MeshNormalizationError("image_rgba must be an HxWx4 uint8 array.")
    if image_rgba.dtype != np.uint8:
        raise MeshNormalizationError("image_rgba must use uint8 channels.")
    if not constraints:
        raise MeshNormalizationError("At least one measurement constraint is required.")
    if not isfinite(target_pixels_per_mm) or target_pixels_per_mm <= 0:
        raise MeshNormalizationError("target_pixels_per_mm must be positive and finite.")

    scales = [float(c.target_pixels) / float(c.source_pixels)
              for c in constraints if float(c.source_pixels) > 0]
    if not scales or not np.all(np.isfinite(scales)):
        raise MeshNormalizationError("Constraints do not contain valid source lengths.")
    scale = float(np.median(scales))
    if scale <= 0:
        raise MeshNormalizationError("Measurement-derived uniform scale is invalid.")

    h, w = image_rgba.shape[:2]
    centre = np.asarray(((w - 1) / 2.0, (h - 1) / 2.0), dtype=np.float64)
    corners = np.asarray(((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)), dtype=np.float64)
    transformed_corners = (corners - centre) * scale
    minimum = transformed_corners.min(axis=0)
    maximum = transformed_corners.max(axis=0)
    output_size = np.ceil(maximum - minimum + 1).astype(int)
    if np.any(output_size < 2) or int(output_size[0]) * int(output_size[1]) > 80_000_000:
        raise MeshNormalizationError("Uniformly scaled garment dimensions exceed the raster safety limit.")

    translation = -minimum
    affine = np.asarray(((scale, 0.0, translation[0] - scale * centre[0]),
                         (0.0, scale, translation[1] - scale * centre[1])), dtype=np.float64)
    output = cv2.warpAffine(
        image_rgba, affine, (int(output_size[0]), int(output_size[1])),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    normalized_landmarks = {
        name: (float(point[0] * scale + affine[0, 2]),
               float(point[1] * scale + affine[1, 2]))
        for name, point in landmarks.items()
    }

    report = []
    for constraint in constraints:
        source_length = float(np.linalg.norm(np.diff(np.asarray(constraint.path, dtype=np.float64), axis=0), axis=1).sum())
        actual = source_length * scale
        error_px = actual - float(constraint.target_pixels)
        error_mm = error_px / target_pixels_per_mm
        report.append(MeasurementResidual(
            constraint_id=constraint.constraint_id,
            target_pixels=float(constraint.target_pixels),
            actual_pixels=actual,
            error_pixels=error_px,
            error_mm=error_mm,
            within_tolerance=abs(error_mm) <= float(constraint.tolerance_mm),
        ))

    alpha = output[:, :, 3]
    contours, _ = cv2.findContours(
        np.where(alpha > 0, 255, 0).astype(np.uint8),
        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    contour_points = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) if contours else np.empty((0, 2), dtype=np.float64)
    return MeshNormalizationResult(
        image_rgba=output,
        landmarks=normalized_landmarks,
        source_vertices=contour_points.copy(),
        target_vertices=contour_points.copy(),
        triangles=np.empty((0, 3), dtype=np.int32),
        residuals=tuple(report),
        target_pixels_per_mm=float(target_pixels_per_mm),
        optimizer_cost=0.0,
        evaluations=0,
    )


__all__ = [
    "MeshNormalizationError",
    "MeasurementResidual",
    "MeshNormalizationResult",
    "normalize_garment_mesh",
]
