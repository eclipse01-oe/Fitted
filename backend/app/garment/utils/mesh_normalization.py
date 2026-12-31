"""Measurement-constrained, shape-preserving 2D garment mesh normalization.

The solver applies a global measurement-derived scale, then permits only
bounded local corrections around that baseline. It does not apply independent
X/Y image scaling or allow contradictory measurements to drag the mesh without
limit. Landmark and measurement paths are explicit mesh vertices so
constraints attach to the detected garment geometry.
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
    max_nfev: int = 120,
    max_local_deformation_fraction: float = 0.04,
) -> MeshNormalizationResult:
    """Fit a smooth 2D garment mesh to all supplied measurement paths.

    Measurement paths are explicit mesh vertices and are optimized together.
    Edge-length and displacement-smoothness terms preserve local shape, while
    an area barrier prevents triangle inversion. This is deliberately not an
    unconstrained per-vertex fit: measurement residuals dominate regularizers,
    and the solver rejects folded or invalid meshes.
    """
    if not isinstance(image_rgba, np.ndarray) or image_rgba.ndim != 3 or image_rgba.shape[2] != 4:
        raise MeshNormalizationError("image_rgba must be an HxWx4 uint8 array.")
    if image_rgba.dtype != np.uint8:
        raise MeshNormalizationError("image_rgba must use uint8 channels.")
    if not constraints:
        raise MeshNormalizationError("At least one measurement constraint is required.")
    if not isfinite(target_pixels_per_mm) or target_pixels_per_mm <= 0:
        raise MeshNormalizationError("target_pixels_per_mm must be positive and finite.")
    if max_nfev < 1:
        raise MeshNormalizationError("max_nfev must be positive.")
    if not isfinite(max_local_deformation_fraction) or not 0 < max_local_deformation_fraction <= 0.25:
        raise MeshNormalizationError(
            "max_local_deformation_fraction must be finite and in (0, 0.25]."
        )

    source, triangles, edges, landmark_ids, constraint_ids = _build_mesh(
        image_rgba[:, :, 3], landmarks, constraints
    )
    if len(triangles) == 0 or len(edges) == 0:
        raise MeshNormalizationError("The garment mesh has no usable triangles or edges.")

    scales = [
        float(constraint.target_pixels) / float(constraint.source_pixels)
        for constraint in constraints
        if float(constraint.source_pixels) > 0
    ]
    if not scales or not np.all(np.isfinite(scales)):
        raise MeshNormalizationError("Constraints do not contain valid source lengths.")
    global_scale = float(np.median(scales))
    if global_scale <= 0:
        raise MeshNormalizationError("Measurement-derived initial scale is invalid.")

    centre = source.mean(axis=0)
    baseline = (source - centre) * global_scale + centre
    edge_source = source[edges[:, 0]] - source[edges[:, 1]]
    edge_target_lengths = np.linalg.norm(edge_source, axis=1) * global_scale
    edge_target_lengths = np.maximum(edge_target_lengths, 1e-6)
    source_areas = _triangle_areas(source, triangles)
    orientation = np.sign(source_areas)
    if np.any(np.abs(source_areas) <= 1e-8):
        raise MeshNormalizationError("Source triangulation contains zero-area faces.")
    baseline_areas = np.abs(source_areas) * global_scale * global_scale
    mesh_span = max(float(np.ptp(baseline[:, 0])), float(np.ptp(baseline[:, 1])), 1.0)
    # Measurements may establish global scale, but local optimization must not
    # freely drag distant vertices to satisfy contradictory dimensions. Keep
    # every local correction inside a small, explicit envelope around the
    # globally scaled source; unsatisfied constraints remain visible as
    # residuals and cause the pipeline's measurement validation to fail.
    max_local_shift = mesh_span * float(max_local_deformation_fraction)
    lower_bounds = (baseline - max_local_shift).reshape(-1)
    upper_bounds = (baseline + max_local_shift).reshape(-1)

    path_data = []
    for constraint, ids in constraint_ids:
        if any(index < 0 or index >= len(source) for index in ids):
            raise MeshNormalizationError(f"{constraint.constraint_id}: invalid mesh path indices.")
        if len(ids) < 2:
            raise MeshNormalizationError(f"{constraint.constraint_id}: path needs at least two vertices.")
        path_data.append((constraint, np.asarray(ids, dtype=np.int64)))

    vertex_count = len(source)
    edge_count = len(edges)
    triangle_count = len(triangles)
    measurement_count = len(path_data)
    residual_count = measurement_count + edge_count + 2 * edge_count + 2 * vertex_count + triangle_count
    sparsity = lil_matrix((residual_count, 2 * vertex_count), dtype=np.int8)
    row = 0
    for _, ids in path_data:
        for index in np.unique(ids):
            sparsity[row, 2 * int(index):2 * int(index) + 2] = 1
        row += 1
    for a, b in edges:
        for index in (int(a), int(b)):
            sparsity[row, 2 * index:2 * index + 2] = 1
        row += 1
    for a, b in edges:
        for index in (int(a), int(b)):
            sparsity[row, 2 * index:2 * index + 2] = 1
        row += 1
    for a, b in edges:
        for index in (int(a), int(b)):
            sparsity[row, 2 * index:2 * index + 2] = 1
        row += 1
    for index in range(vertex_count):
        sparsity[row, 2 * index] = 1
        sparsity[row + 1, 2 * index + 1] = 1
        row += 2
    for triangle in triangles:
        for index in triangle:
            sparsity[row, 2 * int(index):2 * int(index) + 2] = 1
        row += 1

    edge_weight = max(0.0, float(edge_preservation_weight))
    anchor_strength = max(0.0, float(anchor_weight))

    def residual_function(flat):
        vertices = flat.reshape((-1, 2))
        values = []
        # Measurement paths are the primary constraints. Normalize by target
        # length so centimetre-scale paths and shorter sleeve paths are balanced.
        for constraint, ids in path_data:
            path = vertices[ids]
            actual = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            target = float(constraint.target_pixels)
            values.append((actual - target) / max(target, 1.0) * 250.0 * math_sqrt_weight(constraint.weight))

        # Preserve the original local edge-length distribution around the
        # measurement-derived global initialization.
        current_edge_lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        values.extend(
            ((current_edge_lengths - edge_target_lengths) / edge_target_lengths * edge_weight).tolist()
        )

        # Neighbouring vertices should undergo similar displacement. This
        # penalizes spikes without forcing every vertex to remain fixed.
        displacement = vertices - baseline
        edge_scale = np.maximum(edge_target_lengths, 1.0)
        smooth = (displacement[edges[:, 0]] - displacement[edges[:, 1]]) / edge_scale[:, None]
        values.extend((smooth[:, 0] * 0.8).tolist())
        values.extend((smooth[:, 1] * 0.8).tolist())

        # A weak global anchor removes rigid drift while allowing the mesh to
        # adapt locally to independent measurement paths.
        anchor = (vertices - baseline) / mesh_span * anchor_strength
        values.extend(anchor.reshape(-1).tolist())

        # Penalize triangle inversion/collapse. The barrier is zero while a
        # triangle keeps its source orientation and at least 2% of its scaled area.
        signed_areas = _triangle_areas(vertices, triangles) * orientation
        minimum_areas = np.maximum(baseline_areas * 0.02, 1e-5)
        area_penalty = np.maximum(minimum_areas - signed_areas, 0.0) / np.maximum(baseline_areas, 1.0)
        values.extend((area_penalty * 25.0).tolist())
        return np.asarray(values, dtype=np.float64)

    try:
        optimized = least_squares(
            residual_function,
            baseline.reshape(-1),
            jac_sparsity=sparsity.tocsr(),
            method="trf",
            loss="linear",
            bounds=(lower_bounds, upper_bounds),
            max_nfev=int(max_nfev),
            x_scale="jac",
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
        )
    except (ValueError, FloatingPointError) as exc:
        raise MeshNormalizationError(f"Measurement-constrained mesh optimization failed: {exc}") from exc
    if not np.all(np.isfinite(optimized.x)):
        raise MeshNormalizationError("Mesh optimizer returned non-finite vertex coordinates.")

    target_vertices = optimized.x.reshape((-1, 2))
    target_areas = _triangle_areas(target_vertices, triangles) * orientation
    if np.any(target_areas <= np.maximum(baseline_areas * 0.005, 1e-7)):
        raise MeshNormalizationError(
            "Measurement constraints would fold or collapse the garment mesh; "
            "reduce conflicting constraints or improve landmark placement."
        )

    warped, offset = _rasterize_mesh(
        image_rgba, source, target_vertices, triangles
    )
    normalized_landmarks = {
        name: (
            float(target_vertices[index, 0] - offset[0]),
            float(target_vertices[index, 1] - offset[1]),
        )
        for name, index in landmark_ids.items()
    }

    report = []
    for constraint, ids in path_data:
        actual = float(np.linalg.norm(np.diff(target_vertices[ids], axis=0), axis=1).sum())
        target = float(constraint.target_pixels)
        error_px = actual - target
        error_mm = error_px / target_pixels_per_mm
        report.append(MeasurementResidual(
            constraint_id=constraint.constraint_id,
            target_pixels=target,
            actual_pixels=actual,
            error_pixels=error_px,
            error_mm=error_mm,
            within_tolerance=abs(error_mm) <= float(constraint.tolerance_mm),
        ))

    return MeshNormalizationResult(
        image_rgba=warped,
        landmarks=normalized_landmarks,
        source_vertices=source.copy(),
        target_vertices=target_vertices.copy(),
        triangles=triangles.copy(),
        residuals=tuple(report),
        target_pixels_per_mm=float(target_pixels_per_mm),
        optimizer_cost=float(optimized.cost),
        evaluations=int(optimized.nfev),
    )


def math_sqrt_weight(value: float) -> float:
    """Return a finite, non-negative measurement weight multiplier."""
    return float(np.sqrt(max(float(value), 0.0)))


__all__ = [
    "MeshNormalizationError",
    "MeasurementResidual",
    "MeshNormalizationResult",
    "normalize_garment_mesh",
]
