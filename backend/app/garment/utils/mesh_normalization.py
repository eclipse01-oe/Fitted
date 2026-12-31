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
    """Fit all supplied dimensions simultaneously while preserving mesh shape.

    The global similarity scale is only an initialization. The final positions
    are solved jointly from edge-preservation and measurement residuals.
    Coordinates in the returned landmark map are relative to the output image.
    """
    if not isinstance(image_rgba, np.ndarray) or image_rgba.ndim != 3 or image_rgba.shape[2] != 4:
        raise MeshNormalizationError("image_rgba must be an HxWx4 uint8 RGBA array.")
    if image_rgba.dtype != np.uint8:
        raise MeshNormalizationError("image_rgba must use uint8 channels.")
    if not constraints:
        raise MeshNormalizationError("At least one measurement constraint is required.")
    if not isfinite(target_pixels_per_mm) or target_pixels_per_mm <= 0:
        raise MeshNormalizationError("target_pixels_per_mm must be positive and finite.")
    if edge_preservation_weight <= 0 or anchor_weight < 0:
        raise MeshNormalizationError("Mesh regularization weights are invalid.")

    mask = np.where(image_rgba[:, :, 3] > 0, 255, 0).astype(np.uint8)
    source, triangles, edges, landmark_ids, constraint_ids = _build_mesh(mask, landmarks, constraints)

    scales = [c.target_pixels / c.source_pixels for c in constraints if c.source_pixels > 0]
    if not scales:
        raise MeshNormalizationError("Constraints do not contain valid source lengths.")
    scale = float(np.median(scales))
    center = (source.min(axis=0) + source.max(axis=0)) / 2.0
    initial = (source - center) * scale + center
    edge_i, edge_j = edges[:, 0], edges[:, 1]
    source_edge_lengths = np.linalg.norm(source[edge_i] - source[edge_j], axis=1) * scale
    source_areas = _triangle_areas(initial, triangles)
    if np.any(np.abs(source_areas) < 1e-7):
        raise MeshNormalizationError("Initial mesh contains degenerate triangles.")

    # Each residual uses only its local mesh edge or measurement path.
    # Sparse dependency pattern: every edge residual touches two vertices,
    # each anchor residual touches one vertex, and each measurement residual
    # touches only the vertices on its own landmark path.
    # Triangle-orientation residuals prevent the optimizer from folding the
    # garment mesh while satisfying competing measurement constraints.
    residual_count = len(edges) + 2 * len(source) + len(constraint_ids) + len(triangles)
    jac_sparsity = lil_matrix((residual_count, 2 * len(source)), dtype=np.int8)
    row = 0
    for a, b in edges:
        jac_sparsity[row, 2 * int(a):2 * int(a) + 2] = 1
        jac_sparsity[row, 2 * int(b):2 * int(b) + 2] = 1
        row += 1
    for vertex in range(len(source)):
        jac_sparsity[row, 2 * vertex] = 1
        row += 1
        jac_sparsity[row, 2 * vertex + 1] = 1
        row += 1
    for _, ids in constraint_ids:
        for vertex in set(ids):
            jac_sparsity[row, 2 * vertex:2 * vertex + 2] = 1
        row += 1
    for tri in triangles:
        for vertex in tri:
            jac_sparsity[row, 2 * int(vertex):2 * int(vertex) + 2] = 1
        row += 1

    # Preserve each triangle's original winding and at least 2% of its
    # initialized area. This is a soft barrier during optimization; a final
    # hard check below remains the safety gate.
    triangle_signs = np.sign(source_areas)
    minimum_areas = np.abs(source_areas) * 0.02

    def residual(vector):
        points = vector.reshape(-1, 2)
        edge_lengths = np.linalg.norm(points[edge_i] - points[edge_j], axis=1)
        # Normalize aggregate regularizers so a dense mesh does not drown
        # the small number of authoritative measurement constraints.
        edge_res = ((edge_lengths - source_edge_lengths) * edge_preservation_weight) / np.sqrt(max(1, len(edges)))
        anchor_res = (((points - initial) * anchor_weight) / np.sqrt(max(1, len(points)))).ravel()
        measurement_res = []
        for constraint, ids in constraint_ids:
            path = points[ids]
            actual = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            measurement_res.append((actual - constraint.target_pixels) * np.sqrt(constraint.weight))
        signed_areas = triangle_signs * _triangle_areas(points, triangles)
        area_res = np.maximum(0.0, minimum_areas - signed_areas)
        area_res = (area_res / np.sqrt(np.maximum(np.abs(source_areas), 1e-8))) * 25.0
        return np.concatenate((edge_res, anchor_res, np.asarray(measurement_res), area_res))

    solution = least_squares(
        residual, initial.ravel(), method="trf", jac_sparsity=jac_sparsity,
        tr_solver="lsmr", max_nfev=max_nfev,
        ftol=1e-7, xtol=1e-7, gtol=1e-7,
    )
    target = solution.x.reshape(-1, 2)
    target_areas = _triangle_areas(target, triangles)
    signed_target_areas = np.sign(source_areas) * target_areas
    if np.any(signed_target_areas <= 1e-8):
        raise MeshNormalizationError(
            "Measurement fit still folds mesh triangles after orientation-constrained optimization; "
            "refusing corrupted output."
        )

    output, offset = _rasterize_mesh(image_rgba, source, target, triangles)
    normalized_landmarks = {
        name: (float(target[index, 0] - offset[0]), float(target[index, 1] - offset[1]))
        for name, index in landmark_ids.items()
    }
    report = []
    for constraint, ids in constraint_ids:
        actual = float(np.linalg.norm(np.diff(target[ids], axis=0), axis=1).sum())
        error_px = actual - constraint.target_pixels
        error_mm = error_px / target_pixels_per_mm
        report.append(MeasurementResidual(
            constraint_id=constraint.constraint_id,
            target_pixels=float(constraint.target_pixels),
            actual_pixels=actual,
            error_pixels=error_px,
            error_mm=error_mm,
            within_tolerance=abs(error_mm) <= constraint.tolerance_mm,
        ))

    return MeshNormalizationResult(
        image_rgba=output,
        landmarks=normalized_landmarks,
        source_vertices=source,
        target_vertices=target - offset,
        triangles=triangles,
        residuals=tuple(report),
        target_pixels_per_mm=float(target_pixels_per_mm),
        optimizer_cost=float(solution.cost),
        evaluations=int(solution.nfev),
    )


__all__ = [
    "MeshNormalizationError",
    "MeasurementResidual",
    "MeshNormalizationResult",
    "normalize_garment_mesh",
]
