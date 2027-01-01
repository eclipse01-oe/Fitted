"""Measurement-constrained, shape-preserving 2D garment mesh normalization.

The solver applies a global measurement-derived scale, then permits only
bounded local corrections around that baseline. It does not apply independent
X/Y image scaling or allow contradictory measurements to drag the mesh without
limit. Outer contours and enclosed openings are constrained PSLG boundaries;
landmark and measurement paths attach to the detected garment geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
import triangle as tr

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
    topology_clamped: bool = False
    deformation_blend: float = 1.0


def _point_key(point: Sequence[float], precision: int = 4) -> tuple[float, float]:
    return (round(float(point[0]), precision), round(float(point[1]), precision))


def _add_point(points: list[tuple[float, float]], lookup: dict, point) -> int:
    key = _point_key(point)
    if key not in lookup:
        lookup[key] = len(points)
        points.append((float(point[0]), float(point[1])))
    return lookup[key]


def _build_mesh(mask: np.ndarray, landmarks: Mapping, constraints: Sequence):
    """Build a constrained triangulation of the complete garment mask.

    The outer silhouette and every enclosed transparent region are PSLG
    boundaries. This prevents unconstrained Delaunay triangles from bridging
    concavities or filling holes such as the neckline.
    """
    binary = np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if not contours or hierarchy is None:
        raise MeshNormalizationError("The garment alpha mask has no contour.")

    top_level = [
        index for index, item in enumerate(hierarchy[0])
        if int(item[3]) == -1
    ]
    if not top_level:
        raise MeshNormalizationError("The garment alpha mask has no external contour.")
    outer_index = max(top_level, key=lambda index: cv2.contourArea(contours[index]))
    outer_raw = contours[outer_index]
    perimeter = cv2.arcLength(outer_raw, True)
    outer = cv2.approxPolyDP(
        outer_raw, max(0.5, perimeter / 500.0), True
    ).reshape(-1, 2)

    h, w = binary.shape
    points: list[tuple[float, float]] = []
    lookup: dict[tuple[float, float], int] = {}
    segments: list[tuple[int, int]] = []

    def add_ring(ring: np.ndarray) -> list[int]:
        ids = [_add_point(points, lookup, item) for item in ring]
        if len(ids) < 3:
            raise MeshNormalizationError("A panel boundary loop has fewer than three vertices.")
        for index, first in enumerate(ids):
            second = ids[(index + 1) % len(ids)]
            if first != second:
                segments.append((first, second))
        return ids

    add_ring(outer)
    hole_seeds: list[tuple[float, float]] = []
    child_indices = [
        index for index, item in enumerate(hierarchy[0])
        if int(item[3]) == outer_index
    ]
    for index in child_indices:
        hole_contour = contours[index]
        if cv2.contourArea(hole_contour) < 4.0:
            continue
        hole = cv2.approxPolyDP(
            hole_contour,
            max(0.5, cv2.arcLength(hole_contour, True) / 300.0),
            True,
        ).reshape(-1, 2)
        add_ring(hole)
        filled_hole = np.zeros_like(binary)
        cv2.drawContours(filled_hole, [hole_contour], -1, 255, thickness=cv2.FILLED)
        distance = cv2.distanceTransform(filled_hole, cv2.DIST_L2, 5)
        seed_y, seed_x = np.unravel_index(int(np.argmax(distance)), distance.shape)
        if distance[seed_y, seed_x] <= 0:
            raise MeshNormalizationError("Could not find an interior seed for a garment opening.")
        hole_seeds.append((float(seed_x), float(seed_y)))

    # Interior samples provide enough degrees of freedom for local constraints.
    step = max(12, int(round(max(h, w) / 28)))
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            if binary[y, x] > 0:
                _add_point(points, lookup, (x, y))

    landmark_ids = {}
    external_landmarks = {}
    for name, point in landmarks.items():
        x, y = float(point[0]), float(point[1])
        # Cuff centres are derived from two cuff endpoints. They must not
        # become independent mesh vertices, otherwise they can drift away
        # from the opening as the surrounding mesh deforms.
        if name in {"cuff_l_center", "cuff_r_center"}:
            landmark_ids[name] = None
            external_landmarks[name] = (x, y)
            continue

        px, py = int(np.rint(x)), int(np.rint(y))
        if 0 <= px < w and 0 <= py < h and binary[py, px] > 0:
            landmark_ids[name] = _add_point(points, lookup, (x, y))
        else:
            # Some semantic landmarks intentionally sit in an opening (for
            # example the centre of a neckline) or just outside the cloth.
            # Preserve those coordinates under the global scale; do not force
            # the triangulation to fill an opening to accommodate them.
            landmark_ids[name] = None
            external_landmarks[name] = (x, y)

    # Measurement anchors can fall a few pixels outside the binary alpha
    # mask even when the semantic landmark is on the physical cloth edge.
    # A fixed outside point cannot be optimized, so it makes the measurement
    # impossible to satisfy. Snap only near-edge measurement anchors to the
    # nearest foreground pixel; reject distant anchors rather than inventing
    # a path through background.
    mask_yx = np.argwhere(binary > 0)
    if len(mask_yx) == 0:
        raise MeshNormalizationError("The garment mask contains no foreground pixels.")
    mask_xy = mask_yx[:, ::-1].astype(np.float64)
    mask_tree = cKDTree(mask_xy)
    snap_tolerance = max(6.0, min(h, w) * 0.01)

    derived_cuff_centre_keys = {
        _point_key(landmarks[name])
        for name in ("cuff_l_center", "cuff_r_center")
        if name in landmarks
    }

    constraint_ids = []
    for constraint in constraints:
        ids = []
        for point in constraint.path:
            x, y = float(point[0]), float(point[1])
            # A cuff-centre anchor is evaluated from the live endpoint
            # vertices inside the optimizer. Do not insert it into the mesh.
            if _point_key((x, y)) in derived_cuff_centre_keys:
                ids.append(None)
                continue
            px, py = int(np.rint(x)), int(np.rint(y))
            if 0 <= px < w and 0 <= py < h and binary[py, px] > 0:
                anchor = (x, y)
            else:
                distance, nearest = mask_tree.query((x, y), k=1)
                if float(distance) > snap_tolerance:
                    raise MeshNormalizationError(
                        f"{constraint.constraint_id}: measurement anchor "
                        f"({x:.1f}, {y:.1f}) is {float(distance):.1f}px outside "
                        f"the segmented garment (snap limit {snap_tolerance:.1f}px)."
                    )
                anchor = tuple(float(value) for value in mask_xy[int(nearest)])
            ids.append(_add_point(points, lookup, anchor))
        if len(ids) < 2:
            raise MeshNormalizationError(
                f"{constraint.constraint_id}: path needs at least two points."
            )
        constraint_ids.append((constraint, ids))

    source_points = np.asarray(points, dtype=np.float64)
    if len(source_points) < 4:
        raise MeshNormalizationError("Not enough vertices to triangulate the garment.")
    segment_array = np.asarray(segments, dtype=np.int32).reshape(-1, 2)
    if len(segment_array) < 3:
        raise MeshNormalizationError("The garment PSLG has no usable boundary segments.")

    polygon = {"vertices": source_points, "segments": segment_array}
    if hole_seeds:
        polygon["holes"] = np.asarray(hole_seeds, dtype=np.float64)
    try:
        triangulated = tr.triangulate(polygon, "pQY")
    except Exception as exc:
        raise MeshNormalizationError(
            f"Constrained garment triangulation failed: {exc}"
        ) from exc
    if "vertices" not in triangulated or "triangles" not in triangulated:
        raise MeshNormalizationError("Constrained triangulation returned no usable mesh.")

    source = np.asarray(triangulated["vertices"], dtype=np.float64)
    triangles = np.asarray(triangulated["triangles"], dtype=np.int32)
    if len(source) < 4 or len(triangles) == 0:
        raise MeshNormalizationError("Constrained triangulation produced no interior faces.")

    # Triangle may reorder input vertices. Remap every semantic anchor and
    # measurement path by exact geometric proximity instead of assuming that
    # input and output vertex indices are identical.
    tree = cKDTree(source)
    distances, source_to_mesh = tree.query(source_points, k=1)
    if np.any(distances > 1e-5):
        raise MeshNormalizationError("Constrained triangulation changed an input anchor coordinate.")
    landmark_ids = {
        name: (None if index is None else int(source_to_mesh[index]))
        for name, index in landmark_ids.items()
    }
    constraint_ids = [
        (
            constraint,
            [None if index is None else int(source_to_mesh[index]) for index in ids],
        )
        for constraint, ids in constraint_ids
    ]

    edges = set()
    for tri in triangles:
        edges.update(
            tuple(sorted((int(a), int(b))))
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        )
    edge_array = np.asarray(sorted(edges), dtype=np.int32)
    return source, triangles, edge_array, landmark_ids, constraint_ids, external_landmarks


def _triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    p = vertices[triangles]
    return (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])


def _build_edge_regularization_weights(
    edges: np.ndarray,
    vertex_regions: np.ndarray,
    base_edge_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Weight shape preservation and displacement smoothing by semantic edge.

    Chest/upper-chest edges are allowed to change length more easily, while
    their shared displacement is smoothed more strongly. The chest-to-upper-
    chest bridge therefore absorbs a measurement adjustment over several mesh
    cells instead of concentrating it at the chest measurement line.
    """
    count = len(edges)
    edge_preservation = np.full(count, max(0.0, float(base_edge_weight)), dtype=np.float64)
    displacement_smoothing = np.full(count, 2.5, dtype=np.float64)
    if count == 0 or len(vertex_regions) == 0:
        return edge_preservation, displacement_smoothing

    left = np.asarray(vertex_regions, dtype=np.int16)[edges[:, 0]]
    right = np.asarray(vertex_regions, dtype=np.int16)[edges[:, 1]]
    chest_or_upper = np.isin(left, (1, 4)) & np.isin(right, (1, 4))
    chest_upper_bridge = ((left == 1) & (right == 4)) | ((left == 4) & (right == 1))
    chest_lower_transition = ((left == 1) & (right == 5)) | ((left == 5) & (right == 1))
    upper_sleeve_transition = (
        ((left == 4) & np.isin(right, (2, 3)))
        | ((right == 4) & np.isin(left, (2, 3)))
    )

    # Let the torso/upper-chest band stretch gradually instead of forcing each
    # short edge to retain its original length and creating a local kink.
    edge_preservation[chest_or_upper] *= 0.65
    displacement_smoothing[chest_or_upper] = 4.5

    # The common chest/upper-chest edge is the principal extension zone.
    edge_preservation[chest_upper_bridge] *= 0.70
    displacement_smoothing[chest_upper_bridge] = 6.0

    # Preserve the waist taper and armhole/sleeve transition more conservatively.
    edge_preservation[chest_lower_transition] *= 0.80
    displacement_smoothing[chest_lower_transition] = 3.5
    edge_preservation[upper_sleeve_transition] *= 0.85
    displacement_smoothing[upper_sleeve_transition] = 3.5
    return edge_preservation, displacement_smoothing


def _preserve_triangle_areas(
    baseline: np.ndarray,
    proposed: np.ndarray,
    triangles: np.ndarray,
    orientation: np.ndarray,
    minimum_areas: np.ndarray,
) -> tuple[np.ndarray, float, bool]:
    """Back off an invalid deformation without ever returning folded faces."""
    displacement = proposed - baseline

    def valid_at(blend: float) -> bool:
        candidate = baseline + displacement * blend
        areas = _triangle_areas(candidate, triangles) * orientation
        return bool(np.all(areas > minimum_areas))

    if valid_at(1.0):
        return proposed, 1.0, False
    if not valid_at(0.0):
        raise MeshNormalizationError(
            "The globally scaled baseline already contains collapsed garment faces."
        )

    # Find a valid/invalid bracket from the baseline toward the proposed mesh.
    # Sampling first avoids assuming that each triangle's area is monotonic
    # over the entire deformation path.
    lower = 0.0
    upper = 1.0
    bracketed = False
    for blend in np.linspace(1.0 / 128.0, 1.0, 128):
        if valid_at(float(blend)):
            lower = float(blend)
        else:
            upper = float(blend)
            bracketed = True
            break
    if not bracketed:
        return proposed, 1.0, False

    # Refine the last known safe point. The final check below is authoritative.
    for _ in range(48):
        middle = (lower + upper) * 0.5
        if valid_at(middle):
            lower = middle
        else:
            upper = middle

    blend = max(0.0, lower * (1.0 - 1e-4))
    candidate = baseline + displacement * blend
    for _ in range(16):
        areas = _triangle_areas(candidate, triangles) * orientation
        if np.all(areas > minimum_areas):
            return candidate, blend, True
        blend *= 0.99
        candidate = baseline + displacement * blend

    raise MeshNormalizationError(
        "Could not find a non-folded intermediate garment mesh while "
        "backing off the measurement deformation."
    )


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
    region_labels: np.ndarray | None = None,
    regional_deformation_fractions: Mapping[int, float] | None = None,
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

    source, triangles, edges, landmark_ids, constraint_ids, external_landmarks = _build_mesh(
        image_rgba[:, :, 3], landmarks, constraints
    )

    # Resolve each cuff-centre source coordinate to the two endpoint mesh
    # vertices. The centre itself is evaluated as their live midpoint.
    cuff_midpoint_vertices = {}
    for side in ("l", "r"):
        centre_name = f"cuff_{side}_center"
        outer_id = landmark_ids.get(f"cuff_{side}")
        inner_id = landmark_ids.get(f"cuff_{side}_inner")
        if centre_name in landmarks and outer_id is not None and inner_id is not None:
            cuff_midpoint_vertices[_point_key(landmarks[centre_name])] = (
                int(outer_id), int(inner_id)
            )
    if len(triangles) == 0 or len(edges) == 0:
        raise MeshNormalizationError("The garment mesh has no usable triangles or edges.")

    scales = [
        float(constraint.target_pixels) / float(constraint.source_pixels)
        for constraint in constraints
        if float(constraint.source_pixels) > 0
        and bool(getattr(constraint, "scale_reference", True))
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
    # Region-aware deformation envelope: torso measurements may reshape the
    # complete torso region, while sleeves and the shoulder bridge remain more
    # tightly constrained. A distance-based transition softens the shared
    # boundaries so adjacent regions move together instead of shearing apart.
    default_region_fractions = {
        1: 0.14,  # chest: bounded correction, not an oversized independent zone
        2: 0.05,  # left sleeve: allow a little coordinated armhole movement
        3: 0.05,  # right sleeve
        4: 0.12,  # upper chest / shoulder bridge: follow chest correction smoothly
        5: 0.035, # waist/lower torso: preserve natural taper and hem shape
    }
    if regional_deformation_fractions is not None:
        default_region_fractions.update({int(k): float(v) for k, v in regional_deformation_fractions.items()})
    if any(not np.isfinite(v) or v < 0 or v > 0.25 for v in default_region_fractions.values()):
        raise MeshNormalizationError("Regional deformation fractions must be finite and in [0, 0.25].")
    per_vertex_fraction = np.full(len(source), float(max_local_deformation_fraction), dtype=np.float64)
    vertex_regions = np.zeros(len(source), dtype=np.int16)
    if region_labels is not None:
        labels = np.asarray(region_labels)
        if labels.shape != image_rgba.shape[:2] or labels.ndim != 2:
            raise MeshNormalizationError("region_labels must match the garment image dimensions.")
        h, w = labels.shape
        px = np.clip(np.rint(source[:, 0]).astype(int), 0, w - 1)
        py = np.clip(np.rint(source[:, 1]).astype(int), 0, h - 1)
        vertex_regions = labels[py, px].astype(int)

        # Region labels describe where measurements act; they must not create
        # hard displacement boundaries. Blur the per-pixel allowance over the
        # garment mask, then sample that continuous field at mesh vertices.
        # This blends chest, upper-chest, sleeve and lower-torso influence
        # instead of letting adjacent labels receive unrelated motion limits.
        assigned = labels > 0
        fraction_image = np.zeros(labels.shape, dtype=np.float32)
        for region, fraction in default_region_fractions.items():
            fraction_image[labels == region] = float(fraction)
        # The deformation field is sampled at the triangulation's interior
        # vertex spacing (approximately max(image_dimension) / 28). A blur
        # narrower than that spacing is effectively a hard label boundary
        # when sampled at mesh vertices. Blend over at least 1.5 mesh cells so
        # chest, upper chest and sleeve roots share a continuous influence.
        mesh_cell_size = max(labels.shape) / 28.0
        transition_sigma = max(12.0, mesh_cell_size * 1.5)
        support = cv2.GaussianBlur(
            assigned.astype(np.float32), (0, 0), sigmaX=transition_sigma,
            sigmaY=transition_sigma,
        )
        weighted = cv2.GaussianBlur(
            fraction_image, (0, 0), sigmaX=transition_sigma,
            sigmaY=transition_sigma,
        )
        smoothed_fraction = np.divide(
            weighted,
            support,
            out=np.full_like(weighted, float(max_local_deformation_fraction)),
            where=support > 1e-6,
        )
        on_garment = vertex_regions > 0
        sampled_fraction = smoothed_fraction[py, px]
        # The Gaussian field coordinates adjacent regions, but it must not
        # increase a region beyond its own declared deformation envelope.
        # Otherwise a wide torso blend can silently release sleeve vertices.
        region_caps = np.full(len(source), float(max_local_deformation_fraction), dtype=np.float64)
        for region, fraction in default_region_fractions.items():
            region_caps[vertex_regions == region] = float(fraction)
        per_vertex_fraction[on_garment] = np.minimum(
            np.clip(sampled_fraction[on_garment], 0.0, 0.25),
            region_caps[on_garment],
        )

    # Keep measurement anchors local to the dimension they actually measure.
    # In particular, flat chest width may move the two underarm anchors in X,
    # but must not pull them up/down and distort the sleeve/armhole cut.
    per_vertex_shift_x = mesh_span * per_vertex_fraction
    per_vertex_shift_y = mesh_span * per_vertex_fraction
    measurement_axis_fractions = {
        "flat_chest_width": (0.14, 0.025),
        "chest_width": (0.14, 0.025),
        "waist_width": (0.12, 0.04),
        "hem_width": (0.10, 0.04),
        # Body length is a vertical dimension. Give its two measured endpoints
        # enough Y freedom to remove a small global-scale residual while the
        # edge-smoothing field distributes that change through the torso.
        "body_length": (0.025, 0.06),
    }
    for constraint, ids in constraint_ids:
        name = getattr(constraint, "measurement_name", "")
        if name in measurement_axis_fractions:
            x_fraction, y_fraction = measurement_axis_fractions[name]
            for index in ids:
                if index is not None:
                    idx = int(index)
                    per_vertex_shift_x[idx] = max(per_vertex_shift_x[idx], mesh_span * x_fraction)
                    per_vertex_shift_y[idx] = max(per_vertex_shift_y[idx], mesh_span * y_fraction)
    lower_bounds = np.column_stack((
        baseline[:, 0] - per_vertex_shift_x,
        baseline[:, 1] - per_vertex_shift_y,
    )).reshape(-1)
    upper_bounds = np.column_stack((
        baseline[:, 0] + per_vertex_shift_x,
        baseline[:, 1] + per_vertex_shift_y,
    )).reshape(-1)

    path_data = []
    for constraint, ids in constraint_ids:
        if any(index is not None and (index < 0 or index >= len(source)) for index in ids):
            raise MeshNormalizationError(f"{constraint.constraint_id}: invalid mesh path indices.")
        if len(ids) < 2:
            raise MeshNormalizationError(f"{constraint.constraint_id}: path needs at least two vertices.")
        path_data.append((constraint, ids, np.asarray(constraint.path, dtype=np.float64)))

    vertex_count = len(source)
    edge_count = len(edges)
    triangle_count = len(triangles)
    measurement_count = len(path_data)
    residual_count = (
        measurement_count
        + edge_count
        + 2 * edge_count
        + 2 * vertex_count
        + triangle_count
    )
    sparsity = lil_matrix((residual_count, 2 * vertex_count), dtype=np.int8)
    row = 0
    for _, ids, original_path in path_data:
        dependencies = {int(item) for item in ids if item is not None}
        for index, point in zip(ids, original_path):
            if index is None:
                endpoints = cuff_midpoint_vertices.get(_point_key(point))
                if endpoints is not None:
                    dependencies.update(endpoints)
        for index in sorted(dependencies):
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
    edge_preservation_weights, deformation_smoothness_weights = (
        _build_edge_regularization_weights(edges, vertex_regions, edge_weight)
    )
    anchor_strength = max(0.0, float(anchor_weight))

    def residual_function(flat):
        vertices = flat.reshape((-1, 2))
        values = []
        # Measurement paths are the primary constraints. Normalize by target
        # length so centimetre-scale paths and shorter sleeve paths are balanced.
        for constraint, ids, original_path in path_data:
            path_points = []
            for index, point in zip(ids, original_path):
                if index is not None:
                    resolved = vertices[index]
                elif _point_key(point) in cuff_midpoint_vertices:
                    outer_id, inner_id = cuff_midpoint_vertices[_point_key(point)]
                    resolved = (vertices[outer_id] + vertices[inner_id]) * 0.5
                else:
                    resolved = (point - centre) * global_scale + centre
                path_points.append(resolved)
            path = np.asarray(path_points, dtype=np.float64)
            actual = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            target = float(constraint.target_pixels)
            # Keep supplied measurement paths dominant over the shape
            # regularizers. When the geometry cannot satisfy both, the
            # residual report remains out of tolerance rather than hiding it.
            measurement_constraint_strength = 1000.0
            values.append(
                (actual - target) / max(target, 1.0)
                * measurement_constraint_strength
                * math_sqrt_weight(constraint.weight)
            )

        # Preserve the original local edge-length distribution around the
        # measurement-derived global initialization.
        current_edge_lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
        values.extend(
            (
                (current_edge_lengths - edge_target_lengths)
                / edge_target_lengths
                * edge_preservation_weights
            ).tolist()
        )

        # Neighbouring vertices should undergo similar displacement. This
        # penalizes spikes without forcing every vertex to remain fixed.
        displacement = vertices - baseline
        edge_scale = np.maximum(edge_target_lengths, 1.0)
        smooth = (displacement[edges[:, 0]] - displacement[edges[:, 1]]) / edge_scale[:, None]
        values.extend((smooth[:, 0] * deformation_smoothness_weights).tolist())
        values.extend((smooth[:, 1] * deformation_smoothness_weights).tolist())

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

    proposed_vertices = optimized.x.reshape((-1, 2))
    minimum_valid_areas = np.maximum(baseline_areas * 0.005, 1e-7)
    target_vertices, deformation_blend, topology_clamped = _preserve_triangle_areas(
        baseline,
        proposed_vertices,
        triangles,
        orientation,
        minimum_valid_areas,
    )
    target_areas = _triangle_areas(target_vertices, triangles) * orientation
    if np.any(target_areas <= minimum_valid_areas):
        raise MeshNormalizationError(
            "Measurement deformation still collapses the garment mesh after "
            "topology-preserving backoff."
        )

    warped, offset = _rasterize_mesh(
        image_rgba, source, target_vertices, triangles
    )
    normalized_landmarks = {}
    for name, index in landmark_ids.items():
        if index is not None:
            point = target_vertices[index]
        else:
            original_point = np.asarray(external_landmarks[name], dtype=np.float64)
            point = (original_point - centre) * global_scale + centre
        normalized_landmarks[name] = (
            float(point[0] - offset[0]),
            float(point[1] - offset[1]),
        )

    # Publish cuff centres from the transformed endpoints, not from a free
    # mesh vertex. This keeps the landmark semantics exact for downstream
    # sleeve construction and seam diagnostics.
    for side in ("l", "r"):
        outer_name = f"cuff_{side}"
        inner_name = f"cuff_{side}_inner"
        centre_name = f"cuff_{side}_center"
        if outer_name in normalized_landmarks and inner_name in normalized_landmarks:
            outer_point = np.asarray(normalized_landmarks[outer_name], dtype=np.float64)
            inner_point = np.asarray(normalized_landmarks[inner_name], dtype=np.float64)
            midpoint = (outer_point + inner_point) * 0.5
            normalized_landmarks[centre_name] = (
                float(midpoint[0]), float(midpoint[1])
            )

    report = []
    for constraint, ids, original_path in path_data:
        path_points = []
        for index, point in zip(ids, original_path):
            if index is not None:
                resolved = target_vertices[index]
            elif _point_key(point) in cuff_midpoint_vertices:
                outer_id, inner_id = cuff_midpoint_vertices[_point_key(point)]
                resolved = (target_vertices[outer_id] + target_vertices[inner_id]) * 0.5
            else:
                resolved = (point - centre) * global_scale + centre
            path_points.append(resolved)
        path = np.asarray(path_points, dtype=np.float64)
        actual = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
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
        topology_clamped=bool(topology_clamped),
        deformation_blend=float(deformation_blend),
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