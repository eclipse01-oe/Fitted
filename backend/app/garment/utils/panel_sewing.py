"""Assemble the profile-defined front and back panels into one sewn mesh.

The two photographed panels are retained as separate surface regions. Their
profile-defined sewing boundaries are connected with narrow seam bridge faces.
This creates one connected garment shell while preserving the neckline, cuffs,
and hem as open boundaries. It is an image-space assembly preview, not cloth
draping or mannequin fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
import triangle as tr

from app.garment.utils.panel_sewing_boundaries import (
    PanelBoundaryError,
    TwoPanelGeometry,
)


class PanelSewingError(ValueError):
    """Raised when panel surfaces cannot be assembled safely."""


@dataclass(frozen=True)
class SewnGarmentMesh:
    vertices: np.ndarray
    faces: np.ndarray
    front_vertex_count: int
    back_vertex_count: int
    seam_face_count: int
    seam_vertex_pairs: dict[str, int]
    open_edges: tuple[str, ...]
    connected_component_count: int
    seam_boundary_edges_present: int
    seam_boundary_edges_total: int
    seam_boundary_edge_missing: dict[str, tuple[int, ...]]
    boundary_edge_count: int
    boundary_loop_count: int
    boundary_branch_vertex_count: int
    nonmanifold_edge_count: int
    zero_area_face_count: int
    status: str
    uv_coordinates: np.ndarray | None = None

    def write_obj(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            stream.write("# FITTED two-panel sewn garment; image-space preview\n")
            for x, y, z in self.vertices:
                stream.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")
            if self.uv_coordinates is not None:
                uv = np.asarray(self.uv_coordinates, dtype=np.float64)
                if uv.shape != (len(self.vertices), 2) or not np.isfinite(uv).all():
                    raise PanelSewingError("OBJ texture coordinates must be finite Nx2 values.")
                for u, v in uv:
                    stream.write(f"vt {u:.8f} {v:.8f}\n")
                for a, b, c in self.faces:
                    stream.write(f"f {int(a) + 1}/{int(a) + 1} {int(b) + 1}/{int(b) + 1} {int(c) + 1}/{int(c) + 1}\n")
            else:
                for a, b, c in self.faces:
                    stream.write(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")
        return target

    def write_report(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "status": self.status,
            "vertices": int(len(self.vertices)),
            "faces": int(len(self.faces)),
            "front_panel_vertices": self.front_vertex_count,
            "back_panel_vertices": self.back_vertex_count,
            "seam_bridge_faces": self.seam_face_count,
            "seam_vertex_pairs": self.seam_vertex_pairs,
            "open_edges": list(self.open_edges),
            "neckline_selection": {
                "front": "inner_neckline_landmarks",
                "back": "outer_neckline_landmarks",
            },
            "connected_components": self.connected_component_count,
            "topology": {
                "seam_boundary_edges_present": self.seam_boundary_edges_present,
                "seam_boundary_edges_total": self.seam_boundary_edges_total,
                "seam_boundary_edge_missing": {name: list(indices) for name, indices in self.seam_boundary_edge_missing.items()},
                "boundary_edge_count": self.boundary_edge_count,
                "boundary_loop_count": self.boundary_loop_count,
                "boundary_branch_vertex_count": self.boundary_branch_vertex_count,
                "nonmanifold_edge_count": self.nonmanifold_edge_count,
                "zero_area_face_count": self.zero_area_face_count,
                "seam_edges_are_panel_edges": self.seam_boundary_edges_present == self.seam_boundary_edges_total,
                "manifold_by_edge_incidence": self.nonmanifold_edge_count == 0,
            },
            "coordinate_system": "normalized image-space XY; front/back separated along Z",
            "mannequin_fitted": False,
        }
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return target


def _resample_path(points: Sequence[Sequence[float]], count: int) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
        raise PanelSewingError("A sewing boundary must contain at least two 2D points.")
    lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1e-8:
        raise PanelSewingError("A zero-length sewing boundary cannot be assembled.")
    targets = np.linspace(0.0, cumulative[-1], count)
    return np.column_stack((
        np.interp(targets, cumulative, values[:, 0]),
        np.interp(targets, cumulative, values[:, 1]),
    ))


def _inside(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    x = np.clip(np.rint(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
    y = np.clip(np.rint(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[y, x] > 0



def _merge_duplicate_points(
    points: np.ndarray,
    segments: np.ndarray,
    *,
    tolerance: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge coincident PSLG vertices and remap/deduplicate segment indices."""
    values = np.asarray(points, dtype=np.float64)
    edges = np.asarray(segments, dtype=np.int64).reshape(-1, 2)
    if values.ndim != 2 or values.shape[1] != 2:
        raise PanelSewingError("Triangulation points must be an Nx2 array.")
    if not np.isfinite(values).all() or tolerance <= 0:
        raise PanelSewingError("Triangulation points and merge tolerance must be finite.")

    cell_size = float(tolerance)
    buckets: dict[tuple[int, int], list[int]] = {}
    unique: list[np.ndarray] = []
    remap = np.empty(len(values), dtype=np.int64)
    for old_index, point in enumerate(values):
        cell = tuple(np.floor(point / cell_size).astype(np.int64))
        match = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for candidate in buckets.get((cell[0] + dx, cell[1] + dy), ()):
                    if np.linalg.norm(unique[candidate] - point) <= tolerance:
                        match = candidate
                        break
                if match is not None:
                    break
            if match is not None:
                break
        if match is None:
            match = len(unique)
            unique.append(point.copy())
            buckets.setdefault(cell, []).append(match)
        remap[old_index] = match

    remapped_segments = []
    seen = set()
    for a, b in edges:
        first, second = int(remap[int(a)]), int(remap[int(b)])
        if first == second:
            continue
        edge = tuple(sorted((first, second)))
        if edge not in seen:
            seen.add(edge)
            remapped_segments.append((first, second))
    return np.asarray(unique, dtype=np.float64).reshape(-1, 2), np.asarray(
        remapped_segments, dtype=np.int32
    ).reshape(-1, 2)


def _validate_simple_outline(ring: np.ndarray, *, tolerance: float = 1e-8) -> None:
    """Reject degenerate, self-touching, or crossing polygon outlines."""
    points = np.asarray(ring, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise PanelSewingError("Panel outline must contain at least three 2D vertices.")
    if not np.isfinite(points).all():
        raise PanelSewingError("Panel outline contains non-finite coordinates.")
    if abs(float(cv2.contourArea(points.astype(np.float32)))) <= tolerance:
        raise PanelSewingError("Panel outline has zero area.")

    def orient(a, b, c):
        ab, ac = b - a, c - a
        return float(ab[0] * ac[1] - ab[1] * ac[0])

    def on_segment(a, b, p):
        return (
            min(a[0], b[0]) - tolerance <= p[0] <= max(a[0], b[0]) + tolerance
            and min(a[1], b[1]) - tolerance <= p[1] <= max(a[1], b[1]) + tolerance
            and abs(orient(a, b, p)) <= tolerance
        )

    def intersects(a, b, c, d):
        o1, o2 = orient(a, b, c), orient(a, b, d)
        o3, o4 = orient(c, d, a), orient(c, d, b)
        if ((o1 > tolerance and o2 < -tolerance) or
            (o1 < -tolerance and o2 > tolerance)) and (
            (o3 > tolerance and o4 < -tolerance) or
            (o3 < -tolerance and o4 > tolerance)
        ):
            return True
        return (
            on_segment(a, b, c) or on_segment(a, b, d)
            or on_segment(c, d, a) or on_segment(c, d, b)
        )

    count = len(points)
    for first in range(count):
        a, b = points[first], points[(first + 1) % count]
        if np.linalg.norm(a - b) <= tolerance:
            raise PanelSewingError(f"Panel outline contains a zero-length edge at {first}.")
        for second in range(first + 1, count):
            # Adjacent edges share their intended polygon endpoint.
            if second == first or second == first + 1 or (
                first == 0 and second == count - 1
            ):
                continue
            c, d = points[second], points[(second + 1) % count]
            if intersects(a, b, c, d):
                # Include the local ring geometry in the failure report. This
                # lets CI artifacts identify whether the collision comes from
                # overlapping seam arcs, a reversed seam chain, or a bad source
                # silhouette without weakening the strict outline validation.
                lo = max(0, min(first, second) - 3)
                hi = min(count, max(first, second) + 5)
                local = [
                    [round(float(x), 4), round(float(y), 4)]
                    for x, y in points[lo:hi]
                ]
                raise PanelSewingError(
                    f"Panel outline self-touches or crosses at edges {first} and {second}; "
                    f"edge_a=({a.tolist()} -> {b.tolist()}), "
                    f"edge_b=({c.tolist()} -> {d.tolist()}), "
                    f"ring_points[{lo}:{hi}]={local}."
                )



def _extract_simple_silhouette(mask: np.ndarray, *, view_name: str) -> np.ndarray:
    """Extract a simple outer ring, resolving sub-pixel mask pinches conservatively.

    OpenCV traces 8-connected binary boundaries. At a diagonal one-pixel
    contact it can visit the same boundary coordinate twice, producing a
    self-touching contour even though the source is only locally ambiguous.
    Keep the raw contour whenever it is already simple; otherwise use the
    smallest Douglas-Peucker tolerance (capped at 1 px) that removes the
    ambiguous retrace. This changes only the contour representation, not the
    source RGBA texture or mask.
    """
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise PanelSewingError(f"{view_name} panel has no silhouette.")
    contour = max(contours, key=cv2.contourArea)
    raw = contour.reshape(-1, 2).astype(np.float64)
    try:
        _validate_simple_outline(raw)
        return raw
    except PanelSewingError as raw_error:
        for epsilon in (0.25, 0.5, 0.75, 1.0):
            simplified = cv2.approxPolyDP(
                contour, epsilon=float(epsilon), closed=True
            ).reshape(-1, 2).astype(np.float64)
            try:
                _validate_simple_outline(simplified)
                return simplified
            except PanelSewingError:
                continue
        raise PanelSewingError(
            f"{view_name} silhouette remains self-touching after conservative "
            f"sub-pixel contour simplification (maximum 1 px): {raw_error}"
        ) from raw_error



def _neckline_landmark_path(view, *, view_name: str, mirror_x: bool = False) -> np.ndarray:
    """Build the selected neckline boundary for this panel before triangulation.

    The front panel follows the inner neckline anchors. The back panel follows
    the outer neckline centre. These are alternative boundaries, not two lines
    to be overlaid on a filled panel.
    """
    if view_name == "front":
        names = (
            "collar_l",
            "collar_inner_edge_anchor_1",
            "collar_center_inner",
            "collar_inner_edge_anchor_2",
            "collar_r",
        )
    elif view_name == "back":
        names = ("collar_l", "collar_center_outer", "collar_r")
    else:
        raise PanelSewingError(f"Unsupported panel view for neckline selection: {view_name!r}.")

    landmarks = getattr(view, "landmarks", {})
    missing = [name for name in names if name not in landmarks]
    if missing:
        raise PanelSewingError(
            f"{view_name} panel cannot select its neckline; missing landmarks: {', '.join(missing)}."
        )
    points = np.asarray([landmarks[name] for name in names], dtype=np.float64)
    if points.shape != (len(names), 2) or not np.isfinite(points).all():
        raise PanelSewingError(f"{view_name} neckline landmarks must be finite 2D points.")
    if mirror_x:
        points[:, 0] = float(view.image_rgba.shape[1] - 1) - points[:, 0]

    order = np.argsort(points[:, 0])
    points = points[order]
    anchor_x = points[:, 0]
    if np.any(np.diff(anchor_x) <= 1e-5):
        raise PanelSewingError(
            f"{view_name} neckline anchors are not ordered left-to-right after mirroring."
        )
    sample_count = max(24, int(np.ceil(float(anchor_x[-1] - anchor_x[0]) * 0.75)))
    sample_x = np.linspace(anchor_x[0], anchor_x[-1], sample_count)
    sample_y = PchipInterpolator(anchor_x, points[:, 1])(sample_x)
    path = np.column_stack((sample_x, sample_y))
    if not np.isfinite(path).all():
        raise PanelSewingError(f"{view_name} neckline interpolation produced non-finite points.")
    return path


def _replace_neckline_boundary(
    contour: np.ndarray,
    view,
    *,
    view_name: str,
    mirror_x: bool = False,
) -> np.ndarray:
    """Replace the external top-neck arc with the selected front/back neckline."""
    ring = np.asarray(contour, dtype=np.float64)
    path = _neckline_landmark_path(view, view_name=view_name, mirror_x=mirror_x)
    start = int(np.argmin(np.linalg.norm(ring - path[0], axis=1)))
    end = int(np.argmin(np.linalg.norm(ring - path[-1], axis=1)))
    path[0] = ring[start]
    path[-1] = ring[end]

    count = len(ring)
    forward = [start]
    index = start
    while index != end:
        index = (index + 1) % count
        forward.append(index)
        if len(forward) > count:
            raise PanelSewingError(f"{view_name} neckline contour traversal did not terminate.")
    backward = [start]
    index = start
    while index != end:
        index = (index - 1) % count
        backward.append(index)
        if len(backward) > count:
            raise PanelSewingError(f"{view_name} neckline contour traversal did not terminate.")

    forward_length = float(np.linalg.norm(np.diff(ring[np.asarray(forward)], axis=0), axis=1).sum())
    backward_length = float(np.linalg.norm(np.diff(ring[np.asarray(backward)], axis=0), axis=1).sum())
    if forward_length <= backward_length:
        replacement = path
        tail = []
        index = (end + 1) % count
        while index != start:
            tail.append(ring[index])
            index = (index + 1) % count
    else:
        replacement = path[::-1]
        tail = []
        index = (start + 1) % count
        while index != end:
            tail.append(ring[index])
            index = (index + 1) % count

    updated = np.vstack((replacement, np.asarray(tail, dtype=np.float64).reshape(-1, 2)))
    _validate_simple_outline(updated)
    return updated



def _isotonic_positions(values: np.ndarray, end_position: float) -> np.ndarray:
    """Fit nondecreasing contour progress while keeping both seam endpoints fixed."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise PanelSewingError("Seam contour positions must be a finite 1D sequence.")
    weights = np.ones(len(values), dtype=np.float64)
    weights[[0, -1]] = 1e12
    blocks = []
    for index, (value, weight) in enumerate(zip(values, weights)):
        blocks.append([index, index + 1, float(value * weight), float(weight)])
        while len(blocks) > 1:
            left, right = blocks[-2], blocks[-1]
            if left[2] / left[3] <= right[2] / right[3]:
                break
            blocks[-2:] = [[left[0], right[1], left[2] + right[2], left[3] + right[3]]]
    fitted = np.empty_like(values)
    for start, stop, weighted_sum, weight_sum in blocks:
        fitted[start:stop] = weighted_sum / weight_sum
    fitted = np.clip(fitted, 0.0, float(end_position))
    fitted[0], fitted[-1] = 0.0, float(end_position)
    return np.maximum.accumulate(fitted)


def _project_seam_path_monotonically(
    sampled: np.ndarray,
    contour: np.ndarray,
    max_projection_error: float,
    *,
    view_name: str,
    seam_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Project a seam onto one continuous contour arc without branch-jumping."""
    count = len(contour)
    raw_positions = []
    raw_distances = []
    for point in sampled:
        best = None
        for edge_index in range(count):
            a = contour[edge_index]
            b = contour[(edge_index + 1) % count]
            delta = b - a
            denom = float(np.dot(delta, delta))
            fraction = 0.0 if denom <= 1e-12 else float(
                np.clip(np.dot(point - a, delta) / denom, 0.0, 1.0)
            )
            candidate = a + fraction * delta
            distance = float(np.linalg.norm(point - candidate))
            if best is None or distance < best[0]:
                best = (distance, float(edge_index) + fraction)
        raw_distances.append(best[0])
        raw_positions.append(best[1])

    start = raw_positions[0]
    forward = (raw_positions[-1] - start) % count
    backward = (start - raw_positions[-1]) % count
    direction = 1 if forward <= backward else -1
    arc_length = min(forward, backward)
    raw_progress = np.asarray(
        [(direction * (position - start)) % count for position in raw_positions],
        dtype=np.float64,
    )
    progress = _isotonic_positions(raw_progress, arc_length)
    contour_positions = (start + direction * progress) % count

    projected = []
    errors = []
    for point, position in zip(sampled, contour_positions):
        lower = int(math.floor(position)) % count
        fraction = position - math.floor(position)
        candidate = contour[lower] * (1.0 - fraction) + contour[(lower + 1) % count] * fraction
        distance = float(np.linalg.norm(point - candidate))
        projected.append(candidate)
        errors.append(distance)
    worst = int(np.argmax(errors))
    if errors[worst] > max_projection_error:
        raise PanelSewingError(
            f"{view_name}.{seam_name}: monotonic contour projection would move "
            f"sample {worst} by {errors[worst]:.2f}px (limit "
            f"{max_projection_error:.2f}px); the source seam and silhouette disagree."
        )
    return (
        np.asarray(projected, dtype=np.float64),
        contour_positions.astype(np.float64),
        progress.astype(np.float64),
        float(start),
        direction,
    )

def _panel_surface(view, seam_paths, z: float, grid_step: int, seam_sample_count: int, mirror_x: bool = False, view_name: str = "front"):
    """Triangulate a polygon while preserving every sampled sewing edge.

    Seam samples are projected onto the extracted silhouette and inserted into
    its ordered boundary ring. Triangle's PSLG triangulator then guarantees
    that consecutive ring vertices remain actual mesh edges.
    """
    rgba = np.asarray(view.image_rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise PanelSewingError(f"{view.view} panel image must be RGBA.")
    mask = np.where(rgba[:, :, 3] > 0, 255, 0).astype(np.uint8)
    if mirror_x:
        mask = cv2.flip(mask, 1)
    contour = _extract_simple_silhouette(
        mask, view_name=getattr(view, "view", view_name)
    )
    if len(contour) < 3:
        raise PanelSewingError(f"{view_name} panel silhouette has fewer than three boundary points.")
    contour = _replace_neckline_boundary(
        contour, view, view_name=view_name, mirror_x=mirror_x
    )

    sampled_paths = {}
    for name, path in seam_paths.items():
        sampled = _resample_path(path, seam_sample_count)
        if mirror_x:
            sampled[:, 0] = rgba.shape[1] - 1 - sampled[:, 0]
        sampled_paths[name] = sampled

    # Project seam samples onto the silhouette. Original contour vertices
    # lying along a sewing arc are removed so the sampled seam vertices become
    # consecutive polygon vertices and therefore real panel boundary edges.
    projected_paths = {}
    projected_positions = {}
    covered_contour = np.zeros(len(contour), dtype=bool)
    max_projection_error = max(3.0, grid_step * 0.35)
    for name, sampled in sampled_paths.items():
        projected, positions, progress, start_position, direction = (
            _project_seam_path_monotonically(
                sampled, contour, max_projection_error,
                view_name=getattr(view, "view", "panel"), seam_name=name,
            )
        )
        projected_paths[name] = projected
        projected_positions[name] = positions

        # The seam samples now follow one monotonic arc on the silhouette.
        # Remove only the contour vertices on those directed intervals.
        indices = np.arange(len(contour), dtype=np.float64)
        contour_progress = (direction * (indices - start_position)) % len(contour)
        for first_progress, second_progress in zip(progress, progress[1:]):
            covered_contour |= (
                (contour_progress >= first_progress - 1e-6)
                & (contour_progress <= second_progress + 1e-6)
            )

    ring_items = [
        (float(index), point)
        for index, point in enumerate(contour)
        if not covered_contour[index]
    ]
    for name, projected in projected_paths.items():
        ring_items.extend(
            (float(position), point)
            for position, point in zip(projected_positions[name], projected)
        )
    ring_items.sort(key=lambda item: item[0])
    clean_ring = []
    for _, point in ring_items:
        if not clean_ring or np.linalg.norm(point - clean_ring[-1]) > 1e-5:
            clean_ring.append(point)
    if len(clean_ring) > 1 and np.linalg.norm(clean_ring[0] - clean_ring[-1]) <= 1e-5:
        clean_ring.pop()
    ring = np.asarray(clean_ring, dtype=np.float64)

    yy, xx = np.mgrid[grid_step // 2:mask.shape[0]:grid_step,
                      grid_step // 2:mask.shape[1]:grid_step]
    interior = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float64)
    interior = interior[_inside(mask, interior)]
    ring_keys = {tuple(np.round(point, 6)) for point in ring}
    interior = np.asarray(
        [point for point in interior if tuple(np.round(point, 6)) not in ring_keys],
        dtype=np.float64,
    ).reshape(-1, 2)
    _validate_simple_outline(ring)
    raw_points = np.vstack((ring, interior))
    raw_segments = np.column_stack((
        np.arange(len(ring), dtype=np.int32),
        np.roll(np.arange(len(ring), dtype=np.int32), -1),
    ))
    points, segments = _merge_duplicate_points(raw_points, raw_segments)
    if len(segments) < 3:
        raise PanelSewingError(f"{view.view} outline collapsed after duplicate-point merging.")
    try:
        triangulated = tr.triangulate(
            {"vertices": points, "segments": segments},
            "pQY",
        )
    except Exception as exc:
        raise PanelSewingError(f"{view.view} constrained triangulation failed: {exc}") from exc
    if "triangles" not in triangulated or "vertices" not in triangulated:
        raise PanelSewingError(f"{view.view} constrained triangulation returned no faces.")
    mesh_points = np.asarray(triangulated["vertices"], dtype=np.float64)
    triangles = np.asarray(triangulated["triangles"], dtype=np.int64)
    if len(triangles) == 0:
        raise PanelSewingError(f"{view.view} constrained triangulation produced no interior faces.")

    tree = cKDTree(mesh_points)
    output_lookup = {
        tuple(np.round(point, 6)): index
        for index, point in enumerate(mesh_points)
    }

    # Build the actual boundary graph from triangulated panel edges. Each
    # profile seam is represented by the complete boundary-vertex chain
    # between its endpoints, including any contour vertices between samples.
    edge_incidence = {}
    for face in triangles:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge = tuple(sorted((int(a), int(b))))
            edge_incidence[edge] = edge_incidence.get(edge, 0) + 1
    boundary_adjacency = {}
    for (a, b), incidence in edge_incidence.items():
        if incidence == 1:
            boundary_adjacency.setdefault(a, set()).add(b)
            boundary_adjacency.setdefault(b, set()).add(a)

    def boundary_route(start_id, first_step, end_id):
        route = [int(start_id)]
        previous, current = int(start_id), int(first_step)
        for _ in range(len(boundary_adjacency) + 1):
            route.append(current)
            if current == int(end_id):
                return route
            neighbours = boundary_adjacency.get(current, set()) - {previous}
            if len(neighbours) != 1:
                return []
            previous, current = current, next(iter(neighbours))
        return []

    seam_indices = {}
    for name, projected in projected_paths.items():
        start_point, end_point = projected[0], projected[-1]
        start_key = tuple(np.round(start_point, 6))
        end_key = tuple(np.round(end_point, 6))
        start_id = output_lookup.get(start_key)
        end_id = output_lookup.get(end_key)
        if start_id is None:
            distance, start_id = tree.query(start_point, k=1)
            if distance > 1e-4:
                raise PanelSewingError(f"{view.view}.{name}: first seam endpoint was not retained.")
        if end_id is None:
            distance, end_id = tree.query(end_point, k=1)
            if distance > 1e-4:
                raise PanelSewingError(f"{view.view}.{name}: last seam endpoint was not retained.")
        neighbours = boundary_adjacency.get(int(start_id), set())
        routes = [
            boundary_route(start_id, neighbour, end_id)
            for neighbour in neighbours
        ]
        routes = [route for route in routes if len(route) >= 2]
        if not routes:
            raise PanelSewingError(f"{view.view}.{name}: could not trace a real panel boundary chain.")
        expected_length = float(np.linalg.norm(np.diff(projected, axis=0), axis=1).sum())

        def route_length(route):
            return float(np.linalg.norm(np.diff(mesh_points[np.asarray(route, dtype=np.int64)], axis=0), axis=1).sum())

        selected = min(routes, key=lambda route: abs(route_length(route) - expected_length))
        if abs(route_length(selected) - expected_length) > max(8.0, expected_length * 0.12):
            raise PanelSewingError(
                f"{view.view}.{name}: traced boundary chain differs from the profile seam "
                f"length by {abs(route_length(selected) - expected_length):.2f}px."
            )
        seam_indices[name] = np.asarray(selected, dtype=np.int64)

    vertices = np.column_stack((mesh_points[:, 0], -mesh_points[:, 1], np.full(len(mesh_points), z)))
    return vertices, triangles, seam_indices


def _component_count(vertex_count: int, faces: np.ndarray) -> int:
    parent = np.arange(vertex_count, dtype=np.int64)

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return int(value)

    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra

    for face in faces:
        union(face[0], face[1])
        union(face[1], face[2])
    used = np.unique(faces.reshape(-1))
    return len({find(index) for index in used})


def sew_two_panels(
    geometry: TwoPanelGeometry,
    front_view,
    back_view,
    *,
    panel_separation_px: float = 36.0,
    grid_step: int = 12,
    seam_samples: int = 64,
    require_compatible_seams: bool = False,
) -> SewnGarmentMesh:
    """Build front/back panel surfaces and bridge their four paired sewing edges.

    The back view is reflected into the front-view garment coordinate frame,
    then front/back are separated along Z for visibility. Each seam gets matched arc-length samples;
    endpoint direction is selected by minimum endpoint distance.
    """
    if geometry.status != "pass" and require_compatible_seams:
        raise PanelSewingError(
            "Sewing refused because one or more paired boundaries need review."
        )
    if panel_separation_px <= 0 or not math.isfinite(panel_separation_px):
        raise ValueError("panel_separation_px must be positive and finite.")
    if grid_step < 3 or seam_samples < 8:
        raise ValueError("grid_step must be >= 3 and seam_samples must be >= 8.")
    if len(geometry.sewing_pairs) != 4:
        raise PanelSewingError(
            f"Expected four profile-defined joins; received {len(geometry.sewing_pairs)}."
        )

    front_paths = {pair.name: pair.front.points for pair in geometry.sewing_pairs}
    back_paths = {pair.name: pair.back.points for pair in geometry.sewing_pairs}
    front_vertices, front_faces, front_seams = _panel_surface(
        front_view, front_paths, panel_separation_px / 2.0, grid_step, seam_samples, view_name="front"
    )
    back_vertices, back_faces_local, back_seams = _panel_surface(
        back_view, back_paths, -panel_separation_px / 2.0, grid_step, seam_samples, mirror_x=True, view_name="back"
    )
    offset = len(front_vertices)
    back_faces = back_faces_local + offset
    faces = [*front_faces.tolist(), *back_faces.tolist()]
    panel_edge_set = set()
    for tri in (*front_faces, *back_faces):
        panel_edge_set.update(tuple(sorted((int(a), int(b)))) for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])))
    seam_boundary_edges_present = 0
    seam_boundary_edges_total = 0
    seam_pair_counts = {}
    seam_boundary_edge_missing = {}
    seam_face_count = 0

    for pair in geometry.sewing_pairs:
        front_ids = front_seams[pair.name]
        back_ids = back_seams[pair.name]
        front_points = front_vertices[front_ids, :2]
        back_points = back_vertices[back_ids, :2]
        direct_cost = np.linalg.norm(front_points[0] - back_points[0]) + np.linalg.norm(
            front_points[-1] - back_points[-1]
        )
        reverse_cost = np.linalg.norm(front_points[0] - back_points[-1]) + np.linalg.norm(
            front_points[-1] - back_points[0]
        )
        if reverse_cost < direct_cost:
            back_ids = back_ids[::-1]

        seam_pair_counts[pair.name] = int(min(len(front_ids), len(back_ids)))
        front_edges = [
            tuple(sorted((int(front_ids[index]), int(front_ids[index + 1]))))
            for index in range(len(front_ids) - 1)
        ]
        back_edges = [
            tuple(sorted((int(back_ids[index] + offset), int(back_ids[index + 1] + offset))))
            for index in range(len(back_ids) - 1)
        ]
        seam_boundary_edges_total += len(front_edges) + len(back_edges)
        missing_segments = []
        for index, edge in enumerate(front_edges):
            if edge in panel_edge_set:
                seam_boundary_edges_present += 1
            else:
                missing_segments.append(index)
        for index, edge in enumerate(back_edges):
            if edge in panel_edge_set:
                seam_boundary_edges_present += 1
            else:
                missing_segments.append(len(front_edges) + index)
        seam_boundary_edge_missing[pair.name] = tuple(missing_segments)

        # Zipper triangulation supports different vertex counts on the two
        # real boundary chains. Every front and back boundary edge is consumed
        # exactly once by a seam face; no resampled chord can skip panel edges.
        front_lengths = np.concatenate((
            [0.0],
            np.cumsum(np.linalg.norm(np.diff(front_points, axis=0), axis=1)),
        ))
        back_points = back_vertices[back_ids, :2]
        back_lengths = np.concatenate((
            [0.0],
            np.cumsum(np.linalg.norm(np.diff(back_points, axis=0), axis=1)),
        ))
        front_total = max(float(front_lengths[-1]), 1e-8)
        back_total = max(float(back_lengths[-1]), 1e-8)
        fi = bi = 0
        while fi < len(front_ids) - 1 or bi < len(back_ids) - 1:
            next_front = (
                front_lengths[fi + 1] / front_total
                if fi < len(front_ids) - 1 else float("inf")
            )
            next_back = (
                back_lengths[bi + 1] / back_total
                if bi < len(back_ids) - 1 else float("inf")
            )
            f0 = int(front_ids[fi])
            b0 = int(back_ids[bi] + offset)
            if next_front <= next_back:
                f1 = int(front_ids[fi + 1])
                faces.append([f0, b0, f1])
                fi += 1
            else:
                b1 = int(back_ids[bi + 1] + offset)
                faces.append([f0, b0, b1])
                bi += 1
            seam_face_count += 1

    vertices = np.vstack((front_vertices, back_vertices))
    face_array = np.asarray(faces, dtype=np.int64)
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise PanelSewingError("Sewn mesh contains invalid face indices.")
    if face_array.min() < 0 or face_array.max() >= len(vertices):
        raise PanelSewingError("Sewn mesh contains out-of-range face indices.")
    if len(np.unique(face_array, axis=0)) != len(face_array):
        raise PanelSewingError("Sewn mesh contains duplicate faces.")

    components = _component_count(len(vertices), face_array)
    edge_incidence = {}
    for face in face_array:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge = tuple(sorted((int(a), int(b))))
            edge_incidence[edge] = edge_incidence.get(edge, 0) + 1
    boundary_edges = [edge for edge, count in edge_incidence.items() if count == 1]
    boundary_edge_count = len(boundary_edges)
    boundary_adjacency = {}
    for a, b in boundary_edges:
        boundary_adjacency.setdefault(a, set()).add(b)
        boundary_adjacency.setdefault(b, set()).add(a)
    boundary_branch_vertex_count = sum(len(neighbours) != 2 for neighbours in boundary_adjacency.values())
    boundary_loop_count = 0
    unseen_boundary = set(boundary_adjacency)
    while unseen_boundary:
        boundary_loop_count += 1
        stack = [unseen_boundary.pop()]
        while stack:
            current = stack.pop()
            for neighbour in boundary_adjacency[current]:
                if neighbour in unseen_boundary:
                    unseen_boundary.remove(neighbour)
                    stack.append(neighbour)
    nonmanifold_edge_count = sum(count > 2 for count in edge_incidence.values())
    triangle_points = vertices[face_array]
    double_areas = np.linalg.norm(
        np.cross(triangle_points[:, 1] - triangle_points[:, 0],
                 triangle_points[:, 2] - triangle_points[:, 0]), axis=1
    )
    zero_area_face_count = int(np.count_nonzero(double_areas <= 1e-10))
    status = "connected" if components == 1 else "disconnected"
    return SewnGarmentMesh(
        vertices=vertices,
        faces=face_array,
        front_vertex_count=len(front_vertices),
        back_vertex_count=len(back_vertices),
        seam_face_count=seam_face_count,
        seam_vertex_pairs=seam_pair_counts,
        open_edges=tuple(dict.fromkeys((*geometry.front.open_edges, *geometry.back.open_edges))),
        connected_component_count=components,
        seam_boundary_edges_present=seam_boundary_edges_present,
        seam_boundary_edges_total=seam_boundary_edges_total,
        seam_boundary_edge_missing=seam_boundary_edge_missing,
        boundary_edge_count=boundary_edge_count,
        boundary_loop_count=boundary_loop_count,
        boundary_branch_vertex_count=boundary_branch_vertex_count,
        nonmanifold_edge_count=nonmanifold_edge_count,
        zero_area_face_count=zero_area_face_count,
        status=status,
    )


__all__ = ["PanelSewingError", "SewnGarmentMesh", "sew_two_panels"]
