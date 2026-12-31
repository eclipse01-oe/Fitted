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
from scipy.spatial import Delaunay, QhullError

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
    boundary_edge_count: int
    nonmanifold_edge_count: int
    zero_area_face_count: int
    status: str

    def write_obj(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            stream.write("# FITTED two-panel sewn garment; image-space preview\n")
            for x, y, z in self.vertices:
                stream.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")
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
            "connected_components": self.connected_component_count,
            "topology": {
                "seam_boundary_edges_present": self.seam_boundary_edges_present,
                "seam_boundary_edges_total": self.seam_boundary_edges_total,
                "boundary_edge_count": self.boundary_edge_count,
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


def _panel_surface(view, seam_paths, z: float, grid_step: int, seam_sample_count: int, mirror_x: bool = False):
    rgba = np.asarray(view.image_rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise PanelSewingError(f"{view.view} panel image must be RGBA.")
    mask = np.where(rgba[:, :, 3] > 0, 255, 0).astype(np.uint8)
    if mirror_x:
        mask = cv2.flip(mask, 1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise PanelSewingError(f"{view.view} panel has no silhouette.")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)

    samples = [contour]
    seam_counts = {}
    for name, path in seam_paths.items():
        count = seam_sample_count
        sampled = _resample_path(path, count)
        if mirror_x:
            sampled[:, 0] = rgba.shape[1] - 1 - sampled[:, 0]
        samples.append(sampled)
        seam_counts[name] = sampled

    yy, xx = np.mgrid[grid_step // 2:mask.shape[0]:grid_step,
                      grid_step // 2:mask.shape[1]:grid_step]
    grid = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float64)
    grid = grid[_inside(mask, grid)]
    samples.append(grid)
    points = np.vstack(samples)
    points = np.unique(np.round(points, 6), axis=0)
    if len(points) < 4:
        raise PanelSewingError(f"{view.view} panel has too few mesh points.")

    try:
        triangles = Delaunay(points).simplices.astype(np.int64)
    except QhullError as exc:
        raise PanelSewingError(f"{view.view} panel triangulation failed: {exc}") from exc
    centroids = points[triangles].mean(axis=1)
    keep = _inside(mask, centroids)
    triangles = triangles[keep]
    if len(triangles) == 0:
        raise PanelSewingError(f"{view.view} panel triangulation produced no interior faces.")

    # Map each resampled seam coordinate back to its exact triangulation vertex.
    lookup = {tuple(point): index for index, point in enumerate(points)}
    seam_indices = {
        name: np.asarray([lookup[tuple(np.round(point, 6))] for point in sampled], dtype=np.int64)
        for name, sampled in seam_counts.items()
    }
    vertices = np.column_stack((points[:, 0], -points[:, 1], np.full(len(points), z)))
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
        front_view, front_paths, panel_separation_px / 2.0, grid_step, seam_samples
    )
    back_vertices, back_faces_local, back_seams = _panel_surface(
        back_view, back_paths, -panel_separation_px / 2.0, grid_step, seam_samples, mirror_x=True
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
        count = min(len(front_ids), len(back_ids))
        for index in range(count - 1):
            f0, f1 = int(front_ids[index]), int(front_ids[index + 1])
            b0, b1 = int(back_ids[index] + offset), int(back_ids[index + 1] + offset)
            seam_boundary_edges_total += 2
            seam_boundary_edges_present += int(tuple(sorted((f0, f1))) in panel_edge_set)
            seam_boundary_edges_present += int(tuple(sorted((b0, b1))) in panel_edge_set)
            faces.append([f0, b0, f1])
            faces.append([f1, b0, b1])
            seam_face_count += 2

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
    boundary_edge_count = sum(count == 1 for count in edge_incidence.values())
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
        boundary_edge_count=boundary_edge_count,
        nonmanifold_edge_count=nonmanifold_edge_count,
        zero_area_face_count=zero_area_face_count,
        status=status,
    )


__all__ = ["PanelSewingError", "SewnGarmentMesh", "sew_two_panels"]
