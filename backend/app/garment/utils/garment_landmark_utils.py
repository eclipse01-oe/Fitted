"""Semantic landmark and generated garment-panel vertex lookup helpers."""
from __future__ import annotations

import numpy as np


def get_garment_landmark(landmarks: dict, name: str, *, view: str | None = None,
                         required: bool = True) -> np.ndarray | None:
    """Resolve a named 2D garment landmark without depending on HRNet keypoint IDs."""
    source = landmarks.get(view, {}) if view else landmarks
    value = source.get(name) if isinstance(source, dict) else None
    if value is None:
        if required:
            raise KeyError(f"Missing garment landmark {view + '.' if view else ''}{name!r}.")
        return None
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"Garment landmark {name!r} must be a finite 2D point.")
    return point


def get_panel_vertex(panel: dict, vertex_index: int) -> np.ndarray:
    """Return one panel-local 2D/3D vertex with bounds and finiteness checks."""
    vertices = np.asarray(panel.get("vertices_mm"), dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] not in (2, 3):
        raise ValueError(f"Panel {panel.get('name')!r} has invalid vertices_mm.")
    if vertex_index < 0 or vertex_index >= len(vertices):
        raise IndexError(f"Panel vertex {vertex_index} is outside {panel.get('name')!r}.")
    point = vertices[vertex_index]
    if not np.isfinite(point).all():
        raise ValueError("Panel vertex contains non-finite coordinates.")
    return point.copy()


def resolve_panel_landmark_vertex(panel: dict, landmark_name: str,
                                  normalized_landmarks: dict,
                                  view: str, anchor_names: tuple[str, ...] | None = None,
                                  image_to_pattern: dict | None = None) -> dict:
    """Resolve a semantic image landmark to the nearest vertex in its panel.

    The image point is normalized against the selected panel's semantic anchors,
    then projected into the generated panel's 2D bounding rectangle. This is an
    explicit approximate correspondence until the pattern generator exports
    exact landmark-to-pattern-vertex provenance.
    """
    explicit = panel.get("landmark_vertex_indices", {}).get(landmark_name)
    if explicit is not None:
        index = int(explicit)
        return {"panel": panel["name"], "vertex_index": index,
                "point_mm": get_panel_vertex(panel, index).tolist(),
                "method": "pattern_exported_landmark_vertex"}
    image_point = get_garment_landmark(normalized_landmarks, landmark_name, view=view)
    transform = (image_to_pattern or {}).get(view)
    if transform is not None and panel.get("name") in ("front_bodice", "back_bodice"):
        origin = np.asarray(transform["origin_px"], dtype=np.float64)
        scale = float(transform["pixels_per_mm"])
        if origin.shape != (2,) or not np.isfinite(origin).all() or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid {view} image-to-pattern transform.")
        target = (image_point - origin) / scale
        vertices = np.asarray(panel.get("vertices_mm"), dtype=np.float64)
        index = int(np.argmin(np.linalg.norm(vertices - target[None, :], axis=1)))
        return {"panel": panel["name"], "vertex_index": index,
                "point_mm": vertices[index].tolist(), "target_mm": target.tolist(),
                "method": "measured_image_to_pattern_nearest_vertex",
                "approximate": True}
    view_landmarks = normalized_landmarks.get(view, {})
    selected = [view_landmarks[name] for name in anchor_names if name in view_landmarks] if anchor_names else list(view_landmarks.values())
    anchor_points = [np.asarray(v, dtype=np.float64) for v in selected
                     if np.asarray(v).shape == (2,) and np.isfinite(v).all()]
    if not anchor_points:
        raise ValueError(f"No usable {view} landmarks for panel correspondence.")
    image_points = np.asarray(anchor_points)
    lo, hi = image_points.min(axis=0), image_points.max(axis=0)
    uv = (image_point - lo) / np.maximum(hi - lo, 1e-8)
    vertices = np.asarray(panel.get("vertices_mm"), dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or not len(vertices):
        raise ValueError(f"Panel {panel.get('name')!r} has no 2D pattern vertices.")
    p_lo, p_hi = vertices.min(axis=0), vertices.max(axis=0)
    target = np.array([p_lo[0] + uv[0] * (p_hi[0] - p_lo[0]),
                       p_lo[1] + uv[1] * (p_hi[1] - p_lo[1])])
    index = int(np.argmin(np.linalg.norm(vertices - target, axis=1)))
    return {"panel": panel["name"], "vertex_index": index,
            "point_mm": vertices[index].tolist(), "target_mm": target.tolist(),
            "method": "normalized_image_bbox_nearest_pattern_vertex",
            "approximate": True}


def get_panel_boundary_vertices(panel: dict, boundary_name: str) -> np.ndarray:
    """Resolve named boundary index arrays already exported by the pattern builder."""
    indices = panel.get(boundary_name)
    if indices is None:
        raise KeyError(f"Panel {panel.get('name')!r} has no boundary {boundary_name!r}.")
    values = np.asarray(indices, dtype=np.int64)
    vertices = np.asarray(panel.get("vertices_mm"), dtype=np.float64)
    if values.ndim != 1 or not len(values) or values.min() < 0 or values.max() >= len(vertices):
        raise ValueError(f"Panel boundary {boundary_name!r} has invalid vertex indices.")
    return vertices[values].copy()
