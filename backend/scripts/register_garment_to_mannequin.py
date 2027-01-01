"""Register a reconstructed garment in mannequin coordinates.

X/Y garment dimensions remain measurement-driven. Z depth is sampled from the
actual mannequin mesh at corresponding X/Y locations, separately for the
mannequin's front and back surfaces. This is depth referencing, not draping:
the garment is not scaled in X/Y, collision-resolved, or fitted to the body.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import numpy as np
from scipy.spatial import cKDTree

from app.garment.utils.scale_garment_to_mannequin import MannequinScale


def _read_obj(path: Path) -> tuple[np.ndarray, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    vertices = []
    for line_number, line in enumerate(lines, 1):
        if line.startswith("v "):
            values = line.split()
            if len(values) < 4:
                raise ValueError(f"{path}:{line_number}: malformed OBJ vertex.")
            point = np.asarray([float(value) for value in values[1:4]], dtype=np.float64)
            if not np.isfinite(point).all():
                raise ValueError(f"{path}:{line_number}: non-finite OBJ vertex.")
            vertices.append(point)
    if not vertices:
        raise ValueError(f"No vertices found in OBJ: {path}")
    return np.asarray(vertices, dtype=np.float64), lines


def _sample_surface_depth(
    query_xy: np.ndarray,
    mannequin_vertices: np.ndarray,
    *,
    front: bool,
    neighbours: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate Z from the selected mannequin surface using nearby XY vertices."""
    mid_z = float(np.median(mannequin_vertices[:, 2]))
    surface = mannequin_vertices[
        mannequin_vertices[:, 2] >= mid_z if front else mannequin_vertices[:, 2] < mid_z
    ]
    if len(surface) < neighbours:
        raise ValueError("Mannequin OBJ does not contain enough vertices on both depth sides.")
    tree = cKDTree(surface[:, :2])
    distances, indices = tree.query(query_xy, k=min(neighbours, len(surface)))
    if distances.ndim == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    weights = 1.0 / np.maximum(distances, 1e-8) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    depth = np.sum(surface[indices, 2] * weights, axis=1)
    return depth, distances[:, 0]


def register_garment_obj(
    garment_obj: Path,
    mannequin_obj: Path,
    output_obj: Path,
    *,
    human_reference_height_cm: float,
    mannequin_height_cm: float,
) -> dict:
    scale = MannequinScale.from_heights(
        human_reference_height_cm, mannequin_height_cm
    )
    garment_vertices, source_lines = _read_obj(garment_obj)
    mannequin_vertices, _ = _read_obj(mannequin_obj)

    # The pipeline uses 1 target pixel per mm; the HMR2 OBJ is already metres.
    converted = garment_vertices * (0.001 * scale.factor)
    mannequin_min = mannequin_vertices.min(axis=0)
    mannequin_max = mannequin_vertices.max(axis=0)
    mannequin_center = (mannequin_min + mannequin_max) * 0.5
    garment_center_xy = (
        (converted[:, :2].min(axis=0) + converted[:, :2].max(axis=0)) * 0.5
    )
    translation_xy = mannequin_center[:2] - garment_center_xy
    registered = converted.copy()
    registered[:, :2] += translation_xy

    # Preserve each panel's front/back identity and X/Y measurement dimensions,
    # but use the mannequin mesh to supply the corresponding depth surface.
    garment_mid_z = float(np.median(converted[:, 2]))
    front_mask = converted[:, 2] >= garment_mid_z
    back_mask = ~front_mask
    front_depth, front_distance = _sample_surface_depth(
        registered[front_mask, :2], mannequin_vertices, front=True
    )
    back_depth, back_distance = _sample_surface_depth(
        registered[back_mask, :2], mannequin_vertices, front=False
    )
    registered[front_mask, 2] = front_depth
    registered[back_mask, 2] = back_depth

    output_lines = []
    vertex_index = 0
    for line in source_lines:
        if line.startswith("v "):
            x, y, z = registered[vertex_index]
            output_lines.append(f"v {x:.9f} {y:.9f} {z:.9f}")
            vertex_index += 1
        else:
            output_lines.append(line)
    if vertex_index != len(garment_vertices):
        raise RuntimeError("OBJ vertex rewrite count did not match parsed vertices.")

    output_obj.parent.mkdir(parents=True, exist_ok=True)
    output_obj.write_text("\n".join(output_lines) + "\n", encoding="utf-8")

    garment_span = registered.max(axis=0) - registered.min(axis=0)
    mannequin_span = mannequin_max - mannequin_min
    max_sample_distance = float(max(front_distance.max(), back_distance.max()))
    max_accepted_sample_distance_m = 0.08
    registration_valid = max_sample_distance <= max_accepted_sample_distance_m
    report = {
        "status": "registered" if registration_valid else "failed",
        "coordinate_system": {
            "name": "mannequin_world",
            "up_axis": "Y",
            "horizontal_axis": "X",
            "depth_axis": "Z",
            "unit": "metre",
        },
        "scale": {
            "method": "existing_uniform_height_ratio",
            "human_reference_height_cm": scale.human_reference_height_cm,
            "mannequin_height_cm": scale.mannequin_height_cm,
            "factor": scale.factor,
            "source_mesh_unit": "millimetre",
            "target_mesh_unit": "metre",
        },
        "translation_xy_m": translation_xy.tolist(),
        "garment_bounds_m": {
            "min": registered.min(axis=0).tolist(),
            "max": registered.max(axis=0).tolist(),
            "dimensions": garment_span.tolist(),
        },
        "mannequin_bounds_m": {
            "min": mannequin_min.tolist(),
            "max": mannequin_max.tolist(),
            "dimensions": mannequin_span.tolist(),
        },
        "depth_reference": {
            "source": "HMR2 mannequin OBJ surface vertices",
            "method": "inverse_distance_weighted_nearest_XY_surface_samples",
            "front_vertices": int(front_mask.sum()),
            "back_vertices": int(back_mask.sum()),
            "max_nearest_sample_distance_m": max_sample_distance,
            "max_accepted_sample_distance_m": max_accepted_sample_distance_m,
            "front_surface_assumed": "greater_Z_than_mannequin_median",
            "back_surface_assumed": "lesser_Z_than_mannequin_median",
        },
        "mannequin_fitted": False,
        "garment_xy_dimensions_preserved": True,
        "garment_depth_referenced_to_mannequin": True,
        "collision_resolved": False,
        "measurement_policy": (
            "Original garment measurements remain unchanged. X/Y dimensions are "
            "preserved; only unit conversion, XY translation, and Z depth referencing "
            "are applied. No body-fit deformation is performed."
        ),
        "warnings": (
            ["Registration rejected: garment-to-mannequin surface correspondence exceeds "
             f"the {max_accepted_sample_distance_m:.3f} m maximum sample distance. "
             "Do not treat this output as a valid mannequin registration."]
            if not registration_valid else []
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garment-obj", type=Path, required=True)
    parser.add_argument("--mannequin-obj", type=Path, required=True)
    parser.add_argument("--human-reference-height-cm", type=float, required=True)
    parser.add_argument("--mannequin-height-cm", type=float, required=True)
    parser.add_argument("--output-obj", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = register_garment_obj(
        args.garment_obj,
        args.mannequin_obj,
        args.output_obj,
        human_reference_height_cm=args.human_reference_height_cm,
        mannequin_height_cm=args.mannequin_height_cm,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
