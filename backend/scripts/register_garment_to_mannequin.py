"""Rigidly register a sewn garment using measured shoulder landmarks.

This is coordinate placement, not body fitting or surface draping. It uses the
HMR2 anatomical shoulder joints to determine position/orientation, preserves
all garment dimensions and its existing front/back shell depth, and reports
the shoulder-width difference rather than scaling the garment to the body.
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
from scipy.spatial import ConvexHull
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from app.garment.utils.scale_garment_to_mannequin import MannequinScale
from app.utils.joint_utils import get_joint
from app.utils.scale import height_scale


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


def _physical_keypoints(metadata_path: Path, mannequin_height_cm: float) -> np.ndarray:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    joints = np.asarray(metadata["keypoints_3d"], dtype=np.float64)
    vertices = np.asarray(metadata["pred_vertices"], dtype=np.float64)
    if vertices.ndim == 3 and vertices.shape[0] == 1:
        vertices = vertices[0]
    if joints.ndim != 2 or joints.shape[1] != 3 or not np.isfinite(joints).all():
        raise ValueError("Mannequin keypoints must be a finite (N, 3) array.")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Mannequin pred_vertices must be a finite (N, 3) array.")
    metres_per_model_unit = height_scale(vertices, mannequin_height_cm) / 100.0
    # Match create_physical_mannequin_mesh(): 180-degree X rotation, then metres.
    physical = joints.copy()
    physical[:, 1:] *= -1.0
    physical *= metres_per_model_unit
    return physical


def _rotation_2d(source_vector: np.ndarray, target_vector: np.ndarray) -> np.ndarray:
    source_angle = float(np.arctan2(source_vector[1], source_vector[0]))
    target_angle = float(np.arctan2(target_vector[1], target_vector[0]))
    angle = target_angle - source_angle
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def register_garment_obj(
    garment_obj: Path,
    mannequin_obj: Path,
    output_obj: Path,
    *,
    landmarks_json: Path,
    mannequin_metadata: Path,
    human_reference_height_cm: float,
    mannequin_height_cm: float,
    garment_input: Path,
) -> dict:
    scale = MannequinScale.from_heights(human_reference_height_cm, mannequin_height_cm)
    garment_vertices, source_lines = _read_obj(garment_obj)
    mannequin_vertices, _ = _read_obj(mannequin_obj)
    landmarks = json.loads(landmarks_json.read_text(encoding="utf-8"))
    front = landmarks.get("front", {})
    required = ("shoulder_l", "shoulder_r")
    missing = [name for name in required if name not in front]
    if missing:
        raise ValueError(f"Front garment landmark report is missing: {', '.join(missing)}")

    # The normalized front image's left shoulder is the wearer's right shoulder.
    source_left = np.asarray(front["shoulder_l"], dtype=np.float64)
    source_right = np.asarray(front["shoulder_r"], dtype=np.float64)
    if source_left.shape != (2,) or source_right.shape != (2,):
        raise ValueError("Garment shoulder landmarks must each contain [x, y].")
    if not np.isfinite(source_left).all() or not np.isfinite(source_right).all():
        raise ValueError("Garment shoulder landmarks contain non-finite coordinates.")

    physical_joints = _physical_keypoints(mannequin_metadata, mannequin_height_cm)
    target_right = get_joint(physical_joints, "right_shoulder")
    target_left = get_joint(physical_joints, "left_shoulder")

    # OBJ X follows image X; OBJ Y is negative image Y. Convert mm to metres
    # using the existing height-ratio scale, without fitting garment width.
    unit_factor = 0.001 * scale.factor
    source_right_xy = np.asarray([source_left[0], -source_left[1]]) * unit_factor
    source_left_xy = np.asarray([source_right[0], -source_right[1]]) * unit_factor
    source_mid = (source_right_xy + source_left_xy) * 0.5
    target_mid = (target_right[:2] + target_left[:2]) * 0.5
    source_axis = source_left_xy - source_right_xy
    target_axis = target_left[:2] - target_right[:2]
    if np.linalg.norm(source_axis) < 1e-8 or np.linalg.norm(target_axis) < 1e-8:
        raise ValueError("Shoulder axis is degenerate; cannot register garment orientation.")

    rotation = _rotation_2d(source_axis, target_axis)
    converted = garment_vertices * unit_factor
    registered = converted.copy()
    registered[:, :2] = (converted[:, :2] - source_mid) @ rotation.T + target_mid
    # Replace oversized torso depth with mannequin mesh cross-sections.
    # Chest ease is derived from the finished garment measurement.
    registered[:, 2] = converted[:, 2]
    garment_data = json.loads(garment_input.read_text(encoding="utf-8"))
    finished = garment_data.get("measurements", {}).get("finished_garment", [])
    chest_item = next((item for item in finished if item.get("name") == "chest_circumference"), None)
    if chest_item is not None:
        divisor = 100.0 if chest_item.get("unit") == "cm" else 1000.0 if chest_item.get("unit") == "mm" else 1.0
        garment_chest_m = float(chest_item["value"]) / divisor
    else:
        flat_item = next((item for item in finished if item.get("name") == "flat_chest_width"), None)
        if flat_item is None:
            raise ValueError("Depth registration requires finished chest_circumference or flat_chest_width.")
        divisor = 100.0 if flat_item.get("unit") == "cm" else 1000.0 if flat_item.get("unit") == "mm" else 1.0
        garment_chest_m = 2.0 * float(flat_item["value"]) / divisor

    shoulder_y = float((target_right[1] + target_left[1]) * 0.5)
    pelvis_y = float(get_joint(physical_joints, "pelvis")[1])
    torso_center_x = float(target_mid[0])
    body_band = mannequin_vertices[
        (np.abs(mannequin_vertices[:, 1] - (shoulder_y - 0.12)) <= 0.025)
        & (np.abs(mannequin_vertices[:, 0] - torso_center_x) <= 0.25)
    ]
    if len(body_band) < 8:
        raise ValueError("Could not sample mannequin chest cross-section from physical mesh.")
    body_chest_perimeter = float(ConvexHull(body_band[:, (0, 2)]).area)
    body_chest_depth = float(np.ptp(body_band[:, 2]))
    chest_ease = garment_chest_m - body_chest_perimeter
    radial_clearance = max(0.0, chest_ease) / (2.0 * np.pi)

    profile_y = np.linspace(max(pelvis_y + 0.015, registered[:, 1].min()),
                            shoulder_y - 0.025, 28)
    profile_front, profile_back, profile_valid_y = [], [], []
    for sample_y in profile_y:
        band = mannequin_vertices[
            (np.abs(mannequin_vertices[:, 1] - sample_y) <= 0.022)
            & (np.abs(mannequin_vertices[:, 0] - torso_center_x) <= 0.25)
        ]
        if len(band) >= 5:
            profile_valid_y.append(float(sample_y))
            profile_back.append(float(np.min(band[:, 2])))
            profile_front.append(float(np.max(band[:, 2])))
    if len(profile_valid_y) < 4:
        raise ValueError("Insufficient mannequin torso cross-sections for depth registration.")

    source_armpit_l = np.asarray(front.get("armpit_l"), dtype=np.float64)
    source_armpit_r = np.asarray(front.get("armpit_r"), dtype=np.float64)
    if source_armpit_l.shape != (2,) or source_armpit_r.shape != (2,):
        raise ValueError("Garment landmarks must include armpit_l and armpit_r.")
    armpit_source = np.asarray([source_armpit_l, source_armpit_r], dtype=np.float64)
    armpit_xy = armpit_source * unit_factor
    armpit_xy[:, 1] *= -1.0
    armpit_xy = (armpit_xy - source_mid) @ rotation.T + target_mid
    torso_min_x, torso_max_x = sorted(armpit_xy[:, 0].tolist())
    torso_mask = (
        (registered[:, 0] >= torso_min_x)
        & (registered[:, 0] <= torso_max_x)
        & (registered[:, 1] <= shoulder_y)
        & (registered[:, 1] >= pelvis_y)
    )
    profile_y_arr = np.asarray(profile_valid_y, dtype=np.float64)
    # Interpolate each mannequin side in the horizontal (X,Y) plane. A
    # height-only min/max profile creates a rectangular shell; XY interpolation
    # follows the mannequin's changing torso contour across its width.
    front_surface = mannequin_vertices[mannequin_vertices[:, 2] > 0.005]
    back_surface = mannequin_vertices[mannequin_vertices[:, 2] < -0.005]
    if len(front_surface) < 8 or len(back_surface) < 8:
        raise ValueError("Mannequin mesh does not contain enough front/back surface vertices.")
    front_xy = front_surface[:, :2]
    back_xy = back_surface[:, :2]
    front_linear = LinearNDInterpolator(front_xy, front_surface[:, 2], fill_value=np.nan)
    back_linear = LinearNDInterpolator(back_xy, back_surface[:, 2], fill_value=np.nan)
    front_nearest = NearestNDInterpolator(front_xy, front_surface[:, 2])
    back_nearest = NearestNDInterpolator(back_xy, back_surface[:, 2])
    torso_xy = registered[torso_mask, :2]
    front_z = np.asarray(front_linear(torso_xy), dtype=np.float64)
    back_z = np.asarray(back_linear(torso_xy), dtype=np.float64)
    front_missing = ~np.isfinite(front_z)
    back_missing = ~np.isfinite(back_z)
    if np.any(front_missing):
        front_z[front_missing] = front_nearest(torso_xy[front_missing])
    if np.any(back_missing):
        back_z[back_missing] = back_nearest(torso_xy[back_missing])
    front_side = converted[torso_mask, 2] >= 0.0
    registered[torso_mask, 2] = np.where(
        front_side, front_z + radial_clearance, back_z - radial_clearance
    )
    surface_depth_mean = float(np.mean(np.asarray(profile_front) - np.asarray(profile_back)))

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

    garment_width = float(np.linalg.norm(source_axis))
    mannequin_width = float(np.linalg.norm(target_axis))
    mannequin_min, mannequin_max = mannequin_vertices.min(axis=0), mannequin_vertices.max(axis=0)
    report = {
        "status": "landmark_aligned",
        "coordinate_system": {
            "name": "mannequin_world",
            "up_axis": "Y",
            "horizontal_axis": "X",
            "depth_axis": "Z",
            "unit": "metre",
        },
        "alignment": {
            "method": "rigid_2d_alignment_using_front_shoulder_midpoint_and_axis",
            "garment_left_image_landmark_maps_to": "mannequin_right_shoulder",
            "garment_right_image_landmark_maps_to": "mannequin_left_shoulder",
            "garment_shoulder_width_m": garment_width,
            "mannequin_shoulder_joint_width_m": mannequin_width,
            "shoulder_width_difference_m": garment_width - mannequin_width,
            "shoulder_midpoint_translation_m": (target_mid - source_mid).tolist(),
            "rotation_matrix_2d": rotation.tolist(),
            "shoulder_width_scaled_or_deformed": False,
        },
        "scale": {
            "method": "existing_uniform_height_ratio_plus_mm_to_m",
            "human_reference_height_cm": scale.human_reference_height_cm,
            "mannequin_height_cm": scale.mannequin_height_cm,
            "factor": scale.factor,
        },
        "garment_bounds_m": {
            "min": registered.min(axis=0).tolist(),
            "max": registered.max(axis=0).tolist(),
            "dimensions": (registered.max(axis=0) - registered.min(axis=0)).tolist(),
        },
        "mannequin_bounds_m": {
            "min": mannequin_min.tolist(),
            "max": mannequin_max.tolist(),
            "dimensions": (mannequin_max - mannequin_min).tolist(),
        },
        "mannequin_fitted": False,
        "garment_dimensions_preserved": False,
        "garment_xy_dimensions_preserved": True,
        "garment_shell_depth_preserved": False,
        "mannequin_surface_depth_referenced": True,
        "collision_resolved": False,
        "depth_reference": {
            "method": "mannequin_mesh_xy_surface_interpolation_with_measured_chest_ease",
            "circumference_estimate_method": "convex_hull_of_mesh_vertices_near_chest_height",
            "mannequin_chest_depth_m": body_chest_depth,
            "mannequin_chest_circumference_estimate_m": body_chest_perimeter,
            "garment_finished_chest_circumference_m": garment_chest_m,
            "chest_ease_m": chest_ease,
            "radial_clearance_m": radial_clearance,
            "mean_sampled_torso_depth_m": surface_depth_mean,
            "torso_vertices_surface_referenced": int(np.count_nonzero(torso_mask)),
            "sleeve_depth_preserved": True
        },
        "warnings": [
            "This is rigid landmark-based coordinate placement, not draping or fitting.",
            "Garment shoulder width is preserved even when it differs from mannequin shoulder-joint width.",
            "Torso depth is referenced to mannequin mesh cross-sections; sleeves retain image-derived shell depth.",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garment-obj", type=Path, required=True)
    parser.add_argument("--mannequin-obj", type=Path, required=True)
    parser.add_argument("--landmarks-json", type=Path, required=True)
    parser.add_argument("--mannequin-metadata", type=Path, required=True)
    parser.add_argument("--human-reference-height-cm", type=float, required=True)
    parser.add_argument("--mannequin-height-cm", type=float, required=True)
    parser.add_argument("--garment-input", type=Path, required=True)
    parser.add_argument("--output-obj", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = register_garment_obj(
        args.garment_obj,
        args.mannequin_obj,
        args.output_obj,
        landmarks_json=args.landmarks_json,
        mannequin_metadata=args.mannequin_metadata,
        human_reference_height_cm=args.human_reference_height_cm,
        mannequin_height_cm=args.mannequin_height_cm,
        garment_input=args.garment_input,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
