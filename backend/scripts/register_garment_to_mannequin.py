"""Register a sewn garment and reference its depth to mannequin surface regions.

This is coordinate placement and surface-depth referencing, not body fitting or
cloth draping. Shoulder landmarks establish the XY placement. Six torso bands
and two arm-side regions provide front/back depth samples. A small preview-only
clearance offsets the shell from the mannequin; it is not used for fit validation.
Original garment measurements remain unchanged, while the registered 3D shell
depth is intentionally remapped to the mannequin surface.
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
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull, cKDTree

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
    # Stage A — map the complete panel footprint using anatomical landmarks.
    # The back image is mirrored into the front-view garment coordinate frame;
    # therefore its left/right landmark names swap before the two views are
    # combined. One shared warp is applied to both panels so paired sewing
    # boundaries remain geometrically compatible.
    image_path = landmarks_json.parent / "front-normalized.png"
    try:
        import cv2
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        image_width = int(image.shape[1]) if image is not None else int(np.ceil(garment_vertices[:, 0].max())) + 1
    except Exception:
        image_width = int(np.ceil(garment_vertices[:, 0].max())) + 1

    back = landmarks.get("back", {})
    def back_name(name: str) -> str:
        if "_l_" in name:
            return name.replace("_l_", "_r_", 1)
        if "_r_" in name:
            return name.replace("_r_", "_l_", 1)
        if name.endswith("_l"):
            return name[:-2] + "_r"
        if name.endswith("_r"):
            return name[:-2] + "_l"
        return name

    # Anatomical target levels are measured from the mannequin, not guessed
    # from garment image rows. Preserve the supplied finished body length;
    # do not clamp the hem to a pelvis heuristic or shorten the garment.
    neck = get_joint(physical_joints, "neck")
    shoulder_y = float((target_right[1] + target_left[1]) * 0.5)
    pelvis_y = float(get_joint(physical_joints, "pelvis")[1])
    garment_data = json.loads(garment_input.read_text(encoding="utf-8"))
    finished_measurements = garment_data.get("measurements", {}).get("finished_garment", [])
    body_length_item = next((x for x in finished_measurements if x.get("name") == "body_length"), None)
    body_length_m = (
        float(body_length_item["value"]) / {"cm": 100.0, "mm": 1000.0, "m": 1.0}.get(body_length_item.get("unit"), 1.0) * scale.factor
        if body_length_item else 0.64
    )
    hem_target_y = shoulder_y - body_length_m
    armpit_target_y = shoulder_y - min(0.11, max(0.075, (shoulder_y - pelvis_y) * 0.25))

    def torso_edges_at(y_value: float) -> tuple[float, float]:
        band = mannequin_vertices[
            (np.abs(mannequin_vertices[:, 1] - y_value) <= 0.035)
            & (np.abs(mannequin_vertices[:, 2]) <= 0.16)
        ]
        if len(band) < 6:
            band = mannequin_vertices[
                (np.abs(mannequin_vertices[:, 1] - y_value) <= 0.065)
                & (np.abs(mannequin_vertices[:, 2]) <= 0.20)
            ]
        if len(band) < 4:
            raise ValueError(f"Mannequin has insufficient torso surface around Y={y_value:.3f}m.")
        return float(np.quantile(band[:, 0], 0.05)), float(np.quantile(band[:, 0], 0.95))

    def source_landmark(name: str) -> np.ndarray | None:
        front_point = front.get(name)
        back_point = back.get(back_name(name))
        points = []
        if front_point is not None:
            points.append(np.asarray(front_point, dtype=np.float64))
        if back_point is not None:
            point = np.asarray(back_point, dtype=np.float64).copy()
            point[0] = image_width - 1 - point[0]
            points.append(point)
        if not points:
            return None
        pixel = np.mean(np.asarray(points), axis=0)
        xy = np.asarray([pixel[0], -pixel[1]]) * unit_factor
        return (xy - source_mid) @ rotation.T + target_mid

    # Control landmarks cover neckline, shoulders, armholes, torso sides and
    # hem. Side targets follow the mannequin's local torso envelope at their
    # anatomical height, so a vertex cannot remain at an unrelated image-space
    # Y position merely because its Z depth was sampled nearby.
    control_source, control_target, control_names = [], [], []
    def add_control(name: str, target: np.ndarray) -> None:
        source = source_landmark(name)
        if source is not None and np.isfinite(source).all() and np.isfinite(target).all():
            control_source.append(source)
            control_target.append(np.asarray(target, dtype=np.float64))
            control_names.append(name)

    add_control("shoulder_l", target_right[:2])
    add_control("shoulder_r", target_left[:2])
    add_control("collar_center_outer", neck[:2])
    add_control("collar_center_inner", neck[:2] + np.asarray([0.0, -0.012]))
    left_edge_arm, right_edge_arm = torso_edges_at(armpit_target_y)
    add_control("armpit_l", np.asarray([left_edge_arm, armpit_target_y]))
    add_control("armpit_r", np.asarray([right_edge_arm, armpit_target_y]))

    # Sleeve landmarks are mapped independently along each mannequin upper
    # arm. The finished shoulder-to-cuff measurement determines the target
    # point; this prevents the sleeve extensions from inheriting a torso-only
    # warp and hanging away from the arms.
    elbow_right = get_joint(physical_joints, "right_elbow")
    elbow_left = get_joint(physical_joints, "left_elbow")
    sleeve_item = next((x for x in finished_measurements if x.get("name") == "sleeve_length"), None)
    sleeve_length_m = (
        float(sleeve_item["value"]) / {"cm": 100.0, "mm": 1000.0, "m": 1.0}.get(sleeve_item.get("unit"), 1.0) * scale.factor
        if sleeve_item else None
    )
    def cuff_target(shoulder: np.ndarray, elbow: np.ndarray) -> np.ndarray:
        arm_axis = elbow[:2] - shoulder[:2]
        arm_span = float(np.linalg.norm(arm_axis))
        if arm_span <= 1e-8:
            raise ValueError("Mannequin shoulder-to-elbow axis is degenerate.")
        distance = sleeve_length_m if sleeve_length_m is not None else arm_span * 0.55
        return shoulder[:2] + arm_axis / arm_span * distance
    add_control("cuff_l_center", cuff_target(target_right, elbow_right))
    add_control("cuff_r_center", cuff_target(target_left, elbow_left))

    # Side-seam controls are placed at their proportional height between
    # underarm and hem, then snapped to the corresponding mannequin torso edge.
    front_hem_y = float(front.get("hem_center", [0.0, 0.0])[1])
    front_armpit_y = float(np.mean([front.get("armpit_l", [0, 0])[1], front.get("armpit_r", [0, 0])[1]]))
    def side_target(name: str, source_y: float) -> None:
        denominator = max(front_hem_y - front_armpit_y, 1.0)
        fraction = float(np.clip((source_y - front_armpit_y) / denominator, 0.0, 1.0))
        y_value = armpit_target_y + fraction * (hem_target_y - armpit_target_y)
        x_left, x_right = torso_edges_at(y_value)
        target_x = x_left if "_l_" in name else x_right
        add_control(name, np.asarray([target_x, y_value]))

    for name in ("side_seam_l_upper", "side_seam_l_mid", "side_seam_r_upper", "side_seam_r_mid"):
        point = front.get(name)
        if point is not None:
            side_target(name, float(point[1]))
    hem_left_x, hem_right_x = torso_edges_at(hem_target_y)
    add_control("hem_l_corner", np.asarray([hem_left_x, hem_target_y]))
    add_control("hem_r_corner", np.asarray([hem_right_x, hem_target_y]))
    add_control("hem_center", np.asarray([(hem_left_x + hem_right_x) * 0.5, hem_target_y]))

    if len(control_source) < 6:
        raise ValueError(
            "Full-panel landmark placement requires at least six valid anatomical controls; "
            f"received {len(control_source)} ({control_names})."
        )
    source_controls = np.asarray(control_source, dtype=np.float64)
    target_controls = np.asarray(control_target, dtype=np.float64)
    # Remove duplicate source controls while retaining the mean target. This
    # can occur when a synthetic back repeats a neckline/shoulder landmark.
    unique_source, inverse = np.unique(np.round(source_controls, 8), axis=0, return_inverse=True)
    if len(unique_source) != len(source_controls):
        averaged_targets = np.zeros((len(unique_source), 2), dtype=np.float64)
        counts = np.zeros(len(unique_source), dtype=np.float64)
        for idx, group in enumerate(inverse):
            averaged_targets[group] += target_controls[idx]
            counts[group] += 1.0
        target_controls = averaged_targets / counts[:, None]
        source_controls = unique_source
    if len(source_controls) < 6:
        raise ValueError("Anatomical landmark controls collapsed to fewer than six unique points.")
    # Thin-plate spline supplies a smooth, shared 2D position warp. Depth is
    # deliberately untouched here; regional mannequin depth is Stage B.
    displacement = target_controls - source_controls
    landmark_warp = RBFInterpolator(
        source_controls, displacement, kernel="thin_plate_spline", smoothing=1e-7
    )
    registered[:, :2] += landmark_warp(registered[:, :2])
    mapped_control_points = source_controls + landmark_warp(source_controls)
    control_residuals = np.linalg.norm(mapped_control_points - target_controls, axis=1)
    landmark_mapping_report = {
        "method": "shared_thin_plate_spline_from_front_back_anatomical_landmarks",
        "control_landmarks": control_names,
        "unique_control_count": int(len(source_controls)),
        "max_control_residual_m": float(np.max(control_residuals)),
        "mean_control_residual_m": float(np.mean(control_residuals)),
        "front_back_share_same_warp": True,
        "targets": {name: target.tolist() for name, target in zip(control_names, control_target)},
        "hem_target_y_m": hem_target_y,
        "sleeve_target_length_m": sleeve_length_m,
        "mannequin_fitted": False,
    }

    # Stage B — after positional placement, construct six smooth anatomical
    # depth regions. Seven ordered anchors are required for six intervals.
    preview_clearance_m = 0.005
    registered[:, 2] = converted[:, 2]
    finished = garment_data.get("measurements", {}).get("finished_garment", [])
    chest_item = next((x for x in finished if x.get("name") == "chest_circumference"), None)
    if chest_item:
        divisor = {"cm": 100.0, "mm": 1000.0, "m": 1.0}.get(chest_item.get("unit"), 1.0)
        garment_chest_m = float(chest_item["value"]) / divisor
    else:
        flat_item = next((x for x in finished if x.get("name") == "flat_chest_width"), None)
        if not flat_item:
            raise ValueError("Depth registration requires chest_circumference or flat_chest_width.")
        divisor = {"cm": 100.0, "mm": 1000.0, "m": 1.0}.get(flat_item.get("unit"), 1.0)
        garment_chest_m = 2.0 * float(flat_item["value"]) / divisor

    source_armpits = np.asarray([front.get("armpit_l"), front.get("armpit_r")], dtype=np.float64)
    if source_armpits.shape != (2, 2) or not np.isfinite(source_armpits).all():
        raise ValueError("Garment landmarks must include finite armpit_l and armpit_r.")
    # Use the mapped mannequin armhole targets for region selection; the
    # original image-space armpit coordinates are no longer valid after Stage A.
    torso_min_x, torso_max_x = sorted((float(left_edge_arm), float(right_edge_arm)))
    armpit_y = float(armpit_target_y)
    torso_mask = (
        (registered[:, 0] >= torso_min_x) & (registered[:, 0] <= torso_max_x)
        & (registered[:, 1] <= shoulder_y + 0.025)
        & (registered[:, 1] >= min(pelvis_y, float(registered[:, 1].min())))
    )
    # The garment hem, not the mannequin pelvis, defines the lower garment
    # segmentation extent. The pelvis may sit close to the shirt underarm
    # landmark on some HMR2 poses; using it as the lower anchor collapses
    # the middle bands and leaves one enormous lower-torso band.
    hem_y = float(registered[torso_mask, 1].min()) if np.any(torso_mask) else pelvis_y
    if hem_y >= armpit_y:
        raise ValueError("Garment hem must be below its underarm landmarks in mannequin Y coordinates.")
    anchors = np.asarray([
        shoulder_y,
        shoulder_y + 0.45 * (armpit_y - shoulder_y),
        armpit_y,
        armpit_y + 0.34 * (hem_y - armpit_y),
        armpit_y + 0.68 * (hem_y - armpit_y),
        armpit_y + 0.85 * (hem_y - armpit_y),
        hem_y,
    ], dtype=np.float64)
    anchors = np.sort(anchors)[::-1]
    region_names = ["shoulder_upper_chest", "chest", "underarm", "mid_torso", "waist", "lower_torso_hem"]
    front_mesh = mannequin_vertices[mannequin_vertices[:, 2] > 0.003]
    back_mesh = mannequin_vertices[mannequin_vertices[:, 2] < -0.003]
    if len(front_mesh) < 8 or len(back_mesh) < 8:
        raise ValueError("Mannequin mesh lacks front/back surface vertices.")

    def sample_z(xy: np.ndarray, mesh: np.ndarray) -> np.ndarray:
        tree = cKDTree(mesh[:, :2])
        k = min(6, len(mesh))
        distances, indices = tree.query(xy, k=k)
        if k == 1:
            distances, indices = distances[:, None], indices[:, None]
        weights = 1.0 / np.maximum(distances, 1e-5) ** 2
        return np.sum(mesh[indices, 2] * weights, axis=1) / np.sum(weights, axis=1)

    region_reports = []
    torso_indices = np.flatnonzero(torso_mask)
    all_front_z, all_back_z = [], []
    for i, name in enumerate(region_names):
        high, low = float(anchors[i]), float(anchors[i + 1])
        # Small overlap at band edges avoids unreferenced seam rows.
        selected = torso_indices[
            (registered[torso_indices, 1] <= high + 0.008)
            & (registered[torso_indices, 1] >= low - 0.008)
        ]
        if not len(selected):
            region_reports.append({"name": name, "vertex_count": 0, "status": "empty"})
            continue
        xy = registered[selected, :2]
        band_half = max((high - low) * 0.75, 0.025)
        local_front = front_mesh[np.abs(front_mesh[:, 1] - (high + low) * 0.5) <= band_half]
        local_back = back_mesh[np.abs(back_mesh[:, 1] - (high + low) * 0.5) <= band_half]
        if len(local_front) < 4 or len(local_back) < 4:
            raise ValueError(f"Insufficient mannequin surface vertices in anatomical region {name}.")
        fz, bz = sample_z(xy, local_front), sample_z(xy, local_back)
        front_side = converted[selected, 2] >= 0.0
        registered[selected, 2] = np.where(front_side, fz + preview_clearance_m, bz - preview_clearance_m)
        all_front_z.extend(fz.tolist())
        all_back_z.extend(bz.tolist())
        region_reports.append({
            "name": name, "y_range_m": [low, high],
            "vertex_count": int(len(selected)),
            "mean_front_depth_m": float(np.mean(fz)),
            "mean_back_depth_m": float(np.mean(bz)),
            "mean_surface_depth_m": float(np.mean(fz - bz)),
            "preview_clearance_each_side_m": preview_clearance_m, "status": "mapped",
        })

    # Map sleeve extensions separately to the corresponding mannequin arm side.
    sleeve_reports = []
    elbow_right = get_joint(physical_joints, "right_elbow")
    elbow_left = get_joint(physical_joints, "left_elbow")
    sleeve_mask = (
        ((registered[:, 0] < torso_min_x) | (registered[:, 0] > torso_max_x))
        & (registered[:, 1] <= max(shoulder_y, armpit_y) + 0.025)
        & (registered[:, 1] >= min(shoulder_y, float(elbow_right[1]), float(elbow_left[1])) - 0.025)
    )
    sleeve_indices = np.flatnonzero(sleeve_mask)
    for name, shoulder, elbow, sign in (
        ("wearer_right_sleeve", target_right, elbow_right, -1.0),
        ("wearer_left_sleeve", target_left, elbow_left, 1.0),
    ):
        indices = sleeve_indices[((registered[sleeve_indices, 0] - target_mid[0]) * sign) > 0]
        if not len(indices):
            sleeve_reports.append({"name": name, "vertex_count": 0, "status": "empty"})
            continue
        arm_length = float(np.linalg.norm(elbow[:2] - shoulder[:2]))
        arm_region = mannequin_vertices[
            (((mannequin_vertices[:, 0] - target_mid[0]) * sign) > 0)
            & (np.linalg.norm(mannequin_vertices[:, :2] - shoulder[:2], axis=1) <= arm_length + 0.12)
        ]
        fm, bm = arm_region[arm_region[:, 2] > 0.003], arm_region[arm_region[:, 2] < -0.003]
        if len(fm) < 4 or len(bm) < 4:
            sleeve_reports.append({"name": name, "vertex_count": int(len(indices)), "status": "insufficient_arm_surface"})
            continue
        fz, bz = sample_z(registered[indices, :2], fm), sample_z(registered[indices, :2], bm)
        front_side = converted[indices, 2] >= 0.0
        registered[indices, 2] = np.where(front_side, fz + preview_clearance_m, bz - preview_clearance_m)
        sleeve_reports.append({
            "name": name, "vertex_count": int(len(indices)),
            "mean_front_depth_m": float(np.mean(fz)),
            "mean_back_depth_m": float(np.mean(bz)),
            "preview_clearance_each_side_m": preview_clearance_m, "status": "mapped",
        })

    body_chest_perimeter = None
    body_chest_depth = None
    chest_ease = None
    chest_y = shoulder_y + 0.55 * (armpit_y - shoulder_y)
    chest_band = mannequin_vertices[
        (np.abs(mannequin_vertices[:, 1] - chest_y) <= 0.018)
        & (np.abs(mannequin_vertices[:, 0] - target_mid[0]) <= 0.16)
    ]
    if len(chest_band) >= 8:
        body_chest_perimeter = float(ConvexHull(chest_band[:, (0, 2)]).area)
        body_chest_depth = float(np.ptp(chest_band[:, 2]))
        chest_ease = garment_chest_m - body_chest_perimeter
    surface_depth_mean = float(np.mean(np.asarray(all_front_z) - np.asarray(all_back_z))) if all_front_z else 0.0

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
            "method": "rigid_initial_alignment_then_shared_anatomical_landmark_tps",
            "garment_left_image_landmark_maps_to": "mannequin_right_shoulder",
            "garment_right_image_landmark_maps_to": "mannequin_left_shoulder",
            "garment_shoulder_width_m": garment_width,
            "mannequin_shoulder_joint_width_m": mannequin_width,
            "shoulder_width_difference_m": garment_width - mannequin_width,
            "shoulder_midpoint_translation_m": (target_mid - source_mid).tolist(),
            "rotation_matrix_2d": rotation.tolist(),
            "shoulder_width_scaled_or_deformed": True,
        },
        "landmark_mapping": landmark_mapping_report,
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
        "garment_xy_dimensions_preserved": False,
        "garment_shell_depth_preserved": False,
        "mannequin_surface_depth_referenced": True,
        "collision_resolved": False,
        "depth_reference": {
            "method": "six_post-placement_anatomical_regions_with_independent_arm_surface_sampling",
            "circumference_estimate_method": "diagnostic_torso_width_restricted_mesh_band",
            "mannequin_chest_depth_m": body_chest_depth,
            "mannequin_chest_circumference_estimate_m": body_chest_perimeter,
            "garment_finished_chest_circumference_m": garment_chest_m,
            "chest_ease_m": chest_ease,
            "preview_clearance_each_side_m": preview_clearance_m,
            "mean_sampled_torso_depth_m": surface_depth_mean,
            "torso_vertices_surface_referenced": int(np.count_nonzero(torso_mask)),
            "regions": region_reports,
            "sleeves": sleeve_reports,
            "sleeve_depth_preserved": False
        },
        "warnings": [
            "This is landmark-based geometric registration, not cloth draping or fitting.",
            "The landmark warp can deform XY geometry to satisfy anatomical controls; original measurements remain reported separately.",
            "Front and back panels share one anatomical landmark position warp to preserve paired sewing boundaries.",
            "Six regional depth intervals are applied only after landmark-based positional placement; sleeves use separate arm-side surface samples.",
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
