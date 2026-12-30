"""Build the isolated two-panel pattern from normalized landmarks and mask contours."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.garment.pattern.mens_xl_tshirt_pattern import load_mens_xl_measurement_profile
from app.garment.pattern.two_panel_cut_on_sleeve import (
    build_two_panel_cut_on_sleeve_tshirt_pattern,
    validate_two_panel_pattern,
)
from app.garment.reconstruction_v2.boundary_tracing import (
    normalized_pixel_to_pattern_cm,
    trace_contour_path,
)

_EDGE_PATHS = {
    "left_shoulder_sleeve_top": ("cuff_l", "sleeve_l_outer_edge_mid", "shoulder_l"),
    "left_cuff_opening": ("cuff_l_inner", "cuff_l"),
    "left_sleeve_underarm": ("armpit_l", "sleeve_l_inner_edge", "cuff_l_inner"),
    "left_side_seam": ("hem_l_corner", "side_seam_l_mid", "side_seam_l_upper", "armpit_l"),
    "hem": ("hem_r_corner", "hem_center", "hem_l_corner"),
    "right_side_seam": ("armpit_r", "side_seam_r_upper", "side_seam_r_mid", "hem_r_corner"),
    "right_sleeve_underarm": ("cuff_r_inner", "sleeve_r_inner_edge", "armpit_r"),
    "right_cuff_opening": ("cuff_r", "cuff_r_inner"),
    "right_shoulder_sleeve_top": ("shoulder_r", "sleeve_r_outer_edge_mid", "cuff_r"),
    "left_shoulder_neck": ("shoulder_l", "collar_l"),
    "neckline": ("collar_l", "collar_inner_edge_anchor_1", "collar_center_inner", "collar_inner_edge_anchor_2", "collar_r"),
    "right_neck_shoulder": ("collar_r", "shoulder_r"),
}
_PANEL_LANDMARKS = {
    "left_shoulder": "shoulder_l",
    "right_shoulder": "shoulder_r",
    "left_underarm": "armpit_l",
    "right_underarm": "armpit_r",
    "left_cuff_top": "cuff_l",
    "left_cuff_bottom": "cuff_l_inner",
    "right_cuff_top": "cuff_r",
    "right_cuff_bottom": "cuff_r_inner",
    "left_waist": "side_seam_l_mid",
    "right_waist": "side_seam_r_mid",
    "left_hem": "hem_l_corner",
    "right_hem": "hem_r_corner",
    "center_hem": "hem_center",
}
_BACK_EDGE_MIRROR = {
    "left_shoulder_neck": "right_neck_shoulder",
    "right_neck_shoulder": "left_shoulder_neck",
    "left_shoulder_sleeve_top": "right_shoulder_sleeve_top",
    "right_shoulder_sleeve_top": "left_shoulder_sleeve_top",
    "left_cuff_opening": "right_cuff_opening",
    "right_cuff_opening": "left_cuff_opening",
    "left_sleeve_underarm": "right_sleeve_underarm",
    "right_sleeve_underarm": "left_sleeve_underarm",
    "left_side_seam": "right_side_seam",
    "right_side_seam": "left_side_seam",
    "hem": "hem",
    "neckline": "neckline",
}
_MIRROR_LANDMARK = {
    "collar_l": "collar_r", "collar_r": "collar_l",
    "collar_inner_edge_anchor_1": "collar_inner_edge_anchor_2",
    "collar_inner_edge_anchor_2": "collar_inner_edge_anchor_1",
    "shoulder_l": "shoulder_r", "shoulder_r": "shoulder_l",
    "sleeve_l_outer_edge_mid": "sleeve_r_outer_edge_mid",
    "sleeve_r_outer_edge_mid": "sleeve_l_outer_edge_mid",
    "cuff_l": "cuff_r", "cuff_r": "cuff_l",
    "cuff_l_inner": "cuff_r_inner", "cuff_r_inner": "cuff_l_inner",
    "sleeve_l_inner_edge": "sleeve_r_inner_edge",
    "sleeve_r_inner_edge": "sleeve_l_inner_edge",
    "armpit_l": "armpit_r", "armpit_r": "armpit_l",
    "side_seam_l_upper": "side_seam_r_upper",
    "side_seam_r_upper": "side_seam_l_upper",
    "side_seam_l_mid": "side_seam_r_mid",
    "side_seam_r_mid": "side_seam_l_mid",
    "hem_l_corner": "hem_r_corner", "hem_r_corner": "hem_l_corner",
}
_REQUIRED = {
    "collar_l", "collar_center_outer", "collar_r", "shoulder_l", "shoulder_r",
    "sleeve_l_outer_edge_mid", "cuff_l", "cuff_l_inner", "sleeve_l_inner_edge",
    "armpit_l", "side_seam_l_upper", "side_seam_l_mid", "hem_l_corner",
    "hem_center", "hem_r_corner", "side_seam_r_mid", "side_seam_r_upper",
    "armpit_r", "sleeve_r_inner_edge", "cuff_r_inner", "cuff_r",
    "sleeve_r_outer_edge_mid",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--normalized-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--seam-tolerance", type=float, default=0.02)
    return parser.parse_args()


def _measurement_cm(manifest: dict[str, Any], group_name: str, name: str) -> float:
    units = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54}
    for item in manifest.get("measurements", {}).get(group_name, []):
        if item.get("name") == name:
            unit = str(item.get("unit", "cm")).lower()
            if unit not in units:
                raise ValueError(f"Unsupported unit {unit!r} for {group_name}.{name}")
            return float(item["value"]) * units[unit]
    raise ValueError(f"Missing manifest measurement {group_name}.{name}")


def _measurement_profile(manifest_path: Path, profile_path: Path | None) -> dict[str, Any]:
    profile = (
        json.loads(profile_path.read_text(encoding="utf-8"))
        if profile_path else load_mens_xl_measurement_profile()
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    finished = profile["finished_garment_measurements"]
    finished["chest_flat_width"] = _measurement_cm(
        manifest, "finished_garment", "flat_chest_width")
    finished["chest_circumference"] = _measurement_cm(
        manifest, "finished_garment", "chest_circumference")
    finished["front_body_length"] = _measurement_cm(
        manifest, "finished_garment", "body_length")
    finished["back_body_length"] = finished["front_body_length"]
    finished["shoulder_width"] = _measurement_cm(
        manifest, "finished_garment", "shoulder_width")
    finished["sleeve_length"] = _measurement_cm(
        manifest, "finished_garment", "sleeve_length")
    profile["profile"]["measurement_basis"] = (
        "manifest measurements override simulated baseline; unprovided dimensions remain profile estimates"
    )
    return profile


def _edge_json(edge):
    return {
        "name": edge.name,
        "start": list(edge.start),
        "end": list(edge.end),
        "curve_type": edge.curve_type,
        "control_points": [list(point) for point in edge.control_points],
    }


def _assessments(summary: dict[str, Any], view: str) -> dict[str, dict[str, Any]]:
    result = {}
    for item in summary["landmark_quality"][view]["assessments"]:
        name = item["name"]
        point = item["point"]
        if name in result:
            raise ValueError(f"Duplicate normalized landmark {name!r} in {view}.")
        if len(point) != 2 or not all(math.isfinite(float(v)) for v in point):
            raise ValueError(f"Invalid normalized landmark coordinate for {view}.{name}.")
        result[name] = {**item, "point": (float(point[0]), float(point[1]))}
    missing = sorted(_REQUIRED - set(result))
    if missing:
        raise ValueError(f"{view} is missing required landmarks: " + ", ".join(missing))
    return result


def _polyline_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


_PERIMETER_EDGE_ORDER = {
    "front_panel": (
        "left_shoulder_neck", "neckline", "right_neck_shoulder",
        "right_shoulder_sleeve_top", "right_cuff_opening",
        "right_sleeve_underarm", "right_side_seam", "hem",
        "left_side_seam", "left_sleeve_underarm",
        "left_cuff_opening", "left_shoulder_sleeve_top",
    ),
    "back_panel": (
        "left_shoulder_neck", "left_shoulder_sleeve_top",
        "left_cuff_opening", "left_sleeve_underarm", "left_side_seam",
        "hem", "right_side_seam", "right_sleeve_underarm",
        "right_cuff_opening", "right_shoulder_sleeve_top",
        "right_neck_shoulder", "neckline",
    ),
}


def _project_parameter_to_polyline(point, chain):
    points = np.asarray(chain, dtype=float)
    query = np.asarray(point, dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total <= 1e-9:
        return 0.0
    best_distance = float("inf")
    best_parameter = 0.0
    for index, (start, end) in enumerate(zip(points, points[1:])):
        vector = end - start
        denominator = float(vector @ vector)
        fraction = 0.0 if denominator <= 1e-12 else float(
            np.clip(((query - start) @ vector) / denominator, 0.0, 1.0)
        )
        projection = start + fraction * vector
        distance = float(np.linalg.norm(query - projection))
        parameter = (
            cumulative[index] + fraction * float(lengths[index])
        ) / total
        if distance < best_distance:
            best_distance = distance
            best_parameter = parameter
    return best_parameter


def _interpolate_anchor_displacement(parameter, anchors):
    if parameter <= anchors[0][0]:
        return anchors[0][1]
    if parameter >= anchors[-1][0]:
        return anchors[-1][1]
    for (left_t, left_delta), (right_t, right_delta) in zip(anchors, anchors[1:]):
        if left_t <= parameter <= right_t:
            span = right_t - left_t
            fraction = 0.0 if span <= 1e-9 else (parameter - left_t) / span
            return (1.0 - fraction) * left_delta + fraction * right_delta
    return anchors[-1][1]


def _apply_local_measurement_constraints(
    piece, target_shoulder_cm, target_sleeve_cm, edge_lengths, template_edge_lengths
):
    detected = piece["detected_landmarks"]
    original = {
        name: np.asarray(record["pattern_point_cm"], dtype=float)
        for name, record in detected.items()
        if record.get("pattern_point_cm") is not None
    }
    zero = np.zeros(2, dtype=float)
    shoulder_left = original["shoulder_l"]
    shoulder_right = original["shoulder_r"]
    shoulder_width_before = float(np.linalg.norm(shoulder_right - shoulder_left))
    if shoulder_width_before <= 1e-9:
        raise ValueError(f"{piece['name']} has a degenerate shoulder axis.")
    shoulder_axis = (shoulder_right - shoulder_left) / shoulder_width_before
    shoulder_center = (shoulder_left + shoulder_right) / 2.0
    target_left = shoulder_center - shoulder_axis * (target_shoulder_cm / 2.0)
    target_right = shoulder_center + shoulder_axis * (target_shoulder_cm / 2.0)
    shoulder_deltas = {
        "shoulder_l": target_left - shoulder_left,
        "shoulder_r": target_right - shoulder_right,
    }

    displacements = {
        "shoulder_l": shoulder_deltas["shoulder_l"],
        "shoulder_r": shoulder_deltas["shoulder_r"],
        "armpit_l": zero,
        "armpit_r": zero,
        "collar_l": zero,
        "collar_r": zero,
    }
    sleeve_before_after = {}
    for side in ("l", "r"):
        shoulder = original[f"shoulder_{side}"] + shoulder_deltas[f"shoulder_{side}"]
        cuff_outer = original[f"cuff_{side}"]
        cuff_inner = original[f"cuff_{side}_inner"]
        cuff_center = (cuff_outer + cuff_inner) / 2.0
        observed_chord = float(np.linalg.norm(cuff_center - shoulder))
        if observed_chord <= 1e-9:
            raise ValueError(f"{piece['name']} has a degenerate {side} sleeve chord.")
        target_center = shoulder + (
            (cuff_center - shoulder) * (target_sleeve_cm / observed_chord)
        )
        cuff_delta = target_center - cuff_center
        displacements[f"cuff_{side}"] = cuff_delta
        displacements[f"cuff_{side}_inner"] = cuff_delta
        displacements[f"sleeve_{side}_outer_edge_mid"] = (
            shoulder_deltas[f"shoulder_{side}"] + cuff_delta
        ) / 2.0
        displacements[f"sleeve_{side}_inner_edge"] = cuff_delta / 2.0
        sleeve_before_after[side] = {
            "observed_before_mm": observed_chord * 10.0,
            "target_mm": target_sleeve_cm * 10.0,
            "observed_after_mm": target_sleeve_cm * 10.0,
        }

    shoulder_width_after = float(np.linalg.norm(target_right - target_left))
    for name, delta in displacements.items():
        if name in detected and name in original:
            detected[name]["pattern_point_cm"] = (original[name] + delta).tolist()

    for edge in piece["edges"]:
        edge_name = edge["name"]
        details = piece["boundary_trace"][edge_name]
        names = details.get("landmark_sequence", [])
        chain = np.asarray(
            [edge["start"], *edge.get("control_points", []), edge["end"]],
            dtype=float,
        )
        if len(names) >= 2:
            anchor_parameters = []
            for index, name in enumerate(names):
                if name not in original:
                    continue
                parameter = (
                    0.0 if index == 0 else
                    1.0 if index == len(names) - 1 else
                    _project_parameter_to_polyline(original[name], chain)
                )
                delta = displacements.get(name, zero)
                anchor_parameters.append((parameter, delta, name))
            anchor_parameters.sort(key=lambda item: item[0])
            anchors = []
            for parameter, delta, _name in anchor_parameters:
                if anchors and parameter - anchors[-1][0] < 1e-6:
                    anchors[-1] = (anchors[-1][0], delta)
                else:
                    anchors.append((parameter, delta))
            if not anchors:
                anchors = [(0.0, zero), (1.0, zero)]
            elif len(anchors) == 1:
                anchors = [(0.0, anchors[0][1]), (1.0, anchors[0][1])]
            else:
                if anchors[0][0] > 1e-6:
                    anchors.insert(0, (0.0, anchors[0][1]))
                if anchors[-1][0] < 1.0 - 1e-6:
                    anchors.append((1.0, anchors[-1][1]))

            segment_lengths = np.linalg.norm(np.diff(chain, axis=0), axis=1)
            cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
            total = max(float(cumulative[-1]), 1e-9)
            transformed = []
            for point, distance in zip(chain, cumulative):
                parameter = float(distance / total)
                delta = _interpolate_anchor_displacement(parameter, anchors)
                transformed.append(point + delta)
            chain = np.asarray(transformed, dtype=float)

        edge["start"] = chain[0].tolist()
        edge["end"] = chain[-1].tolist()
        edge["control_points"] = chain[1:-1].tolist()
        length_cm = _polyline_length(chain.tolist())
        edge_lengths[(piece["name"], edge_name)] = length_cm
        details["trace_length_cm"] = length_cm
        template_length = template_edge_lengths[(piece["name"], edge_name)]
        details["template_edge_length_cm"] = template_length
        details["template_length_ratio"] = (
            length_cm / template_length if template_length > 1e-9 else None
        )
        details["measurement_geometry_adjustment"] = "landmark_anchored_local_edge_displacement"

    for pattern_name, detected_name in _PANEL_LANDMARKS.items():
        if pattern_name in piece["landmarks"] and detected_name in displacements:
            piece["landmarks"][pattern_name] = (
                np.asarray(piece["landmarks"][pattern_name], dtype=float)
                + displacements[detected_name]
            ).tolist()

    edge_by_name = {edge["name"]: edge for edge in piece["edges"]}
    boundary = []
    for edge_name in _PERIMETER_EDGE_ORDER[piece["name"]]:
        edge = edge_by_name[edge_name]
        chain = [edge["start"], *edge.get("control_points", []), edge["end"]]
        if boundary and math.dist(boundary[-1], chain[0]) <= 1e-6:
            boundary.extend(chain[1:])
        else:
            boundary.extend(chain)
    if len(boundary) > 1 and math.dist(boundary[0], boundary[-1]) <= 1e-6:
        boundary.pop()
    piece["cut_boundary"] = boundary

    shoulder_after = float(np.linalg.norm(
        np.asarray(detected["shoulder_r"]["pattern_point_cm"], dtype=float)
        - np.asarray(detected["shoulder_l"]["pattern_point_cm"], dtype=float)
    ))
    report = {
        "status": "applied",
        "method": "landmark_anchored_local_edge_displacement",
        "applied_to_geometry": True,
        "shoulder_width": {
            "target_mm": target_shoulder_cm * 10.0,
            "observed_before_mm": shoulder_width_before * 10.0,
            "observed_after_mm": shoulder_after * 10.0,
            "relative_error_before": (shoulder_width_before - target_shoulder_cm) / target_shoulder_cm,
            "relative_error_after": (shoulder_after - target_shoulder_cm) / target_shoulder_cm,
        },
        "left_sleeve_chord": {
            **sleeve_before_after["l"],
            "relative_error_before": (
                sleeve_before_after["l"]["observed_before_mm"] - target_sleeve_cm * 10.0
            ) / (target_sleeve_cm * 10.0),
            "relative_error_after": 0.0,
        },
        "right_sleeve_chord": {
            **sleeve_before_after["r"],
            "relative_error_before": (
                sleeve_before_after["r"]["observed_before_mm"] - target_sleeve_cm * 10.0
            ) / (target_sleeve_cm * 10.0),
            "relative_error_after": 0.0,
        },
        "preserved_region": "torso side seams, chest width, body length, neckline, and hem anchors",
    }
    return report


def _write_svg(document: dict[str, Any], path: Path):
    pieces = document["pieces"]
    all_points = [
        point for piece in pieces for edge in piece["edges"]
        for point in (edge["start"], *edge.get("control_points", []), edge["end"])
    ]
    min_x = min(p[0] for p in all_points)
    max_x = max(p[0] for p in all_points)
    min_y = min(p[1] for p in all_points)
    max_y = max(p[1] for p in all_points)
    scale, gap = 9.0, 100.0
    panel_width = max(1.0, (max_x - min_x) * scale)
    panel_height = max(1.0, (max_y - min_y) * scale)
    width, height = panel_width * 2 + gap + 140, panel_height + 140
    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#20242a}.edge{fill:none;stroke:#245b91;stroke-width:2.2}.opening{stroke:#d17a25;stroke-dasharray:7 5}</style>',
    ]
    for index, piece in enumerate(pieces):
        x_offset = 70 + index * (panel_width + gap)
        chunks.append(
            f'<text x="{x_offset + panel_width/2:.1f}" y="32" text-anchor="middle" font-size="22" font-weight="bold">{piece["name"].replace("_", " ").title()}</text>'
        )
        for edge in piece["edges"]:
            chain = [edge["start"], *edge.get("control_points", []), edge["end"]]
            d = f"M {x_offset + (chain[0][0]-min_x)*scale:.2f},{50 + (chain[0][1]-min_y)*scale:.2f}"
            for point in chain[1:]:
                d += f" L {x_offset + (point[0]-min_x)*scale:.2f},{50 + (point[1]-min_y)*scale:.2f}"
            opening = edge["name"] in {"neckline", "hem"} or "cuff_opening" in edge["name"]
            chunks.append(f'<path class="edge {"opening" if opening else ""}" d="{d}"/>')
    chunks.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks), encoding="utf-8")


def main():
    args = parse_args()
    normalized_dir = args.normalized_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((normalized_dir / "normalized-landmark-summary.json").read_text())
    pipeline_report = json.loads((normalized_dir / "normalized-two-view-pipeline-report.json").read_text())
    profile = _measurement_profile(args.input.expanduser().resolve(), args.profile)
    pixels_per_mm = float(pipeline_report["canonical_frame"]["pixels_per_mm"])
    frame_path = normalized_dir / "mannequin-frame-normalization.json"
    if not frame_path.is_file():
        raise FileNotFoundError(f"Missing authoritative mannequin frame: {frame_path}")
    mannequin_frame = json.loads(frame_path.read_text(encoding="utf-8"))
    if mannequin_frame.get("coordinate_frame") != "mannequin_world":
        raise ValueError("Pattern construction requires the mannequin_world physical frame.")
    world_units_per_mm = float(mannequin_frame["units"]["world_units_per_mm"])
    if not math.isfinite(world_units_per_mm) or world_units_per_mm <= 0:
        raise ValueError("Invalid mannequin physical-to-world scale.")
    # The image coordinate origin is the measured high-point shoulder centre.
    # Shoulder slope is retained as a garment shape feature from the image;
    # it must not be added a second time from a profile estimate.
    shoulder_slope = 0.0
    measurement_normalization_reports = {}

    pattern = build_two_panel_cut_on_sleeve_tshirt_pattern(profile)
    validation = validate_two_panel_pattern(pattern)
    document = {
        "schema_version": 2,
        "construction": "experimental_cut_on_sleeve",
        "profile_name": pattern.profile_name,
        "unit": pattern.unit,
        "piece_count": len(pattern.pieces),
        "pieces": [
            {
                "name": piece.name,
                "cut_quantity": piece.cut_quantity,
                "edges": [_edge_json(edge) for edge in piece.boundary],
                "landmarks": {name: list(point) for name, point in piece.landmarks.items()},
                "cut_boundary": [list(point) for point in piece.cut_boundary],
            }
            for piece in pattern.pieces
        ],
        "seams": [
            {
                "name": seam.name,
                "edge_a": {"piece": seam.edge_a.piece_name, "name": seam.edge_a.edge_name},
                "edge_b": {"piece": seam.edge_b.piece_name, "name": _BACK_EDGE_MIRROR[seam.edge_a.edge_name]},
                "reverse_b": False,
            }
            for seam in pattern.seams
        ],
        "openings": [
            {"name": opening.name, "piece": opening.edge.piece_name, "edge": opening.edge.edge_name}
            for opening in pattern.openings
        ],
        "validation": validation,
        "blender_assembly_status": "not_yet_run",
        "measurement_profile": profile,
        "mannequin_frame": mannequin_frame,
        "coordinate_contract": {
            "pattern_unit": "cm",
            "world_units_per_cm": world_units_per_mm * 10.0,
            "physical_scale_source": "finished_garment_measurements_and_mannequin_height",
            "image_pixels_define_shape_only": True,
            "origin": "high_point_shoulder_center",
            "pattern_y_axis": "positive_down_from_high_point_shoulder_center",
        },
        "normalized_pipeline_report": str(
            (normalized_dir / "normalized-two-view-pipeline-report.json")
        ),
    }

    trace_report = {
        "schema_version": 2,
        "geometry_source": "normalized_segmentation_contours",
        "underarm_junction_policy": "use named armpit landmark as an internal sewing junction; trace only the remaining outer-contour anchors",
        "neckline_policy": "trace the inner neckline through its dedicated GarmentIQ inner-edge landmarks; never project it onto the outer silhouette",
    }
    template_edge_lengths = {
        (piece["name"], edge["name"]): _polyline_length(
            [edge["start"], *edge.get("control_points", []), edge["end"]]
        )
        for piece in document["pieces"]
        for edge in piece["edges"]
    }
    edge_lengths = {}
    for piece in document["pieces"]:
        view = "front" if piece["name"] == "front_panel" else "back"
        mask_path = normalized_dir / "final-detection-debug" / view / "mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing {view} segmentation mask: {mask_path}")
        assessments = _assessments(summary, view)
        collar_left = assessments["collar_l"]["point"]
        collar_right = assessments["collar_r"]["point"]
        # Match ImageGuidedGarmentReconstructor's HPS construction: midpoint
        # of the two GarmentIQ neck/shoulder junctions, not a new detection.
        high_point_raw = (
            (collar_left[0] + collar_right[0]) / 2.0,
            (collar_left[1] + collar_right[1]) / 2.0,
        )
        chest_left = assessments["armpit_l"]["point"]
        chest_right = assessments["armpit_r"]["point"]
        hem_center = assessments["hem_center"]["point"]
        observed_chest_px = abs(chest_right[0] - chest_left[0])
        observed_body_px = abs(hem_center[1] - high_point_raw[1])
        if observed_chest_px <= 1e-6 or observed_body_px <= 1e-6:
            raise ValueError(f"{view} has invalid chest/body calibration anchors.")
        finished = profile["finished_garment_measurements"]
        target_chest_px = float(finished["chest_flat_width"]) * 10.0 * pixels_per_mm
        body_measurement_name = "front_body_length" if view == "front" else "back_body_length"
        target_body_px = float(finished[body_measurement_name]) * 10.0 * pixels_per_mm
        scale_x = target_chest_px / observed_chest_px
        scale_y = target_body_px / observed_body_px
        for axis_name, scale_value in (("chest", scale_x), ("body", scale_y)):
            if abs(scale_value - 1.0) > 0.10:
                raise ValueError(
                    f"{view} final GarmentIQ {axis_name} refinement {scale_value:.4f} "
                    "exceeds the 10% detection-drift limit."
                )

        def global_measurement_refinement(point):
            return (
                high_point_raw[0] + (float(point[0]) - high_point_raw[0]) * scale_x,
                high_point_raw[1] + (float(point[1]) - high_point_raw[1]) * scale_y,
            )

        globally_normalized_landmarks = {
            name: global_measurement_refinement(item["point"])
            for name, item in assessments.items()
        }
        high_point = global_measurement_refinement(high_point_raw)
        origin = (high_point[0], high_point[1])
        normalized_landmark_points = globally_normalized_landmarks

        shoulder_left = normalized_landmark_points["shoulder_l"]
        shoulder_right = normalized_landmark_points["shoulder_r"]
        cuff_left = normalized_landmark_points["cuff_l"]
        cuff_left_inner = normalized_landmark_points["cuff_l_inner"]
        cuff_right = normalized_landmark_points["cuff_r"]
        cuff_right_inner = normalized_landmark_points["cuff_r_inner"]

        def sleeve_chord(shoulder, cuff_a, cuff_b):
            cuff_center = (
                (cuff_a[0] + cuff_b[0]) / 2.0,
                (cuff_a[1] + cuff_b[1]) / 2.0,
            )
            return math.hypot(cuff_center[0] - shoulder[0], cuff_center[1] - shoulder[1])

        target_shoulder_mm = float(finished["shoulder_width"]) * 10.0
        target_sleeve_mm = float(finished["sleeve_length"]) * 10.0
        observed_shoulder_mm = math.hypot(
            shoulder_right[0] - shoulder_left[0],
            shoulder_right[1] - shoulder_left[1],
        ) / pixels_per_mm
        observed_sleeve_left_mm = sleeve_chord(
            shoulder_left, cuff_left, cuff_left_inner
        ) / pixels_per_mm
        observed_sleeve_right_mm = sleeve_chord(
            shoulder_right, cuff_right, cuff_right_inner
        ) / pixels_per_mm
        measurement_normalization_reports[view] = {
            "status": "global_measurement_calibration_applied",
            "global_detection_refinement": {
                "observed_chest_width_px": observed_chest_px,
                "target_chest_width_px": target_chest_px,
                "chest_scale": scale_x,
                "normalized_chest_width_mm": target_chest_px / pixels_per_mm,
                "observed_body_length_px": observed_body_px,
                "target_body_length_px": target_body_px,
                "body_scale": scale_y,
                "normalized_body_length_mm": target_body_px / pixels_per_mm,
                "maximum_detection_refinement_ratio": 0.10,
            },
            "local_measurement_constraints": {
                "status": "pending_panel_specific_mapping",
                "reason": "Shoulder and sleeve constraints require seam-aware region mapping; no whole-garment deformation is applied.",
                "shoulder_width": {
                    "target_mm": target_shoulder_mm,
                    "observed_mm": observed_shoulder_mm,
                    "relative_error": abs(observed_shoulder_mm - target_shoulder_mm) / target_shoulder_mm,
                },
                "left_sleeve_chord": {
                    "target_mm": target_sleeve_mm,
                    "observed_mm": observed_sleeve_left_mm,
                    "relative_error": abs(observed_sleeve_left_mm - target_sleeve_mm) / target_sleeve_mm,
                },
                "right_sleeve_chord": {
                    "target_mm": target_sleeve_mm,
                    "observed_mm": observed_sleeve_right_mm,
                    "relative_error": abs(observed_sleeve_right_mm - target_sleeve_mm) / target_sleeve_mm,
                },
            },
        }
        mapped = {
            name: normalized_pixel_to_pattern_cm(
                normalized_landmark_points[name], shoulder_origin_px=origin,
                shoulder_slope_cm=shoulder_slope, pixels_per_mm=pixels_per_mm,
                horizontal_sign=-1.0 if view == "back" else 1.0)
            for name in assessments
        }
        piece["landmarks"] = {
            panel_name: list(mapped[detected_name])
            for panel_name, detected_name in _PANEL_LANDMARKS.items()
        }
        piece["detected_landmarks"] = {
            name: {
                "landmark_id": item.get("landmark_id"),
                "confidence": item.get("confidence"),
                "status": item.get("status"),
                "source": item.get("source"),
                "image_point": list(item["point"]),
                "measurement_normalized_image_point": list(normalized_landmark_points[name]),
                "pattern_point_cm": list(mapped[name]),
            }
            for name, item in assessments.items()
        }
        piece_trace = {}
        for edge in piece["edges"]:
            if edge["name"] not in _EDGE_PATHS:
                raise ValueError(f"No normalized sewing-boundary schema for edge {edge['name']!r}.")
            if view == "front":
                names = _EDGE_PATHS[edge["name"]]
            else:
                source_edge = _BACK_EDGE_MIRROR[edge["name"]]
                names = tuple(
                    _MIRROR_LANDMARK.get(name, name)
                    for name in _EDGE_PATHS[source_edge]
                )
            names = tuple(name for index, name in enumerate(names) if index == 0 or name != names[index - 1])
            image_points = [assessments[name]["point"] for name in names]
            if edge["name"] == "neckline":
                traced = [tuple(assessments[name]["point"]) for name in names]
                details = {
                    "landmark_sequence": list(names),
                    "method": "inner_neckline_landmark_polyline",
                    "projected_to_outer_silhouette": False,
                }
            elif edge["name"] in {
                "left_sleeve_underarm", "right_sleeve_underarm",
                "left_side_seam", "right_side_seam",
            }:
                # Armpits and upper side-seam junctions are internal sewing
                # anchors, not necessarily points on the outer silhouette.
                # Preserve those HRNet points exactly and trace only the
                # remaining anchors that genuinely lie on the garment outline.
                internal_names = {
                    name for name in names
                    if name.startswith("armpit_")
                    or (
                        edge["name"] in {"left_side_seam", "right_side_seam"}
                        and name.startswith("side_seam_")
                        and name.endswith("_upper")
                    )
                }
                prefix_count = 0
                while prefix_count < len(names) and names[prefix_count] in internal_names:
                    prefix_count += 1
                suffix_count = 0
                while (
                    suffix_count < len(names) - prefix_count
                    and names[len(names) - 1 - suffix_count] in internal_names
                ):
                    suffix_count += 1
                contour_end = len(names) - suffix_count
                contour_names = names[prefix_count:contour_end]
                contour_points = image_points[prefix_count:contour_end]
                if len(contour_points) < 2:
                    raise ValueError(
                        f"{view}.{edge['name']} has fewer than two outer-contour anchors: {names}."
                    )
                traced, details = trace_contour_path(
                    mask, contour_points, contour_names
                )
                traced = (
                    [tuple(point) for point in image_points[:prefix_count]]
                    + traced
                    + [tuple(point) for point in image_points[contour_end:]]
                )
                details.update({
                    "landmark_sequence": list(names),
                    "method": "internal_sewing_anchors_plus_outer_contour_trace",
                    "internal_anchors": [
                        *names[:prefix_count],
                        *names[contour_end:],
                    ],
                    "projected_to_outer_silhouette": False,
                })
            else:
                traced, details = trace_contour_path(mask, image_points, names)
            pattern_points = [
                normalized_pixel_to_pattern_cm(
                    global_measurement_refinement(point),
                    shoulder_origin_px=origin,
                    shoulder_slope_cm=shoulder_slope, pixels_per_mm=pixels_per_mm,
                    horizontal_sign=-1.0 if view == "back" else 1.0)
                for point in traced
            ]
            if len(pattern_points) < 2:
                raise ValueError(f"Contour trace for {view}.{edge['name']} has fewer than two points.")
            edge["start"] = list(pattern_points[0])
            edge["end"] = list(pattern_points[-1])
            edge["curve_type"] = "polyline"
            edge["control_points"] = [list(point) for point in pattern_points[1:-1]]
            length_cm = _polyline_length(pattern_points)
            edge_lengths[(piece["name"], edge["name"])] = length_cm
            template_length_cm = template_edge_lengths[(piece["name"], edge["name"])]
            details["trace_length_cm"] = length_cm
            details["template_edge_length_cm"] = template_length_cm
            details["template_length_ratio"] = (
                length_cm / template_length_cm if template_length_cm > 1e-9 else None
            )
            details["landmark_sequence"] = list(names)
            details["warnings"] = [
                f"Anchor {item['landmark']} projects {item['distance_px']:.1f}px from the mask contour."
                for item in details.get("anchor_projections", [])
                if item["distance_px"] > 25.0
            ]
            piece_trace[edge["name"]] = details
        piece["boundary_trace"] = piece_trace
        trace_report[piece["name"]] = {"edges": piece_trace}

    input_manifest = json.loads(args.input.expanduser().resolve().read_text(encoding="utf-8"))
    finished_entries = {
        item["name"]: item
        for item in input_manifest.get("measurements", {}).get("finished_garment", [])
    }
    for required_name in ("shoulder_width", "sleeve_length"):
        if not finished_entries.get(required_name, {}).get("apply_to_geometry", False):
            raise ValueError(
                f"Finished-garment measurement {required_name} must explicitly set apply_to_geometry=true."
            )
    frame_parts = {item["part"]: item for item in mannequin_frame["parts"]}
    target_shoulder_cm = (
        2.0 * float(frame_parts["front_bodice"]["dimensions_mm"]["shoulder_half_width"]) / 10.0
    )
    target_sleeve_cm = (
        float(frame_parts["left_sleeve"]["dimensions_mm"]["shoulder_to_cuff_chord"]) / 10.0
    )
    local_reports = {}
    for piece in document["pieces"]:
        view = "front" if piece["name"] == "front_panel" else "back"
        local_reports[view] = _apply_local_measurement_constraints(
            piece, target_shoulder_cm, target_sleeve_cm,
            edge_lengths, template_edge_lengths,
        )
        measurement_normalization_reports[view]["local_measurement_constraints"] = (
            local_reports[view]
        )

    document["measurement_geometry_normalization"] = {
        "method": "two_axis_chest_body_calibration",
        "coordinate_space": "pattern_centimetres",
        "views": measurement_normalization_reports,
        "preserved_constraints": ["flat_chest_width", "body_length"],
        "applied_constraints": ["flat_chest_width", "body_length", "shoulder_width", "sleeve_length"],
        "deferred_constraints": [],
        "local_geometry_reports": local_reports,
        "views": measurement_normalization_reports,
        "image_landmarks_define_shape": True,
    }

    sewing_checks = []
    for seam in document["seams"]:
        a_ref, b_ref = seam["edge_a"], seam["edge_b"]
        length_a = edge_lengths[(a_ref["piece"], a_ref["name"])]
        length_b = edge_lengths[(b_ref["piece"], b_ref["name"])]
        difference = abs(length_a - length_b) / max((length_a + length_b) / 2.0, 1e-9)
        template_a = template_edge_lengths[(a_ref["piece"], a_ref["name"])]
        template_b = template_edge_lengths[(b_ref["piece"], b_ref["name"])]
        ratio_a = length_a / max(template_a, 1e-9)
        ratio_b = length_b / max(template_b, 1e-9)
        sewing_checks.append({
            "seam": seam["name"],
            "panel_a_length_cm": round(length_a, 4),
            "panel_b_length_cm": round(length_b, 4),
            "profile_template_panel_a_length_cm": round(template_a, 4),
            "profile_template_panel_b_length_cm": round(template_b, 4),
            "profile_template_length_ratios": [round(ratio_a, 4), round(ratio_b, 4)],
            "profile_template_comparison": "informational_only_unmeasured_seam_allowances_and_shape_estimates",
            "relative_difference": round(difference, 6),
            "status": "pass" if difference <= args.seam_tolerance else "review",
        })

    document["landmark_sewing_edge_validation"] = {
        "status": "pass" if all(item["status"] == "pass" for item in sewing_checks) else "review",
        "tolerance": args.seam_tolerance,
        "checks": sewing_checks,
        "geometry_method": "measurement-normalized image contours with internal sewing anchors and landmark-anchored local shoulder/sleeve adjustments",
        "edge_length_adjustments": [
            {
                "piece": piece_name,
                "method": report["method"],
                "shoulder_width_mm": report["shoulder_width"]["observed_after_mm"],
                "left_sleeve_chord_mm": report["left_sleeve_chord"]["observed_after_mm"],
                "right_sleeve_chord_mm": report["right_sleeve_chord"]["observed_after_mm"],
            }
            for piece_name, report in (
                ("front_panel", local_reports["front"]),
                ("back_panel", local_reports["back"]),
            )
        ],
    }
    document["landmark_mapping"] = {
        "source": "GarmentIQ second-pass detections on measurement-normalized images",
        "coordinate_calibration": "canonical physical pixels-per-mm frame; local panel origin at the midpoint of the GarmentIQ collar/shoulder junctions (HPS); back horizontal axis flipped into front garment orientation; no second scale fitting",
        "minimum_confidence": 0.35,
        "views": {
            view: {
                "landmark_count": len(summary["landmark_quality"][view]["assessments"]),
                "source_coordinate_space": "normalized_image_pixels",
                "target_coordinate_space": "pattern_centimetres",
            }
            for view in ("front", "back")
        },
        "edge_geometry": "segmentation-mask contour arcs between ordered perimeter landmarks; armpit and upper side-seam points remain internal sewing anchors; shoulder and sleeve measurements are applied through local edge displacement",
        "seam_contour_adjustments": [],
        "seam_pairing_policy": "front image-left edges pair with back image-right edges and vice versa; back edge anchor sequences are mirrored from their physical front counterparts and retain the same traversal direction in the shared garment frame",
    }
    document["garmentiq_landmark_summary"] = str(
        normalized_dir / "normalized-landmark-summary.json")
    document["seam_length_validation_source"] = "traced segmentation contours with local measurement-constrained shoulder and sleeve geometry"
    document["seam_pairing_policy"] = "cross-view left/right correspondence with mirrored back anchor sequences; both panels use the same physical traversal direction"

    (output / "two-panel-pattern.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8")
    (output / "boundary-trace-report.json").write_text(
        json.dumps(trace_report, indent=2) + "\n", encoding="utf-8")
    (output / "measurement-profile.json").write_text(
        json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    _write_svg(document, output / "two-panel-pattern.svg")
    print(json.dumps({
        "status": document["landmark_sewing_edge_validation"]["status"],
        "panel_count": document["piece_count"],
        "seam_count": len(document["seams"]),
        "sewing_checks": sewing_checks,
        "boundary_trace_report": str(output / "boundary-trace-report.json"),
        "pattern_json": str(output / "two-panel-pattern.json"),
        "pattern_svg": str(output / "two-panel-pattern.svg"),
        "edge_length_adjustments": [],
    }, indent=2))


if __name__ == "__main__":
    main()
