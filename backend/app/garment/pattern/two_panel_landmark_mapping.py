"""Map GarmentIQ's named detections onto the isolated two-panel pattern.

Coordinates are calibrated independently per view from detected shoulder span
and shoulder-to-hem length. Panel edges are then rebuilt through named
GarmentIQ anchors; no sleeve/side seam location is inferred from height.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Mapping



from ..garment_config.garmentiq_landmark_profile import _SHORT_SLEEVE_TOP_MAPPINGS

_GARMENTIQ_IDS = {
    fitted_name: landmark_id
    for landmark_id, _garmentiq_name, fitted_name in _SHORT_SLEEVE_TOP_MAPPINGS
    if fitted_name is not None
}

_REQUIRED = {
    "collar_l", "collar_center_outer", "collar_r",
    "shoulder_l", "shoulder_r",
    "sleeve_l_outer_edge_mid", "cuff_l", "cuff_l_inner",
    "sleeve_l_inner_edge", "armpit_l",
    "side_seam_l_upper", "side_seam_l_mid",
    "hem_l_corner", "hem_center", "hem_r_corner",
    "side_seam_r_mid", "side_seam_r_upper", "armpit_r",
    "sleeve_r_inner_edge", "cuff_r_inner", "cuff_r",
    "sleeve_r_outer_edge_mid",
}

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
    "neckline": ("collar_l", "collar_center_outer", "collar_r"),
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


def _assessments(summary: Mapping[str, Any], view: str) -> dict[str, dict[str, Any]]:
    try:
        items = summary["landmark_quality"][view]["assessments"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Landmark summary is missing the {view} assessments.") from exc
    result = {}
    for item in items:
        name = item.get("name")
        point = item.get("point")
        confidence = item.get("confidence")
        if not isinstance(name, str) or not isinstance(point, list) or len(point) != 2:
            continue
        x, y = float(point[0]), float(point[1])
        if not (isfinite(x) and isfinite(y)):
            continue
        if confidence is not None and not isfinite(float(confidence)):
            continue
        result[name] = {**item, "point": (x, y)}
    return result


def _calibrate_view(
    assessments: Mapping[str, dict[str, Any]],
    *,
    shoulder_width_cm: float,
    body_length_cm: float,
    shoulder_slope_cm: float,
    minimum_confidence: float,
) -> dict[str, dict[str, Any]]:
    missing = sorted(_REQUIRED - set(assessments))
    if missing:
        raise ValueError("GarmentIQ is missing required named landmarks: " + ", ".join(missing))
    for name in _REQUIRED:
        confidence = assessments[name].get("confidence")
        if confidence is not None and float(confidence) < minimum_confidence:
            raise ValueError(
                f"Landmark '{name}' confidence {float(confidence):.3f} is below "
                f"the required {minimum_confidence:.3f}."
            )

    left = assessments["shoulder_l"]["point"]
    right = assessments["shoulder_r"]["point"]
    hem = assessments["hem_center"]["point"]
    shoulder_mid_x = (left[0] + right[0]) / 2
    shoulder_mid_y = (left[1] + right[1]) / 2
    shoulder_pixels = abs(right[0] - left[0])
    body_pixels = hem[1] - shoulder_mid_y
    if shoulder_pixels < 1 or body_pixels < 1:
        raise ValueError("Detected shoulder-to-hem calibration is degenerate.")
    x_scale = shoulder_width_cm / shoulder_pixels
    y_scale = max(body_length_cm - shoulder_slope_cm, 1e-6) / body_pixels

    mapped = {}
    for name, item in assessments.items():
        x, y = item["point"]
        mapped[name] = {
            **item,
            "point_cm": (
                (x - shoulder_mid_x) * x_scale,
                shoulder_slope_cm + (y - shoulder_mid_y) * y_scale,
            ),
        }
    return mapped


def apply_garmentiq_landmarks(
    document: dict[str, Any],
    summary: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    minimum_confidence: float = 0.35,
) -> dict[str, Any]:
    """Replace measurement-guessed panel anchors and edges with GarmentIQ geometry."""
    if document.get("piece_count") != 2 or len(document.get("pieces", [])) != 2:
        raise ValueError("Landmark mapping requires exactly two panels.")
    finished = profile["finished_garment_measurements"]
    shoulder_width = float(finished["shoulder_width"])
    shoulder_slope = float(finished["shoulder_slope"])
    calibrations = {}
    for view, body_length_key in (
        ("front", "front_body_length"),
        ("back", "back_body_length"),
    ):
        calibrations[view] = _calibrate_view(
            _assessments(summary, view),
            shoulder_width_cm=shoulder_width,
            body_length_cm=float(finished[body_length_key]),
            shoulder_slope_cm=shoulder_slope,
            minimum_confidence=minimum_confidence,
        )

    for piece in document["pieces"]:
        view = "front" if piece["name"] == "front_panel" else "back"
        detected = calibrations[view]
        points = {name: item["point_cm"] for name, item in detected.items()}
        piece["landmarks"] = {
            panel_name: list(points[detected_name])
            for panel_name, detected_name in _PANEL_LANDMARKS.items()
        }
        for edge in piece["edges"]:
            path = _EDGE_PATHS[edge["name"]]
            edge["start"] = list(points[path[0]])
            edge["end"] = list(points[path[-1]])
            edge["curve_type"] = "polyline" if len(path) > 2 else "line"
            edge["control_points"] = [list(points[name]) for name in path[1:-1]]

        piece["detected_landmarks"] = {
            name: {
                "landmark_id": item.get("landmark_id", _GARMENTIQ_IDS.get(name)),
                "description": item.get("description"),
                "confidence": item.get("confidence"),
                "status": item.get("status"),
                "image_point": list(item["point"]),
                "pattern_point_cm": list(item["point_cm"]),
            }
            for name, item in detected.items()
        }

    edge_lookup = {
        (piece["name"], edge["name"]): edge
        for piece in document["pieces"] for edge in piece["edges"]
    }

    def edge_length(edge):
        chain = [edge["start"], *edge.get("control_points", []), edge["end"]]
        return sum(
            ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            for a, b in zip(chain, chain[1:])
        )

    def expand_edge_to_length(edge: dict[str, Any], target_length: float) -> None:
        """Add a controlled outward contour between fixed semantic anchors.

        GarmentIQ landmarks remain fixed. Only interpolated contour samples are
        displaced, so the sewing edge can be length-matched without moving its
        named endpoints or intermediate detected landmarks.
        """
        anchors = [edge["start"], *edge.get("control_points", []), edge["end"]]
        current = edge_length(edge)
        if target_length <= current + 1e-7:
            return
        outward_sign = -1.0 if sum(point[0] for point in anchors) < 0 else 1.0

        def expanded(amplitude: float) -> list[list[float]]:
            result: list[list[float]] = []
            for start, end in zip(anchors, anchors[1:]):
                dx, dy = end[0] - start[0], end[1] - start[1]
                for t in (0.25, 0.5, 0.75):
                    result.append([
                        start[0] + dx * t + outward_sign * amplitude * __import__("math").sin(__import__("math").pi * t),
                        start[1] + dy * t,
                    ])
                result.append([end[0], end[1]])
            return result[:-1]

        low, high = 0.0, max(target_length, 1.0)
        for _ in range(72):
            amplitude = (low + high) / 2
            controls = expanded(amplitude)
            candidate = {
                "start": edge["start"],
                "control_points": controls,
                "end": edge["end"],
            }
            if edge_length(candidate) < target_length:
                low = amplitude
            else:
                high = amplitude
        edge["curve_type"] = "polyline"
        edge["control_points"] = expanded((low + high) / 2)

    # Sewing compatibility is a construction constraint. Preserve all detected
    # semantic anchors, then extend only the shorter interpolated contour to
    # the longer measured boundary. Never scale an entire panel or move a
    # GarmentIQ landmark to force a match.
    seam_adjustments = []
    for seam in document["seams"]:
        a_ref, b_ref = seam["edge_a"], seam["edge_b"]
        a = edge_lookup[(a_ref["piece"], a_ref["name"])]
        b = edge_lookup[(b_ref["piece"], b_ref["name"])]
        length_a, length_b = edge_length(a), edge_length(b)
        target = max(length_a, length_b)
        if length_a < target - 1e-6:
            expand_edge_to_length(a, target)
            seam_adjustments.append({"seam": seam["name"], "adjusted_panel": a_ref["piece"], "added_length_cm": round(target-length_a, 4)})
        elif length_b < target - 1e-6:
            expand_edge_to_length(b, target)
            seam_adjustments.append({"seam": seam["name"], "adjusted_panel": b_ref["piece"], "added_length_cm": round(target-length_b, 4)})

    sewing_checks = []
    for seam in document["seams"]:
        a_ref, b_ref = seam["edge_a"], seam["edge_b"]
        a = edge_lookup[(a_ref["piece"], a_ref["name"])]
        b = edge_lookup[(b_ref["piece"], b_ref["name"])]
        length_a, length_b = edge_length(a), edge_length(b)
        difference = abs(length_a - length_b) / max((length_a + length_b) / 2, 1e-9)
        sewing_checks.append({
            "seam": seam["name"],
            "front_or_panel_a_length_cm": round(length_a, 4),
            "back_or_panel_b_length_cm": round(length_b, 4),
            "relative_difference": round(difference, 6),
            "status": "pass" if difference <= 0.02 else "review",
        })

    document["landmark_sewing_edge_validation"] = {
        "status": "pass" if all(item["status"] == "pass" for item in sewing_checks) else "review",
        "tolerance": 0.02,
        "checks": sewing_checks,
    }
    document["landmark_mapping"] = {
        "source": "GarmentIQ HRNet named landmark detections",
        "coordinate_calibration": "per-view shoulder-width and shoulder-to-hem measurements",
        "minimum_confidence": minimum_confidence,
        "views": {
            view: {
                "landmark_count": len(points),
                "calibration_landmarks": ["shoulder_l", "shoulder_r", "hem_center"],
                "source_coordinate_space": "original_image_pixels",
                "target_coordinate_space": "pattern_centimetres",
            }
            for view, points in calibrations.items()
        },
        "edge_geometry": "ordered semantic landmark paths with interpolated sewing-contour length reconciliation",
        "seam_contour_adjustments": seam_adjustments,
    }
    return document
