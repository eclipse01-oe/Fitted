"""Run the real shirt through preprocessing and inspect profile-defined sewing edges.

Run from backend:
    python3 scripts/run_garment_boundary_inspection.py
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.garment.utils.garmentiq_landmark_detector import GarmentIQLandmarkDetector
from app.garment.utils.panel_sewing_boundaries import build_two_panel_geometry
from app.garment.utils.garment_region_segmentation import build_garment_region_map
from app.garment.utils.preprocess_garment_image import preprocess_garment_image


PALETTE = (
    (40, 80, 240),
    (30, 190, 60),
    (230, 120, 20),
    (180, 40, 190),
    (20, 190, 220),
    (220, 50, 100),
)


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _save_rgba(path: Path, rgba: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgba, dtype=np.uint8), mode="RGBA").save(path)


def _draw_landmark_diagnostics(path: Path, view, detection: dict[str, Any]) -> None:
    """Render mapped landmarks in the normalized/cropped image coordinate space."""
    rgba = np.asarray(view.image_rgba, dtype=np.uint8)
    rgb = np.full(rgba.shape[:2] + (3,), 246, dtype=np.uint8)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = np.clip(rgba[:, :, :3] * alpha + rgb * (1.0 - alpha), 0, 255).astype(np.uint8)
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    mappings = {
        str(item["fitted_name"]): item
        for item in detection.get("mappings", ())
        if item.get("fitted_name")
    }
    for name, point in view.landmarks.items():
        if name not in mappings and name not in {"cuff_l_inner", "cuff_r_inner"}:
            continue
        x, y = (int(round(float(value))) for value in point)
        if not (0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0]):
            continue
        mapping = mappings.get(name)
        if mapping is None:
            label = f"derived:{name}"
            color = (190, 80, 20)
        else:
            label = f"{mapping['keypoint_id']}:{name}"
            color = (40, 170, 20) if mapping.get("status") == "validated" else (20, 130, 235)
        cv2.circle(canvas, (x, y), 5, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 7, (15, 15, 15), 1, cv2.LINE_AA)
        origin = (min(canvas.shape[1] - 4, x + 7), max(13, y - 7))
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, (15, 15, 15), 1, cv2.LINE_AA)

    header = f"{path.stem.upper()} | NORMALIZED LANDMARKS + DERIVED CUFFS"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (248, 248, 248), -1)
    cv2.putText(canvas, header[:100], (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (25, 25, 25), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write landmark diagnostic: {path}")


def _detection_report(detection: dict[str, Any]) -> dict[str, Any]:
    coordinates = np.asarray(detection.get("raw_coordinates", ()), dtype=np.float64)
    confidences = np.asarray(detection.get("raw_confidences", ()), dtype=np.float64).reshape(-1)
    mappings = {
        int(item["keypoint_id"]): item
        for item in detection.get("mappings", ())
    }
    points = []
    for index, point in enumerate(coordinates, start=1):
        score_value = confidences[index - 1] if index - 1 < len(confidences) else np.nan
        score = float(score_value) if np.isfinite(score_value) else None
        mapping = mappings.get(index, {})
        points.append({
            "keypoint_id": index,
            "x": float(point[0]) if len(point) > 0 and np.isfinite(point[0]) else None,
            "y": float(point[1]) if len(point) > 1 and np.isfinite(point[1]) else None,
            "raw_score": score,
            "fitted_name": mapping.get("fitted_name"),
            "mapping_status": mapping.get("status", "unmapped"),
            "garmentiq_name": mapping.get("garmentiq_name"),
        })
    return {
        "raw_point_count": int(len(coordinates)),
        "semantic_landmarks": _json_value(detection.get("semantic_landmarks", {})),
        "semantic_scores": _json_value(detection.get("semantic_confidences", {})),
        "unmapped_keypoint_ids": list(detection.get("unmapped_keypoint_ids", ())),
        "points": points,
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _draw_panel_overlay(path: Path, view, panel, pairs) -> None:
    rgba = np.asarray(view.image_rgba, dtype=np.uint8)
    rgb = np.full(rgba.shape[:2] + (3,), 246, dtype=np.uint8)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = np.clip(rgba[:, :, :3] * alpha + rgb * (1.0 - alpha), 0, 255).astype(np.uint8)
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    silhouette = np.asarray(panel.silhouette, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [silhouette], True, (30, 30, 230), 2, cv2.LINE_AA)

    boundaries = {item.name: item for item in panel.boundaries}
    for index, boundary in enumerate(panel.boundaries):
        color = PALETTE[index % len(PALETTE)]
        points = np.rint(np.asarray(boundary.points)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [points], False, color, 4, cv2.LINE_AA)
        if len(points):
            start = tuple(int(v) for v in points[0, 0])
            end = tuple(int(v) for v in points[-1, 0])
            cv2.circle(canvas, start, 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, end, 5, (255, 255, 255), -1, cv2.LINE_AA)
            midpoint = points[len(points) // 2, 0]
            label = f"{boundary.name} ({boundary.length_px:.0f}px)"
            origin = (int(midpoint[0]) + 5, max(18, int(midpoint[1]) - 6))
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, color, 1, cv2.LINE_AA)

    # Mark the profile landmarks used by each seam, so a bad path can be
    # traced back to its semantic anchors instead of judged only by its color.
    for boundary in panel.boundaries:
        for name in boundary.landmark_names:
            point = view.landmarks.get(name)
            if point is None:
                continue
            x, y = (int(round(point[0])), int(round(point[1])))
            cv2.circle(canvas, (x, y), 3, (0, 0, 0), -1, cv2.LINE_AA)

    header = f"{panel.view.upper()} PANEL | silhouette + profile seam paths"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (248, 248, 248), -1)
    cv2.putText(canvas, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (25, 25, 25), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write boundary overlay: {path}")



def _draw_region_overlay(path: Path, view) -> None:
    """Show semantic fit zones over the normalized garment without altering it."""
    region_map = build_garment_region_map(view.image_rgba, view.landmarks)
    rgba = np.asarray(view.image_rgba, dtype=np.uint8)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    base = np.full(rgba.shape[:2] + (3,), 246, dtype=np.float32)
    base = rgba[:, :, :3].astype(np.float32) * alpha + base * (1.0 - alpha)
    colors = {
        1: (235, 145, 95),   # chest
        2: (80, 125, 220),   # left sleeve
        3: (100, 190, 105),  # right sleeve
        4: (205, 155, 205),  # shoulder bridge
        5: (225, 205, 135),  # lower torso
    }
    overlay = base.copy()
    for region, color in colors.items():
        mask = region_map.labels == region
        if np.any(mask):
            overlay[mask] = 0.48 * overlay[mask] + 0.52 * np.asarray(color, dtype=np.float32)
    canvas = cv2.cvtColor(np.clip(overlay, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    names = {
        1: "CHEST", 2: "LEFT SLEEVE", 3: "RIGHT SLEEVE",
        4: "SHOULDER BRIDGE", 5: "WAIST / LOWER TORSO",
    }
    for region, label in names.items():
        ys, xs = np.where(region_map.labels == region)
        if len(xs):
            point = (int(np.median(xs)), int(np.median(ys)))
            cv2.putText(canvas, label, point, cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(canvas, label, point, cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (250, 250, 250), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write region overlay: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path,
        default=Path("references/my-shirt-input.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("image/test/garment-boundary-inspection"),
    )
    parser.add_argument("--max-projection-px", type=float, default=None)
    parser.add_argument("--length-tolerance", type=float, default=0.03)
    parser.add_argument("--shape-tolerance", type=float, default=0.08)
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Garment input JSON not found: {input_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = GarmentIQLandmarkDetector()
    garment = preprocess_garment_image(
        input_path,
        landmark_detector=detector,
        input_root=input_path.parent,
        target_pixels_per_mm=1.0,
        cloth_category="upper",
    )

    # Save evidence immediately after preprocessing. Boundary tracing is allowed
    # to fail later without destroying the images needed to diagnose the failure.
    _save_rgba(output_dir / "normalized-front.png", garment.front.image_rgba)
    _save_rgba(output_dir / "normalized-back.png", garment.back.image_rgba)
    detections = getattr(detector, "detections_by_view", {})
    for view_name, view in (("front", garment.front), ("back", garment.back)):
        detection = detections.get(view_name, {})
        _draw_landmark_diagnostics(
            output_dir / f"{view_name}-landmark-diagnostics.png",
            view,
            detection,
        )
        _draw_region_overlay(
            output_dir / f"{view_name}-region-segmentation.png",
            view,
        )

    diagnostic_report = {
        "phase": "preprocessed_landmarks_captured",
        "garment_id": garment.garment_id,
        "profile_name": garment.profile_name,
        "synthetic_back": garment.synthetic_back,
        "target_pixels_per_mm": garment.target_pixels_per_mm,
        "normalization_warnings": list(garment.normalization_warnings),
        "normalization_residuals": _json_value(garment.normalization_residuals),
        "views": {
            "front": {
                "image_size": list(garment.front.image_rgba.shape[1::-1]),
                "landmark_count": len(garment.front.landmarks),
                "landmarks": _json_value(garment.front.landmarks),
                "derived_cuff_endpoints": {
                    name: _json_value(garment.front.landmarks.get(name))
                    for name in ("cuff_l_inner", "cuff_r_inner")
                },
                "detection": _detection_report(detections.get("front", {})),
            },
            "back": {
                "image_size": list(garment.back.image_rgba.shape[1::-1]),
                "landmark_count": len(garment.back.landmarks),
                "landmarks": _json_value(garment.back.landmarks),
                "derived_cuff_endpoints": {
                    name: _json_value(garment.back.landmarks.get(name))
                    for name in ("cuff_l_inner", "cuff_r_inner")
                },
                "detection": _detection_report(detections.get("back", {})),
            },
        },
        "status": "boundary_trace_not_run",
        "artifacts": [
            "normalized-front.png",
            "normalized-back.png",
            "front-landmark-diagnostics.png",
            "back-landmark-diagnostics.png",
            "front-region-segmentation.png",
            "back-region-segmentation.png",
        ],
    }
    report_path = output_dir / "sewing-boundary-report.json"
    _write_report(report_path, diagnostic_report)

    try:
        geometry = build_two_panel_geometry(
            garment,
            length_tolerance=args.length_tolerance,
            max_projection_px=args.max_projection_px,
            shape_tolerance=args.shape_tolerance,
        )
    except Exception as exc:
        diagnostic_report.update({
            "phase": "boundary_trace_failed",
            "status": "boundary_trace_failed",
            "boundary_error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        })
        _write_report(report_path, diagnostic_report)
        print(json.dumps({
            "status": "boundary_trace_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "diagnostics": str(output_dir),
            "report": str(report_path),
        }, indent=2))
        raise

    _draw_panel_overlay(
        output_dir / "front-sewing-boundaries.png",
        garment.front, geometry.front, geometry.sewing_pairs,
    )
    _draw_panel_overlay(
        output_dir / "back-sewing-boundaries.png",
        garment.back, geometry.back, geometry.sewing_pairs,
    )

    report = {
        **diagnostic_report,
        "phase": "boundary_trace_completed",
        "status": geometry.status,
        "panels": {
            "front": {
                "open_edges": list(geometry.front.open_edges),
                "silhouette_points": len(geometry.front.silhouette),
                "boundaries": [_json_value(item) for item in geometry.front.boundaries],
            },
            "back": {
                "open_edges": list(geometry.back.open_edges),
                "silhouette_points": len(geometry.back.silhouette),
                "boundaries": [_json_value(item) for item in geometry.back.boundaries],
            },
        },
        "sewing_pairs": [
            {
                "name": pair.name,
                "front_boundary": pair.front.name,
                "back_boundary": pair.back.name,
                "front_length_px": pair.front.length_px,
                "back_length_px": pair.back.length_px,
                "relative_length_difference": pair.relative_length_difference,
                "normalized_shape_difference": pair.normalized_shape_difference,
                "status": pair.status,
            }
            for pair in geometry.sewing_pairs
        ],
        "tolerances": {
            "relative_length": geometry.length_tolerance,
            "normalized_shape": geometry.shape_tolerance,
            "max_projection_px": args.max_projection_px,
        },
        "artifacts": diagnostic_report["artifacts"] + [
            "front-sewing-boundaries.png",
            "back-sewing-boundaries.png",
        ],
    }
    _write_report(report_path, report)
    print(json.dumps({
        "status": geometry.status,
        "synthetic_back": garment.synthetic_back,
        "front_boundaries": len(geometry.front.boundaries),
        "back_boundaries": len(geometry.back.boundaries),
        "sewing_pairs": [
            {
                "name": pair.name,
                "length_difference": round(pair.relative_length_difference, 4),
                "shape_difference": round(pair.normalized_shape_difference, 4),
                "status": pair.status,
            }
            for pair in geometry.sewing_pairs
        ],
        "report": str(report_path),
    }, indent=2))

    # A review result is valid inspection output; only invalid states fail.
    if geometry.status not in ("pass", "review"):
        raise RuntimeError(f"Unexpected boundary inspection status: {geometry.status}")


if __name__ == "__main__":
    main()
