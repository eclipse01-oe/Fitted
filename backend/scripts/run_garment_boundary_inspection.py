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
    geometry = build_two_panel_geometry(
        garment,
        length_tolerance=args.length_tolerance,
        max_projection_px=args.max_projection_px,
        shape_tolerance=args.shape_tolerance,
    )

    _save_rgba(output_dir / "normalized-front.png", garment.front.image_rgba)
    _save_rgba(output_dir / "normalized-back.png", garment.back.image_rgba)
    _draw_panel_overlay(
        output_dir / "front-sewing-boundaries.png",
        garment.front, geometry.front, geometry.sewing_pairs,
    )
    _draw_panel_overlay(
        output_dir / "back-sewing-boundaries.png",
        garment.back, geometry.back, geometry.sewing_pairs,
    )

    report = {
        "garment_id": garment.garment_id,
        "profile_name": garment.profile_name,
        "synthetic_back": garment.synthetic_back,
        "target_pixels_per_mm": garment.target_pixels_per_mm,
        "normalization_warnings": list(garment.normalization_warnings),
        "normalization_residuals": _json_value(garment.normalization_residuals),
        "landmark_detection": {
            "front_raw_point_count": int(len(detector.last_raw_coordinates)),
            "front_unmapped_keypoint_ids": list(detector.last_unmapped_keypoint_ids),
            "front_mapping_status": detector.last_mapping_status,
            "front_confidences": detector.last_confidences,
        },
        "panels": {
            "front": {
                "image_size": list(garment.front.image_rgba.shape[1::-1]),
                "landmark_count": len(garment.front.landmarks),
                "open_edges": list(geometry.front.open_edges),
                "silhouette_points": len(geometry.front.silhouette),
                "boundaries": [_json_value(item) for item in geometry.front.boundaries],
            },
            "back": {
                "image_size": list(garment.back.image_rgba.shape[1::-1]),
                "landmark_count": len(garment.back.landmarks),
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
        },
        "status": geometry.status,
        "artifacts": [
            "normalized-front.png",
            "normalized-back.png",
            "front-sewing-boundaries.png",
            "back-sewing-boundaries.png",
        ],
    }
    report_path = output_dir / "sewing-boundary-report.json"
    report_path.write_text(
        json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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

    # "review" is a valid inspection result. Fail only when tracing itself
    # raises; the workflow must still upload overlays for a human review.
    if geometry.status not in ("pass", "review"):
        raise RuntimeError(f"Unexpected boundary inspection status: {geometry.status}")


if __name__ == "__main__":
    main()
