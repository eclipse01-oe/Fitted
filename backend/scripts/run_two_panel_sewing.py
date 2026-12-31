"""Run normalized shirt preprocessing, two-panel sewing, and visual diagnostics."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.garment.utils.garmentiq_landmark_detector import GarmentIQLandmarkDetector
from app.garment.utils.panel_sewing import _neckline_landmark_path, sew_two_panels
from app.garment.utils.garment_3d_shape import shape_garment_3d
from app.garment.utils.panel_sewing_boundaries import build_two_panel_geometry
from app.garment.utils.preprocess_garment_image import PreprocessGarmentImage
from app.garment.utils.garment_region_segmentation import build_garment_region_map
from scripts.image_output import save_array_png


def _draw_panel(view, geometry, path: Path, title: str) -> None:
    rgba = np.asarray(view.image_rgba).copy()
    canvas = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    colors = ((30, 220, 255), (255, 120, 30), (80, 230, 80), (220, 80, 220))
    for index, boundary in enumerate(geometry.boundaries):
        points = np.rint(np.asarray(boundary.points)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [points], False, colors[index % len(colors)], 3, cv2.LINE_AA)
        if len(points):
            x, y = points[len(points) // 2, 0]
            cv2.putText(canvas, boundary.name, (int(x), int(y) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, colors[index % len(colors)], 1,
                        cv2.LINE_AA)
    view_name = getattr(view, "view", "front")
    neckline = _neckline_landmark_path(view, view_name=view_name)
    neckline_points = np.rint(neckline).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [neckline_points], False, (0, 165, 255), 4, cv2.LINE_AA)
    neckline_label = "INNER FRONT NECKLINE" if view_name == "front" else "OUTER BACK NECKLINE"
    midpoint = neckline_points[len(neckline_points) // 2, 0]
    cv2.putText(
        canvas, neckline_label, (int(midpoint[0]) - 75, int(midpoint[1]) - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 165, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def _draw_sewn_wireframe(mesh, path: Path) -> None:
    vertices = mesh.vertices
    projected = np.column_stack((
        vertices[:, 0] + vertices[:, 2] * 0.8,
        -vertices[:, 1] - vertices[:, 2] * 0.55,
    ))
    low = projected.min(axis=0)
    high = projected.max(axis=0)
    scale = min(1100.0 / max(high[0] - low[0], 1.0),
                1000.0 / max(high[1] - low[1], 1.0))
    points = np.rint((projected - low) * scale + 35).astype(np.int32)
    width = int((high[0] - low[0]) * scale + 70)
    height = int((high[1] - low[1]) * scale + 70)
    canvas = np.full((max(height, 200), max(width, 200), 3), 246, dtype=np.uint8)
    for face in mesh.faces:
        polygon = points[face].reshape(-1, 1, 2)
        cv2.polylines(canvas, [polygon], True, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(canvas, "TWO-PANEL SEWN MESH (IMAGE-SPACE PREVIEW)", (18, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"components: {mesh.connected_component_count} | seam bridge faces: {mesh.seam_face_count}",
                (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=BACKEND / "references/my-shirt-input.json")
    parser.add_argument("--output-dir", type=Path, default=BACKEND / "image/test/two-panel-sewing")
    parser.add_argument("--checkpoint", type=Path, default=BACKEND / "app/models/garmentiq/hrnet.pth")
    parser.add_argument("--target-pixels-per-mm", type=float, default=1.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / "sewing-status.json"
    stale_error = args.output_dir / "pipeline-error.txt"
    if stale_error.exists():
        stale_error.unlink()

    try:
        detector = GarmentIQLandmarkDetector(model_path=args.checkpoint, device="cpu")
        preprocessor = PreprocessGarmentImage(
            detector,
            target_pixels_per_mm=args.target_pixels_per_mm,
            cloth_category="upper",
        )
        garment = preprocessor.process(args.input)
        save_array_png(garment.front.image_rgba, args.output_dir / "front-normalized.png", color_order="RGBA")
        save_array_png(garment.back.image_rgba, args.output_dir / "back-normalized.png", color_order="RGBA")
        landmark_report = {}
        for view_name, view in (("front", garment.front), ("back", garment.back)):
            landmark_report[view_name] = {
                name: [round(float(point[0]), 2), round(float(point[1]), 2)]
                for name, point in view.landmarks.items()
            }
            overlay = cv2.cvtColor(view.image_rgba[:, :, :3].copy(), cv2.COLOR_RGB2BGR)
            for name, (x, y) in view.landmarks.items():
                px, py = int(round(x)), int(round(y))
                if 0 <= px < overlay.shape[1] and 0 <= py < overlay.shape[0]:
                    cv2.circle(overlay, (px, py), 5, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(overlay, name, (px + 6, py - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(overlay, name, (px + 6, py - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(args.output_dir / f"{view_name}-landmark-diagnostics.png"), overlay)
        (args.output_dir / "normalized-landmarks.json").write_text(
            json.dumps(landmark_report, indent=2) + "\n", encoding="utf-8"
        )

        # Region labels share the original panel domain; they do not split the
        # front/back panels or create independent sewing pieces.
        for view_name, view in (("front", garment.front), ("back", garment.back)):
            regions = build_garment_region_map(view.image_rgba, view.landmarks)
            palette = {
                1: (70, 150, 245),   # torso
                2: (80, 210, 100),   # left sleeve
                3: (220, 110, 70),   # right sleeve
                4: (190, 90, 210),   # upper chest / shoulder bridge
            }
            base = cv2.cvtColor(view.image_rgba[:, :, :3].copy(), cv2.COLOR_RGB2BGR)
            overlay = base.copy()
            for label, color in palette.items():
                overlay[regions.labels == label] = color
            visual = cv2.addWeighted(base, 0.58, overlay, 0.42, 0.0)
            cv2.putText(
                visual,
                f"{view_name.upper()} REGIONS | coverage {regions.coverage:.1%}",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 2, cv2.LINE_AA,
            )
            cv2.imwrite(str(args.output_dir / f"{view_name}-region-segmentation.png"), visual)
            cv2.imwrite(str(args.output_dir / f"{view_name}-region-labels.png"), regions.labels)

        geometry = build_two_panel_geometry(garment)
        _draw_panel(garment.front, geometry.front,
                    args.output_dir / "front-panel-sewing-boundaries.png", "FRONT PANEL")
        _draw_panel(garment.back, geometry.back,
                    args.output_dir / "back-panel-sewing-boundaries.png", "BACK PANEL")

        mesh = sew_two_panels(
            geometry,
            garment.front,
            garment.back,
            panel_separation_px=36.0,
            grid_step=10,
            seam_samples=64,
            require_compatible_seams=True,
        )
        input_data = json.loads(args.input.read_text(encoding="utf-8"))
        finished = input_data.get("measurements", {}).get("finished_garment", [])
        measurement = next(
            (item for item in finished if item.get("name") == "chest_circumference"),
            None,
        )
        if measurement is None:
            flat = next(
                (item for item in finished if item.get("name") == "flat_chest_width"),
                None,
            )
            if flat is None:
                raise ValueError("3D shaping requires finished chest circumference or flat chest width.")
            circumference_mm = float(flat["value"]) * 2.0 * (10.0 if flat.get("unit") == "cm" else 1.0)
        else:
            circumference_mm = float(measurement["value"]) * (10.0 if measurement.get("unit") == "cm" else 1.0)
        mesh = shape_garment_3d(
            mesh,
            garment.front.image_rgba[:, :, 3],
            garment.front.landmarks,
            chest_circumference_px=circumference_mm * args.target_pixels_per_mm,
            shoulder_width_px=next(
                (
                    float(item["value"])
                    * (10.0 if item.get("unit") == "cm" else 1.0)
                    * args.target_pixels_per_mm
                    for item in finished
                    if item.get("name") == "shoulder_width"
                    and item.get("apply_to_geometry", False)
                ),
                None,
            ),
            sleeve_length_px=next(
                (
                    float(item["value"])
                    * (10.0 if item.get("unit") == "cm" else 1.0)
                    * args.target_pixels_per_mm
                    for item in finished
                    if item.get("name") == "sleeve_length"
                    and item.get("apply_to_geometry", False)
                ),
                None,
            ),
        )
        mesh.write_obj(args.output_dir / "two-panel-sewn-garment.obj")
        mesh.write_report(args.output_dir / "two-panel-sewn-garment.json")
        _draw_sewn_wireframe(mesh, args.output_dir / "two-panel-sewn-wireframe.png")

        measurements_pass = all(
            item.within_tolerance
            for values in garment.normalization_residuals.values()
            for item in values
        )
        topology_pass = (
            mesh.seam_boundary_edges_present == mesh.seam_boundary_edges_total
            and mesh.boundary_loop_count == 4
            and mesh.boundary_branch_vertex_count == 0
            and mesh.nonmanifold_edge_count == 0
            and mesh.zero_area_face_count == 0
        )
        report = {
            "status": "passed" if (
                mesh.connected_component_count == 1
                and geometry.status == "pass"
                and topology_pass
                and measurements_pass
            ) else "failed",
            "mesh_status": mesh.status,
            "boundary_compatibility": geometry.status,
            "synthetic_back": garment.synthetic_back,
            "seams": [
                {
                    "name": pair.name,
                    "status": pair.status,
                    "front_length_px": pair.front.length_px,
                    "back_length_px": pair.back.length_px,
                    "relative_length_difference": pair.relative_length_difference,
                    "normalized_shape_difference": pair.normalized_shape_difference,
                }
                for pair in geometry.sewing_pairs
            ],
            "open_edges": list(mesh.open_edges),
            "connected_components": mesh.connected_component_count,
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "seam_bridge_faces": mesh.seam_face_count,
            "topology": {
                "seam_boundary_edges_present": mesh.seam_boundary_edges_present,
                "seam_boundary_edges_total": mesh.seam_boundary_edges_total,
                "seam_boundary_edge_missing": {name: list(indices) for name, indices in mesh.seam_boundary_edge_missing.items()},
                "boundary_edge_count": mesh.boundary_edge_count,
                "boundary_loop_count": mesh.boundary_loop_count,
                "boundary_branch_vertex_count": mesh.boundary_branch_vertex_count,
                "nonmanifold_edge_count": mesh.nonmanifold_edge_count,
                "zero_area_face_count": mesh.zero_area_face_count,
            },
            "normalization": {
                view: [
                    {
                        "constraint_id": item.constraint_id,
                        "target_pixels": item.target_pixels,
                        "actual_pixels": item.actual_pixels,
                        "error_mm": item.error_mm,
                        "within_tolerance": item.within_tolerance,
                    }
                    for item in values
                ]
                for view, values in garment.normalization_residuals.items()
            },
            "normalization_warnings": list(garment.normalization_warnings),
            "mannequin_fitted": False,
            "note": "This is a sewn image-space shell preview, not a mannequin-draped garment.",
        }
        status_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if mesh.connected_component_count != 1:
            return 2
        if geometry.status != "pass":
            return 3
        if not topology_pass:
            return 4
        if not measurements_pass:
            return 5
        return 0
    except Exception as exc:
        failure = {
            "status": "failed",
            "stage": "preprocessing_or_sewing",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        status_path.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "pipeline-error.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        print(json.dumps(failure, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
