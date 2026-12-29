"""Isolated measurement-normalized two-view garment pipeline.

Bootstrap GarmentIQ landmarks calibrate each view only. Both images are then
warped to a canonical 1 px/mm frame and GarmentIQ is run again on BOTH images.
Only second-pass normalized-image detections are exported for reconstruction.
"""
from __future__ import annotations
import argparse, json, math, shutil, sys
from pathlib import Path
from typing import Any
import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.garment.main import CreateGarment
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.pattern.coordinate_calibration import FrontBackCoordinateCalibrator, ViewScaleReference
from app.garment.pattern.garment_input import normalize_garment_manifest
from app.garment.pattern.image_guided_reconstruction import ImageGuidedGarmentReconstructor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pixels-per-mm", type=float, default=1.0)
    parser.add_argument("--padding-px", type=int, default=32)
    return parser.parse_args()


def references_from_manifest(normalized):
    return tuple(ViewScaleReference(
        view=item["view"], start_landmark=item["start_landmark"],
        end_landmark=item["end_landmark"], physical_length=float(item["physical_length_mm"]),
        unit="mm", label=item["label"], physical_axis=item["physical_axis"],
        physical_direction=int(item["physical_direction"]),
    ) for item in normalized.scale_references)


def warp_to_physical_frame(source, pixel_to_mm, destination, pixels_per_mm, padding_px):
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode source image: {source}")
    height, width = image.shape[:2]
    linear = np.asarray(pixel_to_mm, dtype=np.float64) * pixels_per_mm
    corners = np.asarray([[0., 0.], [width-1., 0.], [width-1., height-1.], [0., height-1.]])
    mapped = corners @ linear.T
    minimum, maximum = mapped.min(axis=0), mapped.max(axis=0)
    translation = -minimum + padding_px
    affine = np.column_stack((linear, translation))
    out_width = int(math.ceil(maximum[0]-minimum[0])) + 2*padding_px + 1
    out_height = int(math.ceil(maximum[1]-minimum[1])) + 2*padding_px + 1
    border = (255, 255, 255, 0) if image.ndim == 3 and image.shape[2] == 4 else (255, 255, 255)
    warped = cv2.warpAffine(image, affine, (out_width, out_height), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), warped):
        raise OSError(f"Could not write normalized image: {destination}")
    return affine, {
        "source_width_px": width, "source_height_px": height,
        "normalized_width_px": out_width, "normalized_height_px": out_height,
        "source_to_normalized_affine": affine.tolist(),
        "pixels_per_mm": pixels_per_mm, "padding_px": padding_px,
    }


def transform_point(point, affine):
    result = affine[:, :2] @ np.asarray(point, dtype=np.float64) + affine[:, 2]
    return float(result[0]), float(result[1])


def write_final_landmark_summary(garment, normalized, output):
    required = {
        "collar_l", "collar_center_outer", "collar_r", "shoulder_l", "shoulder_r",
        "sleeve_l_outer_edge_mid", "cuff_l", "cuff_l_inner", "sleeve_l_inner_edge",
        "armpit_l", "side_seam_l_upper", "side_seam_l_mid", "hem_l_corner",
        "hem_center", "hem_r_corner", "side_seam_r_mid", "side_seam_r_upper",
        "armpit_r", "sleeve_r_inner_edge", "cuff_r_inner", "cuff_r",
        "sleeve_r_outer_edge_mid",
    }
    quality = {}
    for view in ("front", "back"):
        panel = garment.panels[view]
        assessments = []
        for name, item in panel.mapped_landmarks.items():
            confidence = item.get("confidence")
            assessments.append({
                "name": name, "landmark_id": item.get("landmark_id"),
                "point": [float(item["x"]), float(item["y"])],
                "confidence": None if confidence is None else float(confidence),
                "status": "ok" if confidence is None or float(confidence) >= 0.35 else "review",
                "source": "garmentiq_second_pass_on_normalized_image",
            })
        missing = sorted(required - {item["name"] for item in assessments})
        if missing:
            raise RuntimeError(f"Normalized {view} detection missing required landmarks: {', '.join(missing)}")
        quality[view] = {
            "view": view, "coordinate_space": "normalized_image_pixels_at_configured_pixels_per_mm",
            "landmark_count": len(assessments), "assessments": assessments,
            "missing_required_landmarks": [],
        }
    report = {
        "schema_version": 2, "experiment": "normalized_two_view_landmark_pipeline",
        "garment_id": normalized.garment_id, "profile_name": normalized.profile_name,
        "landmark_source": "GarmentIQ second-pass detections on normalized front and back images",
        "bootstrap_landmarks_used_for_reconstruction": False,
        "source_provenance": {
            view: {"source_type": normalized.images[view]["source_type"],
                   "provenance": normalized.images[view]["provenance"]}
            for view in ("front", "back")
        },
        "landmark_quality": quality,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    args = parse_args()
    if args.pixels_per_mm <= 0 or args.padding_px < 0:
        raise ValueError("pixels-per-mm must be positive and padding non-negative.")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    normalized_input = normalize_garment_manifest(args.input.expanduser().resolve())
    source_paths = {view: Path(normalized_input.images[view]["path"]).resolve()
                    for view in ("front", "back")}
    for view, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Resolved {view} source image missing: {path}")

    service = GarmentLandmarkService(args.model.expanduser().resolve(), device=args.device)

    # Pass 1: provisional landmarks. The synthetic template is used only to
    # estimate the transform for the synthetic back image.
    bootstrap_garment = CreateGarment(landmark_service=service, max_width=None).create(
        front_image=source_paths["front"], back_image=source_paths["back"],
        profile_name=normalized_input.profile_name,
        synthetic_back_landmarks=normalized_input.images["back"].get("semantic_landmarks"),
    )
    bootstrap = ImageGuidedGarmentReconstructor().reconstruct(bootstrap_garment)
    calibration = FrontBackCoordinateCalibrator().calibrate(
        bootstrap, references_from_manifest(normalized_input))

    affine_by_view, normalization, normalized_paths = {}, {}, {}
    for view in ("front", "back"):
        estimate = calibration.views[view]
        if estimate.pixel_to_mm_matrix is None:
            raise RuntimeError(f"Cannot normalize {view}: " + "; ".join(estimate.issues))
        destination = output / "normalized-images" / f"{view}-1px-per-mm.png"
        affine, details = warp_to_physical_frame(
            source_paths[view], estimate.pixel_to_mm_matrix, destination,
            args.pixels_per_mm, args.padding_px)
        affine_by_view[view], normalized_paths[view] = affine, destination
        normalization[view] = {
            "calibration_status": estimate.status, "reference_count": estimate.reference_count,
            "horizontal_reference_count": estimate.horizontal_reference_count,
            "vertical_reference_count": estimate.vertical_reference_count,
            "issues": list(estimate.issues), **details,
            "normalized_image": str(destination.relative_to(output)),
        }

    # Pass 2: HRNet detects BOTH normalized views. The synthetic back retains
    # its alpha mask; no bootstrap semantic landmarks are supplied to this pass.
    final_debug = output / "final-detection-debug"
    final_garment = CreateGarment(
        landmark_service=service, output_dir=final_debug, max_width=None).create(
            front_image=normalized_paths["front"], back_image=normalized_paths["back"],
            profile_name=normalized_input.profile_name, presegmented_back=True)
    final_reconstruction = ImageGuidedGarmentReconstructor().reconstruct(final_garment)
    summary = write_final_landmark_summary(
        final_garment, normalized_input, output / "normalized-landmark-summary.json")

    debug_files = {}
    for view in ("front", "back"):
        view_dirs = [path for path in final_debug.rglob(view) if path.is_dir()]
        debug_files[view] = {}
        if view_dirs:
            stable = output / "final-detection-debug" / view
            stable.mkdir(parents=True, exist_ok=True)
            for filename in ("mask.png", "cutout.png", "landmarks.png", "boundaries.png"):
                candidates = list(view_dirs[0].rglob(filename))
                if candidates:
                    target = stable / filename
                    shutil.copy2(candidates[0], target)
                    debug_files[view][filename] = str(target.relative_to(output))

    comparisons = {}
    for view in ("front", "back"):
        before, after = bootstrap.views[view].geometry_landmarks, final_reconstruction.views[view].geometry_landmarks
        rows = []
        for name in sorted(set(before) & set(after)):
            expected = transform_point(before[name], affine_by_view[view])
            detected = after[name]
            rows.append({"landmark": name, "bootstrap_mapped_to_normalized_px": list(expected),
                         "normalized_pass_detection_px": list(detected),
                         "difference_px": math.hypot(detected[0]-expected[0], detected[1]-expected[1])})
        differences = [row["difference_px"] for row in rows]
        comparisons[view] = {
            "comparison_status": "second_pass_garmentiq_detection",
            "common_landmark_count": len(rows),
            "median_detection_shift_px": float(np.median(differences)) if differences else None,
            "p95_detection_shift_px": float(np.percentile(differences, 95)) if differences else None,
            "landmarks": rows,
        }

    report = {
        "schema_version": 1, "pipeline": "normalized_two_view_garment_reconstruction_v2",
        "garment_id": normalized_input.garment_id, "profile_name": normalized_input.profile_name,
        "canonical_frame": {"units": "mm", "pixels_per_mm": args.pixels_per_mm,
                            "padding_px": args.padding_px,
                            "calibration_method": "independent front/back two-axis affine calibration"},
        "bootstrap": {"purpose": "calibration_only",
                      "landmarks_used_for_pattern_or_sewing": False,
                      "calibration_by_view": normalization},
        "normalized_images": {view: str(path.relative_to(output)) for view, path in normalized_paths.items()},
        "final_detection": {
            "model": str(args.model),
            "views": {view: {"landmark_count": summary["landmark_quality"][view]["landmark_count"],
                             "detected_by_garmentiq": True,
                             "provenance": normalized_input.images[view]["source_type"],
                             "debug_files": debug_files[view]}
                      for view in ("front", "back")},
            "comparison_with_transformed_bootstrap": comparisons,
            "authoritative_landmark_file": "normalized-landmark-summary.json",
        },
        "next_stage": "landmark_defined_panel_boundaries_and_sewing",
    }
    (output / "normalized-two-view-pipeline-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
