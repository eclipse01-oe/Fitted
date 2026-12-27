"""Experiment: calibrate image geometry before the final HRNet pass.

A bootstrap HRNet pass supplies provisional semantic anchors. FITTED uses the
existing physical measurements to map each source image into a canonical
one-pixel-per-millimetre frame, then runs HRNet again on the normalized image.
The report compares second-pass detections with the bootstrap landmarks mapped
through the same physical transform. This is an experiment, not an accuracy
claim: the bootstrap detections remain a source of uncertainty.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from app.garment.pattern.coordinate_calibration import (
    FrontBackCoordinateCalibrator,
    ViewScaleReference,
)
from app.garment.pattern.garment_input import normalize_garment_manifest
from app.garment.pattern.image_guided_reconstruction import (
    ImageGuidedGarmentReconstructor,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare raw-image HRNet detections with measurement-normalized detections."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-width", type=int, default=1600)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def manifest_references(normalized) -> tuple[ViewScaleReference, ...]:
    return tuple(
        ViewScaleReference(
            view=item["view"],
            start_landmark=item["start_landmark"],
            end_landmark=item["end_landmark"],
            physical_length=float(item["physical_length_mm"]),
            unit="mm",
            label=item["label"],
            physical_axis=item["physical_axis"],
            physical_direction=int(item["physical_direction"]),
        )
        for item in normalized.scale_references
    )


def warp_to_physical_frame(
    image_path: Path,
    matrix: tuple[tuple[float, float], tuple[float, float]],
    output_path: Path,
    *,
    pixels_per_mm: float = 1.0,
    padding_px: int = 32,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Warp an image by its pixel-to-mm linear map and return its translation."""
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read source image: {image_path}")
    height, width = image.shape[:2]
    linear = np.asarray(matrix, dtype=np.float64) * pixels_per_mm
    corners = np.asarray(
        [[0.0, 0.0], [width - 1.0, 0.0],
         [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float64,
    )
    mapped = corners @ linear.T
    minimum = mapped.min(axis=0)
    maximum = mapped.max(axis=0)
    translation = -minimum + padding_px
    affine = np.column_stack((linear, translation))
    out_width = int(math.ceil(maximum[0] - minimum[0])) + 2 * padding_px + 1
    out_height = int(math.ceil(maximum[1] - minimum[1])) + 2 * padding_px + 1
    border = (0, 0, 0, 0) if image.ndim == 3 and image.shape[2] == 4 else (255, 255, 255)
    warped = cv2.warpAffine(
        image,
        affine,
        (out_width, out_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), warped):
        raise OSError(f"Could not write normalized image: {output_path}")
    return affine, (float(translation[0]), float(translation[1]))


def transform_point(point: tuple[float, float], affine: np.ndarray) -> tuple[float, float]:
    result = affine[:, :2] @ np.asarray(point, dtype=np.float64) + affine[:, 2]
    return float(result[0]), float(result[1])


def build_garment(
    service: GarmentLandmarkService,
    *,
    front: Path,
    back: Path,
    profile_name: str,
    synthetic_back_landmarks: dict[str, tuple[float, float]] | None,
    max_width: int | None,
):
    garment = CreateGarment(
        landmark_service=service,
        max_width=max_width,
    ).create(
        front_image=front,
        back_image=back,
        profile_name=profile_name,
        synthetic_back_landmarks=synthetic_back_landmarks,
    )
    reconstruction = ImageGuidedGarmentReconstructor().reconstruct(garment)
    return garment, reconstruction


def main() -> None:
    args = parse_args()
    if args.max_width <= 0:
        raise ValueError("--max-width must be positive.")
    normalized = normalize_garment_manifest(args.input.expanduser().resolve())
    front_path = Path(normalized.images["front"]["path"])
    back_path = Path(normalized.images["back"]["path"])
    if not front_path.is_file() or not back_path.is_file():
        raise FileNotFoundError("Both resolved front and back source images must exist.")

    service = GarmentLandmarkService(
        model_path=args.model.expanduser().resolve(),
        device=args.device,
    )
    # Bootstrap pass: provisional HRNet landmarks are used only to estimate
    # the initial image-to-physical transform.
    _, bootstrap = build_garment(
        service,
        front=front_path,
        back=back_path,
        profile_name=normalized.profile_name,
        synthetic_back_landmarks=normalized.images["back"].get("semantic_landmarks"),
        max_width=None,
    )
    references = manifest_references(normalized)
    calibration = FrontBackCoordinateCalibrator().calibrate(bootstrap, references)
    for view in ("front", "back"):
        estimate = calibration.views[view]
        if estimate.pixel_to_mm_matrix is None:
            raise RuntimeError(
                f"Cannot pre-normalize {view} image: "
                + "; ".join(estimate.issues)
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    normalized_paths: dict[str, Path] = {}
    affine_by_view: dict[str, np.ndarray] = {}
    transformed_back_landmarks: dict[str, tuple[float, float]] | None = None
    affine_documents: dict[str, list[list[float]]] = {}
    image_dimensions: dict[str, dict[str, int]] = {}

    for view, source_path in (("front", front_path), ("back", back_path)):
        destination = args.output_dir / f"{view}-measurement-normalized.png"
        affine, _ = warp_to_physical_frame(
            source_path,
            calibration.views[view].pixel_to_mm_matrix,
            destination,
        )
        normalized_paths[view] = destination
        affine_by_view[view] = affine
        affine_documents[view] = affine.tolist()
        image = cv2.imread(str(destination), cv2.IMREAD_UNCHANGED)
        image_dimensions[view] = {"width": int(image.shape[1]), "height": int(image.shape[0])}

    raw_back_landmarks = normalized.images["back"].get("semantic_landmarks")
    if raw_back_landmarks:
        transformed_back_landmarks = {
            name: transform_point(point, affine_by_view["back"])
            for name, point in raw_back_landmarks.items()
        }

    # Final detection pass: HRNet sees the measurement-normalized front image.
    # The synthetic back uses the same affine map for both its pixels and anchors.
    _, final_reconstruction = build_garment(
        service,
        front=normalized_paths["front"],
        back=normalized_paths["back"],
        profile_name=normalized.profile_name,
        synthetic_back_landmarks=transformed_back_landmarks,
        max_width=args.max_width,
    )

    comparisons: dict[str, Any] = {}
    for view in ("front", "back"):
        # The current synthetic back supplies explicit semantic landmarks.
        # They are transformed with the image, not independently detected by
        # HRNet, so a zero-shift comparison would be tautological and misleading.
        if view == "back" and raw_back_landmarks:
            comparisons[view] = {
                "comparison_status": "not_evaluated_synthetic_landmarks_transformed",
                "common_landmark_count": 0,
                "median_detection_shift_px": None,
                "p95_detection_shift_px": None,
                "landmarks": [],
                "note": (
                    "Back landmarks were supplied by the synthetic-view generator "
                    "and transformed with the image; they were not independently "
                    "detected by HRNet in this experiment."
                ),
            }
            continue
        before = bootstrap.views[view].geometry_landmarks
        after = final_reconstruction.views[view].geometry_landmarks
        affine = affine_by_view[view]
        rows = []
        for name in sorted(set(before) & set(after)):
            expected = transform_point(before[name], affine)
            detected = after[name]
            rows.append({
                "landmark": name,
                "bootstrap_mapped_to_normalized_px": list(expected),
                "normalized_pass_detection_px": list(detected),
                "difference_px": math.hypot(
                    detected[0] - expected[0], detected[1] - expected[1]
                ),
            })
        differences = [row["difference_px"] for row in rows]
        ordered = sorted(differences)
        comparisons[view] = {
            "common_landmark_count": len(rows),
            "median_detection_shift_px": (
                float(np.median(differences)) if differences else None
            ),
            "p95_detection_shift_px": (
                float(np.percentile(differences, 95)) if differences else None
            ),
            "landmarks": rows,
        }

    document = {
        "schema_version": 1,
        "experiment": "measurement_normalization_before_final_hrnet_detection",
        "garment_id": normalized.garment_id,
        "profile_name": normalized.profile_name,
        "canonical_frame": {
            "units": "mm",
            "pixels_per_mm": 1.0,
            "padding_px": 32,
            "note": (
                "Image warp uses the bootstrap landmark calibration. The first pass "
                "is provisional; the second pass is the detector evaluation. This "
                "experiment does not establish landmark accuracy or sewing readiness."
            ),
        },
        "bootstrap_calibration": {
            "status_by_view": {
                view: calibration.views[view].status
                for view in ("front", "back")
            },
            "matrix_pixel_to_mm_by_view": {
                view: [list(row) for row in calibration.views[view].pixel_to_mm_matrix]
                for view in ("front", "back")
            },
            "reference_count_by_view": {
                view: calibration.views[view].reference_count
                for view in ("front", "back")
            },
        },
        "normalized_images": {
            view: {
                "path": normalized_paths[view].name,
                **image_dimensions[view],
                "source_path": str((front_path if view == "front" else back_path).name),
                "source_to_normalized_affine": affine_documents[view],
            }
            for view in ("front", "back")
        },
        "detection_comparison": comparisons,
        "interpretation": (
            "Detection shifts quantify how HRNet responds to measurement-normalized "
            "inputs; they are not errors against ground truth. Inspect normalized "
            "images and landmark overlays before accepting this preprocessing."
        ),
    }
    report_path = args.output_dir / "measurement-normalization-experiment.json"
    report_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "normalized_images": {view: str(path) for view, path in normalized_paths.items()},
        "median_detection_shift_px": {
            view: comparisons[view]["median_detection_shift_px"]
            for view in ("front", "back")
        },
    }, indent=2))


if __name__ == "__main__":
    main()
