"""Build a 2D garment pattern from a validated image-guided manifest.

The old build_image_guided_pattern.py command remains available for
diagnostic/product-image experiments. This command is the garment reconstruction entry point.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from app.garment.pattern.coordinate_calibration import ViewScaleReference
from app.garment.pattern.image_guided_pattern_bridge import ImageGuidedPatternBridge
from app.garment.pattern.image_guided_reconstruction import ImageGuidedGarmentReconstructor
from app.garment.pattern.landmark_quality import LandmarkQualityAssessor
from app.garment.pattern.reconstruction_types import ObservedFeaturePath
from app.garment.pattern.garment_input import (
    GarmentInputValidationError,
    normalize_garment_manifest,
)


DEFAULT_MODEL = root_path / "models" / "garmentiq" / "hrnet.pth"


def _save(document: dict[str, Any], output_path: Path) -> Path:
    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate flat-lay images and measurements, then build a 2D garment pattern."
    )
    parser.add_argument("--input", required=True, type=Path, help="garment input manifest JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output pattern JSON.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-width", type=int, default=1600)
    parser.add_argument("--debug-output-dir", type=Path)
    args = parser.parse_args()

    try:
        normalized = normalize_garment_manifest(args.input)
    except GarmentInputValidationError as exc:
        parser.exit(2, f"{exc}\n")
    if args.max_width <= 0:
        raise ValueError("--max-width must be positive.")
    input_validation = normalized.to_document()["validation"]
    if not input_validation["can_reconstruct"]:
        raise ValueError(
            "Cannot build a complete 2D pattern until the missing internal "
            "armhole/sleeve-cap traces are supplied under images.<view>.feature_paths: "
            + "; ".join(input_validation["missing_feature_seams"])
        )
    if not args.model.expanduser().is_file():
        raise FileNotFoundError(f"GarmentIQ model not found: {args.model}")

    references = tuple(
        ViewScaleReference(
            view=item["view"],
            start_landmark=(
                "high_point_shoulder_center"
                if item.get("measurement_name") == "body_length"
                else item["start_landmark"]
            ),
            end_landmark=item["end_landmark"],
            physical_length=item["physical_length_mm"],
            unit="mm",
            label=item["label"],
            physical_axis=item["physical_axis"],
            physical_direction=item["physical_direction"],
        )
        for item in normalized.scale_references
    )

    landmark_service = GarmentLandmarkService(
        model_path=args.model.expanduser().resolve(),
        device=args.device,
    )
    creator = CreateGarment(
        landmark_service=landmark_service,
        output_dir=args.debug_output_dir,
        max_width=args.max_width,
    )
    garment = creator.create(
        front_image=normalized.images["front"]["path"],
        back_image=normalized.images["back"]["path"],
        profile_name=normalized.profile_name,
        synthetic_back_landmarks=normalized.images["back"].get("semantic_landmarks"),
    )
    feature_paths_by_view = {
        view: tuple(
            ObservedFeaturePath(
                name=feature["name"],
                points=tuple(
                    (float(point[0]), float(point[1]))
                    for point in feature["points"]
                ),
                source=feature["source"],
                confidence=feature.get("confidence"),
            )
            for feature in normalized.images[view].get("feature_paths", [])
        )
        for view in ("front", "back")
    }
    reconstruction = ImageGuidedGarmentReconstructor().reconstruct(
        garment,
        feature_paths_by_view=feature_paths_by_view,
    )

    landmark_quality_assessor = LandmarkQualityAssessor()
    landmark_quality_documents: dict[str, dict[str, Any]] = {}
    for view, geometry in reconstruction.views.items():
        boundary_names = tuple(dict.fromkeys(
            name
            for segment in geometry.outer_boundary_segments
            for name in (segment.start_landmark, segment.end_landmark)
        ))
        junction_names = tuple(geometry.construction_junctions)
        internal_names = tuple(
            name
            for name in geometry.landmarks
            if name not in boundary_names and name not in junction_names
        )
        quality = landmark_quality_assessor.assess(
            geometry,
            outer_boundary_landmarks=boundary_names,
            construction_junction_landmarks=junction_names,
            internal_landmarks=internal_names,
        )
        landmark_quality_documents[view] = {
            "view": quality.view,
            "boundary_tolerance_px": quality.boundary_tolerance_px,
            "review_count": quality.review_count,
            "issue_counts": quality.issue_counts,
            "missing_outer_boundary_landmarks": list(
                geometry.outer_boundary_missing_landmarks
            ),
            "assessments": [
                {
                    "name": item.name,
                    "point": list(item.point),
                    "confidence": item.confidence,
                    "is_outer_boundary": item.is_outer_boundary,
                    "is_construction_junction": item.is_construction_junction,
                    "is_internal_landmark": item.is_internal_landmark,
                    "nearest_boundary_point": (
                        list(item.nearest_boundary_point)
                        if item.nearest_boundary_point is not None else None
                    ),
                    "boundary_distance_px": item.boundary_distance_px,
                    "signed_contour_distance_px": item.signed_contour_distance_px,
                    "status": item.status,
                    "issues": list(item.issues),
                }
                for item in quality.assessments
            ],
        }

    landmark_quality_requires_review = any(
        item["review_count"] > 0 or item["missing_outer_boundary_landmarks"]
        for item in landmark_quality_documents.values()
    )

    construction = garment.profile.construction
    if construction is None:
        raise ValueError(f"Profile {garment.profile.name!r} has no physical pattern construction.")

    finished_measurements = normalized.measurements["finished_garment"]
    document = ImageGuidedPatternBridge().build_document(
        reconstruction,
        construction,
        references,
        measurements_mm=finished_measurements,
        source_types_by_view={
            view: normalized.images[view]["source_type"]
            for view in ("front", "back")
        },
    )
    document["garment_input"] = normalized.to_document()
    document["landmark_quality"] = landmark_quality_documents
    if landmark_quality_requires_review:
        document["requires_visual_review"] = True
    catalog_front_view = normalized.images["front"]["source_type"] == "catalog_product_image"
    synthetic_back_view = normalized.images["back"]["source_type"] == "synthetic_estimated"
    if catalog_front_view or synthetic_back_view:
        document["requires_visual_review"] = True
        document["view_provenance"] = {}
        if catalog_front_view:
            document["view_provenance"]["front"] = {
                "source_type": "catalog_product_image",
                "review_required": True,
                "limitation": (
                    "The front input is a catalog-style project asset, not a verified "
                    "camera-captured flat-lay of the measured physical shirt."
                ),
            }
        if synthetic_back_view:
            document["view_provenance"]["back"] = {
                "source_type": "synthetic_estimated",
                "is_photographic_observation": False,
                "review_required": True,
                "limitation": (
                    "This back view was procedurally rendered as a geometric proxy. It is not a "
                    "photograph of the physical shirt and cannot establish its exact back shape."
                ),
            }
    measurement_validation = document.get("measurement_validation", {})
    measurement_normalization = document.get("measurement_normalization", {})
    sewing_validation = document["sewing_validation"]
    document["pipeline_readiness"] = {
        "input": "ready",
        "two_dimensional_pattern": (
            "review_required"
            if document["requires_visual_review"]
            or measurement_validation.get("status") != "passed"
            or landmark_quality_requires_review
            else "ready_for_review_signoff"
        ),
        "length_compatibility": (
            "passed" if sewing_validation["length_compatibility_passed"] else "review_required"
        ),
        "three_dimensional_fitting": "blocked_until_pattern_review_signoff",
        "can_start_3d_fitting": False,
        "reasons": [
            (
                "The front view is a catalog-style asset, not a verified flat-lay of the measured shirt; "
                "confirm the detected front geometry manually."
                if catalog_front_view else ""
            ),
            (
                "The back-view geometry comes from a synthetic procedural estimate, not a photograph "
                "of the physical garment; inspect and correct it before approval."
                if synthetic_back_view else ""
            ),
            (
                "The image-guided geometry contains inferred edges or unverified physical calibration."
                if document["requires_visual_review"] and not (catalog_front_view or synthetic_back_view)
                else ""
            ),
            (
                "Measurement constraints changed image-derived geometry; inspect each "
                "recorded observed-to-normalized adjustment and its adjoining seams."
                if measurement_normalization.get("adjustments")
                else ""
            ),
            (
                "Some measurement constraints were not applied or were rolled back because "
                "geometry changes were not explicitly authorized, paired flat-lay evidence "
                "or a declared measurement path was missing, an adjustment exceeded its bound, "
                "or the change worsened seam compatibility."
                if measurement_normalization.get("skipped_constraints")
                else ""
            ),
            (
                "Landmark quality checks flagged low-confidence detections, missing "
                "boundary projections, or silhouette offsets; inspect the original "
                "detector points before approval."
                if landmark_quality_requires_review else ""
            ),
            "A human must approve the 2D panel outlines and seam paths before 3D fitting.",
            "Length compatibility alone is not proof of a sewable 3D garment.",
        ],
    }
    document["pipeline_readiness"]["reasons"] = [
        reason for reason in document["pipeline_readiness"]["reasons"] if reason
    ]

    output = _save(document, args.output)
    print("FITTED GARMENT PATTERN")
    print("Garment:", garment.id)
    print("Profile:", garment.profile.name)
    print("Output:", output)
    print("Input validation: READY")
    print("Physical scale:", document["physical_scale"]["status"])
    print("Pattern pieces:", len(document["pieces"]))
    print("Inferred edges:", document["inferred_edge_count"])
    alignment_report = document.get("view_alignment_diagnostics", {})
    if alignment_report.get("sleeves"):
        print(
            "Back-to-front sleeve alignment residuals "
            "(front-image pixels; in-sample fit):"
        )
        for summary in alignment_report["sleeves"]:
            piece = next(
                item for item in document["pieces"]
                if item["name"] == summary["piece_name"]
            )
            alignment = piece["view_alignment"]
            print(
                f"  {summary['side']} sleeve: "
                f"RMS={summary['rms_residual_px']:.2f}px; "
                f"max={summary['max_residual_px']:.2f}px "
                f"at {summary['largest_residual_landmark']}"
            )
            for landmark in alignment["landmarks_ranked_by_residual"][:3]:
                print(
                    f"    {landmark['name']}: {landmark['residual_px']:.2f}px "
                    f"({landmark['squared_error_share']:.1%} of squared error)"
                )
    print(
        "Measurement constraints:",
        measurement_validation.get("status", "not_evaluated"),
    )
    print(
        "Measurement normalization:",
        f"{len(measurement_normalization.get('adjustments', []))} adjustment(s),",
        f"{len(measurement_normalization.get('skipped_constraints', []))} skipped constraint(s)",
    )
    for adjustment in measurement_normalization.get("adjustments", []):
        print(
            f"  {adjustment['feature']}: "
            f"{adjustment['observed_mm']:.1f} -> {adjustment['normalized_mm']:.1f} mm "
            f"(target={adjustment['measured_mm']:.1f} mm)"
        )
    for skipped in measurement_normalization.get("skipped_constraints", []):
        print(
            f"  NOT APPLIED {skipped['feature']}: {skipped['reason']}"
        )
    for check in measurement_validation.get("checks", []):
        print(
            f"  {check['name']}: {check['status']} "
            f"(measured={check['measured_mm']:.1f} mm, "
            f"observed={check['observed_mm']:.1f} mm, "
            f"normalized={check.get('normalized_mm', check['observed_mm']):.1f} mm, "
            f"before={check['relative_difference']:.1%}, "
            f"after={check.get('normalized_relative_difference', check['relative_difference']):.1%}"
            + (
                f", diagnostic={check['diagnostic_status']}"
                if check.get("diagnostic_status") == "mismatch"
                else ""
            )
            + ")"
        )
    print(
        "Seam length compatibility:",
        "PASS" if sewing_validation["length_compatibility_passed"] else "REVIEW REQUIRED",
    )
    print(
        "Seam diagnostics:",
        f"{sewing_validation.get('provisional_seam_count', 0)} provisional "
        f"({sewing_validation.get('shared_inference_seam_count', 0)} shared-inference);",
        f"{sewing_validation.get('diagnostic_mismatch_count', 0)} numerical mismatch(es)",
    )
    print("Sewing readiness: NOT VERIFIED")
    print("3D fitting: BLOCKED until the 2D pattern is reviewed and approved.")


if __name__ == "__main__":
    main()
