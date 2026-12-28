"""Create a calibrated 2D pattern document from front/back garment photos.

Example:
    python3 scripts/build_image_guided_pattern.py \
        --front images/reference/front.jpg \
        --back images/reference/back.jpg \
        --references references/garment_scale_references.json \
        --output image/test/pattern_geometry/calibrated_pattern_geometry.json

The reference JSON must provide at least two independent physical spans per
view. A span is the known physical distance between the named detected
landmarks in that specific photograph.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from app.garment.pattern.coordinate_calibration import ViewScaleReference
from app.garment.pattern.image_guided_pattern_bridge import (
    ImageGuidedPatternBridge,
)
from app.garment.pattern.image_guided_reconstruction import (
    ImageGuidedGarmentReconstructor,
)
from app.garment.pattern.garment_input import normalize_garment_manifest
from app.garment.pattern.reconstruction_types import ObservedFeaturePath
from app.garment.pattern.landmark_quality import LandmarkQualityAssessor
from app.garment.pattern.feature_path_detection import trace_dark_ridge_path
from app.garment.pattern.panel_geometry_reconstruction import PatternGeometryIncompleteError


DEFAULT_MODEL = root_path / "models" / "garmentiq" / "hrnet.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct four shirt panels from front/back images and export "
            "a physically calibrated millimetre pattern document."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Versioned FITTED garment input JSON; supplies images, scale references and measurements.",
    )
    parser.add_argument("--front", type=Path, help="Front-view garment photograph (legacy input mode).")
    parser.add_argument("--back", type=Path, help="Back-view photograph of the same garment (legacy input mode).")
    parser.add_argument(
        "--references",
        type=Path,
        help="JSON file containing at least two physical landmark spans per view (legacy input mode).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output calibrated pattern JSON path.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"GarmentIQ HRNet checkpoint (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu or cuda.")
    parser.add_argument(
        "--max-width",
        type=int,
        default=1000,
        help="Resize wider input images to this width before inference (default: 1000).",
    )
    parser.add_argument(
        "--debug-output-dir",
        type=Path,
        help="Optional directory for cutouts, masks, boundaries, and landmark visualizations.",
    )
    parser.add_argument(
        "--feature-paths",
        type=Path,
        help=(
            "Optional JSON object with front/back arrays of traced internal "
            "seam paths. Points use original-image pixels."
        ),
    )
    parser.add_argument(
        "--calibration-tolerance",
        type=float,
        default=0.05,
        help="Maximum spread among repeated references on the same axis (default: 0.05).",
    )
    parser.add_argument(
        "--seam-length-tolerance",
        type=float,
        default=0.15,
        help="Maximum relative sewing-edge length mismatch (default: 0.15).",
    )
    return parser.parse_args()


def load_references(path: Path) -> tuple[ViewScaleReference, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Scale-reference JSON not found: {path}")

    document = json.loads(path.read_text(encoding="utf-8"))
    raw_references = (
        document.get("references")
        if isinstance(document, dict)
        else None
    )
    if not isinstance(raw_references, list):
        raise ValueError(
            "Scale-reference JSON must contain a 'references' array."
        )

    references = []
    for index, item in enumerate(raw_references):
        if not isinstance(item, dict):
            raise TypeError(f"Reference #{index + 1} must be a JSON object.")
        try:
            references.append(
                ViewScaleReference(
                    view=item["view"],
                    start_landmark=item["start_landmark"],
                    end_landmark=item["end_landmark"],
                    physical_length=float(item["physical_length"]),
                    unit=item["unit"],
                    label=item["label"],
                    physical_axis=item.get("physical_axis"),
                    physical_direction=int(item.get("physical_direction", 1)),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid scale reference #{index + 1}: {exc}"
            ) from exc

    if not references:
        raise ValueError("At least one scale reference is required per view.")
    return tuple(references)


def load_feature_paths(path: Path | None) -> dict[str, tuple[ObservedFeaturePath, ...]]:
    """Load explicitly traced armhole paths in original-image pixel coordinates."""
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Feature-path JSON not found: {path}")

    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) - {"front", "back"}:
        raise ValueError("Feature-path JSON must be an object with front/back arrays.")

    result: dict[str, tuple[ObservedFeaturePath, ...]] = {}
    for view in ("front", "back"):
        raw_paths = document.get(view, [])
        if not isinstance(raw_paths, list):
            raise ValueError(f"Feature-path entry '{view}' must be an array.")
        parsed = []
        for index, item in enumerate(raw_paths):
            if not isinstance(item, dict):
                raise ValueError(f"{view}[{index}] must be an object.")
            try:
                parsed.append(ObservedFeaturePath(
                    name=item["name"],
                    points=tuple(
                        (float(point[0]), float(point[1]))
                        for point in item["points"]
                    ),
                    source=item.get("source", "manual_trace"),
                    confidence=item.get("confidence"),
                    assumption=item.get("assumption"),
                ))
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"Invalid feature path {view}[{index}]: {exc}") from exc
        if parsed:
            result[view] = tuple(parsed)
    return result


def save_document(document: dict[str, Any], output_path: Path) -> Path:
    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def _manifest_feature_paths(normalized) -> dict[str, tuple[ObservedFeaturePath, ...]]:
    result: dict[str, tuple[ObservedFeaturePath, ...]] = {}
    for view in ("front", "back"):
        paths = normalized.images[view].get("feature_paths", [])
        if view == "back" and normalized.images[view].get("source_type") == "synthetic_estimated":
            # Replace template-derived seam curves with traces from the actual
            # mirrored garment pixels after HRNet detects this back proxy.
            paths = [item for item in paths if item.get("source") != "synthetic_estimate"]
        if paths:
            result[view] = tuple(
                ObservedFeaturePath(
                    name=item["name"],
                    points=tuple(
                        (float(point[0]), float(point[1]))
                        for point in item["points"]
                    ),
                    source=item["source"],
                    confidence=item.get("confidence"),
                    assumption=item.get("assumption"),
                )
                for item in paths
            )
    return result


def _manifest_references(normalized) -> tuple[ViewScaleReference, ...]:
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


def _landmark_quality_documents(reconstruction) -> dict[str, dict[str, Any]]:
    assessor = LandmarkQualityAssessor()
    documents: dict[str, dict[str, Any]] = {}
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
        quality = assessor.assess(
            geometry,
            outer_boundary_landmarks=boundary_names,
            construction_junction_landmarks=junction_names,
            internal_landmarks=internal_names,
        )
        documents[view] = {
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
    return documents


def _unresolved_seam_pairs(
    construction,
    feature_paths: dict[str, tuple[ObservedFeaturePath, ...]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Report unresolved construction-inference seam pairs by source view."""
    edge_map = {edge.name: edge for edge in construction.edges}
    available = {
        view: {path.name for path in feature_paths.get(view, ())}
        for view in ("front", "back")
    }
    unresolved_pairs: list[dict[str, Any]] = []
    unresolved_edges: list[dict[str, str]] = []

    for seam in construction.seams:
        edge_a = edge_map[seam.edge_a]
        edge_b = edge_map[seam.edge_b]
        if (
            edge_a.geometry_source != "construction_inference"
            and edge_b.geometry_source != "construction_inference"
        ):
            continue
        if edge_a.source_view != edge_b.source_view:
            unresolved_pairs.append({
                "seam_name": seam.name,
                "seam_type": seam.seam_type,
                "edge_names": [seam.edge_a, seam.edge_b],
                "source_views": [edge_a.source_view, edge_b.source_view],
                "observed": False,
                "reason": "Paired construction-inference edges do not share one source view.",
            })
            unresolved_edges.extend(
                {"name": name, "reason": f"Seam pair {seam.name} has incompatible source views."}
                for name in (seam.edge_a, seam.edge_b)
            )
            continue

        source_view = edge_a.source_view
        observed = seam.edge_a in available[source_view] or seam.edge_b in available[source_view]
        if not observed:
            unresolved_pairs.append({
                "seam_name": seam.name,
                "seam_type": seam.seam_type,
                "edge_names": [seam.edge_a, seam.edge_b],
                "source_views": [source_view],
                "observed": False,
                "reason": f"No observed {source_view} trace supplied for this seam pair.",
            })
            unresolved_edges.extend(
                {"name": name, "reason": f"No observed {source_view} trace for seam pair {seam.name}."}
                for name in (seam.edge_a, seam.edge_b)
            )

    return unresolved_pairs, unresolved_edges

def _auto_trace_armholes(
    view: str,
    garment,
    reconstruction,
    feature_paths: dict[str, tuple[ObservedFeaturePath, ...]],
    debug_output_dir: Path | None,
) -> list[dict[str, Any]]:
    """Trace armhole ridges in one view, preserving synthetic-back provenance."""
    if view not in ("front", "back"):
        raise ValueError("Armhole tracing view must be front or back.")
    panel = garment.panels[view]
    image_input = garment.source_images.front.image if view == "front" else garment.source_images.back.image
    source = cv2.imread(str(image_input), cv2.IMREAD_COLOR)
    if source is None:
        raise ValueError(f"Could not read {view} source image for seam tracing: {image_input}")

    processed_height, processed_width = panel.boundary.processed_shape
    if source.shape[:2] != (processed_height, processed_width):
        source = cv2.resize(source, (processed_width, processed_height), interpolation=cv2.INTER_AREA)

    image_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
    mask = np.asarray(panel.boundary.mask)
    if mask.dtype == np.bool_ or (mask.size and float(mask.max()) <= 1.0):
        mask = mask.astype(np.uint8) * 255

    scale_x, scale_y = reconstruction.views[view].coordinate_scale
    landmarks = reconstruction.views[view].landmarks
    candidates: list[dict[str, Any]] = []
    accepted_paths: list[ObservedFeaturePath] = []
    overlay = source.copy()
    path_source = "image_trace" if view == "front" else "synthetic_estimate"

    for side in ("l", "r"):
        start = landmarks[f"shoulder_{side}"]
        end = landmarks[f"armpit_{side}"]
        side_name = "left" if side == "l" else "right"
        name = f"{view}_{side_name}_armhole"
        candidate = trace_dark_ridge_path(image_rgb, mask, name=name, start=start, end=end)
        traced_points = [tuple(map(float, point)) for point in candidate.points]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise ValueError(f"No silhouette contour is available to anchor {name}.")
        silhouette_points = np.vstack([contour.reshape(-1, 2) for contour in contours]).astype(np.float64)
        endpoint_snap_distances: list[float] = []
        endpoint_valid = True
        # Landmark quality already permits a 16 px contour-localization band.
        # Use that same evidence band to put the seam endpoints on the actual
        # cutout boundary; keep the stricter 10 mm Blender projection gate.
        for endpoint_index in (0, -1):
            endpoint = np.asarray(traced_points[endpoint_index], dtype=np.float64)
            squared_distances = np.sum((silhouette_points - endpoint) ** 2, axis=1)
            nearest_index = int(np.argmin(squared_distances))
            nearest = silhouette_points[nearest_index]
            distance_px = float(np.sqrt(squared_distances[nearest_index]))
            endpoint_snap_distances.append(distance_px)
            if distance_px <= 16.0:
                traced_points[endpoint_index] = (float(nearest[0]), float(nearest[1]))
            else:
                endpoint_valid = False
        accepted = bool(candidate.accepted and endpoint_valid)
        original_points = tuple((point[0] * scale_x, point[1] * scale_y) for point in traced_points)
        candidate_document = {
            "name": candidate.name,
            "source": path_source,
            "method": candidate.method,
            "confidence": candidate.confidence,
            "confidence_semantics": "heuristic quality score; not a calibrated probability",
            "accepted": accepted,
            "mean_ridge_contrast": candidate.mean_ridge_contrast,
            "ridge_continuity": candidate.ridge_continuity,
            "offset_std_px": candidate.offset_std_px,
            "mask_coverage": candidate.mask_coverage,
            "endpoint_boundary_snap": {
                "method": "nearest_outer_silhouette_pixel",
                "start_distance_px": endpoint_snap_distances[0],
                "end_distance_px": endpoint_snap_distances[1],
                "maximum_allowed_px": 16.0,
            },
            "points_processed_image_px": [list(point) for point in traced_points],
            "points_original_image_px": [list(point) for point in original_points],
        }
        candidates.append(candidate_document)
        points = np.rint(np.asarray(traced_points)).astype(np.int32)
        colour = (0, 0, 255) if accepted else (0, 165, 255)
        cv2.polylines(overlay, [points], False, colour, 3, cv2.LINE_AA)
        cv2.circle(overlay, tuple(points[0]), 6, (255, 0, 0), -1)
        cv2.circle(overlay, tuple(points[-1]), 6, (0, 255, 0), -1)
        cv2.putText(overlay, f"{name}: {candidate.confidence:.2f} {'accepted' if candidate.accepted else 'review'}",
                    (max(5, int(start[0]) - 80), max(20, int(start[1]) - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 1, cv2.LINE_AA)
        if accepted:
            accepted_paths.append(ObservedFeaturePath(
                name=candidate.name, points=original_points, source=path_source,
                confidence=candidate.confidence,
                assumption=("Traced on a horizontally mirrored front cutout; not observed on the physical back." if view == "back" else None),
            ))

    if accepted_paths:
        feature_paths[view] = (*feature_paths.get(view, ()), *accepted_paths)
    if debug_output_dir is not None:
        debug_output_dir.mkdir(parents=True, exist_ok=True)
        filename = "auto-traced-front-seams.png" if view == "front" else "auto-traced-back-seams.png"
        cv2.imwrite(str(debug_output_dir / filename), overlay)
    return candidates

def main() -> None:
    args = parse_args()
    normalized_input = None
    measurements_mm = None
    source_types_by_view = None
    synthetic_back_landmarks = None

    if args.input is not None:
        if any(value is not None for value in (args.front, args.back, args.references, args.feature_paths)):
            raise SystemExit(
                "--input cannot be combined with --front, --back, --references or --feature-paths."
            )
        normalized_input = normalize_garment_manifest(args.input.expanduser().resolve())
        front_path = normalized_input.images["front"]["path"]
        back_path = normalized_input.images["back"]["path"]
        references = _manifest_references(normalized_input)
        feature_paths = _manifest_feature_paths(normalized_input)
        measurements_mm = normalized_input.measurements["finished_garment"]
        source_types_by_view = {
            view: data["source_type"]
            for view, data in normalized_input.images.items()
        }
        # The mirrored back proxy carries its exact alpha mask. Run HRNet on
        # that view rather than substituting the old bounding-box template anchors.
        synthetic_back_landmarks = None
        profile_name = normalized_input.profile_name
    else:
        missing = [
            option for option, value in (
                ("--front", args.front),
                ("--back", args.back),
                ("--references", args.references),
            )
            if value is None
        ]
        if missing:
            raise SystemExit(
                "Legacy mode requires " + ", ".join(missing) + "; "
                "or supply --input with a garment manifest."
            )
        front_path = args.front.expanduser().resolve()
        back_path = args.back.expanduser().resolve()
        references = load_references(args.references.expanduser().resolve())
        feature_paths = load_feature_paths(
            args.feature_paths.expanduser().resolve() if args.feature_paths else None
        )
        profile_name = "short_sleeve_shirt"

    model_path = args.model.expanduser().resolve()
    for label, path in (
        ("Front image", front_path),
        ("Back image", back_path),
        ("GarmentIQ model", model_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    if args.max_width <= 0:
        raise ValueError("--max-width must be positive.")

    landmark_service = GarmentLandmarkService(
        model_path=model_path,
        device=args.device,
    )
    creator = CreateGarment(
        landmark_service=landmark_service,
        output_dir=args.debug_output_dir,
        max_width=args.max_width,
    )
    garment = creator.create(
        front_image=front_path,
        back_image=back_path,
        profile_name=profile_name,
        synthetic_back_landmarks=synthetic_back_landmarks,
        presegmented_back=(source_types_by_view is not None and source_types_by_view.get("back") == "synthetic_estimated"),
    )
    reconstruction = ImageGuidedGarmentReconstructor().reconstruct(
        garment,
        feature_paths_by_view=feature_paths,
    )
    auto_traced_feature_paths = []
    for view in ("front", "back"):
        auto_traced_feature_paths.extend(_auto_trace_armholes(
            view, garment, reconstruction, feature_paths, args.debug_output_dir
        ))
    if any(item["accepted"] for item in auto_traced_feature_paths):
        reconstruction = ImageGuidedGarmentReconstructor().reconstruct(
            garment,
            feature_paths_by_view=feature_paths,
        )

    if normalized_input is not None:
        # Validation must use the feature paths actually supplied to the
        # reconstruction, including accepted front auto-traces and generated
        # synthetic back estimates, rather than only the original manifest.
        for view in ("front", "back"):
            normalized_input.images[view]["feature_paths"] = [
                {
                    "name": feature.name,
                    "points": [[float(x), float(y)] for x, y in feature.points],
                    "source": feature.source,
                    "confidence": feature.confidence,
                    "assumption": feature.assumption,
                    "coordinate_space": "original_image_pixels",
                }
                for feature in feature_paths.get(view, ())
            ]

    construction = garment.profile.construction
    if construction is None:
        raise ValueError(
            f"Profile '{garment.profile.name}' has no physical pattern construction."
        )

    landmark_quality_documents = _landmark_quality_documents(reconstruction)
    quality_requires_review = any(
        report["review_count"] > 0 or report["missing_outer_boundary_landmarks"]
        for report in landmark_quality_documents.values()
    )
    if normalized_input is not None:
        input_document = normalized_input.to_document()
        input_validation = input_document["validation"]
        if not input_validation["can_reconstruct"]:
            unresolved_seam_pairs, unresolved_edges = _unresolved_seam_pairs(
                construction,
                feature_paths,
            )
            diagnostics_document = {
                "schema_version": 1,
                "document_type": "landmark_diagnostics",
                "diagnostic_only": True,
                "requires_visual_review": True,
                "garment_id": normalized_input.garment_id,
                "profile_name": normalized_input.profile_name,
                "coordinate_space": reconstruction.coordinate_space,
                "views": {
                    view: asdict(geometry)
                    for view, geometry in reconstruction.views.items()
                },
                "landmark_quality": landmark_quality_documents,
                "landmark_quality_requires_review": quality_requires_review,
                "auto_traced_feature_paths": auto_traced_feature_paths,
                "unresolved_seam_pairs": unresolved_seam_pairs,
                "unresolved_edges": unresolved_edges,
                "garment_input": input_document,
                "input_manifest": {
                    "garment_id": normalized_input.garment_id,
                    "profile_name": normalized_input.profile_name,
                    "garment_spec": normalized_input.garment_spec,
                    "image_sources": source_types_by_view,
                    "measurement_completeness": input_validation["measurement_completeness"],
                    "missing_feature_seams": input_validation["missing_feature_seams"],
                },
                "pipeline_readiness": {
                    "two_dimensional_pattern": "blocked_missing_edge_evidence",
                    "three_dimensional_fitting": "blocked",
                    "can_start_3d_fitting": False,
                    "reasons": [
                        "HRNet landmark detection and front armhole tracing completed.",
                        "Front seam candidates are heuristic image traces and require visual review.",
                        "The back view is synthetic; its internal seam traces remain unobserved.",
                        *[
                            f"{edge['name']}: {edge['reason']}"
                            for edge in unresolved_edges
                        ],
                    ],
                },
            }
            output_path = save_document(diagnostics_document, args.output)
            print("HRNET LANDMARK AND FRONT-SEAM DIAGNOSTICS")
            print("Garment ID:", garment.id)
            print("Profile:", garment.profile.name)
            print("Output:", output_path)
            print("Accepted front seam traces:", sum(
                item["accepted"] for item in auto_traced_feature_paths
            ))
            print("Unresolved seam pairs:", len(unresolved_seam_pairs))
            for edge in unresolved_edges:
                print(f"  - {edge['name']}: {edge['reason']}")
            return

    bridge = ImageGuidedPatternBridge(
        calibration_tolerance=args.calibration_tolerance,
        seam_length_tolerance=args.seam_length_tolerance,
    )
    try:
        document = bridge.build_document(
            reconstruction,
            construction,
            references,
            measurements_mm=measurements_mm,
            source_types_by_view=source_types_by_view,
        )
    except PatternGeometryIncompleteError as exc:
        if normalized_input is None:
            raise
        input_document = normalized_input.to_document()
        input_validation = input_document["validation"]
        unresolved_edges = [
            {"name": edge.name, "reason": edge.reason}
            for edge in exc.unresolved_edges
        ]
        diagnostics_document = {
            "schema_version": 1,
            "document_type": "landmark_diagnostics",
            "diagnostic_only": True,
            "requires_visual_review": True,
            "garment_id": normalized_input.garment_id,
            "profile_name": normalized_input.profile_name,
            "coordinate_space": reconstruction.coordinate_space,
            "views": {
                view: asdict(geometry)
                for view, geometry in reconstruction.views.items()
            },
            "landmark_quality": landmark_quality_documents,
            "landmark_quality_requires_review": quality_requires_review,
            "auto_traced_feature_paths": auto_traced_feature_paths,
            "unresolved_edges": unresolved_edges,
            "garment_input": input_document,
            "input_manifest": {
                "garment_id": normalized_input.garment_id,
                "profile_name": normalized_input.profile_name,
                "garment_spec": normalized_input.garment_spec,
                "image_sources": source_types_by_view,
                "measurement_completeness": input_validation["measurement_completeness"],
                "missing_feature_seams": input_validation["missing_feature_seams"],
            },
            "pipeline_readiness": {
                "two_dimensional_pattern": "blocked_missing_edge_evidence",
                "three_dimensional_fitting": "blocked",
                "can_start_3d_fitting": False,
                "reasons": [
                    "HRNet landmark detection completed, but complete panel geometry was not reconstructed.",
                    "Front armhole candidates were traced from visible image evidence; review is still required.",
                    "The back view is synthetic, so its internal seam traces remain unobserved.",
                    *[
                        f"{edge['name']}: {edge['reason']}"
                        for edge in unresolved_edges
                    ],
                    *input_validation.get("warnings", []),
                    (
                        "Landmark quality checks flagged detections requiring review."
                        if quality_requires_review else
                        "Landmark quality report is attached; visual review is still required."
                    ),
                ],
            },
        }
        output_path = save_document(diagnostics_document, args.output)
        print("HRNET LANDMARK DIAGNOSTICS — PATTERN GEOMETRY BLOCKED")
        print("Garment ID:", garment.id)
        print("Profile:", garment.profile.name)
        print("Output:", output_path)
        print("Unresolved edges:", len(unresolved_edges))
        for edge in unresolved_edges:
            print(f"  - {edge['name']}: {edge['reason']}")
        return

    document["diagnostic_only"] = True
    document["requires_visual_review"] = True
    document["landmark_quality"] = landmark_quality_documents
    if normalized_input is not None:
        input_document = normalized_input.to_document()
        input_validation = input_document["validation"]
        document["garment_input"] = input_document
        document["pipeline_readiness"] = {
            "two_dimensional_pattern": "diagnostic_review_required",
            "three_dimensional_fitting": "blocked_diagnostic_only",
            "can_start_3d_fitting": False,
            "reasons": [
                "This output was generated by the diagnostic image-guided builder.",
                "It is not eligible for 3D assembly or mannequin fitting.",
                *input_validation.get("blocking_issues", []),
                *[
                    f"Missing observed feature trace: {name}"
                    for name in input_validation.get("missing_feature_seams", [])
                ],
                *input_validation.get("warnings", []),
                (
                    "Landmark quality checks flagged detections requiring review."
                    if quality_requires_review else
                    "Landmark quality report is attached; visual review is still required."
                ),
            ],
        }
        document["input_manifest"] = {
            "garment_id": normalized_input.garment_id,
            "profile_name": normalized_input.profile_name,
            "garment_spec": normalized_input.garment_spec,
            "image_sources": source_types_by_view,
            "measurement_completeness": input_validation["measurement_completeness"],
            "missing_feature_seams": input_validation["missing_feature_seams"],
        }
    output_path = save_document(document, args.output)

    physical_scale = document["physical_scale"]
    sewing = document["sewing_validation"]
    print("IMAGE-GUIDED PHYSICAL PATTERN")
    print("Garment ID:", garment.id)
    print("Profile:", garment.profile.name)
    print("Output:", output_path)
    print("Scale calibration:", physical_scale["status"])
    print(
        "Front directional scales:",
        f"horizontal={physical_scale['front_horizontal_pixels_per_mm']:.6f} px/mm;",
        f"vertical={physical_scale['front_vertical_pixels_per_mm']:.6f} px/mm",
    )
    print(
        "Back directional scales:",
        f"horizontal={physical_scale['back_horizontal_pixels_per_mm']:.6f} px/mm;",
        f"vertical={physical_scale['back_vertical_pixels_per_mm']:.6f} px/mm",
    )
    print("Independent scale validation:", physical_scale["independently_validated"])
    if normalized_input is not None:
        completeness = document["input_manifest"]["measurement_completeness"]
        print(
            "2D reconstruction measurements ready:",
            completeness["two_dimensional_reconstruction"]["measurements_ready"],
        )
        print(
            "Mannequin fitting measurements ready:",
            completeness["mannequin_fitting"]["measurements_ready"],
        )
        measurement_validation = document["measurement_validation"]
        print("Measurement validation:", measurement_validation["status"])
        for check in measurement_validation["checks"]:
            print(
                f"  {check['name']}: {check['status']} "
                f"(measured={check['measured_mm']:.1f} mm; "
                f"observed={check['observed_mm']:.1f} mm; "
                f"difference={check['relative_difference']:.1%})"
            )
        for skipped in document["measurement_normalization"]["skipped_constraints"]:
            print(
                f"  {skipped['measurement_name']}: geometry adjustment not applied - "
                f"{skipped['reason']}"
            )
    print("Pattern pieces:", len(document["pieces"]))
    print("Inferred edges:", document["inferred_edge_count"])
    print(
        "Sewing compatibility:",
        "PASS" if sewing["all_seams_compatible"] else "REVIEW REQUIRED",
    )
    for check in sewing["checks"]:
        print(
            f"  {check['name']}: {check['status']} "
            f"({check['length_a_mm']:.1f} mm / "
            f"{check['length_b_mm']:.1f} mm; "
            f"difference={check['relative_difference']:.1%})"
        )
    print(
        "Sewing edge lengths compatible:",
        sewing["length_compatibility_passed"],
    )
    print("Sewing readiness: NOT VERIFIED")
    if document["requires_visual_review"]:
        print(
            "Visual review is required: inferred curves and/or seam "
            "length mismatches remain."
        )


if __name__ == "__main__":
    main()
