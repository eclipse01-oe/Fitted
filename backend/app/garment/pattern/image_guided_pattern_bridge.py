"""Export calibrated image-derived shirt panels for physical pattern inspection.

This bridge converts the four image-reconstructed panels from processed-image
pixels into a shared millimetre-based pattern document. It does not claim that
an image-derived outline is production-ready: every sewing edge is measured
and reported before the document is marked ready for downstream assembly.
"""

from __future__ import annotations

import json
from copy import deepcopy
from math import hypot, isfinite
from pathlib import Path
from typing import Any, Callable

from ..garment_config.garment_types import GarmentConstruction
from .coordinate_calibration import (
    CoordinateCalibrationReport,
    FrontBackCoordinateCalibrator,
    ViewScaleReference,
)
from .panel_geometry_reconstruction import (
    PatternPanelGeometryReconstructor,
    PatternPieceGeometry,
)
from .measurement_geometry_normalization import normalize_measurement_geometry
from .reconstruction_types import GarmentReconstruction, Point2D


PointTransform = Callable[[Point2D], Point2D]


def _polyline_length(points: tuple[Point2D, ...]) -> float:
    return sum(
        hypot(end[0] - start[0], end[1] - start[1])
        for start, end in zip(points, points[1:])
    )


def _distance(first: Point2D, second: Point2D) -> float:
    return hypot(second[0] - first[0], second[1] - first[1])


def _measurement_value_mm(
    measurements: dict[str, Any] | None,
    name: str,
) -> float | None:
    if not measurements or name not in measurements:
        return None
    item = measurements[name]
    value = item.get("value_mm") if isinstance(item, dict) else item
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Measurement '{name}' must contain a numeric value_mm.")
    if not isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"Measurement '{name}' must be positive and finite.")
    return float(value)


def _require_landmarks(
    landmarks: dict[str, Point2D],
    names: tuple[str, ...],
    *,
    piece_name: str,
) -> None:
    missing = [name for name in names if name not in landmarks]
    if missing:
        raise ValueError(
            f"Cannot normalize '{piece_name}'; missing landmark(s): "
            + ", ".join(missing)
        )


def _bodice_transform(
    geometry: PatternPieceGeometry,
    reconstruction: GarmentReconstruction,
    calibration: CoordinateCalibrationReport,
) -> tuple[PointTransform, dict[str, Any]]:
    if len(geometry.source_views) != 1:
        raise ValueError(
            f"Bodice '{geometry.piece_name}' must have exactly one source view."
        )

    view_name = geometry.source_views[0]
    view = reconstruction.views[view_name]
    landmarks = view.geometry_landmarks
    _require_landmarks(
        landmarks,
        ("shoulder_l", "shoulder_r", "armpit_l", "armpit_r"),
        piece_name=geometry.piece_name,
    )

    estimate = calibration.views[view_name]
    matrix = estimate.pixel_to_mm_matrix
    if matrix is None:
        raise ValueError(
            f"The {view_name} view has no usable two-axis affine transform."
        )

    armpit_center = (
        (landmarks["armpit_l"][0] + landmarks["armpit_r"][0]) / 2.0,
        (landmarks["armpit_l"][1] + landmarks["armpit_r"][1]) / 2.0,
    )
    shoulder_center = (
        (landmarks["shoulder_l"][0] + landmarks["shoulder_r"][0]) / 2.0,
        (landmarks["shoulder_l"][1] + landmarks["shoulder_r"][1]) / 2.0,
    )
    armpit_offset_mm = (
        matrix[0][0] * (armpit_center[0] - shoulder_center[0])
        + matrix[0][1] * (armpit_center[1] - shoulder_center[1]),
        matrix[1][0] * (armpit_center[0] - shoulder_center[0])
        + matrix[1][1] * (armpit_center[1] - shoulder_center[1]),
    )

    def transform(point: Point2D) -> Point2D:
        dx = point[0] - shoulder_center[0]
        dy = point[1] - shoulder_center[1]
        physical_x = matrix[0][0] * dx + matrix[0][1] * dy
        physical_y = matrix[1][0] * dx + matrix[1][1] * dy
        return (
            physical_x - armpit_offset_mm[0],
            30.0 + physical_y,
        )

    return transform, {
        "source_view": view_name,
        "pixels_per_mm": estimate.pixels_per_mm,
        "horizontal_pixels_per_mm": estimate.horizontal_pixels_per_mm,
        "vertical_pixels_per_mm": estimate.vertical_pixels_per_mm,
        "pixel_to_mm_matrix": [list(row) for row in matrix],
        "origin_landmarks": ["armpit_l", "armpit_r", "shoulder_l", "shoulder_r"],
        "armpit_center_px": list(armpit_center),
        "shoulder_center_px": list(shoulder_center),
        "shoulder_y_mm": 30.0,
        "transform_method": "two_axis_affine",
    }


def _sleeve_transform(
    geometry: PatternPieceGeometry,
    reconstruction: GarmentReconstruction,
    calibration: CoordinateCalibrationReport,
) -> tuple[PointTransform, dict[str, Any]]:
    # Sleeve registration first maps each view with its own physical
    # calibration, then uses a rigid transform into front-image coordinates.
    # Applying the front matrix here therefore preserves both views' calibrated
    # physical dimensions without a second scale or shear.
    view_name = "front"
    landmarks = reconstruction.views[view_name].geometry_landmarks
    side = "l" if geometry.piece_name == "left_sleeve" else "r"
    names = (
        f"shoulder_{side}",
        f"cuff_{side}",
        f"cuff_{side}_inner",
    )
    _require_landmarks(landmarks, names, piece_name=geometry.piece_name)

    estimate = calibration.views[view_name]
    matrix = estimate.pixel_to_mm_matrix
    if matrix is None:
        raise ValueError("The front view has no usable two-axis affine transform.")

    shoulder = landmarks[f"shoulder_{side}"]
    cuff = landmarks[f"cuff_{side}"]
    cuff_inner = landmarks[f"cuff_{side}_inner"]
    cuff_center = (
        (cuff[0] + cuff_inner[0]) / 2.0,
        (cuff[1] + cuff_inner[1]) / 2.0,
    )

    def image_vector_to_mm(vector: Point2D) -> Point2D:
        return (
            matrix[0][0] * vector[0] + matrix[0][1] * vector[1],
            matrix[1][0] * vector[0] + matrix[1][1] * vector[1],
        )

    longitudinal = image_vector_to_mm((
        cuff_center[0] - shoulder[0],
        cuff_center[1] - shoulder[1],
    ))
    longitudinal_length = hypot(*longitudinal)
    if longitudinal_length <= 1e-6:
        raise ValueError(
            f"Cannot normalize '{geometry.piece_name}': shoulder and cuff "
            "midpoint are coincident after physical calibration."
        )
    axis_y = (
        longitudinal[0] / longitudinal_length,
        longitudinal[1] / longitudinal_length,
    )
    axis_x = (-axis_y[1], axis_y[0])
    cuff_vector = image_vector_to_mm((
        cuff[0] - cuff_inner[0],
        cuff[1] - cuff_inner[1],
    ))
    if axis_x[0] * cuff_vector[0] + axis_x[1] * cuff_vector[1] < 0:
        axis_x = (-axis_x[0], -axis_x[1])

    def transform(point: Point2D) -> Point2D:
        from_cuff = image_vector_to_mm((
            point[0] - cuff_center[0],
            point[1] - cuff_center[1],
        ))
        from_shoulder = image_vector_to_mm((
            point[0] - shoulder[0],
            point[1] - shoulder[1],
        ))
        x_mm = from_cuff[0] * axis_x[0] + from_cuff[1] * axis_x[1]
        y_mm = from_shoulder[0] * axis_y[0] + from_shoulder[1] * axis_y[1]
        return (x_mm, 30.0 + y_mm)

    return transform, {
        "source_view": view_name,
        "pixels_per_mm": estimate.pixels_per_mm,
        "horizontal_pixels_per_mm": estimate.horizontal_pixels_per_mm,
        "vertical_pixels_per_mm": estimate.vertical_pixels_per_mm,
        "pixel_to_mm_matrix": [list(row) for row in matrix],
        "origin_landmarks": [
            f"shoulder_{side}",
            f"cuff_{side}",
            f"cuff_{side}_inner",
        ],
        "shoulder_px": list(shoulder),
        "cuff_center_px": list(cuff_center),
        "transverse_axis": list(axis_x),
        "longitudinal_axis": list(axis_y),
        "shoulder_y_mm": 30.0,
        "transform_method": "two_axis_affine_then_sleeve_local_rotation",
    }


class ImageGuidedPatternBridge:
    """Create a calibrated millimetre pattern document from image geometry."""

    def __init__(
        self,
        *,
        calibration_tolerance: float = 0.05,
        seam_length_tolerance: float = 0.15,
        measurement_tolerance: float = 0.15,
    ) -> None:
        if (
            not isfinite(seam_length_tolerance)
            or not 0 <= seam_length_tolerance < 1
        ):
            raise ValueError(
                "seam_length_tolerance must be finite and between 0 and 1."
            )
        self.calibrator = FrontBackCoordinateCalibrator(
            consistency_tolerance=calibration_tolerance
        )
        if (
            not isfinite(measurement_tolerance)
            or not 0 <= measurement_tolerance < 1
        ):
            raise ValueError(
                "measurement_tolerance must be finite and between 0 and 1."
            )
        self.seam_length_tolerance = seam_length_tolerance
        self.measurement_tolerance = measurement_tolerance
        self.panel_reconstructor = PatternPanelGeometryReconstructor()

    def _validate_reference_direction_diversity(
        self,
        reconstruction: GarmentReconstruction,
        references: tuple[ViewScaleReference, ...],
    ) -> None:
        """Require independent scale references along different image axes."""
        minimum_axis_cross_product = 0.25
        for view_name in ("front", "back"):
            landmarks = reconstruction.views[view_name].geometry_landmarks
            vectors = []
            for reference in references:
                if reference.view != view_name:
                    continue
                start = landmarks.get(reference.start_landmark)
                end = landmarks.get(reference.end_landmark)
                if start is None or end is None:
                    continue
                vector = (end[0] - start[0], end[1] - start[1])
                length = hypot(*vector)
                if length > 1e-9:
                    vectors.append((vector[0] / length, vector[1] / length))

            has_independent_axes = any(
                abs(first[0] * second[1] - first[1] * second[0])
                >= minimum_axis_cross_product
                for index, first in enumerate(vectors)
                for second in vectors[index + 1:]
            )
            if not has_independent_axes:
                raise ValueError(
                    f"The {view_name} view needs at least two non-parallel "
                    "physical references. Use spans in different directions "
                    "(for example, one horizontal and one vertical measurement)."
                )

    def build_document(
        self,
        reconstruction: GarmentReconstruction,
        construction: GarmentConstruction,
        references: tuple[ViewScaleReference, ...],
        *,
        measurements_mm: dict[str, Any] | None = None,
        source_types_by_view: dict[str, str] | None = None,
        coordinate_calibration: CoordinateCalibrationReport | None = None,
    ) -> dict[str, Any]:
        """Build a physical-scale document and report every sewing-edge pair.

        Each view requires at least one horizontal and one vertical physical
        reference. This defines a two-axis affine transform. Repeated references
        on each axis independently validate that transform.

        Source types keep photographed, catalog-reference and synthetic geometry
        distinct in the exported edge provenance.
        """

        if source_types_by_view is not None:
            if set(source_types_by_view) != {"front", "back"}:
                raise ValueError(
                    "source_types_by_view must declare exactly front and back."
                )
            allowed_source_types = {
                "flat_lay", "catalog_product_image", "synthetic_estimated"
            }
            unsupported = {
                value for value in source_types_by_view.values()
                if value not in allowed_source_types
            }
            if unsupported:
                raise ValueError(
                    "Unsupported image source type(s): "
                    + ", ".join(sorted(unsupported))
                )

        calibration = coordinate_calibration or self.calibrator.calibrate(
            reconstruction, references
        )
        if not calibration.has_transform:
            problems = []
            for view_name in ("front", "back"):
                estimate = calibration.views[view_name]
                if not estimate.has_transform:
                    details = "; ".join(estimate.issues) or "missing transform"
                    problems.append(f"{view_name}: {details}")
            raise ValueError(
                "Image-derived pattern export requires usable horizontal/vertical "
                "transforms for both views. " + " ".join(problems)
            )

        if coordinate_calibration is None:
            self._validate_reference_direction_diversity(
                reconstruction,
                references,
            )

        geometries = self.panel_reconstructor.reconstruct(
            reconstruction,
            construction,
            calibration=calibration,
            source_types_by_view=source_types_by_view,
        )
        geometry_by_piece = {
            geometry.piece_name: geometry
            for geometry in geometries
        }
        expected_pieces = {piece.name for piece in construction.pieces}
        missing_pieces = expected_pieces - set(geometry_by_piece)
        if missing_pieces:
            raise ValueError(
                "Pattern reconstruction omitted required piece(s): "
                + ", ".join(sorted(missing_pieces))
            )

        edge_definitions = {
            edge.name: edge
            for edge in construction.edges
        }
        transformed_edges: dict[str, tuple[Point2D, ...]] = {}
        transformed_landmarks_by_piece: dict[str, dict[str, Point2D]] = {}
        piece_documents = []

        for geometry in geometries:
            if geometry.kind == "bodice":
                transform, normalization = _bodice_transform(
                    geometry,
                    reconstruction,
                    calibration,
                )
            elif geometry.kind == "sleeve":
                transform, normalization = _sleeve_transform(
                    geometry,
                    reconstruction,
                    calibration,
                )
            else:
                raise ValueError(
                    f"Unsupported pattern kind '{geometry.kind}' for "
                    f"'{geometry.piece_name}'."
                )

            outline = [list(transform(point)) for point in geometry.outline]
            landmark_view_name = (
                "front" if geometry.kind == "sleeve" else geometry.source_views[0]
            )
            source_landmarks = reconstruction.views[landmark_view_name].geometry_landmarks
            transformed_landmarks_by_piece[geometry.piece_name] = {
                name: transform(point) for name, point in source_landmarks.items()
            }
            edge_documents = []
            for edge_name, points in geometry.edges:
                definition = edge_definitions.get(edge_name)
                if definition is None:
                    raise ValueError(
                        f"Geometry edge '{edge_name}' is missing from the "
                        "configured garment construction."
                    )
                physical_points = tuple(transform(point) for point in points)
                transformed_edges[edge_name] = physical_points
                is_inferred = edge_name in geometry.inferred_edges
                is_provisional = edge_name in geometry.provisional_edges
                resolved_geometry_source = dict(geometry.edge_sources).get(
                    edge_name, definition.geometry_source
                )
                landmark_confidences = reconstruction.views[
                    definition.source_view
                ].landmark_confidences
                endpoint_scores = [
                    landmark_confidences[name]
                    for name in definition.landmark_path
                    if name in landmark_confidences
                ]
                source_type = (
                    source_types_by_view.get(definition.source_view)
                    if source_types_by_view is not None
                    else None
                )
                provenance_type = (
                    "inferred"
                    if is_inferred
                    else (
                        "provisional"
                        if is_provisional
                        else (
                            "synthetic_ground_truth"
                            if resolved_geometry_source == "observed_synthetic_ground_truth"
                            else (
                                "synthetic_estimated"
                                if source_type == "synthetic_estimated"
                                else (
                                    "catalog_reference"
                                    if source_type == "catalog_product_image"
                                    else (
                                        "observed_feature_trace"
                                        if resolved_geometry_source.startswith("observed_")
                                        else "observed"
                                    )
                                )
                            )
                        )
                    )
                )
                confidence_is_unscored = (
                    is_inferred
                    or is_provisional
                    or source_type == "synthetic_estimated"
                    or resolved_geometry_source == "observed_synthetic_ground_truth"
                )
                confidence_note = (
                    "Synthetic template coordinates are estimates, not detector "
                    "outputs; no detector confidence is available."
                    if source_type == "synthetic_estimated"
                    else (
                        "Landmark-polyline geometry is provisional; endpoint confidence "
                        "does not score the complete curve."
                        if is_provisional
                        else (
                            "Ground-truth feature trace from a synthetic test fixture; "
                            "not photographic evidence."
                            if resolved_geometry_source == "observed_synthetic_ground_truth"
                            else (
                                "Endpoint detector confidence is not a calibrated "
                                "probability that the complete edge geometry is correct."
                            )
                        )
                    )
                )
                edge_documents.append(
                    {
                        "name": edge_name,
                        "role": definition.role,
                        "points": [list(point) for point in physical_points],
                        "inferred": is_inferred,
                        "geometry_status": "provisional" if is_provisional else "resolved",
                        "provenance": {
                            "type": provenance_type,
                            "source_type": source_type,
                            "declared_geometry_source": definition.geometry_source,
                            "resolved_geometry_source": resolved_geometry_source,
                            "source_view": definition.source_view,
                            "confidence": {
                                "score": (
                                    min(endpoint_scores)
                                    if endpoint_scores and not confidence_is_unscored
                                    else None
                                ),
                                "status": (
                                    "synthetic_estimate_unscored"
                                    if source_type == "synthetic_estimated"
                                    else (
                                        "endpoint_landmark_confidence"
                                        if endpoint_scores and not confidence_is_unscored
                                        else "unscored"
                                    )
                                ),
                                "note": confidence_note,
                            },
                        },
                    }
                )

            piece_document = {
                "name": geometry.piece_name,
                "kind": geometry.kind,
                "source_views": list(geometry.source_views),
                "coordinate_space": "physical_pattern_mm",
                "outline": outline,
                "edges": edge_documents,
                "inferred_edges": list(geometry.inferred_edges),
                "provisional_edges": list(geometry.provisional_edges),
                "scale_source_view": normalization["source_view"],
                "normalization": normalization,
                "landmarks_mm": {
                    name: list(point)
                    for name, point in transformed_landmarks_by_piece[geometry.piece_name].items()
                },
            }
            if geometry.alignment_diagnostics is not None:
                piece_document["view_alignment"] = (
                    geometry.alignment_diagnostics.to_document()
                )
                piece_document["view_alignment"]["diagnostic_stage"] = (
                    "pre_measurement_normalization"
                )
            piece_documents.append(piece_document)

        observed_landmarks_by_piece = deepcopy(transformed_landmarks_by_piece)
        observed_transformed_edges = dict(transformed_edges)
        measurement_normalization = normalize_measurement_geometry(
            piece_documents=piece_documents,
            transformed_edges=transformed_edges,
            transformed_landmarks_by_piece=transformed_landmarks_by_piece,
            edge_definitions=edge_definitions,
            measurements_mm=measurements_mm,
            source_types_by_view=source_types_by_view,
        )

        # Treat local measurement deformations as one transaction. Reject the
        # complete batch if it materially worsens a configured mating seam.
        seam_regressions = []
        for seam in construction.seams:
            before_a = observed_transformed_edges.get(seam.edge_a)
            before_b = observed_transformed_edges.get(seam.edge_b)
            after_a = transformed_edges.get(seam.edge_a)
            after_b = transformed_edges.get(seam.edge_b)
            if any(path is None for path in (before_a, before_b, after_a, after_b)):
                continue
            before_lengths = (_polyline_length(before_a), _polyline_length(before_b))
            after_lengths = (_polyline_length(after_a), _polyline_length(after_b))
            before_mean = sum(before_lengths) / 2.0
            after_mean = sum(after_lengths) / 2.0
            if min(*before_lengths, *after_lengths) <= 1e-6:
                continue
            before_difference = abs(before_lengths[0] - before_lengths[1]) / before_mean
            after_difference = abs(after_lengths[0] - after_lengths[1]) / after_mean
            materially_worsened = after_difference > before_difference + 0.005
            crossed_tolerance = (
                before_difference <= self.seam_length_tolerance
                and after_difference > self.seam_length_tolerance
            )
            worsened_outside_tolerance = (
                before_difference > self.seam_length_tolerance
                and materially_worsened
                and after_difference > self.seam_length_tolerance
            )
            if crossed_tolerance or worsened_outside_tolerance:
                seam_regressions.append({
                    "seam": seam.name,
                    "before_relative_difference": before_difference,
                    "after_relative_difference": after_difference,
                    "before_lengths_mm": list(before_lengths),
                    "after_lengths_mm": list(after_lengths),
                })

        if measurement_normalization["adjustments"] and seam_regressions:
            rejected_adjustments = deepcopy(measurement_normalization["adjustments"])
            rollback_reason = (
                "The complete measurement-adjustment transaction was rolled back "
                "because it materially worsened at least one mating seam."
            )
            for adjustment in rejected_adjustments:
                adjustment["status"] = "rolled_back"
                adjustment["rollback_reason"] = rollback_reason
            for piece_document in piece_documents:
                observed = piece_document["observed_geometry"]
                piece_document["outline"] = deepcopy(observed["outline"])
                piece_document["landmarks_mm"] = deepcopy(observed["landmarks_mm"])
                for edge_document in piece_document["edges"]:
                    edge_name = edge_document["name"]
                    original_points = deepcopy(observed["edges"][edge_name])
                    edge_document["points"] = original_points
                    transformed_edges[edge_name] = tuple(
                        (float(point[0]), float(point[1]))
                        for point in original_points
                    )
                piece_document.pop("measurement_adjustments", None)
            transformed_landmarks_by_piece.clear()
            transformed_landmarks_by_piece.update(deepcopy(observed_landmarks_by_piece))
            measurement_normalization["adjustments"] = []
            measurement_normalization["rejected_adjustments"] = rejected_adjustments
            measurement_normalization["skipped_constraints"].append({
                "feature": "measurement_geometry_normalization",
                "measurement_name": None,
                "status": "not_applied",
                "reason": (
                    "The proposed local adjustments pushed a seam beyond the configured "
                    "length tolerance or materially worsened a seam already outside tolerance. "
                    "The complete adjustment transaction was rolled back. Regressions: "
                    + "; ".join(
                        f"{item['seam']} {item['before_relative_difference']:.1%} "
                        f"-> {item['after_relative_difference']:.1%}"
                        for item in seam_regressions
                    )
                ),
            })
            measurement_normalization["seam_safety_guard"] = {
                "status": "rolled_back",
                "seam_length_tolerance": self.seam_length_tolerance,
                "material_worsening_threshold": 0.005,
                "regressions": seam_regressions,
            }
        else:
            measurement_normalization["seam_safety_guard"] = {
                "status": "passed" if measurement_normalization["adjustments"] else "not_needed",
                "seam_length_tolerance": self.seam_length_tolerance,
                "material_worsening_threshold": 0.005,
                "regressions": [],
            }

        for piece_document in piece_documents:
            # Measurement-driven deformation must not export a degenerate or
            # self-intersecting panel, even when every target dimension matches.
            PatternPieceGeometry(
                piece_name=piece_document["name"],
                kind=piece_document["kind"],
                source_views=tuple(piece_document["source_views"]),
                coordinate_space=piece_document["coordinate_space"],
                outline=tuple(
                    (float(point[0]), float(point[1]))
                    for point in piece_document["outline"]
                ),
                edges=tuple(
                    (
                        edge["name"],
                        tuple(
                            (float(point[0]), float(point[1]))
                            for point in edge["points"]
                        ),
                    )
                    for edge in piece_document["edges"]
                ),
                inferred_edges=tuple(piece_document["inferred_edges"]),
            )
        unit_to_mm = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}
        measurement_normalization["scale_reference_constraints"] = [
            {
                "view": reference.view,
                "axis": reference.physical_axis,
                "start_landmark": reference.start_landmark,
                "end_landmark": reference.end_landmark,
                "label": reference.label,
                "physical_length_mm": (
                    reference.physical_length * unit_to_mm[reference.unit]
                ),
                "application": "per_view_affine_scale",
            }
            for reference in references
        ]

        seam_documents = []
        seam_checks = []
        for seam in construction.seams:
            edge_a = edge_definitions[seam.edge_a]
            edge_b = edge_definitions[seam.edge_b]
            points_a = transformed_edges.get(edge_a.name)
            points_b = transformed_edges.get(edge_b.name)
            if points_a is None or points_b is None:
                raise ValueError(
                    f"Sewing seam '{seam.name}' references missing geometry: "
                    f"{edge_a.name}, {edge_b.name}."
                )

            length_a = _polyline_length(points_a)
            length_b = _polyline_length(points_b)
            if length_a <= 1e-6 or length_b <= 1e-6:
                raise ValueError(
                    f"Sewing seam '{seam.name}' contains a zero-length edge."
                )
            mean_length = (length_a + length_b) / 2.0
            relative_difference = abs(length_a - length_b) / mean_length
            diagnostic_status = (
                "within_tolerance"
                if relative_difference <= self.seam_length_tolerance
                else "mismatch"
            )
            source_view_a = edge_a.source_view
            source_view_b = edge_b.source_view
            shared_inference_pair = (
                source_view_a == source_view_b
                and edge_a.geometry_source == "construction_inference"
                and edge_b.geometry_source == "construction_inference"
                and edge_a.landmark_path == tuple(reversed(edge_b.landmark_path))
            )
            comparison_basis = (
                "shared_inference"
                if shared_inference_pair
                else (
                    "same_view_geometry"
                    if source_view_a == source_view_b
                    else "cross_view_physical_estimate"
                )
            )
            review_reasons: list[str] = []

            if shared_inference_pair:
                review_reasons.append(
                    "Both mating edges are generated by the same construction-inference "
                    "rule from the same endpoint pair in reverse order. Their matching "
                    "lengths are equal by construction, not independent evidence that "
                    "the inferred seam shape is correct."
                )

            if source_view_a != source_view_b:
                if source_types_by_view is not None:
                    for view_name in (source_view_a, source_view_b):
                        source_type = source_types_by_view[view_name]
                        if source_type != "flat_lay":
                            review_reasons.append(
                                f"The {view_name} source is '{source_type}', not a "
                                "verified flat-lay photograph."
                            )
                if not calibration.is_calibrated and not all(
                    estimate.status == "measurement_normalized"
                    for estimate in calibration.views.values()
                ):
                    review_reasons.append(
                        "Front/back physical scales are affine estimates, not "
                        "independently validated calibrations."
                    )

            status = (
                "provisional"
                if review_reasons
                else diagnostic_status
            )

            seam_documents.append(
                {
                    "name": seam.name,
                    "type": seam.seam_type,
                    "edge_a": {
                        "piece": edge_a.piece_name,
                        "name": edge_a.name,
                    },
                    "edge_b": {
                        "piece": edge_b.piece_name,
                        "name": edge_b.name,
                    },
                }
            )
            seam_checks.append(
                {
                    "name": seam.name,
                    "edge_a": edge_a.name,
                    "edge_b": edge_b.name,
                    "length_a_mm": length_a,
                    "length_b_mm": length_b,
                    "relative_difference": relative_difference,
                    "status": status,
                    "diagnostic_status": diagnostic_status,
                    "comparison_basis": comparison_basis,
                    "review_reasons": review_reasons,
                    "source_views": [source_view_a, source_view_b],
                    "source_types": {
                        source_view_a: (
                            source_types_by_view[source_view_a]
                            if source_types_by_view is not None
                            else None
                        ),
                        source_view_b: (
                            source_types_by_view[source_view_b]
                            if source_types_by_view is not None
                            else None
                        ),
                    },
                }
            )

        all_seams_compatible = all(
            item["status"] == "within_tolerance"
            for item in seam_checks
        )
        provisional_seam_count = sum(
            item["status"] == "provisional" for item in seam_checks
        )
        shared_inference_seam_count = sum(
            item["comparison_basis"] == "shared_inference"
            for item in seam_checks
        )
        diagnostic_mismatch_count = sum(
            item["diagnostic_status"] == "mismatch"
            for item in seam_checks
        )
        inferred_edge_count = sum(
            len(geometry.inferred_edges)
            for geometry in geometries
        )

        measurement_checks: list[dict[str, Any]] = []

        def add_measurement_check(
            measurement_name: str,
            observed_mm: float,
            feature_name: str,
            source_view_name: str,
            *,
            raw_observed_mm: float | None = None,
        ) -> None:
            expected_mm = _measurement_value_mm(measurements_mm, measurement_name)
            if expected_mm is None:
                return
            raw_value = observed_mm if raw_observed_mm is None else raw_observed_mm
            relative_difference = abs(raw_value - expected_mm) / expected_mm
            normalized_relative_difference = (
                abs(observed_mm - expected_mm) / expected_mm
            )
            diagnostic_status = (
                "within_tolerance"
                if relative_difference <= self.measurement_tolerance
                else "mismatch"
            )
            normalized_diagnostic_status = (
                "within_tolerance"
                if normalized_relative_difference <= self.measurement_tolerance
                else "mismatch"
            )
            source_type = (
                source_types_by_view.get(source_view_name)
                if source_types_by_view is not None
                else None
            )
            measurement_item = (measurements_mm or {}).get(measurement_name)
            measurement_source = (
                measurement_item.get("source")
                if isinstance(measurement_item, dict)
                else None
            )
            measurement_confidence = (
                measurement_item.get("confidence")
                if isinstance(measurement_item, dict)
                else None
            )
            review_reasons: list[str] = []
            if measurement_source is not None and measurement_source != "tape_measure":
                review_reasons.append(
                    f"The measurement source is '{measurement_source}', not a direct "
                    "tape measurement of the exact garment."
                )
            if measurement_confidence is not None and measurement_confidence < 1.0:
                review_reasons.append(
                    f"The declared measurement confidence is {measurement_confidence:.2f}; "
                    "treat this constraint as an estimate."
                )
            if source_type is not None and source_type != "flat_lay":
                review_reasons.append(
                    f"The {source_view_name} source is '{source_type}', not a "
                    "verified flat-lay photograph of the measured garment."
                )
            measurement_path = (
                measurement_item.get("measurement_path")
                if isinstance(measurement_item, dict)
                else None
            )
            if (
                measurement_name == "sleeve_length"
                and measurement_path != "straight_line_shoulder_to_cuff_center_chord"
            ):
                review_reasons.append(
                    "The manifest does not declare the supported "
                    "straight_line_shoulder_to_cuff_center_chord path for sleeve_length; "
                    "the reported chord is diagnostic only and must not be treated as "
                    "proof that the tape measurement used the same path."
                )
            if abs(observed_mm - raw_value) > 1e-6:
                review_reasons.append(
                    "The image-derived geometry was locally adjusted to satisfy this "
                    "measurement. Review the normalized panel and adjoining seam paths."
                )
            measurement_checks.append({
                "name": feature_name,
                "measurement_name": measurement_name,
                "measured_mm": expected_mm,
                "observed_mm": raw_value,
                "normalized_mm": observed_mm,
                "adjustment_mm": observed_mm - raw_value,
                "relative_difference": relative_difference,
                "normalized_relative_difference": normalized_relative_difference,
                "status": "provisional" if review_reasons else diagnostic_status,
                "diagnostic_status": diagnostic_status,
                "normalized_diagnostic_status": normalized_diagnostic_status,
                "normalization_applied": abs(observed_mm - raw_value) > 1e-6,
                "source_view": source_view_name,
                "source_type": source_type,
                "measurement_source": measurement_source,
                "measurement_confidence": measurement_confidence,
                "review_reasons": review_reasons,
                "measurement_path": measurement_path if measurement_name == "sleeve_length" else None,
                "comparison_definition": (
                    "straight_line_shoulder_to_cuff_center_chord"
                    if measurement_name == "sleeve_length"
                    and measurement_path == "straight_line_shoulder_to_cuff_center_chord"
                    else (
                        "diagnostic_straight_line_shoulder_to_cuff_center_chord_proxy"
                        if measurement_name == "sleeve_length"
                        else "landmark_to_landmark_straight_line"
                    )
                ),
            })

        # Compare dimensions not used to set the affine scale against the
        # resulting physical geometry. Scale-reference dimensions (shoulder
        # width/body length) are still checked as a consistency safeguard.
        for view_name, piece_name in (
            ("front", "front_bodice"),
            ("back", "back_bodice"),
        ):
            points = transformed_landmarks_by_piece.get(piece_name, {})
            if "shoulder_l" in points and "shoulder_r" in points:
                raw_points = observed_landmarks_by_piece.get(piece_name, {})
                add_measurement_check(
                    "shoulder_width",
                    _distance(points["shoulder_l"], points["shoulder_r"]),
                    f"{view_name}_shoulder_width",
                    view_name,
                    raw_observed_mm=(
                        _distance(raw_points["shoulder_l"], raw_points["shoulder_r"])
                        if "shoulder_l" in raw_points and "shoulder_r" in raw_points
                        else None
                    ),
                )
            collar_name = (
                "collar_center_outer"
                if "collar_center_outer" in points
                else "collar_center_inner"
            )
            length_origin = (
                "high_point_shoulder_center"
                if "high_point_shoulder_center" in points
                else collar_name
            )
            if length_origin in points and "hem_center" in points:
                raw_points = observed_landmarks_by_piece.get(piece_name, {})
                raw_origin = (
                    "high_point_shoulder_center"
                    if "high_point_shoulder_center" in raw_points
                    else collar_name
                )
                add_measurement_check(
                    "body_length",
                    _distance(points[length_origin], points["hem_center"]),
                    f"{view_name}_body_length",
                    view_name,
                    raw_observed_mm=(
                        _distance(raw_points[raw_origin], raw_points["hem_center"])
                        if raw_origin in raw_points and "hem_center" in raw_points
                        else None
                    ),
                )
            if "armpit_l" in points and "armpit_r" in points:
                raw_points = observed_landmarks_by_piece.get(piece_name, {})
                add_measurement_check(
                    "flat_chest_width",
                    _distance(points["armpit_l"], points["armpit_r"]),
                    f"{view_name}_underarm_width",
                    view_name,
                    raw_observed_mm=(
                        _distance(raw_points["armpit_l"], raw_points["armpit_r"])
                        if "armpit_l" in raw_points and "armpit_r" in raw_points
                        else None
                    ),
                )

        for side, piece_name in (
            ("left", "left_sleeve"),
            ("right", "right_sleeve"),
        ):
            points = transformed_landmarks_by_piece.get(piece_name, {})
            shoulder_name = "shoulder_l" if side == "left" else "shoulder_r"
            cuff_name = "cuff_l" if side == "left" else "cuff_r"
            cuff_inner_name = "cuff_l_inner" if side == "left" else "cuff_r_inner"
            if all(name in points for name in (
                shoulder_name, cuff_name, cuff_inner_name
            )):
                cuff_center = (
                    (points[cuff_name][0] + points[cuff_inner_name][0]) / 2.0,
                    (points[cuff_name][1] + points[cuff_inner_name][1]) / 2.0,
                )
                raw_points = observed_landmarks_by_piece.get(piece_name, {})
                raw_cuff_center = (
                    (
                        raw_points[cuff_name][0] + raw_points[cuff_inner_name][0]
                    ) / 2.0,
                    (
                        raw_points[cuff_name][1] + raw_points[cuff_inner_name][1]
                    ) / 2.0,
                ) if cuff_name in raw_points and cuff_inner_name in raw_points else None
                add_measurement_check(
                    "sleeve_length",
                    _distance(points[shoulder_name], cuff_center),
                    f"{side}_shoulder_to_cuff_chord",
                    "front",
                    raw_observed_mm=(
                        _distance(raw_points[shoulder_name], raw_cuff_center)
                        if shoulder_name in raw_points and raw_cuff_center is not None
                        else None
                    ),
                )

        required_measurement_names = {"flat_chest_width", "body_length"}
        provided_measurements = set(measurements_mm or {})
        checked_measurement_names = {
            item["measurement_name"] for item in measurement_checks
        }
        check_counts = {
            name: sum(
                item["measurement_name"] == name
                for item in measurement_checks
            )
            for name in sorted(provided_measurements | required_measurement_names)
        }
        missing_measurements = sorted(
            required_measurement_names - provided_measurements
        )
        missing_geometry_checks = sorted(
            name
            for name in provided_measurements
            if name in {
                "flat_chest_width", "body_length", "shoulder_width", "sleeve_length"
            }
            and check_counts.get(name, 0) < 2
        )
        measurement_status = (
            "not_evaluated"
            if not measurements_mm
            else (
                "passed"
                if (
                    not missing_measurements
                    and not missing_geometry_checks
                    and required_measurement_names.issubset(checked_measurement_names)
                    and all(
                        item["status"] == "within_tolerance"
                        for item in measurement_checks
                    )
                )
                else "review_required"
            )
        )
        measurement_validation = {
            "tolerance": self.measurement_tolerance,
            "status": measurement_status,
            "provisional_check_count": sum(
                item["status"] == "provisional"
                for item in measurement_checks
            ),
            "diagnostic_mismatch_count": sum(
                item["diagnostic_status"] == "mismatch"
                for item in measurement_checks
            ),
            "normalized_diagnostic_mismatch_count": sum(
                item["normalized_diagnostic_status"] == "mismatch"
                for item in measurement_checks
            ),
            "normalization_adjustment_count": sum(
                item["normalization_applied"]
                for item in measurement_checks
            ),
            "all_checked_dimensions_compatible": (
                measurement_status == "passed"
            ),
            "missing_measurements": missing_measurements,
            "missing_geometry_checks": missing_geometry_checks,
            "geometry_check_counts": check_counts,
            "checks": measurement_checks,
            "note": (
                "Flat chest width and body length establish each view's affine scale. "
                "Shoulder width and sleeve length drive bounded local geometry normalization. "
                "Each check retains the pre-adjustment observed value, normalized value and "
                "remaining difference. Sleeve length currently uses a straight shoulder-to-cuff "
                "centre chord because the input contract does not yet declare a measurement path. "
                "Non-flat-lay comparisons and any adjusted geometry remain provisional."
            ),
        }

        alignment_summaries = [
            {
                "piece_name": geometry.piece_name,
                "side": geometry.alignment_diagnostics.side,
                "method": geometry.alignment_diagnostics.method,
                "fit_space": geometry.alignment_diagnostics.fit_space,
                "rms_residual_px": geometry.alignment_diagnostics.rms_residual_px,
                "max_residual_px": geometry.alignment_diagnostics.max_residual_px,
                "largest_residual_landmark": (
                    geometry.alignment_diagnostics.largest_residual_landmark
                ),
            }
            for geometry in geometries
            if geometry.alignment_diagnostics is not None
        ]

        return {
            "schema_version": 1,
            "profile_name": reconstruction.profile_name,
            "units": "mm",
            "coordinate_system": {
                "x": "panel_local_transverse",
                "y": "panel_local_longitudinal",
                "source": (
                    "measurement_normalized_image_geometry"
                    if all(
                        estimate.status == "measurement_normalized"
                        for estimate in calibration.views.values()
                    )
                    else "calibrated_image_geometry"
                ),
            },
            "physical_scale": {
                "status": (
                    "measurement_normalized"
                    if all(
                        estimate.status == "measurement_normalized"
                        for estimate in calibration.views.values()
                    )
                    else "calibrated" if calibration.is_calibrated
                    else "affine_estimated"
                ),
                "calibration_method": (
                    "finished_measurement_and_mannequin_frame_identity"
                    if all(
                        estimate.status == "measurement_normalized"
                        for estimate in calibration.views.values()
                    )
                    else "two_axis_affine"
                ),
                "independently_validated": calibration.is_calibrated,
                "front_pixels_per_mm": calibration.views["front"].pixels_per_mm,
                "back_pixels_per_mm": calibration.views["back"].pixels_per_mm,
                "front_horizontal_pixels_per_mm": calibration.views["front"].horizontal_pixels_per_mm,
                "front_vertical_pixels_per_mm": calibration.views["front"].vertical_pixels_per_mm,
                "back_horizontal_pixels_per_mm": calibration.views["back"].horizontal_pixels_per_mm,
                "back_vertical_pixels_per_mm": calibration.views["back"].vertical_pixels_per_mm,
                "front_pixel_to_mm_matrix": [
                    list(row) for row in calibration.views["front"].pixel_to_mm_matrix
                ],
                "back_pixel_to_mm_matrix": [
                    list(row) for row in calibration.views["back"].pixel_to_mm_matrix
                ],
                "front_reference_count": calibration.views["front"].reference_count,
                "back_reference_count": calibration.views["back"].reference_count,
                "front_axis_reference_counts": {
                    "horizontal": calibration.views["front"].horizontal_reference_count,
                    "vertical": calibration.views["front"].vertical_reference_count,
                },
                "back_axis_reference_counts": {
                    "horizontal": calibration.views["back"].horizontal_reference_count,
                    "vertical": calibration.views["back"].vertical_reference_count,
                },
                "note": (
                    "The normalized images already use 1px per millimetre, fixed "
                    "from finished-garment measurements and mannequin height before "
                    "second-pass landmark detection. Pattern geometry uses an identity "
                    "pixel-to-mm transform; HRNet landmarks define shape, not global scale."
                    if all(
                        estimate.status == "measurement_normalized"
                        for estimate in calibration.views.values()
                    )
                    else (
                        "A two-axis affine transform maps horizontal and vertical "
                        "references into millimetres. With one reference per axis "
                        "this is an affine estimate, not an independently validated "
                        "physical scale. At least two consistent measurements per "
                        "axis are required for validation."
                    )
                ),
            },
            "pieces": piece_documents,
            "view_alignment_diagnostics": {
                "method": "six_point_rigid_per_view_mm",
                "fit_space": "per_view_mm_from_references",
                "source_view": "back",
                "target_view": "front",
                "residual_units": "front_image_pixels",
                "diagnostic_stage": "pre_measurement_normalization",
                "fit_residual_caveat": (
                    "Each view is mapped through its own physical calibration before "
                    "a proper rigid registration. Registration cannot add scale or shear. "
                    "Residuals are measured on the same six correspondences used to fit "
                    "the rigid transform, so they are not independent validation. "
                    "They describe the observed geometry before measurement-constrained "
                    "local normalization; post-normalization edge compatibility is reported "
                    "separately by sewing_validation."
                ),
                "sleeves": alignment_summaries,
            },
            "seams": seam_documents,
            "sewing_validation": {
                "tolerance": self.seam_length_tolerance,
                "all_seams_compatible": all_seams_compatible,
                "provisional_seam_count": provisional_seam_count,
                "shared_inference_seam_count": shared_inference_seam_count,
                "diagnostic_mismatch_count": diagnostic_mismatch_count,
                "length_compatibility_passed": all_seams_compatible,
                "sewing_ready": False,
                "readiness_status": "not_verified",
                "readiness_reasons": [
                    "Edge-length compatibility does not verify seam shape, sewing topology, "
                    "allowances, fabric behavior, or a sewn 3D assembly."
                ],
                "checks": seam_checks,
            },
            "measurement_validation": measurement_validation,
            "measurement_normalization": measurement_normalization,
            "geometry_provenance": {
                "observed_edge_count": sum(
                    1
                    for geometry in geometries
                    for edge_name, _ in geometry.edges
                    if (
                        edge_name not in geometry.inferred_edges
                        and edge_name not in geometry.provisional_edges
                        and (
                            source_types_by_view is None
                            or source_types_by_view.get(
                                edge_definitions[edge_name].source_view
                            ) in (None, "flat_lay")
                        )
                    )
                ),
                "catalog_reference_edge_count": sum(
                    1
                    for geometry in geometries
                    for edge_name, _ in geometry.edges
                    if (
                        edge_name not in geometry.inferred_edges
                        and edge_name not in geometry.provisional_edges
                        and source_types_by_view is not None
                        and source_types_by_view.get(
                            edge_definitions[edge_name].source_view
                        ) == "catalog_product_image"
                    )
                ),
                "synthetic_estimated_edge_count": sum(
                    1
                    for geometry in geometries
                    for edge_name, _ in geometry.edges
                    if (
                        edge_name not in geometry.inferred_edges
                        and edge_name not in geometry.provisional_edges
                        and source_types_by_view is not None
                        and source_types_by_view.get(
                            edge_definitions[edge_name].source_view
                        ) == "synthetic_estimated"
                    )
                ),
                "inferred_edge_count": inferred_edge_count,
                "provisional_edge_count": sum(
                    len(geometry.provisional_edges) for geometry in geometries
                ),
                "confidence_policy": (
                    "Raw detector confidence is reported only for observed edge endpoints. "
                    "It is not a calibrated probability of complete edge accuracy. "
                    "Construction-inferred curves remain unscored and explicitly identified."
                ),
            },
            "inferred_edge_count": inferred_edge_count,
            "requires_visual_review": (
                inferred_edge_count > 0
                or any(geometry.provisional_edges for geometry in geometries)
                or not all_seams_compatible
                or (
                    not calibration.is_calibrated
                    and not all(
                        estimate.status == "measurement_normalized"
                        for estimate in calibration.views.values()
                    )
                )
                or measurement_status != "passed"
                or bool(measurement_normalization["adjustments"])
                or bool(measurement_normalization["skipped_constraints"])
            ),
        }


def save_image_guided_pattern_document(
    reconstruction: GarmentReconstruction,
    construction: GarmentConstruction,
    references: tuple[ViewScaleReference, ...],
    output_path: str | Path,
    *,
    calibration_tolerance: float = 0.05,
    seam_length_tolerance: float = 0.15,
) -> Path:
    """Build and atomically save a calibrated image-guided pattern document."""

    document = ImageGuidedPatternBridge(
        calibration_tolerance=calibration_tolerance,
        seam_length_tolerance=seam_length_tolerance,
    ).build_document(
        reconstruction,
        construction,
        references,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


__all__ = [
    "ImageGuidedPatternBridge",
    "save_image_guided_pattern_document",
]
