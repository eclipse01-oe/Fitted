"""Export calibrated image-derived shirt panels for physical pattern inspection.

This bridge converts the four image-reconstructed panels from processed-image
pixels into a shared millimetre-based pattern document. It does not claim that
an image-derived outline is production-ready: every sewing edge is measured
and reported before the document is marked ready for downstream assembly.
"""

from __future__ import annotations

import json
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
from .reconstruction_types import GarmentReconstruction, Point2D


PointTransform = Callable[[Point2D], Point2D]


def _polyline_length(points: tuple[Point2D, ...]) -> float:
    return sum(
        hypot(end[0] - start[0], end[1] - start[1])
        for start, end in zip(points, points[1:])
    )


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
    # PatternPanelGeometryReconstructor aligns both sleeve views into front
    # image coordinates, so one front-view scale applies to the entire piece.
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
        self.seam_length_tolerance = seam_length_tolerance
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
    ) -> dict[str, Any]:
        """Build a physical-scale document and report every sewing-edge pair.

        Each view requires at least one horizontal and one vertical physical
        reference. This defines a two-axis affine transform. Repeated references
        on each axis independently validate that transform.
        """

        calibration = self.calibrator.calibrate(reconstruction, references)
        if not calibration.has_transform:
            problems = []
            for view_name in ("front", "back"):
                estimate = calibration.views[view_name]
                if not estimate.has_transform:
                    details = "; ".join(estimate.issues) or "insufficient references"
                    problems.append(f"{view_name}: {details}")
            raise ValueError(
                "Image-derived pattern export requires usable horizontal/vertical "
                "affine transforms for both views. " + " ".join(problems)
            )

        self._validate_reference_direction_diversity(
            reconstruction,
            references,
        )

        geometries = self.panel_reconstructor.reconstruct(
            reconstruction,
            construction,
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
                edge_documents.append(
                    {
                        "name": edge_name,
                        "role": definition.role,
                        "points": [list(point) for point in physical_points],
                        "inferred": edge_name in geometry.inferred_edges,
                    }
                )

            piece_documents.append(
                {
                    "name": geometry.piece_name,
                    "kind": geometry.kind,
                    "source_views": list(geometry.source_views),
                    "coordinate_space": "physical_pattern_mm",
                    "outline": outline,
                    "edges": edge_documents,
                    "inferred_edges": list(geometry.inferred_edges),
                    "scale_source_view": normalization["source_view"],
                    "normalization": normalization,
                }
            )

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
            status = (
                "within_tolerance"
                if relative_difference <= self.seam_length_tolerance
                else "mismatch"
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
                }
            )

        all_seams_compatible = all(
            item["status"] == "within_tolerance"
            for item in seam_checks
        )
        inferred_edge_count = sum(
            len(geometry.inferred_edges)
            for geometry in geometries
        )

        return {
            "schema_version": 1,
            "profile_name": reconstruction.profile_name,
            "units": "mm",
            "coordinate_system": {
                "x": "panel_local_transverse",
                "y": "panel_local_longitudinal",
                "source": "calibrated_image_geometry",
            },
            "physical_scale": {
                "status": (
                    "calibrated" if calibration.is_calibrated
                    else "affine_estimated"
                ),
                "calibration_method": "two_axis_affine",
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
                    "A two-axis affine transform maps horizontal and vertical "
                    "references into millimetres. With one reference per axis "
                    "this is an affine estimate, not an independently validated "
                    "physical scale. At least two consistent measurements per "
                    "axis are required for validation."
                ),
            },
            "pieces": piece_documents,
            "seams": seam_documents,
            "sewing_validation": {
                "tolerance": self.seam_length_tolerance,
                "all_seams_compatible": all_seams_compatible,
                "sewing_ready": all_seams_compatible,
                "checks": seam_checks,
            },
            "inferred_edge_count": inferred_edge_count,
            "requires_visual_review": (
                inferred_edge_count > 0
                or not all_seams_compatible
                or not calibration.is_calibrated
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
