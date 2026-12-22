"""Export image-reconstructed and measurement-driven patterns to Blender."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..garment_config.garment_types import GarmentConstruction
from .coordinate_calibration import CoordinateCalibrationReport
from .panel_geometry_reconstruction import PatternPieceGeometry
from .pattern_types import GarmentPattern, PatternEdge


def build_pattern_geometry_document(
    geometries: tuple[PatternPieceGeometry, ...],
    construction: GarmentConstruction,
    *,
    profile_name: str,
    calibration: CoordinateCalibrationReport | None = None,
) -> dict[str, Any]:
    """Build a portable pattern document in pixels or validated millimetres.

    No physical scale is inferred from image dimensions. A calibrated export
    requires validated front and back scale estimates.
    """
    if not profile_name:
        raise ValueError("profile_name cannot be empty.")
    if not geometries:
        raise ValueError("At least one reconstructed pattern piece is required.")

    calibrated = calibration is not None
    if calibrated and not calibration.is_calibrated:
        statuses = {
            view: calibration.views[view].status
            for view in ("front", "back")
        }
        raise ValueError(
            "Cannot export millimetre geometry until both views are calibrated; "
            f"received {statuses}."
        )

    edge_definitions = {edge.name: edge for edge in construction.edges}
    seam_documents = []
    piece_edge_names = {
        geometry.piece_name: set(geometry.edge_map)
        for geometry in geometries
    }

    for seam in construction.seams:
        edge_a = edge_definitions[seam.edge_a]
        edge_b = edge_definitions[seam.edge_b]
        if (
            edge_a.name not in piece_edge_names.get(edge_a.piece_name, set())
            or edge_b.name not in piece_edge_names.get(edge_b.piece_name, set())
        ):
            raise ValueError(
                f"Seam '{seam.name}' references geometry that is missing "
                "from the reconstructed panel pieces."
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

    piece_documents = []
    for geometry in geometries:
        source_view = (
            "front"
            if geometry.kind == "sleeve"
            else geometry.source_views[0]
        )
        pixels_per_mm = None
        if calibrated:
            estimate = calibration.views[source_view]
            pixels_per_mm = estimate.pixels_per_mm
            if pixels_per_mm is None or pixels_per_mm <= 0:
                raise ValueError(
                    f"The calibrated {source_view} scale is invalid."
                )

        def convert(point: tuple[float, float]) -> list[float]:
            if pixels_per_mm is None:
                return [float(point[0]), float(point[1])]
            return [
                float(point[0] / pixels_per_mm),
                float(point[1] / pixels_per_mm),
            ]

        edge_documents = []
        for edge_name, points in geometry.edges:
            definition = edge_definitions.get(edge_name)
            if definition is None:
                raise ValueError(
                    f"Reconstructed edge '{edge_name}' is absent from construction."
                )
            edge_documents.append(
                {
                    "name": edge_name,
                    "role": definition.role,
                    "points": [convert(point) for point in points],
                    "inferred": edge_name in geometry.inferred_edges,
                    "provisional": edge_name in geometry.provisional_edges,
                    "geometry_source": dict(geometry.edge_sources).get(
                        edge_name, definition.geometry_source
                    ),
                }
            )

        piece_documents.append(
            {
                "name": geometry.piece_name,
                "kind": geometry.kind,
                "source_views": list(geometry.source_views),
                "coordinate_space": geometry.coordinate_space,
                "outline": [convert(point) for point in geometry.outline],
                "edges": edge_documents,
                "inferred_edges": list(geometry.inferred_edges),
                "provisional_edges": list(geometry.provisional_edges),
                "scale_source_view": source_view,
            }
        )

    return {
        "schema_version": 1,
        "profile_name": profile_name,
        "units": "mm" if calibrated else "px",
        "coordinate_system": {
            "x": "right",
            "y": "down",
            "source": "processed_image_pixels",
        },
        "physical_scale": (
            {
                "status": "calibrated",
                "front_pixels_per_mm": calibration.views["front"].pixels_per_mm,
                "back_pixels_per_mm": calibration.views["back"].pixels_per_mm,
                "note": "Millimetres derived from validated per-view references.",
            }
            if calibrated
            else {
                "status": "not_calibrated",
                "note": (
                    "Coordinates remain image pixels. Blender preview may use "
                    "a display-only scale; do not treat it as garment dimensions."
                ),
            }
        ),
        "pieces": piece_documents,
        "seams": seam_documents,
    }



_PATTERN_UNIT_TO_MM = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
}


def _pattern_edge_role(edge_name: str, piece_name: str) -> str:
    """Map physical pattern edge names to the roles used by the Blender layout."""
    if piece_name == "sleeve":
        if edge_name in {"front_sleeve_cap", "back_sleeve_cap"}:
            return "sleeve_cap"
        if edge_name == "sleeve_hem":
            return "cuff"
        if "underarm_seam" in edge_name:
            return "underarm_seam"

    if "armhole" in edge_name:
        return "armhole"
    if "neckline" in edge_name:
        return "neckline"
    if "shoulder" in edge_name:
        return "shoulder"
    if "side_seam" in edge_name:
        return "side_seam"
    if edge_name in {"hem", "sleeve_hem"}:
        return "hem"
    return "boundary"


def _sample_pattern_edge(
    edge: PatternEdge,
    *,
    curve_samples: int,
) -> list[list[float]]:
    """Sample a line, polyline or Bézier edge for Blender guide curves."""
    if edge.curve_type == "line":
        points = (edge.start, edge.end)
    elif edge.curve_type == "polyline":
        points = (edge.start, *edge.control_points, edge.end)
    else:
        sampled = []
        for index in range(curve_samples + 1):
            t = index / curve_samples
            one_minus_t = 1.0 - t
            if edge.curve_type == "quadratic_bezier":
                control = edge.control_points[0]
                point = (
                    one_minus_t**2 * edge.start[0]
                    + 2.0 * one_minus_t * t * control[0]
                    + t**2 * edge.end[0],
                    one_minus_t**2 * edge.start[1]
                    + 2.0 * one_minus_t * t * control[1]
                    + t**2 * edge.end[1],
                )
            elif edge.curve_type == "cubic_bezier":
                control_1, control_2 = edge.control_points
                point = (
                    one_minus_t**3 * edge.start[0]
                    + 3.0 * one_minus_t**2 * t * control_1[0]
                    + 3.0 * one_minus_t * t**2 * control_2[0]
                    + t**3 * edge.end[0],
                    one_minus_t**3 * edge.start[1]
                    + 3.0 * one_minus_t**2 * t * control_1[1]
                    + 3.0 * one_minus_t * t**2 * control_2[1]
                    + t**3 * edge.end[1],
                )
            else:
                raise ValueError(
                    f"Unsupported pattern curve type: {edge.curve_type}."
                )
            sampled.append(point)
        points = tuple(sampled)

    return [[float(point[0]), float(point[1])] for point in points]


def build_garment_pattern_document(
    pattern: GarmentPattern,
    *,
    curve_samples: int = 48,
) -> dict[str, Any]:
    """Build the existing Blender interchange schema from a physical pattern.

    The pattern's source unit is converted to millimetres. Each mesh outline
    uses the cutting boundary; named edge guides retain the stitch-line paths.
    This keeps the measurement-driven sewing pattern compatible with the
    existing Blender importer without changing the image-reconstruction export.
    """
    if curve_samples < 2:
        raise ValueError("curve_samples must be at least 2.")
    if pattern.unit not in _PATTERN_UNIT_TO_MM:
        raise ValueError(f"Unsupported pattern unit: {pattern.unit!r}.")

    unit_to_mm = _PATTERN_UNIT_TO_MM[pattern.unit]

    def convert(point: tuple[float, float]) -> list[float]:
        return [
            float(point[0] * unit_to_mm),
            float(point[1] * unit_to_mm),
        ]

    piece_documents = []
    for piece in pattern.pieces:
        if len(piece.cut_boundary) < 4:
            raise ValueError(
                f"Pattern piece '{piece.name}' has no generated cutting boundary. "
                "Apply seam allowances before exporting to Blender."
            )
        if piece.cut_boundary[0] != piece.cut_boundary[-1]:
            raise ValueError(
                f"Cutting boundary for '{piece.name}' must be explicitly closed."
            )

        # Blender's mesh builder expects a polygon loop without a duplicated
        # final vertex. The edge guide below retains the closing point.
        cut_outline = piece.cut_boundary[:-1]
        if len(cut_outline) < 3:
            raise ValueError(
                f"Cutting boundary for '{piece.name}' has fewer than three vertices."
            )

        edge_documents = []
        for edge in piece.boundary:
            edge_documents.append(
                {
                    "name": edge.name,
                    "role": _pattern_edge_role(edge.name, piece.name),
                    "points": [
                        convert(tuple(point))
                        for point in _sample_pattern_edge(
                            edge,
                            curve_samples=curve_samples,
                        )
                    ],
                    "inferred": False,
                }
            )

        edge_documents.append(
            {
                "name": "cut_line",
                "role": "cut_line",
                "points": [convert(point) for point in piece.cut_boundary],
                "inferred": False,
            }
        )

        piece_documents.append(
            {
                "name": piece.name,
                "kind": "sleeve" if piece.name == "sleeve" else "bodice",
                "source_views": ["measurement_profile"],
                "coordinate_space": f"physical_pattern_{pattern.unit}",
                "outline": [convert(point) for point in cut_outline],
                "edges": edge_documents,
                "inferred_edges": [],
                "scale_source_view": "measurement_profile",
                "cut_quantity": piece.cut_quantity,
                "seam_allowances_mm": {
                    name: float(value * unit_to_mm)
                    for name, value in piece.seam_allowances.items()
                },
            }
        )

    seam_documents = [
        {
            "name": seam.name,
            "type": "seam",
            "edge_a": {
                "piece": seam.edge_a.piece_name,
                "name": seam.edge_a.edge_name,
            },
            "edge_b": {
                "piece": seam.edge_b.piece_name,
                "name": seam.edge_b.edge_name,
            },
            "reverse_b": seam.reverse_b,
        }
        for seam in pattern.seams
    ]

    opening_documents = [
        {
            "name": opening.name,
            "edge": {
                "piece": opening.edge.piece_name,
                "name": opening.edge.edge_name,
            },
        }
        for opening in pattern.openings
    ]

    return {
        "schema_version": 1,
        "profile_name": pattern.profile_name,
        "units": "mm",
        "coordinate_system": {
            "x": "right",
            "y": "down",
            "source": "measurement_driven_physical_pattern",
        },
        "physical_scale": {
            "status": "pattern_unit_conversion",
            "source_unit": pattern.unit,
            "target_unit": "mm",
            "note": (
                "Coordinates were converted from the pattern's declared unit. "
                "This does not claim that the source baseline was independently "
                "validated against a physical garment."
            ),
        },
        "pieces": piece_documents,
        "seams": seam_documents,
        "openings": opening_documents,
    }


def save_garment_pattern_document(
    pattern: GarmentPattern,
    output_path: str | Path,
    *,
    curve_samples: int = 48,
) -> Path:
    """Write a measurement-driven pattern handoff JSON for Blender."""
    document = build_garment_pattern_document(
        pattern,
        curve_samples=curve_samples,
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


def save_pattern_geometry_document(
    geometries: tuple[PatternPieceGeometry, ...],
    construction: GarmentConstruction,
    output_path: str | Path,
    *,
    profile_name: str,
    calibration: CoordinateCalibrationReport | None = None,
) -> Path:
    """Write a Blender handoff JSON file and return its exact path."""
    document = build_pattern_geometry_document(
        geometries,
        construction,
        profile_name=profile_name,
        calibration=calibration,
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
    "build_pattern_geometry_document",
    "save_pattern_geometry_document",
    "build_garment_pattern_document",
    "save_garment_pattern_document",
]
