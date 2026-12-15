"""Export reconstructed panel geometry and sewing topology for Blender."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..garment_config.garment_types import GarmentConstruction
from .coordinate_calibration import CoordinateCalibrationReport
from .panel_geometry_reconstruction import PatternPieceGeometry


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
        json.dumps(document, indent=2, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


__all__ = [
    "build_pattern_geometry_document",
    "save_pattern_geometry_document",
]
