"""Load and validate manually traced armhole paths.

Annotations are sampled polylines in the processed-image coordinate space.
They are separate from detector landmarks and are shared by each bodice/
sleeve edge pair belonging to the same physical armhole seam.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path

from ..garment_config.garment_types import GarmentConstruction, GarmentView
from .reconstruction_types import (
    GarmentReconstruction,
    Point2D,
)

ANNOTATION_SCHEMA_VERSION = 1
ARMHOLE_SEAM_TYPE = "armhole"
ANNOTATION_ENDPOINT_TOLERANCE_PX = 12.0


@dataclass(frozen=True)
class ManualArmholeAnnotation:
    """One human-traced armhole seam in one source view."""

    seam_name: str
    view: GarmentView
    start_landmark: str
    end_landmark: str
    points: tuple[Point2D, ...]

    def __post_init__(self) -> None:
        if not self.seam_name or not self.start_landmark or not self.end_landmark:
            raise ValueError("Armhole annotations require a seam and endpoint names.")
        if self.start_landmark == self.end_landmark:
            raise ValueError("Armhole annotation endpoints must be distinct.")
        if self.view not in ("front", "back"):
            raise ValueError(f"Unsupported armhole annotation view: {self.view!r}.")
        if len(self.points) < 3:
            raise ValueError("An armhole annotation requires at least three points.")
        for point in self.points:
            if len(point) != 2 or not all(isfinite(value) for value in point):
                raise ValueError(f"Armhole annotation contains an invalid point: {point}.")


def load_armhole_annotations(
    path: str | Path,
    *,
    reconstruction: GarmentReconstruction,
    construction: GarmentConstruction,
) -> dict[str, ManualArmholeAnnotation]:
    """Load annotation JSON and validate profile, seam identity, and endpoints.

    The first and last points are snapped to the detector's shoulder/armpit
    anchors only when the annotation is already within a small endpoint
    tolerance. Interior user-traced points are preserved.
    """
    annotation_path = Path(path).expanduser()
    try:
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OSError(f"Could not read armhole annotation file: {annotation_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid armhole annotation JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Armhole annotation file must contain a JSON object.")
    if payload.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported armhole annotation schema version: {payload.get('schema_version')!r}."
        )
    if payload.get("profile_name") != reconstruction.profile_name:
        raise ValueError(
            "Armhole annotation profile does not match the reconstruction: "
            f"{payload.get('profile_name')!r} != {reconstruction.profile_name!r}."
        )

    source_names = payload.get("source_images")
    if source_names is not None:
        if not isinstance(source_names, dict):
            raise ValueError("The source_images field must be an object.")
        for view in ("front", "back"):
            source_image = getattr(reconstruction.source_images, view)
            if isinstance(source_image, (str, Path)):
                expected_name = Path(source_image).name
                if source_names.get(view) != expected_name:
                    raise ValueError(
                        f"Armhole annotations were created for a different {view} image."
                    )

    seam_map = {
        seam.name: seam
        for seam in construction.seams
        if seam.seam_type == ARMHOLE_SEAM_TYPE
    }
    edge_map = {edge.name: edge for edge in construction.edges}
    raw_annotations = payload.get("annotations")
    if not isinstance(raw_annotations, dict):
        raise ValueError("Armhole annotation file requires an annotations object.")

    unknown_names = set(raw_annotations) - set(seam_map)
    if unknown_names:
        raise ValueError(
            f"Unknown armhole seam annotation(s): {sorted(unknown_names)}."
        )

    annotations: dict[str, ManualArmholeAnnotation] = {}
    for seam_name, raw_annotation in raw_annotations.items():
        if not isinstance(raw_annotation, dict):
            raise ValueError(f"Annotation '{seam_name}' must be an object.")

        seam = seam_map[seam_name]
        edge_a = edge_map[seam.edge_a]
        edge_b = edge_map[seam.edge_b]
        if edge_a.source_view != edge_b.source_view:
            raise ValueError(
                f"Armhole seam '{seam_name}' must connect edges from the same view."
            )

        view = raw_annotation.get("view")
        start_landmark = raw_annotation.get("start_landmark")
        end_landmark = raw_annotation.get("end_landmark")
        if view != edge_a.source_view:
            raise ValueError(
                f"Annotation '{seam_name}' has view {view!r}; "
                f"expected {edge_a.source_view!r}."
            )
        if len(edge_a.landmark_path) != 2 or edge_b.landmark_path != tuple(
            reversed(edge_a.landmark_path)
        ):
            raise ValueError(
                f"Armhole seam '{seam_name}' does not define reversed two-point edge paths."
            )
        expected_start, expected_end = edge_a.landmark_path
        if (start_landmark, end_landmark) != (expected_start, expected_end):
            raise ValueError(
                f"Annotation '{seam_name}' must run from "
                f"'{expected_start}' to '{expected_end}'."
            )

        raw_points = raw_annotation.get("points")
        if not isinstance(raw_points, list):
            raise ValueError(f"Annotation '{seam_name}' requires a points array.")
        try:
            points = tuple(
                (float(point[0]), float(point[1]))
                for point in raw_points
                if isinstance(point, (list, tuple)) and len(point) == 2
            )
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Annotation '{seam_name}' contains invalid points.") from exc
        if len(points) != len(raw_points):
            raise ValueError(f"Annotation '{seam_name}' contains malformed points.")
        annotation = ManualArmholeAnnotation(
            seam_name=seam_name,
            view=view,
            start_landmark=start_landmark,
            end_landmark=end_landmark,
            points=points,
        )

        geometry = reconstruction.views[view]
        anchors = geometry.geometry_landmarks
        start = anchors.get(expected_start)
        end = anchors.get(expected_end)
        if start is None or end is None:
            raise ValueError(
                f"Annotation '{seam_name}' is missing its endpoint landmarks."
            )

        start_distance = hypot(
            annotation.points[0][0] - start[0],
            annotation.points[0][1] - start[1],
        )
        end_distance = hypot(
            annotation.points[-1][0] - end[0],
            annotation.points[-1][1] - end[1],
        )
        if start_distance > ANNOTATION_ENDPOINT_TOLERANCE_PX:
            raise ValueError(
                f"Annotation '{seam_name}' starts {start_distance:.1f}px from "
                f"'{expected_start}' (limit {ANNOTATION_ENDPOINT_TOLERANCE_PX:.1f}px)."
            )
        if end_distance > ANNOTATION_ENDPOINT_TOLERANCE_PX:
            raise ValueError(
                f"Annotation '{seam_name}' ends {end_distance:.1f}px from "
                f"'{expected_end}' (limit {ANNOTATION_ENDPOINT_TOLERANCE_PX:.1f}px)."
            )

        height, width = geometry.processed_shape
        if any(
            x < 0 or y < 0 or x >= width or y >= height
            for x, y in annotation.points
        ):
            raise ValueError(
                f"Annotation '{seam_name}' has points outside the processed image."
            )

        snapped_points = (
            start,
            *annotation.points[1:-1],
            end,
        )
        annotations[seam_name] = ManualArmholeAnnotation(
            seam_name=seam_name,
            view=view,
            start_landmark=expected_start,
            end_landmark=expected_end,
            points=tuple(snapped_points),
        )

    return annotations


__all__ = [
    "ANNOTATION_SCHEMA_VERSION",
    "ANNOTATION_ENDPOINT_TOLERANCE_PX",
    "ManualArmholeAnnotation",
    "load_armhole_annotations",
]
