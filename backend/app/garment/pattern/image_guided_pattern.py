"""Create an initial physical 2D outline from a prepared GarmentInstance.

This first version converts the real front/back silhouette contours into
centimetre-scale outline pieces. It deliberately does not infer or fabricate
internal panel cuts, separate sleeves, sewing edges, or openings.
"""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from ..garment_panel.garment_instance import GarmentInstance, GarmentPanelInstance
from .pattern_types import GarmentPattern, PatternEdge, PatternPiece

_CM_PER_UNIT = {
    "mm": 0.1,
    "cm": 1.0,
    "m": 100.0,
    "in": 2.54,
}


class ImageGuidedPatternGenerator:
    """Generate front/back outline pieces from an image-derived garment instance.

    Required measurements:
        chest: full garment chest circumference.
        length: garment length from shoulder level to bottom hem.

    The front-view underarm landmark distance is treated as the flat front
    chest width (half the full circumference). The image's shoulder-to-hem
    contour height is calibrated to the supplied garment length.

    This is an initial image-guided geometry stage, not a finished sewing
    pattern. It produces two outline pieces and leaves seam topology empty.
    """

    PROFILE_NAME = "short_sleeve_shirt"
    REQUIRED_LANDMARKS = (
        "shoulder_l",
        "shoulder_r",
        "armpit_l",
        "armpit_r",
    )

    def __init__(self, *, contour_epsilon: float = 1.5) -> None:
        if not isfinite(contour_epsilon) or contour_epsilon < 0:
            raise ValueError("contour_epsilon must be a finite non-negative number.")
        self.contour_epsilon = contour_epsilon

    def generate(self, garment: GarmentInstance) -> GarmentPattern:
        if garment.profile.name != self.PROFILE_NAME:
            raise ValueError(
                f"Expected profile '{self.PROFILE_NAME}', "
                f"received '{garment.profile.name}'."
            )

        chest_cm = self._measurement_cm(garment, "chest")
        length_cm = self._measurement_cm(garment, "length")

        pieces: list[PatternPiece] = []
        for view in ("front", "back"):
            panel = garment.panels[view]
            mapped = self._map_profile_landmarks(garment, panel, view)
            panel.mapped_landmarks = mapped
            pieces.append(
                self._build_outline_piece(
                    panel=panel,
                    view=view,
                    mapped_landmarks=mapped,
                    chest_cm=chest_cm,
                    length_cm=length_cm,
                )
            )

        return GarmentPattern(
            profile_name=garment.profile.name,
            pieces=tuple(pieces),
            # Seam/opening edge segmentation is the next stage. Do not invent
            # edge references while each piece is still one continuous outline.
            seams=(),
            openings=(),
            unit="cm",
        )

    @staticmethod
    def _measurement_cm(garment: GarmentInstance, name: str) -> float:
        aliases = {
            "chest": ("chest", "chest_circumference"),
            "length": ("length", "body_length", "garment_length"),
        }
        value = next(
            (garment.measurements[key] for key in aliases[name]
             if key in garment.measurements),
            None,
        )
        if value is None:
            raise ValueError(
                f"Missing required garment measurement '{name}'. "
                f"Accepted keys: {aliases[name]}"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Measurement '{name}' must be numeric.")
        value = float(value)
        if not isfinite(value) or value <= 0:
            raise ValueError(f"Measurement '{name}' must be finite and positive.")
        return value * _CM_PER_UNIT[garment.measurement_unit]

    @staticmethod
    def _map_profile_landmarks(
        garment: GarmentInstance,
        panel: GarmentPanelInstance,
        view: str,
    ) -> dict[str, dict[str, Any]]:
        """Apply the profile's detector-ID mappings to this view's predictions."""

        detected_by_id = {
            int(item["landmark_id"]): item
            for item in panel.landmarks_in_boundary_space
        }
        mapped: dict[str, dict[str, Any]] = {}

        for mapping in garment.profile.landmark_mappings:
            if (
                mapping.garmentiq_class != garment.garmentiq_class
                or mapping.view != view
                or mapping.fitted_name is None
            ):
                continue

            detected = detected_by_id.get(mapping.landmark_id)
            if detected is None:
                continue

            mapped[mapping.fitted_name] = {
                "landmark_id": mapping.landmark_id,
                "garmentiq_name": mapping.garmentiq_name,
                "x": float(detected["x"]),
                "y": float(detected["y"]),
                "confidence": float(detected["confidence"]),
                "mapping_status": mapping.status,
            }

        missing = [name for name in ImageGuidedPatternGenerator.REQUIRED_LANDMARKS
                   if name not in mapped]
        if missing:
            raise ValueError(
                f"Cannot calibrate {view} outline; profile mappings did not "
                f"produce required landmarks: {', '.join(missing)}."
            )

        return mapped

    def _build_outline_piece(
        self,
        *,
        panel: GarmentPanelInstance,
        view: str,
        mapped_landmarks: dict[str, dict[str, Any]],
        chest_cm: float,
        length_cm: float,
    ) -> PatternPiece:
        if not panel.boundary.components:
            raise ValueError(f"No silhouette components found for {view} view.")

        # The boundary extractor sorts components by area; use the largest
        # connected component as the primary garment silhouette for this MVP.
        contour = panel.boundary.components[0].outer_contour
        contour = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
        simplified = cv2.approxPolyDP(
            contour,
            epsilon=self.contour_epsilon,
            closed=True,
        ).reshape(-1, 2)

        if len(simplified) < 3:
            raise ValueError(f"The {view} silhouette has fewer than three vertices.")

        left_armpit = mapped_landmarks["armpit_l"]
        right_armpit = mapped_landmarks["armpit_r"]
        shoulder_left = mapped_landmarks["shoulder_l"]
        shoulder_right = mapped_landmarks["shoulder_r"]

        chest_pixel_width = abs(right_armpit["x"] - left_armpit["x"])
        if chest_pixel_width <= 1e-6:
            raise ValueError(f"Invalid armpit span in {view} landmark coordinates.")

        shoulder_y = (shoulder_left["y"] + shoulder_right["y"]) / 2.0
        hem_y = float(np.max(simplified[:, 1]))
        body_pixel_length = hem_y - shoulder_y
        if body_pixel_length <= 1e-6:
            raise ValueError(f"Invalid shoulder-to-hem height in {view} silhouette.")

        # A flat front/back view represents approximately half the full chest
        # circumference. X and Y are calibrated independently to the supplied
        # physical garment measurements.
        half_chest_cm = chest_cm / 2.0
        scale_x = half_chest_cm / chest_pixel_width
        scale_y = length_cm / body_pixel_length
        x_origin = (left_armpit["x"] + right_armpit["x"]) / 2.0

        def to_pattern_point(x: float, y: float) -> tuple[float, float]:
            return (
                float((x - x_origin) * scale_x + half_chest_cm / 2.0),
                float((y - shoulder_y) * scale_y),
            )

        points = [to_pattern_point(float(x), float(y)) for x, y in simplified]
        # Drop consecutive duplicate vertices caused by contour simplification.
        deduplicated: list[tuple[float, float]] = []
        for point in points:
            if not deduplicated or not np.allclose(point, deduplicated[-1], atol=1e-7):
                deduplicated.append(point)
        if len(deduplicated) < 3:
            raise ValueError(f"The simplified {view} outline is degenerate.")

        # PatternEdge's polyline stores the complete contour as one closed edge.
        first = deduplicated[0]
        remainder = tuple(deduplicated[1:])
        outline_edge = PatternEdge(
            name="outer_silhouette",
            start=first,
            end=first,
            curve_type="polyline",
            control_points=remainder,
        )

        pattern_landmarks = {
            name: to_pattern_point(float(item["x"]), float(item["y"]))
            for name, item in mapped_landmarks.items()
        }

        return PatternPiece(
            name=f"{view}_outline",
            boundary=(outline_edge,),
            landmarks=pattern_landmarks,
        )


__all__ = ["ImageGuidedPatternGenerator"]
