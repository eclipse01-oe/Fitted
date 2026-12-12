"""Create calibrated 2D garment outline pieces from a prepared garment instance.

The initial pattern stage preserves image proportions using one shared physical
scale. Chest circumference calibrates the combined front/back armpit spans;
garment length is a validation target and is not used to stretch the image.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class PatternViewCalibration:
    """Image dimensions and predicted physical dimensions for one view."""

    chest_pixel_width: float
    body_pixel_length: float
    width_cm: float
    predicted_length_cm: float
    length_error_cm: float
    length_error_percent: float
    independent_vertical_scale_cm_per_pixel: float
    distortion_percent: float


@dataclass(frozen=True)
class PatternCalibration:
    """Shared image-to-centimetre calibration and its measurement checks."""

    chest_target_cm: float
    length_target_cm: float
    total_chest_pixel_width: float
    scale_cm_per_pixel: float
    front: PatternViewCalibration
    back: PatternViewCalibration


class ImageGuidedPatternGenerator:
    """Generate front/back outline pieces from an image-derived garment instance.

    The front and back underarm spans are combined to represent the full flat
    chest circumference. A single scale is then applied to both image axes and
    both views. This preserves image proportions rather than independently
    forcing width and length to match their supplied measurements.

    The supplied length is reported as a validation target. It does not alter
    the generated geometry. This stage produces two outline pieces and leaves
    internal panels, seams, and openings for later stages.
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

    def calibrate(self, garment: GarmentInstance) -> PatternCalibration:
        """Calculate a shared scale and report how well image proportions fit.

        Chest circumference is distributed between the front and back views in
        proportion to their detected armpit spans. The length measurement is
        only a check; a large discrepancy indicates that the image framing,
        landmarks, or supplied measurements need review.
        """
        self._validate_garment(garment)
        chest_cm = self._measurement_cm(garment, "chest")
        length_cm = self._measurement_cm(garment, "length")

        view_data: dict[str, tuple[dict[str, dict[str, Any]], float, float]] = {}
        total_pixel_width = 0.0

        for view in ("front", "back"):
            panel = garment.panels[view]
            mapped = self._map_profile_landmarks(garment, panel, view)
            _, pixel_width, body_pixel_length = self._view_geometry(
                panel, mapped, view
            )
            view_data[view] = (mapped, pixel_width, body_pixel_length)
            total_pixel_width += pixel_width

        if total_pixel_width <= 1e-6:
            raise ValueError("Combined front/back armpit span is invalid.")

        scale = chest_cm / total_pixel_width

        def make_view_calibration(view: str) -> PatternViewCalibration:
            _, pixel_width, pixel_length = view_data[view]
            width_cm = pixel_width * scale
            predicted_length_cm = pixel_length * scale
            length_error_cm = predicted_length_cm - length_cm
            length_error_percent = (length_error_cm / length_cm) * 100.0
            independent_vertical_scale = length_cm / pixel_length
            distortion_percent = (
                (independent_vertical_scale / scale) - 1.0
            ) * 100.0
            return PatternViewCalibration(
                chest_pixel_width=pixel_width,
                body_pixel_length=pixel_length,
                width_cm=width_cm,
                predicted_length_cm=predicted_length_cm,
                length_error_cm=length_error_cm,
                length_error_percent=length_error_percent,
                independent_vertical_scale_cm_per_pixel=independent_vertical_scale,
                distortion_percent=distortion_percent,
            )

        return PatternCalibration(
            chest_target_cm=chest_cm,
            length_target_cm=length_cm,
            total_chest_pixel_width=total_pixel_width,
            scale_cm_per_pixel=scale,
            front=make_view_calibration("front"),
            back=make_view_calibration("back"),
        )

    def generate(self, garment: GarmentInstance) -> GarmentPattern:
        calibration = self.calibrate(garment)
        pieces: list[PatternPiece] = []

        for view in ("front", "back"):
            panel = garment.panels[view]
            mapped = self._map_profile_landmarks(garment, panel, view)
            panel.mapped_landmarks = mapped
            view_calibration = getattr(calibration, view)
            pieces.append(
                self._build_outline_piece(
                    panel=panel,
                    view=view,
                    mapped_landmarks=mapped,
                    scale=calibration.scale_cm_per_pixel,
                    view_width_cm=view_calibration.width_cm,
                )
            )

        return GarmentPattern(
            profile_name=garment.profile.name,
            pieces=tuple(pieces),
            seams=(),
            openings=(),
            unit="cm",
        )

    def _validate_garment(self, garment: GarmentInstance) -> None:
        if garment.profile.name != self.PROFILE_NAME:
            raise ValueError(
                f"Expected profile '{self.PROFILE_NAME}', "
                f"received '{garment.profile.name}'."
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

        missing = [
            name for name in ImageGuidedPatternGenerator.REQUIRED_LANDMARKS
            if name not in mapped
        ]
        if missing:
            raise ValueError(
                f"Cannot calibrate {view} outline; profile mappings did not "
                f"produce required landmarks: {', '.join(missing)}."
            )
        return mapped

    def _view_geometry(
        self,
        panel: GarmentPanelInstance,
        mapped_landmarks: dict[str, dict[str, Any]],
        view: str,
    ) -> tuple[np.ndarray, float, float]:
        if not panel.boundary.components:
            raise ValueError(f"No silhouette components found for {view} view.")

        contour = np.asarray(
            panel.boundary.components[0].outer_contour,
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        simplified = cv2.approxPolyDP(
            contour,
            epsilon=self.contour_epsilon,
            closed=True,
        ).reshape(-1, 2)

        if len(simplified) < 3:
            raise ValueError(f"The {view} silhouette has fewer than three vertices.")

        left_armpit = mapped_landmarks["armpit_l"]
        right_armpit = mapped_landmarks["armpit_r"]
        pixel_width = abs(right_armpit["x"] - left_armpit["x"])
        if pixel_width <= 1e-6:
            raise ValueError(f"Invalid armpit span in {view} landmark coordinates.")

        shoulder_y = (
            mapped_landmarks["shoulder_l"]["y"]
            + mapped_landmarks["shoulder_r"]["y"]
        ) / 2.0
        hem_y = float(np.max(simplified[:, 1]))
        pixel_length = hem_y - shoulder_y
        if pixel_length <= 1e-6:
            raise ValueError(f"Invalid shoulder-to-hem height in {view} silhouette.")

        return simplified, pixel_width, pixel_length

    def _build_outline_piece(
        self,
        *,
        panel: GarmentPanelInstance,
        view: str,
        mapped_landmarks: dict[str, dict[str, Any]],
        scale: float,
        view_width_cm: float,
    ) -> PatternPiece:
        simplified, _, _ = self._view_geometry(panel, mapped_landmarks, view)
        left_armpit = mapped_landmarks["armpit_l"]
        right_armpit = mapped_landmarks["armpit_r"]
        shoulder_y = (
            mapped_landmarks["shoulder_l"]["y"]
            + mapped_landmarks["shoulder_r"]["y"]
        ) / 2.0
        x_origin = (left_armpit["x"] + right_armpit["x"]) / 2.0

        def to_pattern_point(x: float, y: float) -> tuple[float, float]:
            return (
                float((x - x_origin) * scale + view_width_cm / 2.0),
                float((y - shoulder_y) * scale),
            )

        points = [to_pattern_point(float(x), float(y)) for x, y in simplified]
        deduplicated: list[tuple[float, float]] = []
        for point in points:
            if not deduplicated or not np.allclose(point, deduplicated[-1], atol=1e-7):
                deduplicated.append(point)
        if len(deduplicated) < 3:
            raise ValueError(f"The simplified {view} outline is degenerate.")

        first = deduplicated[0]
        outline_edge = PatternEdge(
            name="outer_silhouette",
            start=first,
            end=first,
            curve_type="polyline",
            control_points=tuple(deduplicated[1:]),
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


__all__ = [
    "PatternViewCalibration",
    "PatternCalibration",
    "ImageGuidedPatternGenerator",
]
