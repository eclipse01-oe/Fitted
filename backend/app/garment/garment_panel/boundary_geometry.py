"""Pure silhouette and contour geometry shared by photo and synthetic views."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GarmentBoundaryComponent:
    """One connected garment silhouette and any enclosed holes it contains.

    Contours use OpenCV's ``(N, 1, 2)`` integer pixel-coordinate format.
    The outer contour is ordered around the component boundary. Hole contours
    are enclosed transparent regions, not garment seam definitions.
    """

    outer_contour: np.ndarray
    hole_contours: tuple[np.ndarray, ...]
    area: float


@dataclass(frozen=True)
class GarmentBoundaryResult:
    """Image-specific silhouette data extracted from one garment view."""

    mask: np.ndarray
    components: tuple[GarmentBoundaryComponent, ...]
    processed_shape: tuple[int, int]
    original_shape: tuple[int, int]
    coordinate_scale: tuple[float, float]
    visualization: np.ndarray | None = None

    @property
    def outer_contours(self) -> tuple[np.ndarray, ...]:
        """Return the outer contour for each detected garment component."""

        return tuple(component.outer_contour for component in self.components)


def _find_boundary_components(
    mask: np.ndarray,
    *,
    min_component_area: float,
    min_hole_area: float,
) -> tuple[GarmentBoundaryComponent, ...]:
    """Extract external garment components and their enclosed holes."""

    contours, hierarchy = cv2.findContours(
        mask.copy(),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_NONE,
    )

    if hierarchy is None or not contours:
        raise ValueError(
            "No garment boundary was detected. Check the input image and "
            "background-removal result."
        )

    hierarchy = hierarchy[0]
    components: list[GarmentBoundaryComponent] = []

    for contour_index, contour in enumerate(contours):
        # In RETR_CCOMP, parent == -1 identifies an outer contour.
        if hierarchy[contour_index][3] != -1:
            continue

        area = abs(float(cv2.contourArea(contour)))
        if area < min_component_area:
            continue

        holes: list[np.ndarray] = []
        child_index = int(hierarchy[contour_index][2])

        while child_index != -1:
            hole = contours[child_index]
            hole_area = abs(float(cv2.contourArea(hole)))
            if hole_area >= min_hole_area:
                holes.append(hole)
            child_index = int(hierarchy[child_index][0])

        components.append(
            GarmentBoundaryComponent(
                outer_contour=contour,
                hole_contours=tuple(holes),
                area=area,
            )
        )

    if not components:
        raise ValueError(
            "The foreground mask contains no garment component above "
            f"min_component_area={min_component_area}."
        )

    # The largest component is usually the garment body; retain smaller
    # components too because a garment may have detached straps or pieces.
    components.sort(key=lambda component: component.area, reverse=True)
    return tuple(components)


def _make_visualization(
    bgra: np.ndarray,
    components: tuple[GarmentBoundaryComponent, ...],
) -> np.ndarray:
    """Composite the cutout on white and draw detected contours for debugging."""

    bgr = bgra[:, :, :3].astype(np.float32)
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    white = np.full_like(bgr, 255.0)
    visualization = (bgr * alpha + white * (1.0 - alpha)).clip(0, 255).astype(
        np.uint8
    )

    for component in components:
        cv2.drawContours(
            visualization,
            [component.outer_contour],
            contourIdx=-1,
            color=(40, 180, 40),
            thickness=2,
        )
        if component.hole_contours:
            cv2.drawContours(
                visualization,
                list(component.hole_contours),
                contourIdx=-1,
                color=(30, 30, 220),
                thickness=2,
            )

    return visualization


