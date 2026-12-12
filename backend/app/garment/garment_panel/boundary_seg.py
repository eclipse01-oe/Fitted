from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..garment_config.garment_types import ImageInput, SegmentationConfig
from ..garment_utils.garment_img_preprocessing import handle_img_types, process_garment_img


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


def boundary_segments(
    image: ImageInput,
    *,
    alpha_threshold: int = 127,
    min_component_area: float = 1000.0,
    min_hole_area: float = 25.0,
    max_width: int | None = 1000,
    segmentation: SegmentationConfig = SegmentationConfig(),
    save_cutout_path: str | Path | None = None,
    save_mask_path: str | Path | None = None,
    save_visualization_path: str | Path | None = None,
) -> GarmentBoundaryResult:
    """Extract the garment silhouette from one front or back image.

    This function performs silhouette extraction; it does not yet split the
    garment into front/back fabric panels or create ``PanelBoundarySegment``
    objects. That later step must associate the contour with detected
    GarmentIQ landmarks and the selected ``PanelDefinition``.

    Args:
        image: Original garment image as a path, bytes, or BGR NumPy array.
        alpha_threshold: Alpha value (0-255) used to convert rembg's soft mask
            into a binary silhouette.
        min_component_area: Ignore outer components smaller than this area,
            measured in pixels in the processed image.
        min_hole_area: Ignore enclosed holes smaller than this area.
        max_width: Maximum inference width. Use ``None`` to avoid resizing.
        segmentation: rembg model and optional clothing category.
        save_cutout_path: Optional destination for the transparent BGRA PNG.
        save_mask_path: Optional destination for the binary silhouette mask.
        save_visualization_path: Optional destination for a contour preview.

    Returns:
        A ``GarmentBoundaryResult`` containing the binary mask, outer contours,
        enclosed holes, processed/original dimensions, and coordinate scale.

    Coordinate system:
        Contours are in processed-image pixel coordinates as ``(x, y)``.
        To map a contour point back to the original image, multiply x by
        ``coordinate_scale[0]`` and y by ``coordinate_scale[1]``.
    """

    if not 0 <= alpha_threshold <= 255:
        raise ValueError("alpha_threshold must be between 0 and 255.")
    if min_component_area < 0:
        raise ValueError("min_component_area cannot be negative.")
    if min_hole_area < 0:
        raise ValueError("min_hole_area cannot be negative.")

    # Decode once to capture the source dimensions. Passing this BGR array
    # onward avoids decoding paths/bytes a second time.
    original_bgr = handle_img_types(image)
    original_height, original_width = original_bgr.shape[:2]

    bgra = process_garment_img(
        original_bgr,
        save_path=save_cutout_path,
        max_width=max_width,
        segmentation=segmentation,
    )

    processed_height, processed_width = bgra.shape[:2]
    alpha = bgra[:, :, 3]
    _, mask = cv2.threshold(
        alpha,
        alpha_threshold,
        255,
        cv2.THRESH_BINARY,
    )

    components = _find_boundary_components(
        mask,
        min_component_area=min_component_area,
        min_hole_area=min_hole_area,
    )

    visualization = None
    if save_visualization_path is not None:
        visualization = _make_visualization(bgra, components)
        destination = Path(save_visualization_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), visualization):
            raise OSError(f"Failed to save boundary visualization: {destination}")

    if save_mask_path is not None:
        destination = Path(save_mask_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), mask):
            raise OSError(f"Failed to save garment mask: {destination}")

    scale_x = original_width / processed_width
    scale_y = original_height / processed_height

    return GarmentBoundaryResult(
        mask=mask,
        components=components,
        processed_shape=(processed_height, processed_width),
        original_shape=(original_height, original_width),
        coordinate_scale=(scale_x, scale_y),
        visualization=visualization,
    )


__all__ = [
    "GarmentBoundaryComponent",
    "GarmentBoundaryResult",
    "boundary_segments",
]
