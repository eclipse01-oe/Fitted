from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..garment_config.garment_types import ImageInput, SegmentationConfig
from ..garment_utils.garment_img_preprocessing import handle_img_types, process_garment_img
from .boundary_geometry import (
    GarmentBoundaryComponent,
    GarmentBoundaryResult,
    _find_boundary_components,
    _make_visualization,
)


def boundary_segments(
    image: ImageInput,
    *,
    alpha_threshold: int = 127,
    min_component_area: float = 1000.0,
    min_hole_area: float = 25.0,
    max_width: int | None = 1000,
    segmentation: SegmentationConfig = SegmentationConfig(),
    presegmented_alpha: bool = False,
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

    if presegmented_alpha:
        if not isinstance(image, (str, Path)):
            raise TypeError("Pre-segmented alpha input must be a PNG filesystem path.")
        bgra = cv2.imread(str(Path(image).expanduser().resolve()), cv2.IMREAD_UNCHANGED)
        if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
            raise ValueError("Pre-segmented garment input must be a readable four-channel image.")
        original_height, original_width = bgra.shape[:2]
        if max_width is not None and original_width > max_width:
            scale = max_width / original_width
            processed_height = max(1, round(original_height * scale))
            bgra = cv2.resize(bgra, (max_width, processed_height), interpolation=cv2.INTER_AREA)
        if save_cutout_path is not None:
            destination = Path(save_cutout_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), bgra):
                raise OSError(f"Failed to save pre-segmented garment cutout: {destination}")
    else:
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
