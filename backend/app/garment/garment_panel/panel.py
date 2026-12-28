from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from ..garment_config.garment_types import (
    GarmentView,
    ImageInput,
    SegmentationConfig,
)
from ..landmark.landmark_service import GarmentLandmarkService
from .boundary_seg import GarmentBoundaryResult, boundary_segments


def _save_landmark_visualization(
    boundary: GarmentBoundaryResult,
    landmarks: tuple[dict, ...],
    save_path: str | Path,
) -> None:
    """Draw detected landmarks on the garment boundary visualization."""

    if boundary.visualization is not None:
        output = boundary.visualization.copy()
    else:
        output = cv2.cvtColor(
            boundary.mask,
            cv2.COLOR_GRAY2BGR,
        )

    height, width = output.shape[:2]

    for landmark in landmarks:
        x = landmark["x"]
        y = landmark["y"]

        if not (0 <= x < width and 0 <= y < height):
            continue

        point = (round(x), round(y))

        cv2.circle(
            output,
            point,
            6,
            (0, 0, 255),
            -1,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            str(landmark["landmark_id"]),
            (point[0] + 7, point[1] - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    destination = Path(save_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(destination), output):
        raise OSError(
            f"Failed to save landmark visualization: {destination}"
        )


def create_panel(
    image: ImageInput,
    view: GarmentView,
    garment_class: str,
    landmark_service: GarmentLandmarkService,
    save_path: str | Path | None = None,
    save_mask_path: str | Path | None = None,
    save_visualization_path: str | Path | None = None,
    save_landmark_visualization_path: str | Path | None = None,
    max_width: int | None = 1000,
    segmentation: SegmentationConfig = SegmentationConfig(),
    presegmented_alpha: bool = False,
) -> dict[str, Any]:
    """Prepare one garment view for later panel-boundary reconstruction."""

    if view not in ("front", "back"):
        raise ValueError("View must be either 'front' or 'back'.")

    boundary_result: GarmentBoundaryResult = boundary_segments(
        image=image,
        max_width=max_width,
        save_cutout_path=save_path,
        save_mask_path=save_mask_path,
        save_visualization_path=save_visualization_path,
        segmentation=segmentation,
        presegmented_alpha=presegmented_alpha,
    )

    landmark_detection = landmark_service.detect(
        image=image,
        garmentiq_class=garment_class,
        view=view,
    )

    original_shape = tuple(landmark_detection["image_shape"])

    if original_shape != boundary_result.original_shape:
        raise ValueError(
            "Landmark and boundary source dimensions do not match: "
            f"landmarks={original_shape}, "
            f"boundary={boundary_result.original_shape}."
        )

    scale_x, scale_y = boundary_result.coordinate_scale

    landmarks_in_boundary_space = tuple(
        {
            **landmark,
            "x": landmark["x"] / scale_x,
            "y": landmark["y"] / scale_y,
            "coordinate_space": "processed_image_pixels",
        }
        for landmark in landmark_detection["landmarks"]
    )

    if save_landmark_visualization_path is not None:
        _save_landmark_visualization(
            boundary=boundary_result,
            landmarks=landmarks_in_boundary_space,
            save_path=save_landmark_visualization_path,
        )

    return {
        "garment_face": view,
        "view": view,
        "garmentiq_class": garment_class,
        "boundary": boundary_result,
        "landmark_detection": landmark_detection,
        "landmarks_in_boundary_space": landmarks_in_boundary_space,
        "landmark_visualization_path": (
            str(save_landmark_visualization_path)
            if save_landmark_visualization_path is not None
            else None
        ),
    }

