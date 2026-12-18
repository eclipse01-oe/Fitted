from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from ..garment_config.garment_types import (
    GarmentProfile,
    GarmentView,
    ImageInput,
    SegmentationConfig,
)
from ..landmark.landmark_service import GarmentLandmarkService
from .boundary_seg import (
    GarmentBoundaryResult,
    _find_boundary_components,
    _make_visualization,
    boundary_segments,
)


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


def create_synthetic_panel(
    image: str | Path,
    *,
    view: GarmentView,
    profile: GarmentProfile,
    semantic_landmarks: dict[str, tuple[float, float]],
    save_path: str | Path | None = None,
    save_mask_path: str | Path | None = None,
    save_visualization_path: str | Path | None = None,
    save_landmark_visualization_path: str | Path | None = None,
    min_component_area: float = 1000.0,
) -> dict[str, Any]:
    """Prepare a procedural template view without photographic ML inference.

    The template PNG must carry an alpha channel. Its alpha mask is the exact
    silhouette supplied by the template renderer; semantic landmark locations
    are template coordinates with deliberately low confidence. No rembg or
    GarmentIQ inference is run for this view.
    """
    if view not in ("front", "back"):
        raise ValueError("View must be either 'front' or 'back'.")
    if view != "back":
        raise ValueError("Synthetic template panels are supported only for the back view.")
    if not isinstance(image, (str, Path)):
        raise TypeError("Synthetic template images must be file paths.")

    image_path = Path(image).expanduser().resolve()
    bgra = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise ValueError(f"Could not read synthetic template image: {image_path}")
    if bgra.ndim != 3 or bgra.shape[2] != 4:
        raise ValueError(
            "Synthetic template images must be RGBA PNGs with an explicit alpha mask."
        )

    height, width = bgra.shape[:2]
    _, mask = cv2.threshold(bgra[:, :, 3], 127, 255, cv2.THRESH_BINARY)
    components = _find_boundary_components(
        mask,
        min_component_area=min_component_area,
        min_hole_area=25.0,
    )
    visualization = _make_visualization(bgra, components)
    boundary = GarmentBoundaryResult(
        mask=mask,
        components=components,
        processed_shape=(height, width),
        original_shape=(height, width),
        coordinate_scale=(1.0, 1.0),
        visualization=visualization,
    )

    if save_path is not None:
        destination = Path(save_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), bgra):
            raise OSError(f"Failed to save synthetic cutout: {destination}")
    if save_mask_path is not None:
        destination = Path(save_mask_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), mask):
            raise OSError(f"Failed to save synthetic mask: {destination}")
    if save_visualization_path is not None:
        destination = Path(save_visualization_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), visualization):
            raise OSError(f"Failed to save synthetic boundary preview: {destination}")

    mappings = [
        mapping
        for mapping in profile.landmark_mappings
        if mapping.view == view
        and mapping.garmentiq_class == profile.garmentiq_class
        and mapping.fitted_name is not None
    ]
    required_names = {mapping.fitted_name for mapping in mappings}
    missing = sorted(required_names - semantic_landmarks.keys())
    if missing:
        raise ValueError(
            "Synthetic template is missing mapped semantic landmarks: "
            + ", ".join(missing)
        )

    detections: list[dict[str, Any]] = []
    for mapping in mappings:
        assert mapping.fitted_name is not None
        x, y = semantic_landmarks[mapping.fitted_name]
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise ValueError(
                f"Synthetic landmark {mapping.fitted_name!r} lies outside "
                f"the {width}x{height} template: {(x, y)}."
            )
        detections.append({
            "landmark_id": mapping.landmark_id,
            "x": float(x),
            "y": float(y),
            "confidence": 0.1,
            "is_synthetic_estimate": True,
        })

    landmark_detection = {
        "garmentiq_class": profile.garmentiq_class,
        "view": view,
        "image_name": image_path.name,
        "image_shape": (height, width),
        "coordinate_space": "original_image_pixels",
        "device": "procedural_template",
        "inference_time_seconds": 0.0,
        "landmark_count": len(detections),
        "landmarks": detections,
        "derived_landmark_instructions": {},
        "measurements": {},
        "detection_dictionary": {},
        "is_synthetic_estimate": True,
    }
    landmarks_in_boundary_space = tuple(
        {
            **landmark,
            "coordinate_space": "processed_image_pixels",
        }
        for landmark in detections
    )

    if save_landmark_visualization_path is not None:
        _save_landmark_visualization(
            boundary=boundary,
            landmarks=landmarks_in_boundary_space,
            save_path=save_landmark_visualization_path,
        )

    return {
        "view": view,
        "garmentiq_class": profile.garmentiq_class,
        "boundary": boundary,
        "landmark_detection": landmark_detection,
        "landmarks_in_boundary_space": landmarks_in_boundary_space,
        "landmark_visualization_path": (
            str(save_landmark_visualization_path)
            if save_landmark_visualization_path is not None
            else None
        ),
        "source_type": "synthetic_estimated",
    }
