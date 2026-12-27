from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
import garmentiq as giq
from garmentiq.utils.device import resolve_device

from garmentiq.garment_classes import garment_classes
from garmentiq.landmark.detection.model_definition import (
    PoseHighResolutionNet,
)

from ..garment_config.garment_types import GarmentView, ImageInput
from ..garment_utils.garment_img_preprocessing import handle_img_types


def load_checkpoint_strict(
    model: torch.nn.Module,
    model_path: str | Path,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Load a complete, shape-compatible checkpoint or fail before inference.

    GarmentIQ's convenience loader intentionally uses strict=False. That can
    leave randomly initialised HRNet layers when a checkpoint only partially
    matches. FITTED must not accept that silent degradation for geometry input.
    """
    checkpoint_path = Path(model_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"GarmentIQ checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in checkpoint.items()
    ):
        raise TypeError(
            "HRNet checkpoint must be a flat state dictionary of named tensors."
        )

    expected = model.state_dict()
    expected_keys = set(expected)
    checkpoint_keys = set(checkpoint)
    missing = sorted(expected_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - expected_keys)
    shape_mismatches = [
        (key, tuple(expected[key].shape), tuple(checkpoint[key].shape))
        for key in sorted(expected_keys & checkpoint_keys)
        if expected[key].shape != checkpoint[key].shape
    ]
    if missing or unexpected or shape_mismatches:
        details = []
        if missing:
            details.append(f"missing keys: {missing[:8]}")
        if unexpected:
            details.append(f"unexpected keys: {unexpected[:8]}")
        if shape_mismatches:
            details.append("shape mismatches: " + repr(shape_mismatches[:8]))
        raise RuntimeError(
            "HRNet checkpoint is not fully compatible with "
            f"{type(model).__name__}: " + "; ".join(details)
        )

    model.load_state_dict(checkpoint, strict=True)
    resolved_device = resolve_device(device)
    model = model.to(resolved_device)
    if resolved_device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model.eval()
    return model


class GarmentLandmarkService:
    """Load GarmentIQ once and reuse it for garment landmark detection."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self._inference_lock = Lock()

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"GarmentIQ checkpoint not found: {self.model_path}"
            )

        self.model = load_checkpoint_strict(
            PoseHighResolutionNet(),
            self.model_path,
            self.device,
        )

    @staticmethod
    def _get_image_name(image: ImageInput) -> str | None:
        if isinstance(image, (str, Path)):
            return Path(image).name
        return None

    def detect(
        self,
        image: ImageInput,
        garmentiq_class: str,
        view: GarmentView,
    ) -> dict[str, Any]:
        """Detect landmarks and return coordinates in input-image pixels.

        GarmentIQ accepts an image path. The input is therefore decoded once
        into an OpenCV BGR array and written to a temporary PNG. This also
        supports bytes and NumPy-array inputs without converting an array to
        its string representation and mistakenly treating that string as a
        filesystem path.
        """

        if garmentiq_class not in garment_classes:
            raise ValueError(
                f"Unsupported GarmentIQ class: {garmentiq_class}"
            )

        if view not in ("front", "back"):
            raise ValueError("View must be either 'front' or 'back'.")

        img = handle_img_types(image)
        height, width = img.shape[:2]
        image_name = self._get_image_name(image)

        with TemporaryDirectory(prefix="garmentiq-") as temp_dir:
            image_path = Path(temp_dir) / "garment.png"

            if not cv2.imwrite(str(image_path), img):
                raise OSError(
                    f"Failed to prepare image for GarmentIQ: {image_path}"
                )

            start_time = perf_counter()

            with self._inference_lock, torch.inference_mode():
                coords, maxvals, detection_dict = giq.landmark.detect(
                    class_name=garmentiq_class,
                    class_dict=garment_classes,
                    image_path=str(image_path),
                    model=self.model,
                    scale_std=200.0,
                    resize_dim=[288, 384],
                    normalize_mean=[0.485, 0.456, 0.406],
                    normalize_std=[0.229, 0.224, 0.225],
                    device=self.device,
                )

            elapsed = perf_counter() - start_time

        coords = np.asarray(coords)
        maxvals = np.asarray(maxvals)

        if coords.ndim != 3 or coords.shape[0] != 1 or coords.shape[2] != 2:
            raise ValueError(
                f"Unexpected landmark coordinate shape: {coords.shape}"
            )

        confidences = maxvals.reshape(-1)
        if coords.shape[1] != confidences.size:
            raise ValueError(
                "Coordinate and confidence counts do not match: "
                f"{coords.shape[1]} coordinates, {confidences.size} confidences."
            )

        class_results = detection_dict.get(garmentiq_class, {})
        named_landmarks = class_results.get("landmarks", {})

        landmarks: list[dict[str, Any]] = []
        for landmark_id, (xy, confidence) in enumerate(
            zip(coords[0], confidences),
            start=1,
        ):
            metadata = named_landmarks.get(str(landmark_id), {})
            is_predefined = metadata.get("predefined")

            landmarks.append(
                {
                    "landmark_id": landmark_id,
                    "description": metadata.get("description"),
                    "predefined": is_predefined,
                    "type": (
                        "predefined"
                        if is_predefined is True
                        else "unmapped_prediction"
                    ),
                    "x": float(xy[0]),
                    "y": float(xy[1]),
                    "confidence": float(confidence),
                }
            )

        derived_instructions = {
            landmark_id: information
            for landmark_id, information in named_landmarks.items()
            if information.get("predefined") is False
        }

        return {
            "garmentiq_class": garmentiq_class,
            "view": view,
            "image_name": image_name,
            "image_shape": (height, width),
            "coordinate_space": "original_image_pixels",
            "device": self.device,
            "inference_time_seconds": round(elapsed, 3),
            "landmark_count": len(landmarks),
            "landmarks": landmarks,
            "derived_landmark_instructions": derived_instructions,
            "measurements": class_results.get("measurements", {}),
            "detection_dictionary": detection_dict,
        }
