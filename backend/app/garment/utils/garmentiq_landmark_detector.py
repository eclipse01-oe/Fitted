"""GarmentIQ HRNet adapter for FITTED's semantic landmark interface.

GarmentIQ returns one-based keypoint IDs and image-space coordinates. FITTED's
profile mappings translate those IDs into construction-oriented landmark names.
"""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping

import numpy as np
from PIL import Image

from app.garment.garment_config.garment_profiles import get_garment_profile


class GarmentIQLandmarkDetector:
    """Run GarmentIQ HRNet and return FITTED semantic landmarks.

    The model is loaded lazily and reused for subsequent front/back images.
    GarmentIQ's detector accepts an image path, so in-memory RGB arrays are
    written to a short-lived PNG before inference.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        device: str = "cpu",
        scale_std: float = 200.0,
        resize_dim: tuple[int, int] = (288, 384),
    ) -> None:
        default_path = Path(__file__).resolve().parents[2] / "models" / "garmentiq" / "hrnet.pth"
        self.model_path = Path(
            model_path or os.environ.get("FITTED_HRNET_MODEL", default_path)
        ).expanduser()
        self.device = device
        self.scale_std = float(scale_std)
        self.resize_dim = tuple(int(value) for value in resize_dim)
        if self.scale_std <= 0 or not np.isfinite(self.scale_std):
            raise ValueError("scale_std must be positive and finite.")
        if len(self.resize_dim) != 2 or min(self.resize_dim) <= 0:
            raise ValueError("resize_dim must contain two positive dimensions.")
        self._model = None
        self._class_dict = None
        self._detect = None
        self.last_confidences: dict[str, float] = {}
        self.last_raw_coordinates = np.empty((0, 2), dtype=np.float64)
        self.last_raw_confidences = np.empty((0,), dtype=np.float64)
        self.last_detection_dict = {}
        self.last_unmapped_keypoint_ids: tuple[int, ...] = ()
        self.last_mapping_status: dict[str, str] = {}
        # Preserve each inference separately: preprocessing invokes the same
        # detector for front and back, so a single "last" result loses front data.
        self.detections_by_view: dict[str, dict] = {}

    def __call__(
        self,
        image_rgb: np.ndarray,
        *,
        view: str,
        profile_name: str,
    ) -> Mapping[str, tuple[float, float]]:
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("GarmentIQ expects an 8-bit RGB image.")
        if view not in ("front", "back"):
            raise ValueError("view must be 'front' or 'back'.")

        profile = get_garment_profile(profile_name)
        if not profile.garmentiq_class:
            raise ValueError(
                f"Garment profile {profile_name!r} has no GarmentIQ class mapping."
            )
        mappings = tuple(
            item for item in profile.landmark_mappings
            if item.view == view
            and item.fitted_name is not None
        )
        if not mappings:
            raise ValueError(
                f"Garment profile {profile_name!r} has no semantic HRNet mappings for {view}."
            )

        self._load_model()
        with NamedTemporaryFile(suffix=".png") as temporary:
            Image.fromarray(image, mode="RGB").save(temporary.name, format="PNG")
            coordinates, confidences, detection_dict = self._detect(
                class_name=profile.garmentiq_class,
                class_dict=self._class_dict,
                image_path=temporary.name,
                model=self._model,
                scale_std=self.scale_std,
                resize_dim=list(self.resize_dim),
                normalize_mean=[0.485, 0.456, 0.406],
                normalize_std=[0.229, 0.224, 0.225],
                device=self.device,
            )

        raw_points = np.asarray(coordinates, dtype=np.float64)
        if raw_points.ndim == 3 and raw_points.shape[0] == 1:
            raw_points = raw_points[0]
        self.last_raw_coordinates = raw_points.copy()
        self.last_raw_confidences = np.asarray(confidences, dtype=np.float64).copy()
        self.last_detection_dict = detection_dict
        mapped_ids = {int(mapping.landmark_id) for mapping in mappings}
        self.last_unmapped_keypoint_ids = tuple(
            keypoint_id for keypoint_id in range(1, len(raw_points) + 1)
            if keypoint_id not in mapped_ids
        )
        self.last_mapping_status = {
            str(mapping.fitted_name): str(mapping.status) for mapping in mappings
        }

        landmarks = self._map_coordinates(
            coordinates,
            mappings,
            image_shape=image.shape[:2],
        )
        points = np.asarray(coordinates)
        if points.ndim == 3 and points.shape[0] == 1:
            points = points[0]
        self.last_confidences = self._map_confidences(
            confidences, mappings, len(points)
        )
        self.detections_by_view[view] = {
            "raw_coordinates": raw_points.copy(),
            "raw_confidences": self.last_raw_confidences.copy(),
            "semantic_landmarks": dict(landmarks),
            "semantic_confidences": dict(self.last_confidences),
            "unmapped_keypoint_ids": tuple(self.last_unmapped_keypoint_ids),
            "mapping_status": dict(self.last_mapping_status),
            "mappings": tuple({
                "keypoint_id": int(mapping.landmark_id),
                "garmentiq_name": mapping.garmentiq_name,
                "fitted_name": mapping.fitted_name,
                "status": str(mapping.status),
            } for mapping in mappings),
        }
        return landmarks

    def _load_model(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                "GarmentIQ HRNet checkpoint was not found at "
                f"{self.model_path}. Set FITTED_HRNET_MODEL to its actual path."
            )
        try:
            import torch
            import garmentiq as giq
            from garmentiq.garment_classes import garment_classes
            from garmentiq.landmark.detection.model_definition import PoseHighResolutionNet
        except ImportError as exc:
            raise RuntimeError(
                "HRNet inference requires garmentiq==0.0.4.11 and its dependencies."
            ) from exc

        # GarmentIQ's helper calls torch.load() without weights_only=False.
        # This trusted HRNet checkpoint uses PyTorch's legacy serialization
        # format, which PyTorch 2.6+ rejects under the new default. Load it
        # explicitly as a trusted state_dict, then initialise the same model
        # class GarmentIQ uses for inference.
        state_dict = torch.load(
            str(self.model_path),
            map_location=self.device,
            weights_only=False,
        )
        model = PoseHighResolutionNet()
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self._model = model
        self._class_dict = garment_classes
        self._detect = giq.landmark.detect

    @staticmethod
    def _map_coordinates(
        coordinates,
        mappings,
        *,
        image_shape: tuple[int, int],
    ) -> dict[str, tuple[float, float]]:
        """Convert GarmentIQ's one-based keypoint IDs to FITTED landmarks."""
        points = np.asarray(coordinates, dtype=np.float64)
        if points.ndim == 3:
            if points.shape[0] != 1:
                raise ValueError(
                    f"Expected one HRNet image result, received batch size {points.shape[0]}."
                )
            points = points[0]
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(
                f"Unexpected GarmentIQ coordinate shape: {points.shape}."
            )

        height, width = image_shape
        result: dict[str, tuple[float, float]] = {}
        for mapping in mappings:
            index = int(mapping.landmark_id) - 1
            if index < 0 or index >= len(points):
                raise ValueError(
                    f"GarmentIQ keypoint ID {mapping.landmark_id} is outside "
                    f"the returned {len(points)}-point coordinate array."
                )
            x, y = points[index]
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            if not (0 <= x < width and 0 <= y < height):
                continue
            name = str(mapping.fitted_name)
            if name in result:
                raise ValueError(f"Duplicate FITTED landmark mapping: {name!r}.")
            result[name] = (float(x), float(y))

        if not result:
            raise ValueError("HRNet did not return any usable mapped garment landmarks.")
        return result

    @staticmethod
    def _map_confidences(confidences, mappings, coordinate_count):
        """Retain raw GarmentIQ maxvals without treating them as probabilities."""
        if confidences is None:
            return {}
        values = np.asarray(confidences, dtype=np.float64)
        if values.ndim == 3 and values.shape[0] == 1:
            values = values[0]
        values = values.reshape(-1)
        if values.size < coordinate_count:
            raise ValueError("HRNet confidence output is shorter than its coordinates.")
        return {
            str(mapping.fitted_name): float(values[int(mapping.landmark_id) - 1])
            for mapping in mappings
            if 0 <= int(mapping.landmark_id) - 1 < coordinate_count
        }
