"""Image preprocessing for the two-panel FITTED garment pipeline.

Processing order:
1. Validate the garment input and measurements.
2. Detect semantic landmarks on each supplied, unmodified image.
3. Remove the background and isolate the garment.
4. Crop to the garment alpha bounds.
5. Normalize each view from its own measured horizontal/vertical anchors.
6. If no back image was supplied, mirror the normalized front cutout to
   create an explicitly synthetic back proxy.

Landmark detection is injected so the preprocessing pipeline does not bind
itself to a particular HRNet/GarmentIQ runtime or checkpoint location.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image


Point = tuple[float, float]
Landmarks = Mapping[str, Point]
View = str


class LandmarkDetector(Protocol):
    """Detect semantic garment landmarks in the original, unmodified image."""

    def __call__(
        self,
        image_rgb: np.ndarray,
        *,
        view: View,
        profile_name: str,
    ) -> Landmarks: ...


@dataclass(frozen=True)
class NormalizedGarmentView:
    view: View
    image_rgba: np.ndarray
    landmarks: dict[str, Point]
    source_type: str
    synthetic: bool
    pixels_per_mm: float
    source_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]


@dataclass(frozen=True)
class PreprocessedGarment:
    garment_id: str
    profile_name: str
    front: NormalizedGarmentView
    back: NormalizedGarmentView
    measurements: dict[str, float]
    measurement_unit: str
    synthetic_back: bool
    target_pixels_per_mm: float


class GarmentInputError(ValueError):
    """Raised when the input cannot support reliable image preprocessing."""


class PreprocessGarmentImage:
    """Validate, segment, crop and measurement-normalize garment views."""

    def __init__(
        self,
        landmark_detector: LandmarkDetector,
        *,
        target_pixels_per_mm: float = 1.0,
        max_image_dimension: int = 6000,
        segmentation_session=None,
        cloth_category: str = "upper",
    ) -> None:
        if target_pixels_per_mm <= 0:
            raise ValueError("target_pixels_per_mm must be greater than zero.")
        if max_image_dimension < 64:
            raise ValueError("max_image_dimension must be at least 64.")

        self.landmark_detector = landmark_detector
        self.target_pixels_per_mm = float(target_pixels_per_mm)
        self.max_image_dimension = int(max_image_dimension)
        if cloth_category not in ("upper", "lower", "full"):
            raise ValueError("cloth_category must be 'upper', 'lower' or 'full'.")
        self.segmentation_session = segmentation_session
        self.cloth_category = cloth_category

    def process(
        self,
        input_data: str | Path | Mapping,
        *,
        input_root: str | Path | None = None,
    ) -> PreprocessedGarment:
        """Run the complete preprocessing path from a JSON file or mapping."""

        data, root = self._load_input(input_data, input_root)
        self._validate_input(data)

        profile_name = data["profile_name"]
        measurements, unit = self._read_measurements(data["measurements"])

        front_spec = data["images"]["front"]
        front_rgb = self._load_image(front_spec["path"], root)
        front_landmarks = self._detect_original(front_rgb, "front", profile_name)
        front_rgba, front_crop = self._segment_and_crop(front_rgb)
        front = self._normalize_view(
            view="front",
            rgba=front_rgba,
            original_landmarks=front_landmarks,
            crop_box=front_crop,
            scale_references=data["scale_references"],
            measurements=measurements,
            unit=unit,
            source_type=front_spec.get("source_type", "user_upload"),
            synthetic=False,
            view_key="front",
        )

        back_spec = data["images"].get("back")
        back_path = back_spec.get("path") if isinstance(back_spec, Mapping) else None
        back_is_supplied = bool(back_path) and not str(back_path).startswith("generated:")

        if back_is_supplied:
            back_rgb = self._load_image(back_path, root)
            back_landmarks = self._detect_original(back_rgb, "back", profile_name)
            back_rgba, back_crop = self._segment_and_crop(back_rgb)
            back = self._normalize_view(
                view="back",
                rgba=back_rgba,
                original_landmarks=back_landmarks,
                crop_box=back_crop,
                scale_references=data["scale_references"],
                measurements=measurements,
                unit=unit,
                source_type=back_spec.get("source_type", "user_upload"),
                synthetic=False,
                view_key="back",
            )
        else:
            # The back is generated only after front segmentation and
            # measurement normalization. Preserve the RGB texture and alpha.
            mirrored = cv2.flip(front.image_rgba, 1)
            back_landmarks = {
                name: (float(mirrored.shape[1] - 1 - x), float(y))
                for name, (x, y) in front.landmarks.items()
            }
            back = NormalizedGarmentView(
                view="back",
                image_rgba=mirrored,
                landmarks=back_landmarks,
                source_type="synthetic_estimated",
                synthetic=True,
                pixels_per_mm=front.pixels_per_mm,
                source_size=front.source_size,
                crop_box=front.crop_box,
            )

        return PreprocessedGarment(
            garment_id=str(data["garment_id"]),
            profile_name=profile_name,
            front=front,
            back=back,
            measurements=measurements,
            measurement_unit=unit,
            synthetic_back=back.synthetic,
            target_pixels_per_mm=self.target_pixels_per_mm,
        )

    @staticmethod
    def _load_input(input_data, input_root):
        if isinstance(input_data, Mapping):
            return dict(input_data), Path(input_root or ".").resolve()
        path = Path(input_data).expanduser().resolve()
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise GarmentInputError(f"Cannot read garment input JSON: {exc}") from exc
        return data, Path(input_root).resolve() if input_root else path.parent

    @staticmethod
    def _validate_input(data: Mapping) -> None:
        required = ("garment_id", "profile_name", "images", "measurements", "scale_references")
        missing = [key for key in required if key not in data]
        if missing:
            raise GarmentInputError(f"Missing required garment input fields: {missing}")
        if not isinstance(data["images"], Mapping) or "front" not in data["images"]:
            raise GarmentInputError("images.front is required.")
        front = data["images"]["front"]
        if not isinstance(front, Mapping) or not front.get("path"):
            raise GarmentInputError("images.front.path is required.")
        if not isinstance(data["scale_references"], Sequence):
            raise GarmentInputError("scale_references must be a list.")

    @staticmethod
    def _read_measurements(measurement_data: Mapping) -> tuple[dict[str, float], str]:
        if not isinstance(measurement_data, Mapping):
            raise GarmentInputError("measurements must be an object.")
        values: dict[str, float] = {}
        units: set[str] = set()
        for group in ("body", "finished_garment", "pattern", "back_view"):
            for item in measurement_data.get(group, []):
                if not isinstance(item, Mapping):
                    continue
                name = item.get("name")
                value = item.get("value")
                unit = item.get("unit")
                if name and value is not None:
                    number = float(value)
                    if not np.isfinite(number) or number <= 0:
                        raise GarmentInputError(f"Measurement {name!r} must be positive.")
                    values[str(name)] = number
                    if unit:
                        units.add(str(unit).lower())
        if len(units) > 1:
            raise GarmentInputError("Convert measurements to one common unit before preprocessing.")
        unit = next(iter(units), "cm")
        if unit not in ("mm", "cm", "m"):
            raise GarmentInputError(f"Unsupported measurement unit: {unit}")
        if not values:
            raise GarmentInputError("No usable measurements were supplied.")
        return values, unit

    def _load_image(self, image_path, root: Path) -> np.ndarray:
        path = Path(str(image_path)).expanduser()
        if not path.is_absolute():
            path = root / path
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise GarmentInputError(f"Cannot open garment image {path}: {exc}") from exc
        return self._validate_rgb(rgb)

    def _detect_original(self, rgb: np.ndarray, view: View, profile_name: str) -> dict[str, Point]:
        # This deliberately happens before background removal, crop or resize.
        detected = self.landmark_detector(rgb.copy(), view=view, profile_name=profile_name)
        if not isinstance(detected, Mapping) or not detected:
            raise GarmentInputError(f"Landmark detection returned no landmarks for {view}.")
        result: dict[str, Point] = {}
        for name, point in detected.items():
            if not isinstance(point, Sequence) or len(point) != 2:
                raise GarmentInputError(f"Invalid coordinate for landmark {name!r}.")
            x, y = float(point[0]), float(point[1])
            if not np.isfinite(x + y):
                raise GarmentInputError(f"Non-finite coordinate for landmark {name!r}.")
            if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
                raise GarmentInputError(f"Landmark {name!r} lies outside the original image.")
            result[str(name)] = (x, y)
        return result

    def _segment_and_crop(self, rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        try:
            from rembg import new_session, remove
        except ImportError as exc:
            raise RuntimeError("Background removal requires the rembg[cpu] dependency.") from exc

        if self.segmentation_session is None:
            # Reuse the clothing-specific U2Net session for both views.
            self.segmentation_session = new_session("u2net_cloth_seg")

        source = Image.fromarray(rgb).convert("RGB")
        mask_result = remove(
            source,
            only_mask=True,
            post_process_mask=True,
            session=self.segmentation_session,
            cloth_category=self.cloth_category,
        )
        if isinstance(mask_result, Image.Image):
            mask = np.asarray(mask_result.convert("L"))
        else:
            mask = np.asarray(Image.open(BytesIO(mask_result)).convert("L"))
        if mask.shape != rgb.shape[:2]:
            raise GarmentInputError("Background-removal mask dimensions do not match the source image.")

        alpha = np.where(mask >= 128, 255, 0).astype(np.uint8)
        if cv2.countNonZero(alpha) == 0:
            raise GarmentInputError("Background removal produced an empty garment mask.")

        rgba = np.dstack((rgb, alpha))
        x, y, width, height = cv2.boundingRect(alpha)
        cropped = rgba[y:y + height, x:x + width].copy()
        if width < 16 or height < 16:
            raise GarmentInputError("Detected garment crop is too small to reconstruct.")
        return cropped, (x, y, width, height)

    def _normalize_view(
        self,
        *,
        view: View,
        rgba: np.ndarray,
        original_landmarks: Landmarks,
        crop_box: tuple[int, int, int, int],
        scale_references: Sequence[Mapping],
        measurements: Mapping[str, float],
        unit: str,
        source_type: str,
        synthetic: bool,
        view_key: str,
    ) -> NormalizedGarmentView:
        x0, y0, _, _ = crop_box
        local = {
            name: (x - x0, y - y0)
            for name, (x, y) in original_landmarks.items()
        }

        axis_scales: dict[str, list[float]] = {"horizontal": [], "vertical": []}
        for reference in scale_references:
            if reference.get("view") != view_key:
                continue
            axis = reference.get("physical_axis")
            start = reference.get("start_landmark")
            end = reference.get("end_landmark")
            measurement_name = reference.get("measurement_name")
            if axis not in axis_scales or start not in local or end not in local:
                continue
            if measurement_name not in measurements:
                continue
            delta = np.subtract(local[end], local[start])
            # A declared physical axis is normalized from its corresponding
            # image axis; diagonal distance would mix horizontal and vertical
            # scale and silently skew the garment.
            distance_px = abs(float(delta[0] if axis == "horizontal" else delta[1]))
            if distance_px <= 1e-6:
                raise GarmentInputError(f"Scale reference {start}–{end} has zero pixel length.")
            physical_mm = measurements[measurement_name] * {"mm": 1.0, "cm": 10.0, "m": 1000.0}[unit]
            axis_scales[axis].append(distance_px / physical_mm)

        missing_axes = [axis for axis, samples in axis_scales.items() if not samples]
        if missing_axes:
            raise GarmentInputError(
                f"{view} view lacks valid landmark/measurement scale references for: {missing_axes}"
            )

        # Median of independent same-axis references reduces sensitivity to
        # one slightly misplaced landmark without mixing horizontal/vertical.
        px_per_mm_x = float(np.median(axis_scales["horizontal"]))
        px_per_mm_y = float(np.median(axis_scales["vertical"]))
        target = self.target_pixels_per_mm
        scale_x = target / px_per_mm_x
        scale_y = target / px_per_mm_y

        height, width = rgba.shape[:2]
        new_width = max(1, int(round(width * scale_x)))
        new_height = max(1, int(round(height * scale_y)))
        interpolation = cv2.INTER_AREA if scale_x < 1 or scale_y < 1 else cv2.INTER_CUBIC
        normalized = cv2.resize(rgba, (new_width, new_height), interpolation=interpolation)
        normalized_landmarks = {
            name: (float(x * scale_x), float(y * scale_y))
            for name, (x, y) in local.items()
        }
        return NormalizedGarmentView(
            view=view,
            image_rgba=normalized,
            landmarks=normalized_landmarks,
            source_type=source_type,
            synthetic=synthetic,
            pixels_per_mm=target,
            source_size=(width, height),
            crop_box=crop_box,
        )

    def _validate_rgb(self, image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise GarmentInputError("Garment image must decode to an 8-bit RGB image.")
        height, width = image.shape[:2]
        if min(height, width) < 32:
            raise GarmentInputError("Garment image is too small.")
        if max(height, width) > self.max_image_dimension:
            raise GarmentInputError(
                f"Image dimensions exceed the {self.max_image_dimension}px safety limit."
            )
        return image

def preprocess_garment_image(
    input_data: str | Path | Mapping,
    *,
    landmark_detector: LandmarkDetector,
    input_root: str | Path | None = None,
    target_pixels_per_mm: float = 1.0,
    cloth_category: str = "upper",
    segmentation_session=None,
) -> PreprocessedGarment:
    """Convenience entry point for the complete garment preprocessing stage."""

    processor = PreprocessGarmentImage(
        landmark_detector,
        target_pixels_per_mm=target_pixels_per_mm,
        cloth_category=cloth_category,
        segmentation_session=segmentation_session,
    )
    return processor.process(input_data, input_root=input_root)
