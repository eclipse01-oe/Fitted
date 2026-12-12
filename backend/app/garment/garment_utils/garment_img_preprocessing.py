from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from rembg import new_session, remove

from ..garment_config.garment_types import ImageInput, SegmentationConfig


MAX_WIDTH = 1000
<<<<<<< HEAD
=======
REMBG_MODEL = "u2netp_cloth_seg"
>>>>>>> ec1eef4 (test repo 7th commit)

_SESSIONS: dict[str, Any] = {}
_SESSION_LOCK = Lock()


def handle_img_types(image: ImageInput) -> np.ndarray:
    """Decode an image into a three-channel, uint8 OpenCV BGR array.

    ``np.ndarray`` inputs are expected to already be in BGR order, matching
    ``cv2.imread``. Bytes and filesystem paths are decoded by OpenCV.
    Alpha channels on file/bytes inputs are intentionally discarded here:
    this function prepares the original photograph for background removal.
    """

    if isinstance(image, np.ndarray):
        img = image.copy()
    elif isinstance(image, bytes):
        encoded = np.frombuffer(image, dtype=np.uint8)
        img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    elif isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
    else:
        raise TypeError(
            "image must be a filesystem path, encoded bytes, or a BGR NumPy array."
        )

    if img is None:
        raise ValueError("Unable to load or decode the image.")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(
            f"Expected a three-channel BGR image; received shape {img.shape}."
        )

    if img.dtype != np.uint8:
        raise ValueError(
            f"Expected image dtype uint8; received {img.dtype}."
        )

    return np.ascontiguousarray(img)


def _get_rembg_session(model: str):
    """Reuse one rembg session per model for the lifetime of the process."""

    if model not in _SESSIONS:
        with _SESSION_LOCK:
            if model not in _SESSIONS:
                _SESSIONS[model] = new_session(model)

    return _SESSIONS[model]


def process_garment_img(
    image: ImageInput,
    save_path: str | Path | None = None,
    *,
    max_width: int | None = MAX_WIDTH,
    segmentation: SegmentationConfig = SegmentationConfig(),
) -> np.ndarray:
    """Remove the background and return a BGRA image.

    Args:
        image: Path, encoded image bytes, or a BGR NumPy array.
        save_path: Optional path for saving the transparent PNG.
        max_width: Resize images wider than this value before inference.
            Set to ``None`` to preserve the input dimensions.
        segmentation: rembg model and, for cloth parsing, target clothing class.

    Returns:
        A uint8 OpenCV BGRA array. The alpha channel contains the foreground
        mask produced by rembg.

    Note:
        If resizing occurs, returned coordinates/dimensions are in the resized
        image space. ``extract_garment_boundaries`` records the scale needed to
        map contour coordinates back to the original image space.
    """

    img = handle_img_types(image)

    if max_width is not None:
        if max_width <= 0:
            raise ValueError("max_width must be a positive integer or None.")

        height, width = img.shape[:2]
        if width > max_width:
            scale = max_width / width
            resized_height = max(1, round(height * scale))
            img = cv2.resize(
                img,
                (max_width, resized_height),
                interpolation=cv2.INTER_AREA,
            )

    # rembg interprets NumPy image arrays as RGB, whereas OpenCV loads BGR.
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rembg_options = {}
    if segmentation.model == "u2net_cloth_seg":
        rembg_options["cloth_category"] = segmentation.cloth_category

    cutout_rgba = remove(
        rgb,
        session=_get_rembg_session(segmentation.model),
        **rembg_options,
    )

    if not isinstance(cutout_rgba, np.ndarray):
        cutout_rgba = np.asarray(cutout_rgba)

    if (
        cutout_rgba.ndim != 3
        or cutout_rgba.shape[2] != 4
        or cutout_rgba.dtype != np.uint8
    ):
        raise RuntimeError(
            "Background removal did not return a uint8 four-channel RGBA image; "
            f"received shape={cutout_rgba.shape}, dtype={cutout_rgba.dtype}."
        )

    bgra = cv2.cvtColor(cutout_rgba, cv2.COLOR_RGBA2BGRA)

    if save_path is not None:
        destination = Path(save_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), bgra):
            raise OSError(f"Failed to save transparent garment image: {destination}")

    return bgra
