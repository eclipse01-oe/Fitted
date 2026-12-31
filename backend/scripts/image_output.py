"""Convert NumPy image arrays into viewable PNG files."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def save_array_png(array: np.ndarray, path: str | Path, *, color_order: str = "RGBA") -> Path:
    """Write HxW, HxWx3, or HxWx4 arrays as PNG using OpenCV.

    Float arrays in [0, 1] are scaled to [0, 255]. Other numeric arrays are
    clipped to [0, 255]. RGB/RGBA inputs are reordered for OpenCV.
    """
    image = np.asarray(array)
    if image.ndim == 2:
        pass
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        order = color_order.upper()
        if image.shape[2] == 3 and order == "RGB":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif image.shape[2] == 4 and order == "RGBA":
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
        elif order not in ("BGR", "BGRA"):
            raise ValueError(f"Unsupported color order {color_order!r} for {image.shape[2]} channels.")
    else:
        raise ValueError(f"Expected HxW, HxWx3, or HxWx4 image array; got {image.shape}.")

    if np.issubdtype(image.dtype, np.floating):
        finite = image[np.isfinite(image)]
        if finite.size and finite.min() >= 0.0 and finite.max() <= 1.0:
            image = image * 255.0
    image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    image = np.clip(image, 0, 255).astype(np.uint8)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), image):
        raise OSError(f"OpenCV could not write PNG: {target}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NumPy .npy file")
    parser.add_argument("output", type=Path, help="Destination .png file")
    parser.add_argument("--color-order", choices=("RGBA", "RGB", "BGRA", "BGR"), default="RGBA")
    args = parser.parse_args()
    save_array_png(np.load(args.input, allow_pickle=False), args.output, color_order=args.color_order)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
