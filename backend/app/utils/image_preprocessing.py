from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GarmentCropResult:
    image: np.ndarray
    mask: np.ndarray

    x: int
    y: int
    width: int
    height: int


class GarmentCropper:

    def __init__(
        self,
        padding: int = 0,
    ):
        self.padding = padding

    # ========================================================
    # VALIDATION
    # ========================================================

    @staticmethod
    def _validate_mask(
        mask: np.ndarray,
    ) -> np.ndarray:

        if mask is None:
            raise ValueError(
                "Mask is None."
            )

        if not isinstance(
            mask,
            np.ndarray,
        ):
            raise TypeError(
                "Mask must be a NumPy array."
            )

        if mask.ndim != 2:
            raise ValueError(
                "Mask must be a 2D array."
            )

        if mask.size == 0:
            raise ValueError(
                "Mask is empty."
            )

        return np.where(
            mask > 0,
            255,
            0,
        ).astype(np.uint8)

    @staticmethod
    def _validate_image(
        image: np.ndarray,
    ) -> np.ndarray:

        if image is None:
            raise ValueError(
                "Image is None."
            )

        if not isinstance(
            image,
            np.ndarray,
        ):
            raise TypeError(
                "Image must be a NumPy array."
            )

        if image.ndim not in (2, 3):
            raise ValueError(
                "Image must be 2D or 3D."
            )

        if image.size == 0:
            raise ValueError(
                "Image is empty."
            )

        return image

    # ========================================================
    # BOUNDING BOX
    # ========================================================

    def get_bbox(
        self,
        mask: np.ndarray,
    ) -> tuple[int, int, int, int]:

        mask = self._validate_mask(
            mask
        )

        ys, xs = np.where(
            mask > 0
        )

        if len(xs) == 0:
            raise ValueError(
                "Mask contains no foreground pixels."
            )

        x_min = max(
            0,
            int(xs.min()) - self.padding,
        )

        y_min = max(
            0,
            int(ys.min()) - self.padding,
        )

        x_max = min(
            mask.shape[1],
            int(xs.max()) + self.padding + 1,
        )

        y_max = min(
            mask.shape[0],
            int(ys.max()) + self.padding + 1,
        )

        return (
            x_min,
            y_min,
            x_max - x_min,
            y_max - y_min,
        )

    # ========================================================
    # CROP
    # ========================================================

    def crop(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> GarmentCropResult:

        image = self._validate_image(
            image
        )

        mask = self._validate_mask(
            mask
        )

        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                "Image and mask dimensions do not match."
            )

        x, y, width, height = (
            self.get_bbox(mask)
        )

        cropped_image = image[
            y:y + height,
            x:x + width,
        ]

        cropped_mask = mask[
            y:y + height,
            x:x + width,
        ]

        return GarmentCropResult(
            image=cropped_image,
            mask=cropped_mask,
            x=x,
            y=y,
            width=width,
            height=height,
        )

    # ========================================================
    # NORMALIZE
    # ========================================================

    @staticmethod
    def normalize_mask(
        mask: np.ndarray,
    ) -> np.ndarray:

        return np.where(
            mask > 0,
            255,
            0,
        ).astype(np.uint8)

    # ========================================================
    # FRONT / BACK
    # ========================================================

    def prepare_single_view(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> dict[str, GarmentCropResult]:

        result = self.crop(
            image=image,
            mask=mask,
        )

        return {
            "front": result,
        }

    def prepare_two_view(
        self,
        front_image: np.ndarray,
        front_mask: np.ndarray,
        back_image: np.ndarray,
        back_mask: np.ndarray,
    ) -> dict[str, GarmentCropResult]:

        front = self.crop(
            image=front_image,
            mask=front_mask,
        )

        back = self.crop(
            image=back_image,
            mask=back_mask,
        )

        return {
            "front": front,
            "back": back,
        }

    # ========================================================
    # COMPLETE
    # ========================================================

    def process(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        back_image: np.ndarray | None = None,
        back_mask: np.ndarray | None = None,
    ) -> dict[str, GarmentCropResult]:

        if (
            back_image is None
            and back_mask is None
        ):
            return self.prepare_single_view(
                image=image,
                mask=mask,
            )

        if (
            back_image is None
            or back_mask is None
        ):
            raise ValueError(
                "back_image and back_mask must "
                "both be provided for two-view processing."
            )

        return self.prepare_two_view(
            front_image=image,
            front_mask=mask,
            back_image=back_image,
            back_mask=back_mask,
        )