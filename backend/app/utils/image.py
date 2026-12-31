from typing import Any
import numpy as np

import torch
import cv2
import mediapipe as mp


def preprocess_image(
    image_bytes: bytes,
    max_width: int = 1024,
) -> dict[str, Any]:
    """
    Preprocess an image for the FITTED pipeline.

    Returns:
        mp_image  : MediaPipe image (RGB)
        np_image  : Resized RGB image
        cv_image  : Resized BGR image (for HMR2)
        org_image : Original BGR image
        scale     : Resize scale applied
        org_w     : Original width
        org_h     : Original height
    """

    np_buffer = np.frombuffer(
        image_bytes,
        dtype=np.uint8,
    )

    cv_img = cv2.imdecode(
        np_buffer,
        cv2.IMREAD_COLOR,
    )

    if cv_img is None:
        raise ValueError("Could not decode image")

    org_image = cv_img.copy()

    org_h, org_w = org_image.shape[:2]

    scale = 1.0

    image = cv_img

    if org_w > max_width:

        scale = max_width / org_w

        new_size = (
            int(org_w * scale),
            int(org_h * scale),
        )

        image = cv2.resize(
            cv_img,
            new_size,
            interpolation=cv2.INTER_AREA,
        )

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image,
    )

    image_tensor = (
        torch.from_numpy(rgb_image)
        .permute(2, 0, 1)
        .float()
        / 255.0
    )

    batch_image = image_tensor.unsqueeze(0)

    return {
        "mp_image": mp_image,
        "np_image": rgb_image,
        "cv_image": image,
        "org_image": org_image,
        "scale": scale,
        "org_w": org_w,
        "org_h": org_h,
        "image_tensor": image_tensor,
        "batch_image": batch_image,
    }