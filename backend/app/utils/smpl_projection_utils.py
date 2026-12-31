from __future__ import annotations

import numpy as np
import torch


def project_vertices_to_image(
    vertices: torch.Tensor,
    camera_translation: torch.Tensor,
    focal_length: torch.Tensor,
    image_size: int,
) -> np.ndarray:
    """
    Project SMPL 3D vertices into image pixel coordinates.

    Parameters
    ----------
    vertices:
        SMPL vertices.
        Shape: (V, 3)

    camera_translation:
        HMR2 camera translation.
        Shape: (3,)

    focal_length:
        HMR2 focal length.
        Shape: (2,) or (1, 2)

    image_size:
        HMR2 model image size, e.g. 256.

    Returns
    -------
    np.ndarray
        Pixel coordinates with shape (V, 2).

        Each row is:

            [x_pixel, y_pixel]
    """

    if vertices.ndim != 2 or vertices.shape[-1] != 3:
        raise ValueError(
            f"Expected vertices shape (V, 3), "
            f"got {vertices.shape}"
        )

    if camera_translation.shape != (3,):
        raise ValueError(
            "camera_translation must have shape (3,), "
            f"got {camera_translation.shape}"
        )

    # Make sure everything uses the same device/dtype.
    device = vertices.device
    dtype = vertices.dtype

    camera_translation = camera_translation.to(
        device=device,
        dtype=dtype,
    )

    focal_length = focal_length.to(
        device=device,
        dtype=dtype,
    ).reshape(-1)

    if focal_length.numel() == 1:
        fx = fy = focal_length[0]
    elif focal_length.numel() == 2:
        fx = focal_length[0]
        fy = focal_length[1]
    else:
        raise ValueError(
            "focal_length must contain one or two values."
        )

    points = vertices + camera_translation.unsqueeze(0)

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # Prevent division by zero.
    z = torch.clamp(z, min=1e-8)


    x_image = fx * (x / z)
    y_image = fy * (y / z)


    center = image_size / 2.0

    x_pixel = x_image + center
    y_pixel = y_image + center

    projected = torch.stack(
        [x_pixel, y_pixel],
        dim=-1,
    )

    return (
        projected
        .detach()
        .cpu()
        .numpy()
    )