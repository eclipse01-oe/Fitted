from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class BodyMetadata:

    @staticmethod
    def serialize(
        uuid: str,
        joints: torch.Tensor | np.ndarray,
        camera_translation: torch.Tensor | np.ndarray,
        focal_length: torch.Tensor | np.ndarray,
        pred_vertices: torch.Tensor | np.ndarray,
        pred_cam: torch.Tensor | np.ndarray,
        faces: np.ndarray,
        height: float,
    ) -> dict[str, Any]:

        def to_list(
            value: torch.Tensor | np.ndarray,
        ) -> list:
            if isinstance(value, torch.Tensor):
                value = (
                    value.detach()
                    .cpu()
                    .numpy()
                )

            return np.asarray(
                value
            ).tolist()

        return {
            "uuid": uuid,
            "height": float(height),
            "keypoints_3d": to_list(joints),
            "camera_translation": to_list(camera_translation),
            "focal_length": to_list(focal_length),
            "pred_vertices": to_list(pred_vertices),
            "pred_cam": to_list(pred_cam),
            "faces": to_list(faces),
        }

    @staticmethod
    def save(
        metadata: dict[str, Any],
        path: Path,
    ) -> Path:

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                metadata,
                indent=2,
            )
        )

        return path

    @staticmethod
    def load(
        path: Path,
    ) -> dict[str, Any]:

        return json.loads(
            path.read_text()
        )


def numpy_to_json(
    value: Any,
) -> Any:
    """
    Convert NumPy / Torch values into JSON-compatible
    Python values.

    This is useful for garment metadata and intermediate
    reconstruction results.
    """

    if isinstance(value, torch.Tensor):
        value = (
            value.detach()
            .cpu()
            .numpy()
        )

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, dict):
        return {
            key: numpy_to_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            numpy_to_json(item)
            for item in value
        ]

    return value


def save_json(
    data: Any,
    path: Path,
) -> Path:
    """
    Save arbitrary FITTED data as JSON after converting
    NumPy/Torch values into JSON-safe Python types.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    serializable = numpy_to_json(
        data
    )

    path.write_text(
        json.dumps(
            serializable,
            indent=2,
        )
    )

    return path


def load_json(
    path: Path,
) -> Any:
    return json.loads(
        path.read_text()
    )