from __future__ import annotations

import json
from pathlib import Path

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
    ) -> dict:

        def to_list(value):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()

            return np.asarray(value).tolist()

        return {
            "uuid": uuid,
            "height": height,
            "keypoints_3d": to_list(joints),
            "camera_translation": to_list(camera_translation),
            "focal_length": to_list(focal_length),
            "pred_vertices": to_list(pred_vertices),
            "pred_cam": to_list(pred_cam),
            "faces": to_list(faces),
        }

    @staticmethod
    def save(
        metadata: dict,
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
    ) -> dict:

        return json.loads(
            path.read_text()
        )
