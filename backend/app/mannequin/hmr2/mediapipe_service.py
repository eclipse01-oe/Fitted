from typing import Any

import numpy as np
import torch as tc

from ...config.settings import mp_model
from ...utils.mediapipe_utils import (
    create_detector,
    detect_pose,
)


class Mediapipe:
    """
    MediaPipe Pose wrapper.

    Responsibilities:
        - Detect pose landmarks
        - Generate person bounding box
        """

    def __init__(self):
        self.detector = create_detector(
            str(mp_model("heavy"))
        )

    @tc.no_grad()
    def get_mp_data(
        self,
        mp_image,
        np_image,
        padding: float = 0.20,
    ) -> dict[str, Any]:
        """
        Detect pose landmarks and generate a padded bounding box.

        Args:
            mp_image:
                MediaPipe image.

            np_image:
                RGB numpy image.

            padding:
                Percentage padding around the detected body.

        Returns:
            detection_result
            landmarks
            boxes
        """

        result = detect_pose(
            self.detector,
            mp_image,
        )

        if not result.pose_landmarks:
            raise ValueError("No person detected.")

        landmarks = result.pose_landmarks[0]

        height, width = np_image.shape[:2]

        xs = np.array(
            [lm.x * width for lm in landmarks],
            dtype=np.float32,
        )

        ys = np.array(
            [lm.y * height for lm in landmarks],
            dtype=np.float32,
        )

        xmin = xs.min()
        xmax = xs.max()

        ymin = ys.min()
        ymax = ys.max()

        box_width = xmax - xmin
        box_height = ymax - ymin

        xmin -= box_width * padding
        xmax += box_width * padding

        ymin -= box_height * padding
        ymax += box_height * padding

        xmin = max(0, int(xmin))
        ymin = max(0, int(ymin))

        xmax = min(width, int(xmax))
        ymax = min(height, int(ymax))

        boxes = np.array(
            [[xmin, ymin, xmax, ymax]],
            dtype=np.float32,
        )

        return {
            "detection_result": result,
            "landmarks": landmarks,
            "boxes": boxes,
        }