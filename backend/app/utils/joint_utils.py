import numpy as np
from typing import Literal


JointName = Literal[
    "pelvis",
    "neck",

    "left_shoulder",
    "right_shoulder",

    "left_elbow",
    "right_elbow",

    "left_wrist",
    "right_wrist",

    "left_hip",
    "right_hip",
    "mid_hip",

    "left_knee",
    "right_knee",

    "left_ankle",
    "right_ankle",

    "left_heel",
    "right_heel",
]


JOINTS = {
    "neck": 1,

    "right_shoulder": 2,
    "left_shoulder": 5,

    "right_elbow": 3,
    "left_elbow": 6,

    "right_wrist": 4,
    "left_wrist": 7,

    "mid_hip": 8,
    "right_hip": 9,
    "left_hip": 12,

    "right_knee": 10,
    "left_knee": 13,

    "right_ankle": 11,
    "left_ankle": 14,

    "left_heel": 21,
    "right_heel": 24,

    "pelvis": 39,
}


def get_joint(
    joints: np.ndarray,
    name: JointName,
) -> np.ndarray:
    """
    Return a joint coordinate by name.

    Parameters
    ----------
    joints
        Joint array with shape (N, 3).

    name
        Human-readable joint name.

    Returns
    -------
    np.ndarray
        Joint coordinate with shape (3,).
    """

    if name not in JOINTS:
        raise ValueError(
            f"Unknown joint '{name}'. "
            f"Valid joints are: {list(JOINTS.keys())}"
        )

    return joints[JOINTS[name]]


def get_spine(
    joints: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Derive virtual spine landmarks.

    spine1, spine2 and spine3 are derived landmarks.
    They are NOT entries in the HMR2 joint array.

    Anatomical path:

        neck
          |
       spine3
          |
       spine2
          |
       spine1
          |
       pelvis

    The torso centerline is estimated from:
        neck
        shoulder midpoint
        pelvis
    """

    neck = get_joint(joints, "neck")

    left_shoulder = get_joint(
        joints,
        "left_shoulder",
    )

    right_shoulder = get_joint(
        joints,
        "right_shoulder",
    )

    pelvis = get_joint(
        joints,
        "pelvis",
    )

    # Center point between the shoulders.
    shoulder_center = (
        left_shoulder + right_shoulder
    ) / 2.0

    # Quadratic Bézier control points.
    p0 = neck
    p1 = shoulder_center
    p2 = pelvis

    def bezier(t: float) -> np.ndarray:
        return (
            (1.0 - t) ** 2 * p0
            + 2.0 * (1.0 - t) * t * p1
            + t ** 2 * p2
        )

    # Neck -> pelvis.
    spine3 = bezier(0.25)
    spine2 = bezier(0.50)
    spine1 = bezier(0.75)

    return {
        "spine1": spine1,
        "spine2": spine2,
        "spine3": spine3,
    }