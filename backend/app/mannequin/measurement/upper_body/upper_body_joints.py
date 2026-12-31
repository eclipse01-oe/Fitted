import numpy as np
from typing import Literal

from ....utils.geometry_utils import (
    polyline_length,
    distance_3d,
)

from ....utils.joint_utils import (
    get_joint,
    get_spine,
)

from ....utils.vertices_utils import get_vertices

from ....utils.waist_utils import get_waist_landmark


Side = Literal["left", "right"]


def shoulder_width(
    joints: np.ndarray,
) -> float:
    """
    Distance between left and right shoulder.
    """

    left = get_joint(
        joints,
        "left_shoulder",
    )

    right = get_joint(
        joints,
        "right_shoulder",
    )

    return distance_3d(
        left,
        right,
    )


def arm_length(
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Full arm length.

    Path:
        shoulder -> elbow -> wrist
    """

    shoulder = get_joint(
        joints,
        "left_shoulder"
        if side == "left"
        else "right_shoulder",
    )

    elbow = get_joint(
        joints,
        "left_elbow"
        if side == "left"
        else "right_elbow",
    )

    wrist = get_joint(
        joints,
        "left_wrist"
        if side == "left"
        else "right_wrist",
    )

    return polyline_length(
        [
            shoulder,
            elbow,
            wrist,
        ]
    )


def back_length(
    joints: np.ndarray,
) -> float:
    """
    Measure center-back length.

    Path:
        neck -> spine3 -> spine2 -> spine1 -> pelvis
    """

    spine = get_spine(joints)

    return polyline_length(
        [
            get_joint(joints, "neck"),
            spine["spine3"],
            spine["spine2"],
            spine["spine1"],
            get_joint(joints, "pelvis"),
        ]
    )


def shoulder_to_waist(
    joints: np.ndarray,
    vertices: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Measure shoulder-to-waist length.

    Path:
        shoulder -> spine3 -> spine2 -> spine1 -> pelvis
    """

    shoulder_name = (
        "left_shoulder"
        if side == "left"
        else "right_shoulder"
    )

    spine = get_spine(joints)
    neck = get_joint(joints, "neck")
    pelvis = get_joint(joints, "pelvis")
    waist = get_waist_landmark(vertices, neck, pelvis)


    return polyline_length(
        [
            get_joint(joints, shoulder_name),
            spine["spine3"],
            spine["spine2"],
            spine["spine1"],
            waist
        ]
    )


def shoulder_to_hip(
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Measure shoulder-to-hip length.

    Path:
        shoulder -> spine3 -> spine2 -> spine1 -> hip
    """

    shoulder_name = (
        "left_shoulder"
        if side == "left"
        else "right_shoulder"
    )

    hip_name = (
        "left_hip"
        if side == "left"
        else "right_hip"
    )

    spine = get_spine(joints)

    return polyline_length(
        [
            get_joint(joints, shoulder_name),
            spine["spine3"],
            spine["spine2"],
            spine["spine1"],
            get_joint(joints, hip_name),
        ]
    )