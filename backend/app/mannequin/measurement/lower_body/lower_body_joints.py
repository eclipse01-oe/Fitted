import numpy as np
from typing import Literal

from ..upper_body.upper_body_vertices import waist

from ....utils.geometry_utils import polyline_length
from ....utils.joint_utils import get_joint

Side = Literal["left", "right"]

def inseam(
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Measure inseam.

    Path:
        waist -> hip -> knee -> ankle

    Parameters
    ----------
    joints
        Shape:
            (N, 3)

    side
        "left" or "right"

    Returns
    -------
    float
        Inseam length.
    """
    groin = "mid_hip"

    knee = (
        "left_knee"
        if side == "left"
        else "right_knee"
    )

    ankle = (
        "left_ankle"
        if side == "left"
        else "right_ankle"
    )

    return polyline_length(
        [
            get_joint(joints, groin),
            get_joint(joints, knee),
            get_joint(joints, ankle),
        ]
    )


def outseam(
    joints: np.ndarray,
    vertices: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Measure outseam.

    Path:
        waist -> hip -> knee -> ankle

    Parameters
    ----------
    joints
        Shape:
            (N, 3)

    vertices
        Shape:
            (N, 3)

    side
        "left" or "right"

    Returns
    -------
    float
        Outseam length.
    """

    waist_region = waist(vertices, joints)

    hip = (
        "left_hip"
        if side == "left"
        else "right_hip"
    )

    knee = (
        "left_knee"
        if side == "left"
        else "right_knee"
    )

    ankle = (
        "left_ankle"
        if side == "left"
        else "right_ankle"
    )

    return polyline_length(
        [
            waist_region,
            get_joint(joints, hip),
            get_joint(joints, knee),
            get_joint(joints, ankle),
        ]
    )

def knee_length_inseam(
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Measure knee inseam.

    Path:
        mid_hip(groin) -> knee

    Parameters
    ----------

    joints
        Shape:
            (N, 3)

    side
        "left" or "right"

    Returns
    -------
    float
        Knee inseam length.
    """
    
    groin = "mid_hip"

    knee = (
        "left_knee"
        if side == "left"
        else "right_knee"
    )

    return polyline_length(
        [
            get_joint(joints, groin),
            get_joint(joints, knee),
        ]
    )


def knee_length_outseam(
    joints: np.ndarray,
    vertices: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Measure knee outseam.

    Path:
        waist -> hip -> knee
    
    Parameters
    ----------
    joints
        Shape:
            (N, 3)
    vertices
        Shape:
            (N, 3)
    side
        "left" or "right"
    
    Returns
    -------
    float
        Knee outseam length.
    """
    
    waist_region = waist(vertices, joints)

    hip = (
        "left_hip"
        if side == "left"
        else "right_hip"
    )

    knee = (
        "left_knee"
        if side == "left"
        else "right_knee"
    )

    return polyline_length(
        [
            waist_region,
            get_joint(joints, hip),
            get_joint(joints, knee),
        ]
    )