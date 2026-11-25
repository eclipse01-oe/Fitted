from typing import Literal

import numpy as np

from ....utils.vertices_utils import (
    region_width,
    region_height,
    region_length,
    get_vertices,
    region_circumference
)

from ....utils.joint_utils import (
    get_joint,
)

from ....utils.waist_utils import (
    waist_circumference_measurement,
    waist_width_measurement,
    get_waist_landmark
)

Side = Literal["left", "right"]
GirthRegion = Literal["arm", "forearm", "wrist"]

def chest_width(vertices: np.ndarray) -> float:
    """
    Horizontal width of the chest.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    Returns
    -------
    float
    """
    chest_vertices = get_vertices(
        vertices,
        "spine2",
    )
    return region_width(chest_vertices)


def chest_depth(vertices: np.ndarray) -> float:
    """
    Maximum front-to-back depth of the chest.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    Returns
    -------
    float
        Chest depth.
    """

    chest = get_vertices(
        vertices,
        "spine2",
    )

    return region_length(chest)


def chest_circumference(vertices: np.ndarray) -> float:
    """
    Approximate chest circumference.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    Returns
    -------
    float
        Chest circumference.
    """

    chest = get_vertices(
        vertices,
        "spine2",
    )

    return region_circumference(chest)


def waist(vertices: np.ndarray, joints: np.ndarray):
    """
       Horizontal width of the waist.
    
       Parameters
       ----------
       vertices
           Shape:
               (6890, 3)
    
       Returns
       -------
       float
    """
    neck = get_joint(joints, "neck")
    pelvis = get_joint(joints, "pelvis")
    return get_waist_landmark(vertices, neck, pelvis)


def waist_width(vertices: np.ndarray, joints: np.ndarray) -> float:
    """
    Horizontal width of the waist.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    Returns
    -------
    float
    """
    neck = get_joint(
        joints,
        "neck",
    )

    pelvis = get_joint(
        joints,
        "pelvis",
    )

    return waist_width_measurement(
        vertices,
        neck,
        pelvis,
    )


def waist_circumference(
    vertices: np.ndarray,
    joints: np.ndarray,
) -> float:
    """
    Approximate waist circumference.

    Parameters
    ----------
    vertices
        Shape:
            (6890,3)

    Returns
    -------
    float
        Waist circumference.
    """

    neck = get_joint(
        joints,
        "neck",
    )

    pelvis = get_joint(
        joints,
        "pelvis",
    )

    return waist_circumference_measurement(
        vertices,
        neck,
        pelvis,
    )


def neck_width(vertices: np.ndarray) -> float:
    """
    Horizontal width of the neck.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    Returns
    -------
    float
    """
    neck_vertices = get_vertices(
        vertices,
        "neck",
    )
    return region_width(neck_vertices)


def neck_circumference(vertices: np.ndarray) -> float:
    """
    Approximate neck circumference.

    Parameters
    ----------
    vertices
        Shape:
            (6890,3)

    Returns
    -------
    float
        Neck circumference.
    """

    neck = get_vertices(
        vertices,
        "neck",
    )

    return region_circumference(neck)


def torso_length(vertices: np.ndarray) -> float:
    """
    Vertical torso length.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    Returns
    -------
    float
    """
    torso_vertices = get_vertices(
        vertices,
        "spine",
    )
    return region_height(torso_vertices)


def shoulder_depth(
    vertices: np.ndarray,
    side: Side,
) -> float:
    """
    Front-to-back shoulder depth.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    Returns
    -------
    float
    """
    region = "leftShoulder" if side == "left" else "rightShoulder"
    shoulder_vertices = get_vertices(
        vertices,
        region,
    )
    return region_length(shoulder_vertices)



def region_girth(vertices: np.ndarray, side: Side, region: GirthRegion) -> float:
    """
    Approximate limb circumference using Ramanujan's ellipse approximation.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    side
        "left" or "right"

    region
        One of:
            "arm"
            "forearm"
            "wrist"

    Returns
    -------
    float
        Circumference in model units.
    """
    pos = "leftArm"
    if region == "forearm":
        pos = "leftForeArm" if side == "left" else "rightForeArm"
    elif region == "wrist":
        pos = "leftHand" if side == "left" else "rightHand"
    elif region == "arm":
        pos = "leftArm" if side == "left" else "rightArm"

    pos_vertices = get_vertices(
        vertices,
        pos,
    )

    width = region_width(pos_vertices)
    depth = region_length(pos_vertices)

    a = width / 2
    b = depth / 2

    # Ramanujan ellipse approximation
    return float(
        np.pi * (
            3 * (a + b)
            - np.sqrt((3 * a + b) * (a + 3 * b))
        )
    )
