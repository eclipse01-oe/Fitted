from typing import Literal
import numpy as np

from ....utils.vertices_utils import (
    get_vertices,
    region_circumference,
    region_width,
)
from ....utils.calf_utils import calf_circumference_measurement
from ....utils.knee_utils import knee_circumference_measurement
from ....utils.ankle_utils import ankle_circumference_measurement

Side = Literal["left", "right"]

def hip_width(vertices: np.ndarray) -> float:
    """
    Compute hip width.
    """

    hip_vertices = get_vertices(
        vertices,
        "hips",
    )

    return region_width(hip_vertices)


def hip_circumference(vertices: np.ndarray) -> float:
    """
    Approximate hip circumference.
    """
    hip_vertices = get_vertices(
        vertices,
        "hips",
    )
    return region_circumference(hip_vertices)


def thigh_circumference(
    vertices: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Approximate thigh circumference.
    """

    region = (
        "leftUpLeg"
        if side == "left"
        else "rightUpLeg"
    )

    thigh_vertices = get_vertices(
        vertices,
        region,
    )
    return region_circumference(thigh_vertices)


def knee_circumference(
    vertices: np.ndarray,
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Approximate knee circumference.
    """

    return knee_circumference_measurement(vertices, joints, side)



def calf_circumference(
    vertices: np.ndarray,
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Approximate calf circumference.

    Note
    ----
    Uses the lower-leg region in the current SMPL segmentation.
    """

    return calf_circumference_measurement(vertices, joints, side)


def ankle_circumference(
    vertices: np.ndarray,
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Approximate ankle circumference.
    """

    return ankle_circumference_measurement(vertices, joints, side)

