from typing import Literal
import numpy as np

from .joint_utils import get_joint
from .vertices_utils import (get_vertices)
from .section_derive_utils import _cross_section_perimeter


Side = Literal["left", "right"]

def knee_circumference_measurement(
    vertices: np.ndarray,
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Estimate knee circumference.

    The known knee joint is used as the
    anatomical anchor. A cross-section of
    the lower-leg mesh is taken around the
    knee along the hip-to-ankle anatomical axis.
    """

    knee_name = (
        "left_knee"
        if side == "left"
        else "right_knee"
    )

    hip_name = (
        "left_hip"
        if side == "left"
        else "right_hip"
    )

    ankle_name = (
        "left_ankle"
        if side == "left"
        else "right_ankle"
    )

    knee = get_joint(
        joints,
        knee_name,
    )

    hip = get_joint(
        joints,
        hip_name,
    )

    ankle = get_joint(
        joints,
        ankle_name,
    )

    axis = ankle - hip

    axis_length = np.linalg.norm(
        axis
    )

    if axis_length < 1e-8:
        raise ValueError(
            "Hip and ankle are too close "
            "to determine leg axis."
        )

    axis_unit = (
        axis / axis_length
    )

    region_name = (
        "leftLeg"
        if side == "left"
        else "rightLeg"
    )

    leg_vertices = get_vertices(
        vertices,
        region_name,
    )

    relative = (
        leg_vertices - knee
    )

    axial_distance = np.abs(
        relative @ axis_unit
    )

    # Small slice around the known knee.
    mask = (
        axial_distance <= 0.025
    )

    section = leg_vertices[
        mask
    ]

    if len(section) < 8:
        raise ValueError(
            "Not enough vertices around "
            "knee to calculate circumference."
        )

    perimeter = _cross_section_perimeter(
        section,
        axis_unit,
    )

    if perimeter <= 0:
        raise ValueError(
            "Unable to calculate knee "
            "cross-section."
        )

    return float(perimeter)