from typing import Literal
import numpy as np
from .vertices_utils import get_vertices
from .joint_utils import get_joint
from .section_derive_utils import _cross_section_perimeter

Side = Literal["left", "right"]

def ankle_circumference_measurement(
    vertices: np.ndarray,
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Estimate ankle circumference.

    The known ankle joint is used as the
    anatomical anchor. A small cross-section
    around the ankle is extracted from the
    lower-leg mesh.
    """

    ankle_name = (
        "left_ankle"
        if side == "left"
        else "right_ankle"
    )

    hip_name = (
        "left_hip"
        if side == "left"
        else "right_hip"
    )

    ankle = get_joint(
        joints,
        ankle_name,
    )

    hip = get_joint(
        joints,
        hip_name,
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
        leg_vertices - ankle
    )

    axial_distance = np.abs(
        relative @ axis_unit
    )

    mask = (
        axial_distance <= 0.020
    )

    section = leg_vertices[
        mask
    ]

    if len(section) < 8:
        raise ValueError(
            "Not enough vertices around "
            "ankle to calculate circumference."
        )

    perimeter = _cross_section_perimeter(
        section,
        axis_unit,
    )

    if perimeter <= 0:
        raise ValueError(
            "Unable to calculate ankle "
            "cross-section."
        )

    return float(perimeter)