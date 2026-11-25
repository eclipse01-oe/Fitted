import numpy as np
from typing import Literal

from .joint_utils import get_joint
from .vertices_utils import (get_vertices)
from .section_derive_utils import (_cross_section_perimeter)

Side = Literal["left", "right"]

def calf_circumference_measurement(
    vertices: np.ndarray,
    joints: np.ndarray,
    side: Side = "left",
) -> float:
    """
    Estimate calf circumference.

    The knee and ankle are known joints. The lower-leg
    mesh is sliced along the knee-to-ankle axis at
    multiple positions. The cross-section with the
    largest perimeter is selected as the calf.

    Parameters
    ----------
    vertices
        SMPL vertices, shape (6890, 3).

    joints
        Joint array containing the known knee and ankle
        coordinates.

    side
        "left" or "right".

    Returns
    -------
    float
        Estimated calf circumference in SMPL model units.
    """

    knee_name = (
        "left_knee"
        if side == "left"
        else "right_knee"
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

    ankle = get_joint(
        joints,
        ankle_name,
    )

    axis = ankle - knee

    axis_length = np.linalg.norm(axis)

    if axis_length < 1e-8:
        raise ValueError(
            "Knee and ankle are too close "
            "to determine lower-leg axis."
        )

    axis_unit = axis / axis_length

    region = (
        "leftLeg"
        if side == "left"
        else "rightLeg"
    )

    leg_vertices = get_vertices(
        vertices,
        region,
    )


    relative = (
        leg_vertices - knee
    )

    t = (
        relative @ axis_unit
    ) / axis_length


    candidate_mask = (
        (t >= 0.05)
        & (t <= 0.80)
    )

    candidates = leg_vertices[
        candidate_mask
    ]

    candidate_t = t[
        candidate_mask
    ]

    if len(candidates) < 20:
        raise ValueError(
            "Not enough lower-leg vertices "
            "to determine calf circumference."
        )

    best_perimeter = -np.inf

    samples = np.linspace(
        0.05,
        0.80,
        51,
    )

    tolerance = 0.025

    for sample_t in samples:

        mask = (
            np.abs(
                candidate_t - sample_t
            )
            <= tolerance
        )

        section = candidates[
            mask
        ]

        if len(section) < 8:
            continue

        perimeter = _cross_section_perimeter(
            section,
            axis_unit,
        )

        if (
            perimeter > 0
            and perimeter > best_perimeter
        ):
            best_perimeter = perimeter

    if not np.isfinite(best_perimeter):
        raise ValueError(
            "Unable to determine calf "
            "cross-section."
        )

    return float(best_perimeter)