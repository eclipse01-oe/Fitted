import numpy as np
from typing import Literal

from .smpl_seg_utils import get_region
from .section_derive_utils import (
    _cross_section_perimeter,
    _project_to_torso_plane
)


def get_waist_landmark(
    vertices: np.ndarray,
    neck: np.ndarray,
    pelvis: np.ndarray,
) -> np.ndarray:
    """
    Estimate a virtual anatomical waist landmark
    from the SMPL torso mesh.

    The waist is determined from the narrowest
    torso cross-section between the neck and pelvis.

    Parameters
    ----------
    vertices
        SMPL vertices, shape (6890, 3).

    neck
        Neck joint coordinate, shape (3,).

    pelvis
        Pelvis coordinate, shape (3,).

    Returns
    -------
    np.ndarray
        Estimated waist coordinate, shape (3,).
    """

    torso_regions: list[
        Literal["spine", "spine1", "spine2", "hips"]
    ] = [
        "spine",
        "spine1",
        "spine2",
        "hips",
    ]

    torso_indices = []

    for region in torso_regions:
        torso_indices.extend(
            get_region(region)
        )

    torso_indices = np.asarray(
        torso_indices,
        dtype=np.int64,
    )

    torso_vertices = vertices[
        torso_indices
    ]

    axis = neck - pelvis

    axis_length = np.linalg.norm(axis)

    if axis_length < 1e-8:
        raise ValueError(
            "Neck and pelvis are too close "
            "to determine torso axis."
        )

    axis_unit = (
        axis / axis_length
    )

    # Position of every torso vertex along
    # the neck-pelvis axis.
    relative = (
        torso_vertices - pelvis
    )

    t = (
        relative @ axis_unit
    ) / axis_length

    # Waist normally lies in the lower-middle
    # portion of the torso, above the pelvis.
    candidate_mask = (
        (t >= 0.30)
        & (t <= 0.70)
    )

    candidates = torso_vertices[
        candidate_mask
    ]

    candidate_t = t[
        candidate_mask
    ]

    if len(candidates) < 20:
        raise ValueError(
            "Not enough torso vertices "
            "to determine waist."
        )

    # Search multiple cross-sections.
    best_perimeter = np.inf
    best_t = None

    samples = np.linspace(
        0.30,
        0.70,
        41,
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
            and perimeter < best_perimeter
        ):
            best_perimeter = perimeter
            best_t = sample_t

    if best_t is None:
        raise ValueError(
            "Unable to determine waist "
            "cross-section."
        )

    # Convert the selected position back
    # into a 3D point.
    waist = (
        pelvis
        + best_t * axis
    )

    return waist


def waist_circumference_measurement(
    vertices: np.ndarray,
    neck: np.ndarray,
    pelvis: np.ndarray,
) -> float:
    """
    Estimate waist circumference from the
    narrowest torso cross-section.

    Returns
    -------
    float
        Waist circumference in SMPL model units.
    """

    torso_regions: list[
        Literal["spine", "spine1", "spine2", "hips"]
    ] = [
        "spine",
        "spine1",
        "spine2",
        "hips",
    ]

    torso_indices = []

    for region in torso_regions:
        torso_indices.extend(
            get_region(region)
        )

    torso_indices = np.asarray(
        torso_indices,
        dtype=np.int64,
    )

    torso_vertices = vertices[
        torso_indices
    ]

    axis = neck - pelvis

    axis_length = np.linalg.norm(axis)

    if axis_length < 1e-8:
        raise ValueError(
            "Neck and pelvis are too close "
            "to determine torso axis."
        )

    axis_unit = (
        axis / axis_length
    )

    relative = (
        torso_vertices - pelvis
    )

    t = (
        relative @ axis_unit
    ) / axis_length

    candidate_mask = (
        (t >= 0.30)
        & (t <= 0.70)
    )

    candidates = torso_vertices[
        candidate_mask
    ]

    candidate_t = t[
        candidate_mask
    ]

    best_perimeter = np.inf

    samples = np.linspace(
        0.30,
        0.70,
        41,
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
            and perimeter < best_perimeter
        ):
            best_perimeter = perimeter

    if not np.isfinite(best_perimeter):
        raise ValueError(
            "Unable to determine waist "
            "circumference."
        )

    return float(best_perimeter)


def waist_width_measurement(
    vertices: np.ndarray,
    neck: np.ndarray,
    pelvis: np.ndarray,
) -> float:
    """
    Estimate waist width at the narrowest
    torso cross-section.
    """

    torso_regions: list[
        Literal["spine", "spine1", "spine2", "hips"]
    ] = [
        "spine",
        "spine1",
        "spine2",
        "hips",
    ]

    torso_indices = []

    for region in torso_regions:
        torso_indices.extend(
            get_region(region)
        )

    torso_indices = np.asarray(
        torso_indices,
        dtype=np.int64,
    )

    torso_vertices = vertices[
        torso_indices
    ]

    axis = neck - pelvis

    axis_length = np.linalg.norm(axis)

    if axis_length < 1e-8:
        raise ValueError(
            "Neck and pelvis are too close."
        )

    axis_unit = (
        axis / axis_length
    )

    relative = (
        torso_vertices - pelvis
    )

    t = (
        relative @ axis_unit
    ) / axis_length

    candidates = torso_vertices[
        (t >= 0.30) &
        (t <= 0.70)
    ]

    candidate_t = t[
        (t >= 0.30) &
        (t <= 0.70)
    ]

    best_perimeter = np.inf
    best_section = None

    samples = np.linspace(
        0.30,
        0.70,
        41,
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
            and perimeter < best_perimeter
        ):
            best_perimeter = perimeter
            best_section = section

    if best_section is None:
        raise ValueError(
            "Unable to determine waist section."
        )

    projected = _project_to_torso_plane(
        best_section,
        axis_unit,
    )

    # Width = maximum horizontal span
    # of the cross-section.
    width = (
        projected[:, 0].max()
        - projected[:, 0].min()
    )

    return float(width)