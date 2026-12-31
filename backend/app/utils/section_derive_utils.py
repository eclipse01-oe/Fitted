import numpy as np
from scipy.spatial import ConvexHull

from .smpl_seg_utils import get_region


def _project_to_torso_plane(
    points: np.ndarray,
    axis: np.ndarray,
) -> np.ndarray:
    """
    Project 3D points onto the plane perpendicular to `axis`.

    Parameters
    ----------
    points
        Shape (N, 3).

    axis
        Torso axis, shape (3,).

    Returns
    -------
    np.ndarray
        Shape (N, 2).
    """

    axis = axis / (
        np.linalg.norm(axis) + 1e-8
    )

    # Choose a reference direction that is not
    # parallel to the torso axis.
    reference = np.array(
        [0.0, 0.0, 1.0],
        dtype=np.float64,
    )

    if abs(np.dot(axis, reference)) > 0.9:
        reference = np.array(
            [1.0, 0.0, 0.0],
            dtype=np.float64,
        )

    # First perpendicular direction.
    u = np.cross(
        axis,
        reference,
    )

    u /= (
        np.linalg.norm(u) + 1e-8
    )

    # Second perpendicular direction.
    v = np.cross(
        axis,
        u,
    )

    v /= (
        np.linalg.norm(v) + 1e-8
    )

    return np.column_stack(
        [
            points @ u,
            points @ v,
        ]
    )


def _cross_section_perimeter(
    points: np.ndarray,
    axis: np.ndarray,
) -> float:
    """
    Estimate the perimeter of a torso cross-section.

    The points are projected onto the plane
    perpendicular to the torso axis and their
    convex-hull perimeter is calculated.
    """

    if len(points) < 3:
        return 0.0

    projected = _project_to_torso_plane(
        points,
        axis,
    )

    try:
        hull = ConvexHull(projected)

    except Exception:
        return 0.0

    perimeter = 0.0

    hull_points = projected[
        hull.vertices
    ]

    for i in range(len(hull_points)):
        p1 = hull_points[i]
        p2 = hull_points[
            (i + 1) % len(hull_points)
        ]

        perimeter += np.linalg.norm(
            p2 - p1
        )

    return float(perimeter)



def _circumference_at_joint(
    vertices: np.ndarray,
    joint: np.ndarray,
    axis: np.ndarray,
    region_vertices: np.ndarray,
    radius: float,
) -> float:
    """
    Estimate circumference around a known
    anatomical joint.

    Parameters
    ----------
    vertices
        Full SMPL mesh vertices.

    joint
        Known joint coordinate, shape (3,).

    axis
        Anatomical axis through the joint.

    region_vertices
        Vertices from the relevant body region.

    radius
        Distance around the joint used to
        collect nearby mesh vertices.

    Returns
    -------
    float
        Estimated circumference.
    """

    axis = axis / (
        np.linalg.norm(axis) + 1e-8
    )

    relative = (
        region_vertices - joint
    )

    # Remove the component along the
    # anatomical axis.
    axial_component = (
        relative @ axis
    )

    perpendicular = (
        relative
        - np.outer(
            axial_component,
            axis,
        )
    )

    radial_distance = np.linalg.norm(
        perpendicular,
        axis=1,
    )

    mask = (
        radial_distance <= radius
    )

    section = region_vertices[
        mask
    ]

    if len(section) < 8:
        return 0.0

    return _cross_section_perimeter(
        section,
        axis,
    )