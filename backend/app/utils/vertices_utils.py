from __future__ import annotations

from typing import Literal

import numpy as np

from .smpl_seg_utils import get_vertices, VertexRegion


Axis = Literal["x", "y", "z"]


def merge_regions(
    vertices: np.ndarray,
    *regions: VertexRegion,
) -> np.ndarray:
    """
    Merge multiple SMPL body regions into one array.

    Parameters
    ----------
    vertices
        Shape:
            (6890, 3)

    regions
        Any number of SMPL segmentation names.

    Returns
    -------
    np.ndarray

        Shape:
            (N, 3)

        N depends on the selected regions.

    Example
    -------
    >>> merge_regions(
    ...     vertices,
    ...     "spine",
    ...     "leftShoulder",
    ...     "rightShoulder",
    ... )
    """

    parts = []

    for region in regions:
        parts.append(get_vertices(vertices, region))

    return np.concatenate(parts, axis=0)


def slice_vertices(
    vertices: np.ndarray,
    axis: Axis,
    value: float,
    tolerance: float,
) -> np.ndarray:
    """
    Extract vertices lying inside a thin slice.

    Parameters
    ----------
    vertices
        Shape:
            (N, 3)

    axis
        Coordinate axis.

        x -> left/right

        y -> height

        z -> depth

    value
        Slice position.

    tolerance
        Half-thickness of the slice.

    Returns
    -------
    np.ndarray

        Shape:
            (M, 3)

        M depends on how many vertices fall inside
        the slice.
    """

    axis_map = {
        "x": 0,
        "y": 1,
        "z": 2,
    }

    idx = axis_map[axis]

    mask = (
        np.abs(vertices[:, idx] - value)
        <= tolerance
    )

    return vertices[mask]


def order_slice_points(
    points: np.ndarray,
) -> np.ndarray:
    """
    Order slice points clockwise.

    This is required before computing a perimeter.

    Parameters
    ----------
    points
        Shape:
            (N, 3)

    Returns
    -------
    np.ndarray

        Shape:
            (N, 3)

    Notes
    -----
    The current implementation assumes the slice is
    horizontal (constant y).

    Therefore we project onto the X-Z plane and sort
    by polar angle.

    This works well for chest, waist, hips, neck,
    thighs, calves, wrists and similar measurements.
    """

    if len(points) == 0:
        return points

    center = points.mean(axis=0)

    dx = points[:, 0] - center[0]
    dz = points[:, 2] - center[2]

    angles = np.arctan2(dz, dx)

    order = np.argsort(angles)

    return points[order]



def closed_polyline_length(
    points: np.ndarray,
) -> float:
    """
    Compute the perimeter of ordered points.

    Parameters
    ----------
    points
        Shape:
            (N, 3)

        Points MUST already be ordered around
        the body.

    Returns
    -------
    float
        Perimeter.
    """

    if len(points) < 2:
        return 0.0

    total = 0.0

    for current, nxt in zip(points[:-1], points[1:]):
        total += np.linalg.norm(nxt - current)

    total += np.linalg.norm(points[0] - points[-1])

    return float(total)


def region_width(
    region_vertices: np.ndarray,
) -> float:
    """
    Compute the left-to-right width of a body region.

    Parameters
    ----------
    region_vertices
        Shape:
            (N, 3)

        Vertices belonging to the region.

    Returns
    -------
    float
        Width in model units.
    """

    x = region_vertices[:, 0]

    return float(x.max() - x.min())


def region_height(
    region_vertices: np.ndarray,
) -> float:
    """
    Compute the top-to-bottom height of a body region.

    Parameters
    ----------
    region_vertices
        Shape:
            (N, 3)

        Vertices belonging to the region.

    Returns
    -------
    float
        Height in model units.
    """

    y = region_vertices[:, 1]

    return float(y.max() - y.min())



def region_length(
    region_vertices: np.ndarray,
) -> float:
    """
    Compute the front-to-back depth of a body region.

    Parameters
    ----------
    region_vertices
        Shape:
            (N, 3)

        Vertices belonging to the region.

    Returns
    -------
    float
    """

    z = region_vertices[:, 2]

    return float(z.max() - z.min())



def region_circumference(
    region_vertices: np.ndarray,
) -> float:
    """
    Approximate the circumference of a body region using
    Ramanujan's ellipse approximation.

    Parameters
    ----------
    region_vertices
        Shape:
            (N, 3)

    region
        SMPL body region.

    Returns
    -------
    float
        Circumference in model units.
    """

    width = region_width(
        region_vertices
    )

    length = region_length(
        region_vertices
    )

    semi_width = width / 2
    semi_length = length / 2

    return float(
        np.pi * (3 * (semi_width + semi_length)
        - np.sqrt((3 * semi_width + semi_length) 
        * (semi_width + 3 * semi_length))
        )
    )