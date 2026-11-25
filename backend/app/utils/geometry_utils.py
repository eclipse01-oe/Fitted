import numpy as np
from typing import Iterable


def distance_3d(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute the Euclidean distance between two 3D points.

    Parameters
    ----------
    a : np.ndarray
        First point [x, y, z]

    b : np.ndarray
        Second point [x, y, z]

    Returns
    -------
    float
        Distance between the points.
    """
    return float(np.linalg.norm(a - b))


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute the midpoint between two 3D points.

    Returns
    -------
    np.ndarray
        Midpoint [x, y, z]
    """
    return (a + b) / 2.0


def polyline_length(points: Iterable[np.ndarray]) -> float:
    """
    Compute the length of a connected path.

    Example
    -------
    A ---- B ---- C

    returns

    AB + BC
    """
    points = list(points)

    if len(points) < 2:
        return 0.0

    total = 0.0

    for current, next_point in zip(points[:-1], points[1:]):
        total += distance_3d(current, next_point)

    return total


def angle_between(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    degrees: bool = True,
) -> float:
    """
    Compute the angle ABC.

    The angle is measured at point B.

          A
         /
        /
       B------C

    Parameters
    ----------
    a, b, c : np.ndarray
        Three 3D points.

    degrees : bool
        Return angle in degrees if True.
        Otherwise radians.

    Returns
    -------
    float
        Angle ABC.
    """

    ba = a - b
    bc = c - b

    ba = ba / np.linalg.norm(ba)
    bc = bc / np.linalg.norm(bc)

    cosine = np.clip(np.dot(ba, bc), -1.0, 1.0)

    angle = np.arccos(cosine)

    if degrees:
        angle = np.degrees(angle)

    return float(angle)
