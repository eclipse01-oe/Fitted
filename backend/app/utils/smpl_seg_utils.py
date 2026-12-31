import json
from typing import Literal
import numpy as np

from ..config.settings import smpl_seg_path

VertexRegion = Literal[
    "head",
    "neck",
    "spine",
    "spine1",
    "spine2",
    "hips",
    "leftShoulder",
    "rightShoulder",
    "leftArm",
    "rightArm",
    "leftForeArm",
    "rightForeArm",
    "leftHand",
    "rightHand",
    "leftHandIndex1",
    "rightHandIndex1",
    "leftUpLeg",
    "rightUpLeg",
    "leftLeg",
    "rightLeg",
    "leftFoot",
    "rightFoot",
    "leftToeBase",
    "rightToeBase",
]

SEG_PATH = smpl_seg_path()

with open(SEG_PATH, "r") as f:
    BODY_SEGMENTS = json.load(f)


def get_region(name: VertexRegion) -> list[int]:
    """
    Return the vertex indices for a body region.

    Example:
        get_region("leftArm")
    """

    if name not in BODY_SEGMENTS:
        raise ValueError(
            f"Unknown body region '{name}'. "
            f"Available regions: {', '.join(BODY_SEGMENTS.keys())}"
        )

    return BODY_SEGMENTS[name]


def get_vertices(
    vertices: np.ndarray,
    region: VertexRegion,
) -> np.ndarray:
    """
    Extract all vertices belonging to one body region.

    Parameters
    -
    vertices
        Shape:
            (6890, 3)

    region
        Example:
            "head"

    Returns
    -
    np.ndarray

        Shape:
            (N, 3)
    """

    indices = get_region(region)

    return vertices[indices]


