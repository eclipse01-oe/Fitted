"""Semantic garment-region segmentation over a continuous garment mask.

Regions are labels on one shared image/mesh domain; they are not separate
pattern pieces. Garment profiles supply semantic landmarks, while this first
implementation supports the upper-body landmark vocabulary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cv2
import numpy as np


REGION_BACKGROUND = 0
REGION_CHEST = 1
REGION_TORSO = REGION_CHEST  # Backwards-compatible name for the upper torso.
REGION_LEFT_SLEEVE = 2
REGION_RIGHT_SLEEVE = 3
REGION_UPPER_CHEST = 4
REGION_LOWER_TORSO = 5


@dataclass(frozen=True)
class GarmentRegionMap:
    """A mutually exclusive region label map clipped to the garment alpha."""

    labels: np.ndarray
    coverage: float

    def mask(self, region: int) -> np.ndarray:
        return self.labels == int(region)


def build_garment_region_map(
    image_rgba: np.ndarray,
    landmarks: Mapping[str, tuple[float, float]],
) -> GarmentRegionMap:
    """Partition an upper-body garment mask into torso, sleeves and upper chest.

    The regions share their semantic boundaries and remain in the same
    coordinate space. This function does not cut, duplicate or disconnect
    mesh vertices. Ambiguous/missing landmarks are rejected instead of
    guessing fixed image fractions.
    """
    image = np.asarray(image_rgba)
    if image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError("Region segmentation requires an RGBA uint8 garment image.")

    required = {
        "torso": (
            "armpit_l", "side_seam_l_mid", "hem_l_corner", "hem_center",
            "hem_r_corner", "side_seam_r_mid", "armpit_r",
        ),
        "left_sleeve": (
            "shoulder_l", "sleeve_l_outer_edge_mid", "cuff_l",
            "cuff_l_inner", "sleeve_l_inner_edge", "armpit_l",
        ),
        "right_sleeve": (
            "shoulder_r", "sleeve_r_outer_edge_mid", "cuff_r",
            "cuff_r_inner", "sleeve_r_inner_edge", "armpit_r",
        ),
        "upper_chest": (
            "collar_l", "shoulder_l", "armpit_l", "armpit_r",
            "shoulder_r", "collar_r",
        ),
    }
    missing = sorted({name for names in required.values() for name in names if name not in landmarks})
    if missing:
        raise ValueError(f"Region segmentation is missing semantic landmarks: {missing}")

    alpha = image[:, :, 3] > 0
    if not np.any(alpha):
        raise ValueError("Cannot segment regions from an empty garment mask.")

    h, w = alpha.shape
    labels = np.zeros((h, w), dtype=np.uint8)

    def polygon_mask(names: tuple[str, ...]) -> np.ndarray:
        points = np.asarray([landmarks[name] for name in names], dtype=np.float64)
        if points.shape != (len(names), 2) or not np.isfinite(points).all():
            raise ValueError(f"Invalid coordinates in region polygon {names}.")
        points[:, 0] = np.clip(points[:, 0], 0, w - 1)
        points[:, 1] = np.clip(points[:, 1], 0, h - 1)
        polygon = np.rint(points).astype(np.int32)
        if abs(cv2.contourArea(polygon.reshape(-1, 1, 2))) < 4.0:
            raise ValueError(f"Region polygon {names} is degenerate.")
        result = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(result, [polygon], 1)
        return (result > 0) & alpha

    # Split the body at the two side-seam midpoints. Chest and lower torso
    # remain one connected garment domain, but receive different fit envelopes:
    # chest can satisfy the measured underarm width; the waist-to-hem area
    # otherwise stays close to the observed silhouette.
    chest = polygon_mask((
        "armpit_l", "armpit_r", "side_seam_r_mid", "side_seam_l_mid",
    ))
    lower_torso = polygon_mask((
        "side_seam_l_mid", "side_seam_r_mid", "hem_r_corner",
        "hem_center", "hem_l_corner",
    ))
    left_sleeve = polygon_mask(required["left_sleeve"])
    right_sleeve = polygon_mask(required["right_sleeve"])
    upper_chest = polygon_mask(required["upper_chest"])

    # The sleeve polygons own the actual sleeve extensions. The chest and
    # lower-torso polygons own the body below the armhole junctions; upper
    # chest fills the shoulder bridge only where no other region owns pixels.
    labels[chest] = REGION_CHEST
    labels[lower_torso & (labels == REGION_BACKGROUND)] = REGION_LOWER_TORSO
    labels[left_sleeve & (labels == REGION_BACKGROUND)] = REGION_LEFT_SLEEVE
    labels[right_sleeve & (labels == REGION_BACKGROUND)] = REGION_RIGHT_SLEEVE
    labels[upper_chest & (labels == REGION_BACKGROUND)] = REGION_UPPER_CHEST

    assigned = (labels > REGION_BACKGROUND) & alpha
    coverage = float(np.count_nonzero(assigned) / max(np.count_nonzero(alpha), 1))
    if not np.any(chest) or not np.any(lower_torso) or not np.any(left_sleeve) or not np.any(right_sleeve):
        raise ValueError("Region segmentation failed to identify chest, lower torso and both sleeves.")
    return GarmentRegionMap(labels=labels, coverage=coverage)


__all__ = [
    "GarmentRegionMap",
    "build_garment_region_map",
    "REGION_BACKGROUND",
    "REGION_TORSO",
    "REGION_CHEST",
    "REGION_LOWER_TORSO",
    "REGION_LEFT_SLEEVE",
    "REGION_RIGHT_SLEEVE",
    "REGION_UPPER_CHEST",
]
