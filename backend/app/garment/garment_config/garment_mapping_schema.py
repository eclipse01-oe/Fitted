"""Reusable semantic garment-to-mannequin correspondence declarations.

Garment profiles reference a mapping profile by name; the detailed correspondence
rules live here rather than bloating garment_profiles.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


SurfaceSide = Literal["front", "back", "left", "right", "any"]
PanelName = Literal["front_bodice", "back_bodice", "left_sleeve", "right_sleeve"]


@dataclass(frozen=True)
class MannequinTarget:
    """Semantic target resolved against the currently loaded mannequin mesh."""
    joint: str | None = None
    region: str | None = None
    side: Literal["left", "right", "center"] = "center"
    surface: SurfaceSide = "any"
    joint_fraction: float | None = None
    # Optional local offsets are expressed in metres after physical conversion.
    vertical_offset_m: float = 0.0
    lateral_offset_m: float = 0.0


@dataclass(frozen=True)
class LandmarkCorrespondence:
    garment_landmark: str
    view: Literal["front", "back"]
    panel: PanelName
    target: MannequinTarget
    required: bool = True
    min_confidence: float = 0.0


@dataclass(frozen=True)
class GarmentMappingProfile:
    name: str
    correspondences: tuple[LandmarkCorrespondence, ...]
    max_landmark_error_m: float = 0.035
    max_surface_resolution_distance_m: float = 0.18
    allow_planar_scale: bool = True

    def __post_init__(self):
        keys = [(item.view, item.garment_landmark, item.panel) for item in self.correspondences]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate garment landmark in mapping profile {self.name!r}.")
        if self.max_landmark_error_m <= 0 or self.max_surface_resolution_distance_m <= 0:
            raise ValueError("Mapping validation tolerances must be positive.")


def _c(name, view, panel, joint=None, region=None, side="center",
       surface="any", fraction=None, required=True):
    return LandmarkCorrespondence(
        garment_landmark=name, view=view, panel=panel,
        target=MannequinTarget(
            joint=joint, region=region, side=side, surface=surface,
            joint_fraction=fraction,
        ),
        required=required,
    )


# Front/back image-side labels are intentionally explicit. Back-view l/r labels
# are mirrored by the existing image convention, so the physical side changes.
_SHORT_SLEEVE_FRONT = (
    _c("shoulder_l", "front", "front_bodice", "left_shoulder", "leftShoulder", "left", "front"),
    _c("shoulder_r", "front", "front_bodice", "right_shoulder", "rightShoulder", "right", "front"),
    _c("armpit_l", "front", "front_bodice", "left_shoulder", "leftArm", "left", "front", fraction=0.12),
    _c("armpit_r", "front", "front_bodice", "right_shoulder", "rightArm", "right", "front", fraction=0.12),
    _c("collar_l", "front", "front_bodice", "neck", "neck", "left", "front"),
    _c("collar_r", "front", "front_bodice", "neck", "neck", "right", "front"),
    _c("collar_center_inner", "front", "front_bodice", "neck", "neck", "center", "front"),
    _c("side_seam_l_mid", "front", "front_bodice", None, "torso_surface", "left", "front"),
    _c("side_seam_r_mid", "front", "front_bodice", None, "torso_surface", "right", "front"),
    _c("hem_center", "front", "front_bodice", "mid_hip", "hips", "center", "front"),
    _c("shoulder_l", "front", "left_sleeve", "left_shoulder", "leftShoulder", "left", "front"),
    _c("sleeve_l_inner_edge", "front", "left_sleeve", "left_shoulder", "leftArm", "left", "front", fraction=0.12),
    _c("cuff_l_center", "front", "left_sleeve", "left_shoulder", "leftArm", "left", "front", fraction=0.55),
    _c("shoulder_r", "front", "right_sleeve", "right_shoulder", "rightShoulder", "right", "front"),
    _c("sleeve_r_inner_edge", "front", "right_sleeve", "right_shoulder", "rightArm", "right", "front", fraction=0.12),
    _c("cuff_r_center", "front", "right_sleeve", "right_shoulder", "rightArm", "right", "front", fraction=0.55),
    _c("sleeve_l_outer_edge_mid", "front", "left_sleeve", "left_shoulder", "leftArm", "left", "any", fraction=0.35),
    _c("sleeve_r_outer_edge_mid", "front", "right_sleeve", "right_shoulder", "rightArm", "right", "any", fraction=0.35),
)
_SHORT_SLEEVE_BACK = (
    _c("shoulder_r", "back", "back_bodice", "left_shoulder", "leftShoulder", "left", "back"),
    _c("shoulder_l", "back", "back_bodice", "right_shoulder", "rightShoulder", "right", "back"),
    _c("armpit_r", "back", "back_bodice", "left_shoulder", "leftArm", "left", "back", fraction=0.12),
    _c("armpit_l", "back", "back_bodice", "right_shoulder", "rightArm", "right", "back", fraction=0.12),
    _c("collar_r", "back", "back_bodice", "neck", "neck", "left", "back"),
    _c("collar_l", "back", "back_bodice", "neck", "neck", "right", "back"),
    _c("collar_center_inner", "back", "back_bodice", "neck", "neck", "center", "back"),
    _c("side_seam_r_mid", "back", "back_bodice", None, "torso_surface", "left", "back"),
    _c("side_seam_l_mid", "back", "back_bodice", None, "torso_surface", "right", "back"),
    _c("hem_center", "back", "back_bodice", "mid_hip", "hips", "center", "back"),
    _c("shoulder_r", "back", "left_sleeve", "left_shoulder", "leftShoulder", "left", "back"),
    _c("sleeve_r_inner_edge", "back", "left_sleeve", "left_shoulder", "leftArm", "left", "back", fraction=0.12),
    _c("cuff_r_center", "back", "left_sleeve", "left_shoulder", "leftArm", "left", "front", fraction=0.55),
    _c("shoulder_l", "back", "right_sleeve", "right_shoulder", "rightShoulder", "right", "back"),
    _c("sleeve_l_inner_edge", "back", "right_sleeve", "right_shoulder", "rightArm", "right", "back", fraction=0.12),
    _c("cuff_l_center", "back", "right_sleeve", "right_shoulder", "rightArm", "right", "front", fraction=0.55),
)

SHORT_SLEEVE_SHIRT_MAPPING = GarmentMappingProfile(
    name="short_sleeve_shirt",
    correspondences=(*_SHORT_SLEEVE_FRONT, *_SHORT_SLEEVE_BACK),
)

MAPPING_PROFILES = {SHORT_SLEEVE_SHIRT_MAPPING.name: SHORT_SLEEVE_SHIRT_MAPPING}


def get_mapping_profile(name: str) -> GarmentMappingProfile:
    try:
        return MAPPING_PROFILES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown garment mapping profile {name!r}; available: {sorted(MAPPING_PROFILES)}") from exc
