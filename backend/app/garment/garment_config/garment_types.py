from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np


ImageInput: TypeAlias = str | Path | bytes | np.ndarray

GarmentView = Literal["front", "back"]
ClothCategory = Literal["upper", "lower", "full"]


@dataclass(frozen=True)
class SegmentationConfig:
    """Model and optional clothing class used to extract an image mask.

    ``u2net_cloth_seg`` requires one clothing category. Human segmentation
    uses a separate model and therefore does not accept ``cloth_category``.
    Other rembg models can be selected by their registered model name.
    """

    model: str = "u2netp"
    cloth_category: ClothCategory | None = None

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("Segmentation model must not be empty.")

        if self.model == "u2net_cloth_seg":
            if self.cloth_category not in ("upper", "lower", "full"):
                raise ValueError(
                    "u2net_cloth_seg requires cloth_category to be "
                    "'upper', 'lower', or 'full'."
                )
        elif self.cloth_category is not None:
            raise ValueError(
                "cloth_category can only be set when model='u2net_cloth_seg'."
            )


MappingStatus = Literal[
    "candidate",
    "verified",
    "unmapped",
    "unsupported",
]

BoundaryType = Literal[
    "line",
    "quadratic_bezier",
    "cubic_bezier",
    "silhouette",
]

ParameterValue: TypeAlias = str | int | float | bool | None


@dataclass(frozen=True)
class GarmentIQKeypoint:
    """
    A direct HRNet keypoint.

    ID is one-based and corresponds to the position
    in the GarmentIQ coordinate array.

    Name is None when GarmentIQ does not provide
    a semantic description.
    """

    id: int
    name: str | None


@dataclass(frozen=True)
class DerivedLandmark:
    """
    A landmark defined by GarmentIQ's derivation instructions.

    These are not necessarily direct HRNet predictions.
    Their IDs may exceed the model's coordinate count.
    """

    id: int
    name: str
    function: str
    parameters: tuple[tuple[str, ParameterValue], ...] = ()
    neighbor_landmark_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class MeasurementDefinition:
    """A measurement defined by GarmentIQ."""

    name: str
    start_landmark_id: int
    end_landmark_id: int
    description: str | None = None


@dataclass(frozen=True)
class GarmentIQClassSchema:
    """
    Complete landmark definition for one GarmentIQ class.

    Every direct model keypoint must be represented,
    including unnamed keypoints.
    """

    name: str
    keypoints: tuple[GarmentIQKeypoint, ...]
    derived_landmarks: tuple[DerivedLandmark, ...] = ()
    measurements: tuple[MeasurementDefinition, ...] = ()

    @property
    def model_keypoint_count(self) -> int:
        return len(self.keypoints)


@dataclass(frozen=True)
class LandmarkMapping:
    """
    Maps a GarmentIQ landmark to a FITTED semantic name.

    Numeric IDs are class-specific.

    Mapping status remains 'candidate' until the relationship
    has been validated against garment geometry and orientation.
    """

    garmentiq_class: str
    view: GarmentView
    landmark_id: int
    garmentiq_name: str | None
    fitted_name: str | None
    status: MappingStatus = "candidate"


@dataclass(frozen=True)
class PanelBoundarySegment:
    """
    Describes one ordered segment of a panel's outer boundary.

    Landmark names refer to FITTED semantic names, not GarmentIQ IDs.
    Internal openings (such as a front neckline) belong in the profile's
    opening definitions and must not be inserted into this outer boundary.

    Connection geometry is explicit:
    - line: no control landmarks
    - quadratic_bezier: one control landmark
    - cubic_bezier: two control landmarks
    - silhouette: follows an image-derived contour and has no controls
    """

    start_landmark: str
    end_landmark: str
    boundary_type: BoundaryType = "line"
    control_landmarks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.start_landmark or not self.end_landmark:
            raise ValueError("Boundary segments require start and end landmarks.")
        if self.start_landmark == self.end_landmark:
            raise ValueError("A boundary segment must connect two distinct landmarks.")

        expected_controls = {
            "line": 0,
            "quadratic_bezier": 1,
            "cubic_bezier": 2,
            "silhouette": 0,
        }[self.boundary_type]
        if len(self.control_landmarks) != expected_controls:
            raise ValueError(
                f"{self.boundary_type} requires exactly {expected_controls} "
                f"control landmark(s); received {len(self.control_landmarks)}."
            )
        if len(set(self.control_landmarks)) != len(self.control_landmarks):
            raise ValueError("Boundary control landmarks must be unique.")
        if set(self.control_landmarks) & {
            self.start_landmark,
            self.end_landmark,
        }:
            raise ValueError("Control landmarks must differ from segment endpoints.")


@dataclass(frozen=True)
class PanelDefinition:
    """
    Defines one individual fabric panel.

    landmark_names:
        Semantic landmarks available for constructing this panel.

    boundary_segments:
        Ordered geometric segments forming the panel's external outline.
        Internal openings are represented separately by GarmentProfile and
        are not part of this sequence.
    """

    name: str
    view: GarmentView
    landmark_names: tuple[str, ...]
    boundary_segments: tuple[PanelBoundarySegment, ...] = ()
    outer_boundary_landmarks: tuple[str, ...] = ()
    construction_junction_landmarks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.outer_boundary_landmarks) != len(set(self.outer_boundary_landmarks)):
            raise ValueError("Outer boundary landmarks must be unique and ordered.")
        unknown = set(self.outer_boundary_landmarks) - set(self.landmark_names)
        if unknown:
            raise ValueError(f"Outer boundary contains undeclared panel landmarks: {sorted(unknown)}")
        if self.outer_boundary_landmarks and len(self.outer_boundary_landmarks) < 3:
            raise ValueError("An outer boundary requires at least three landmarks.")
        if len(self.construction_junction_landmarks) != len(set(self.construction_junction_landmarks)):
            raise ValueError("Construction junction landmarks must be unique.")
        unknown_junctions = set(self.construction_junction_landmarks) - set(self.landmark_names)
        if unknown_junctions:
            raise ValueError(
                f"Construction junctions contain undeclared panel landmarks: {sorted(unknown_junctions)}"
            )
        if set(self.outer_boundary_landmarks) & set(self.construction_junction_landmarks):
            raise ValueError("Construction junctions must not be treated as outer-boundary landmarks.")


@dataclass(frozen=True)
class Edge:
    """
    A semantic edge used by a seam or opening definition.

    These names refer to FITTED landmarks. An opening edge is internal
    boundary information; it must not be treated as an outer silhouette edge.
    """

    panel: str
    landmark_a: str
    landmark_b: str


@dataclass(frozen=True)
class GarmentProfile:
    """
    FITTED garment construction profile.

    This describes how a garment is represented and assembled,
    independently of the actual coordinates detected for
    an individual garment image. The selected GarmentIQ detector
    class is stored here so callers only need to select a profile.

    Panel boundary segments describe external outlines. Front and back
    openings are kept separately, so an internal neckline can be retained
    as opening geometry without becoming part of the panel's outer boundary.
    """

    name: str
    garmentiq_class: str | None
    panels: tuple[PanelDefinition, ...]
    landmark_mappings: tuple[LandmarkMapping, ...]
    seams: tuple[tuple[Edge, Edge], ...]
    front_openings: tuple[Edge, ...]
    back_openings: tuple[Edge, ...]
    mapping_status: MappingStatus = "candidate"
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)


@dataclass
class Garment3DPanel:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    landmarks: dict[str, np.ndarray]


@dataclass
class Garment3D:
    profile: GarmentProfile
    vertices: np.ndarray
    faces: np.ndarray


@dataclass
class FittedPanel:
    name: str
    vertices_3d: np.ndarray
    faces: np.ndarray
    garment_landmarks_3d: dict[str, np.ndarray]
    body_targets_3d: dict[str, np.ndarray]
    landmark_errors: dict[str, float]
    scale: float


@dataclass
class FittedGarment:
    profile: GarmentProfile
    panels: dict[str, FittedPanel]
    fit_score: float
