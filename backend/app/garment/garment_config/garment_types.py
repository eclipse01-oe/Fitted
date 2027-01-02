from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np


ImageInput: TypeAlias = str | Path | bytes | np.ndarray

GarmentView = Literal["front", "back"]
ClothCategory = Literal["upper", "lower", "full"]
PatternPieceKind = Literal["bodice", "sleeve", "panel"]
PatternEdgeRole = Literal[
    "armhole",
    "sleeve_cap",
    "shoulder_seam",
    "side_seam",
    "underarm_seam",
    "neckline",
    "hem",
    "cuff",
    "outer_sleeve_outline",
    "panel_seam",
]
PatternEdgeGeometry = Literal["line", "curve"]
PatternEdgeGeometrySource = Literal[
    "silhouette",
    "landmark_path",
    "construction_inference",
]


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

    construction_junction_landmarks:
        Points where panel construction paths meet, such as an underarm junction.

    internal_landmarks:
        Points on internal openings or sewing/construction paths. They remain
        available for pattern construction but are not checked against the
        photographed garment's outer silhouette.

    outer_boundary_correction_limits:
        Explicit (landmark, maximum offset ratio) rules for accepting nearest-
        contour candidates as geometry coordinates. The ratio is relative to
        the selected silhouette's bounding-box diagonal; detector coordinates
        remain unchanged.
    """

    name: str
    view: GarmentView
    landmark_names: tuple[str, ...]
    boundary_segments: tuple[PanelBoundarySegment, ...] = ()
    outer_boundary_landmarks: tuple[str, ...] = ()
    construction_junction_landmarks: tuple[str, ...] = ()
    internal_landmarks: tuple[str, ...] = ()
    outer_boundary_correction_limits: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.boundary_segments:
            segment_landmarks = {
                name
                for segment in self.boundary_segments
                for name in (
                    segment.start_landmark,
                    segment.end_landmark,
                    *segment.control_landmarks,
                )
            }
            unknown_boundary_landmarks = segment_landmarks - set(self.landmark_names)
            if unknown_boundary_landmarks:
                raise ValueError(
                    f"Panel boundary contains undeclared landmarks: {sorted(unknown_boundary_landmarks)}"
                )
            for current, following in zip(
                self.boundary_segments,
                (*self.boundary_segments[1:], self.boundary_segments[0]),
            ):
                if current.end_landmark != following.start_landmark:
                    raise ValueError(
                        f"Panel '{self.name}' boundary segments must form one ordered closed outline; "
                        f"'{current.end_landmark}' does not connect to '{following.start_landmark}'."
                    )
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
        if len(self.internal_landmarks) != len(set(self.internal_landmarks)):
            raise ValueError("Internal landmarks must be unique.")
        unknown_internal = set(self.internal_landmarks) - set(self.landmark_names)
        if unknown_internal:
            raise ValueError(
                f"Internal landmarks contain undeclared panel landmarks: {sorted(unknown_internal)}"
            )
        if set(self.internal_landmarks) & (
            set(self.outer_boundary_landmarks) | set(self.construction_junction_landmarks)
        ):
            raise ValueError(
                "Internal landmarks must be distinct from outer-boundary landmarks "
                "and construction junctions."
            )
        correction_names = tuple(
            name for name, _ in self.outer_boundary_correction_limits
        )
        if len(correction_names) != len(set(correction_names)):
            raise ValueError("Outer-boundary correction rules must be unique.")
        if set(correction_names) - set(self.outer_boundary_landmarks):
            raise ValueError(
                "Boundary corrections may only target declared outer-boundary landmarks."
            )
        for name, maximum_offset_ratio in self.outer_boundary_correction_limits:
            if (
                not np.isfinite(maximum_offset_ratio)
                or maximum_offset_ratio <= 0
                or maximum_offset_ratio > 0.25
            ):
                raise ValueError(
                    f"Boundary correction limit for '{name}' must be in (0, 0.25]."
                )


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
class PatternPieceDefinition:
    """One physical fabric piece in the garment's sewing construction.

    A piece may draw information from more than one photograph. For example,
    a sleeve uses its front and back views to define both halves of its cap
    and its underarm seam. These are pattern pieces, not image crops.
    """

    name: str
    kind: PatternPieceKind
    source_views: tuple[GarmentView, ...]
    landmark_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A pattern piece requires a name.")
        if not self.source_views or len(self.source_views) != len(set(self.source_views)):
            raise ValueError("A pattern piece requires unique source views.")
        if not self.landmark_names or len(self.landmark_names) != len(set(self.landmark_names)):
            raise ValueError("A pattern piece requires unique landmark names.")


@dataclass(frozen=True)
class PatternEdgeDefinition:
    """A named boundary or sewing edge belonging to one physical pattern piece.

    The ordered landmark path records available geometric anchors. It is not
    itself a finished spline or a measured sewing curve.
    """

    name: str
    piece_name: str
    source_view: GarmentView
    role: PatternEdgeRole
    landmark_path: tuple[str, ...]
    geometry: PatternEdgeGeometry
    geometry_source: PatternEdgeGeometrySource

    def __post_init__(self) -> None:
        if not self.name or not self.piece_name:
            raise ValueError("A pattern edge requires a name and owning piece.")
        if len(self.landmark_path) < 2:
            raise ValueError("A pattern edge requires at least two ordered landmarks.")
        if len(self.landmark_path) != len(set(self.landmark_path)):
            raise ValueError("A pattern edge landmark path cannot repeat landmarks.")


@dataclass(frozen=True)
class SewingSeamDefinition:
    """Two pattern edges that are intended to be sewn together.

    The edge paths should be ordered in opposite directions so their
    corresponding endpoints meet when the pieces are assembled.
    """

    name: str
    edge_a: str
    edge_b: str
    seam_type: Literal[
        "armhole",
        "shoulder",
        "side",
        "sleeve_underarm",
        "panel_join",
    ]

    def __post_init__(self) -> None:
        if not self.name or not self.edge_a or not self.edge_b:
            raise ValueError("A sewing seam requires a name and two edge references.")
        if self.edge_a == self.edge_b:
            raise ValueError("A sewing seam must join two distinct edges.")


@dataclass(frozen=True)
class GarmentConstruction:
    """Physical pattern-piece topology, separate from front/back image views.

    This defines which pieces exist and which of their edges are sewn
    together. It deliberately does not claim that hidden seams or curves
    have already been geometrically reconstructed.
    """

    pieces: tuple[PatternPieceDefinition, ...]
    edges: tuple[PatternEdgeDefinition, ...]
    seams: tuple[SewingSeamDefinition, ...]

    def __post_init__(self) -> None:
        piece_map = {piece.name: piece for piece in self.pieces}
        edge_map = {edge.name: edge for edge in self.edges}
        if len(piece_map) != len(self.pieces):
            raise ValueError("Garment construction contains duplicate pattern pieces.")
        if len(edge_map) != len(self.edges):
            raise ValueError("Garment construction contains duplicate pattern edges.")

        for edge in self.edges:
            piece = piece_map.get(edge.piece_name)
            if piece is None:
                raise ValueError(
                    f"Pattern edge '{edge.name}' references unknown piece '{edge.piece_name}'."
                )
            if edge.source_view not in piece.source_views:
                raise ValueError(
                    f"Pattern edge '{edge.name}' uses view '{edge.source_view}', "
                    f"which is not a source view for piece '{piece.name}'."
                )
            unknown_landmarks = set(edge.landmark_path) - set(piece.landmark_names)
            if unknown_landmarks:
                raise ValueError(
                    f"Pattern edge '{edge.name}' references undeclared landmarks: "
                    f"{sorted(unknown_landmarks)}."
                )
            sleeve_roles = {
                "sleeve_cap", "underarm_seam", "outer_sleeve_outline", "cuff"
            }
            if edge.role in sleeve_roles and piece.kind != "sleeve":
                raise ValueError(
                    f"Pattern edge '{edge.name}' role '{edge.role}' requires a sleeve piece."
                )
            if piece.kind == "sleeve" and edge.role not in sleeve_roles:
                raise ValueError(
                    f"Pattern edge '{edge.name}' role '{edge.role}' is incompatible "
                    "with a sleeve piece."
                )
            if piece.kind == "panel" and edge.role not in {
                "panel_seam", "neckline", "hem", "cuff"
            }:
                raise ValueError(
                    f"Pattern edge '{edge.name}' role '{edge.role}' is incompatible "
                    "with a continuous panel."
                )

        seam_names = [seam.name for seam in self.seams]
        if len(seam_names) != len(set(seam_names)):
            raise ValueError("Garment construction contains duplicate sewing seams.")

        used_edges: set[str] = set()
        for seam in self.seams:
            for edge_name in (seam.edge_a, seam.edge_b):
                if edge_name not in edge_map:
                    raise ValueError(
                        f"Sewing seam '{seam.name}' references unknown edge '{edge_name}'."
                    )
                if edge_name in used_edges:
                    raise ValueError(
                        f"Pattern edge '{edge_name}' is assigned to more than one sewing seam."
                    )
                used_edges.add(edge_name)

            edge_a = edge_map[seam.edge_a]
            edge_b = edge_map[seam.edge_b]
            expected_roles = {
                "armhole": {"armhole", "sleeve_cap"},
                "shoulder": {"shoulder_seam"},
                "side": {"side_seam"},
                "sleeve_underarm": {"underarm_seam"},
                "panel_join": {"panel_seam"},
            }[seam.seam_type]
            if {edge_a.role, edge_b.role} != expected_roles:
                raise ValueError(
                    f"Sewing seam '{seam.name}' of type '{seam.seam_type}' "
                    f"must join edge roles {sorted(expected_roles)}."
                )
            paths_run_opposite = edge_a.landmark_path == tuple(reversed(edge_b.landmark_path))
            if (
                not paths_run_opposite
                and seam.seam_type == "panel_join"
                and {edge_a.source_view, edge_b.source_view} == {"front", "back"}
            ):
                # The same physical side appears on opposite image sides when
                # a garment is turned over. Its view-relative landmark names
                # therefore differ by standalone l/r tokens, even though the
                # path direction is still physically reversed.
                opposite_view_reverse = tuple(
                    "_".join(
                        "r" if token == "l" else "l" if token == "r" else token
                        for token in name.split("_")
                    )
                    for name in reversed(edge_b.landmark_path)
                )
                paths_run_opposite = edge_a.landmark_path == opposite_view_reverse
            if not paths_run_opposite:
                raise ValueError(
                    f"Sewing seam '{seam.name}' has edge landmark paths that "
                    "do not run in opposite directions after view-side correspondence."
                )

            piece_a = piece_map[edge_a.piece_name]
            piece_b = piece_map[edge_b.piece_name]
            if seam.seam_type == "panel_join":
                if piece_a.kind != "panel" or piece_b.kind != "panel" or piece_a.name == piece_b.name:
                    raise ValueError(
                        f"Panel join '{seam.name}' must connect the distinct front and back panels."
                    )
                if {edge_a.source_view, edge_b.source_view} != {"front", "back"}:
                    raise ValueError(
                        f"Panel join '{seam.name}' must pair front and back boundary paths."
                    )
            elif seam.seam_type == "sleeve_underarm":
                if piece_a.name != piece_b.name or piece_a.kind != "sleeve":
                    raise ValueError(
                        f"Sleeve underarm seam '{seam.name}' must join two edges "
                        "of the same sleeve piece."
                    )
                if edge_a.source_view == edge_b.source_view:
                    raise ValueError(
                        f"Sleeve underarm seam '{seam.name}' must combine front "
                        "and back edge observations."
                    )
            else:
                if piece_a.name == piece_b.name:
                    raise ValueError(
                        f"Sewing seam '{seam.name}' must join two different pieces."
                    )
                if edge_a.source_view != edge_b.source_view and seam.seam_type == "armhole":
                    raise ValueError(
                        f"Armhole seam '{seam.name}' must match edges from the same view."
                    )
                if seam.seam_type in ("shoulder", "side") and edge_a.source_view == edge_b.source_view:
                    raise ValueError(
                        f"Sewing seam '{seam.name}' must join front and back observations."
                    )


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

    The optional construction field is the physical cut-and-sew topology.
    The legacy seams field stores paired front/back reference edges; use
    construction.seams for actual pattern-piece assembly relationships.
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
    construction: GarmentConstruction | None = None
    # Name of the separately declared semantic mannequin correspondence profile.
    mapping_profile_name: str | None = None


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
