from .garment_types import (
    Edge,
    FittedGarment,
    FittedPanel,
    Garment3D,
    Garment3DPanel,
    GarmentProfile,
    GarmentView,
    GarmentConstruction,
    PatternPieceDefinition,
    PatternEdgeDefinition,
    SewingSeamDefinition,
    SegmentationConfig,
    LandmarkMapping,
    MappingStatus,
    PanelDefinition,
)

from .garmentiq_landmark_profile import (
    _LONG_SLEEVE_DRESS_MAPPINGS,
    _LONG_SLEEVE_TOP_MAPPINGS,
    _SHORT_SLEEVE_DRESS_MAPPINGS,
    _SHORT_SLEEVE_TOP_MAPPINGS,
    _SHORTS_MAPPINGS,
    _SKIRT_MAPPINGS,
    _TROUSERS_MAPPINGS,
    _VEST_DRESS_MAPPINGS,
    _VEST_MAPPINGS,
)


UPPER_CLOTHING_SEGMENTATION = SegmentationConfig(
    model="u2net_cloth_seg",
    cloth_category="upper",
)
LOWER_CLOTHING_SEGMENTATION = SegmentationConfig(
    model="u2net_cloth_seg",
    cloth_category="lower",
)
FULL_BODY_CLOTHING_SEGMENTATION = SegmentationConfig(
    model="u2net_cloth_seg",
    cloth_category="full",
)


def _panels(
    landmark_names: tuple[str, ...],
    outer_boundary_landmarks: tuple[str, ...] = (),
    construction_junction_landmarks: tuple[str, ...] = (),
    internal_landmarks: tuple[str, ...] = (),
    front_outer_boundary_correction_limits: tuple[tuple[str, float], ...] = (),
    back_outer_boundary_correction_limits: tuple[tuple[str, float], ...] = (),
) -> tuple[PanelDefinition, ...]:
    """
    Create the front and back panel definitions.

    Both views currently share the same FITTED landmark
    vocabulary. Their detected coordinates remain separate.
    Outer-boundary geometry will be defined during reconstruction.
    Opening edges are declared separately on GarmentProfile.
    """

    return (
        PanelDefinition(
            name="front",
            view="front",
            landmark_names=landmark_names,
            boundary_segments=(),
            outer_boundary_landmarks=outer_boundary_landmarks,
            construction_junction_landmarks=construction_junction_landmarks,
            internal_landmarks=internal_landmarks,
            outer_boundary_correction_limits=front_outer_boundary_correction_limits,
        ),
        PanelDefinition(
            name="back",
            view="back",
            landmark_names=landmark_names,
            boundary_segments=(),
            outer_boundary_landmarks=outer_boundary_landmarks,
            construction_junction_landmarks=construction_junction_landmarks,
            internal_landmarks=internal_landmarks,
            outer_boundary_correction_limits=back_outer_boundary_correction_limits,
        ),
    )


def _view_mappings(
    garmentiq_class: str,
    view: GarmentView,
    mappings: tuple[tuple[int, str | None, str | None], ...],
) -> tuple[LandmarkMapping, ...]:
    """
    Build mappings for one specific image view.

    Each entry contains:
        (GarmentIQ landmark ID, GarmentIQ name, FITTED name)

    GarmentIQ landmark IDs are one-based.

    A None FITTED name means that the detector landmark
    currently has no direct equivalent in the profile.
    """

    result = []

    for landmark_id, garmentiq_name, fitted_name in mappings:
        status: MappingStatus = (
            "candidate"
            if fitted_name is not None
            else "unmapped"
        )

        result.append(
            LandmarkMapping(
                garmentiq_class=garmentiq_class,
                view=view,
                landmark_id=landmark_id,
                garmentiq_name=garmentiq_name,
                fitted_name=fitted_name,
                status=status,
            )
        )

    return tuple(result)


def _both_view_mappings(
    garmentiq_class: str,
    mappings: tuple[tuple[int, str | None, str | None], ...],
) -> tuple[LandmarkMapping, ...]:
    """
    Register the same semantic mapping for both image views.

    The view is still stored on every individual mapping.
    """

    return (
        *_view_mappings(
            garmentiq_class=garmentiq_class,
            view="front",
            mappings=mappings,
        ),
        *_view_mappings(
            garmentiq_class=garmentiq_class,
            view="back",
            mappings=mappings,
        ),
    )


def _paired_seams(
    *segments: tuple[str, str],
) -> tuple[tuple[Edge, Edge], ...]:
    """
    Create corresponding front/back reference edges.

    These pairs preserve comparable landmark spans across the two photographs;
    they are not the physical cut-and-sew topology. That is represented by
    GarmentProfile.construction.seams.

    Each segment is represented by:
        (start_landmark, end_landmark)
    """

    return tuple(
        (
            Edge("front", start, end),
            Edge("back", start, end),
        )
        for start, end in segments
    )


def _openings(
    *,
    front: tuple[tuple[str, str], ...] = (),
    back: tuple[tuple[str, str], ...] = (),
) -> tuple[tuple[Edge, ...], tuple[Edge, ...]]:
    """
    Build internal opening-boundary edges for the front and back panels.

    These remain separate from PanelDefinition.boundary_segments, which
    describe the panel's external outline. The front inner neckline is
    retained here as an opening feature, not as an outer body edge.

    Each segment is represented by:
        (start_landmark, end_landmark)

    The returned tuple is:
        (front_openings, back_openings)

    The two views are declared independently because an opening's
    front and back boundary geometry does not have to be identical.
    """

    front_openings = tuple(
        Edge("front", start, end)
        for start, end in front
    )

    back_openings = tuple(
        Edge("back", start, end)
        for start, end in back
    )

    return front_openings, back_openings


def _profile(
    *,
    name: str,
    garmentiq_class: str | None,
    landmark_names: tuple[str, ...],
    landmark_mappings: tuple[LandmarkMapping, ...],
    outer_boundary_landmarks: tuple[str, ...] = (),
    construction_junction_landmarks: tuple[str, ...] = (),
    internal_landmarks: tuple[str, ...] = (),
    front_outer_boundary_correction_limits: tuple[tuple[str, float], ...] = (),
    back_outer_boundary_correction_limits: tuple[tuple[str, float], ...] = (),
    construction: GarmentConstruction | None = None,
    seams: tuple[tuple[Edge, Edge], ...],
    segmentation: SegmentationConfig,
    front_openings: tuple[tuple[str, str], ...] = (),
    back_openings: tuple[tuple[str, str], ...] = (),
    mapping_status: MappingStatus = "candidate",
) -> GarmentProfile:
    front_edges, back_edges = _openings(
        front=front_openings,
        back=back_openings,
    )

    return GarmentProfile(
        name=name,
        garmentiq_class=garmentiq_class,
        panels=_panels(
            landmark_names=landmark_names,
            outer_boundary_landmarks=outer_boundary_landmarks,
            construction_junction_landmarks=construction_junction_landmarks,
            internal_landmarks=internal_landmarks,
            front_outer_boundary_correction_limits=front_outer_boundary_correction_limits,
            back_outer_boundary_correction_limits=back_outer_boundary_correction_limits,
        ),
        landmark_mappings=landmark_mappings,
        seams=seams,
        front_openings=front_edges,
        back_openings=back_edges,
        mapping_status=mapping_status,
        segmentation=segmentation,
        construction=construction,
    )


SLEEVELESS_SHIRT = _profile(
    name="sleeveless_shirt",
    segmentation=UPPER_CLOTHING_SEGMENTATION,
    garmentiq_class="vest",
    landmark_names=(
        "shoulder_l",
        "collar_l",
        "collar_r",
        "shoulder_r",
        "armpit_r",
        "hem_r",
        "hem_l",
        "armpit_l",
    ),
    landmark_mappings=_both_view_mappings(
        "vest",
        _VEST_MAPPINGS,
    ),
    seams=_paired_seams(
        ("shoulder_l", "collar_l"),
        ("collar_r", "shoulder_r"),
        ("armpit_r", "hem_r"),
        ("armpit_l", "hem_l"),
    ),
    front_openings=(
        ("collar_l", "collar_r"),
        ("shoulder_l", "armpit_l"),
        ("shoulder_r", "armpit_r"),
        ("hem_l", "hem_r"),
    ),
    back_openings=(
        ("collar_l", "collar_r"),
        ("shoulder_l", "armpit_l"),
        ("shoulder_r", "armpit_r"),
        ("hem_l", "hem_r"),
    ),
)


SHORT_SLEEVE_SHIRT_CONSTRUCTION = GarmentConstruction(
    pieces=(
        PatternPieceDefinition(
            name="front_bodice",
            kind="bodice",
            source_views=("front",),
            landmark_names=(
                "collar_l", "collar_r",
                "collar_inner_edge_anchor_1", "collar_center_inner",
                "collar_inner_edge_anchor_2",
                "shoulder_l", "shoulder_r",
                "armpit_l", "armpit_r",
                "side_seam_l_upper", "side_seam_l_mid",
                "side_seam_r_upper", "side_seam_r_mid",
                "hem_l_corner", "hem_center", "hem_r_corner",
            ),
        ),
        PatternPieceDefinition(
            name="back_bodice",
            kind="bodice",
            source_views=("back",),
            landmark_names=(
                "collar_l", "collar_r",
                "collar_inner_edge_anchor_1", "collar_center_inner",
                "collar_inner_edge_anchor_2",
                "shoulder_l", "shoulder_r",
                "armpit_l", "armpit_r",
                "side_seam_l_upper", "side_seam_l_mid",
                "side_seam_r_upper", "side_seam_r_mid",
                "hem_l_corner", "hem_center", "hem_r_corner",
            ),
        ),
        PatternPieceDefinition(
            name="left_sleeve",
            kind="sleeve",
            source_views=("front", "back"),
            landmark_names=(
                "shoulder_l", "armpit_l", "sleeve_l_outer_edge_mid",
                "sleeve_l_inner_edge", "cuff_l", "cuff_l_inner",
            ),
        ),
        PatternPieceDefinition(
            name="right_sleeve",
            kind="sleeve",
            source_views=("front", "back"),
            landmark_names=(
                "shoulder_r", "armpit_r", "sleeve_r_outer_edge_mid",
                "sleeve_r_inner_edge", "cuff_r", "cuff_r_inner",
            ),
        ),
    ),
    edges=(
        # Front bodice edges.
        PatternEdgeDefinition(
            name="front_left_armhole", piece_name="front_bodice",
            source_view="front", role="armhole",
            landmark_path=("shoulder_l", "armpit_l"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="front_right_armhole", piece_name="front_bodice",
            source_view="front", role="armhole",
            landmark_path=("shoulder_r", "armpit_r"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="front_left_shoulder", piece_name="front_bodice",
            source_view="front", role="shoulder_seam",
            landmark_path=("collar_l", "shoulder_l"),
            geometry="line", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="front_right_shoulder", piece_name="front_bodice",
            source_view="front", role="shoulder_seam",
            landmark_path=("shoulder_r", "collar_r"),
            geometry="line", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="front_left_side", piece_name="front_bodice",
            source_view="front", role="side_seam",
            landmark_path=("armpit_l", "side_seam_l_upper", "side_seam_l_mid", "hem_l_corner"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="front_right_side", piece_name="front_bodice",
            source_view="front", role="side_seam",
            landmark_path=("armpit_r", "side_seam_r_upper", "side_seam_r_mid", "hem_r_corner"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="front_neckline", piece_name="front_bodice",
            source_view="front", role="neckline",
            landmark_path=(
                "collar_l", "collar_inner_edge_anchor_1",
                "collar_center_inner", "collar_inner_edge_anchor_2", "collar_r",
            ),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="front_hem", piece_name="front_bodice",
            source_view="front", role="hem",
            landmark_path=("hem_l_corner", "hem_center", "hem_r_corner"),
            geometry="curve", geometry_source="silhouette",
        ),

        # Back bodice edges. Their paths are reversed where they mate to
        # front bodice edges, preserving opposite sewing directions.
        PatternEdgeDefinition(
            name="back_left_armhole", piece_name="back_bodice",
            source_view="back", role="armhole",
            landmark_path=("shoulder_l", "armpit_l"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="back_right_armhole", piece_name="back_bodice",
            source_view="back", role="armhole",
            landmark_path=("shoulder_r", "armpit_r"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="back_left_shoulder", piece_name="back_bodice",
            source_view="back", role="shoulder_seam",
            landmark_path=("shoulder_l", "collar_l"),
            geometry="line", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="back_right_shoulder", piece_name="back_bodice",
            source_view="back", role="shoulder_seam",
            landmark_path=("collar_r", "shoulder_r"),
            geometry="line", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="back_left_side", piece_name="back_bodice",
            source_view="back", role="side_seam",
            landmark_path=("hem_l_corner", "side_seam_l_mid", "side_seam_l_upper", "armpit_l"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="back_right_side", piece_name="back_bodice",
            source_view="back", role="side_seam",
            landmark_path=("hem_r_corner", "side_seam_r_mid", "side_seam_r_upper", "armpit_r"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="back_neckline", piece_name="back_bodice",
            source_view="back", role="neckline",
            landmark_path=(
                "collar_l", "collar_inner_edge_anchor_1",
                "collar_center_inner", "collar_inner_edge_anchor_2", "collar_r",
            ),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="back_hem", piece_name="back_bodice",
            source_view="back", role="hem",
            landmark_path=("hem_r_corner", "hem_center", "hem_l_corner"),
            geometry="curve", geometry_source="silhouette",
        ),

        # Each sleeve cap is divided into front and back arcs so it can mate
        # to the corresponding front and back bodice armhole.
        PatternEdgeDefinition(
            name="left_sleeve_front_cap", piece_name="left_sleeve",
            source_view="front", role="sleeve_cap",
            landmark_path=("armpit_l", "shoulder_l"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="left_sleeve_back_cap", piece_name="left_sleeve",
            source_view="back", role="sleeve_cap",
            landmark_path=("armpit_l", "shoulder_l"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="left_sleeve_front_underarm", piece_name="left_sleeve",
            source_view="front", role="underarm_seam",
            landmark_path=("armpit_l", "sleeve_l_inner_edge", "cuff_l_inner"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="left_sleeve_back_underarm", piece_name="left_sleeve",
            source_view="back", role="underarm_seam",
            landmark_path=("cuff_l_inner", "sleeve_l_inner_edge", "armpit_l"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="left_sleeve_front_outline", piece_name="left_sleeve",
            source_view="front", role="outer_sleeve_outline",
            landmark_path=("shoulder_l", "sleeve_l_outer_edge_mid", "cuff_l"),
            geometry="curve", geometry_source="silhouette",
        ),
        PatternEdgeDefinition(
            name="left_sleeve_back_outline", piece_name="left_sleeve",
            source_view="back", role="outer_sleeve_outline",
            landmark_path=("shoulder_l", "sleeve_l_outer_edge_mid", "cuff_l"),
            geometry="curve", geometry_source="silhouette",
        ),
        PatternEdgeDefinition(
            name="left_sleeve_front_cuff", piece_name="left_sleeve",
            source_view="front", role="cuff",
            landmark_path=("cuff_l", "cuff_l_inner"),
            geometry="curve", geometry_source="silhouette",
        ),
        PatternEdgeDefinition(
            name="left_sleeve_back_cuff", piece_name="left_sleeve",
            source_view="back", role="cuff",
            landmark_path=("cuff_l_inner", "cuff_l"),
            geometry="curve", geometry_source="silhouette",
        ),

        PatternEdgeDefinition(
            name="right_sleeve_front_cap", piece_name="right_sleeve",
            source_view="front", role="sleeve_cap",
            landmark_path=("armpit_r", "shoulder_r"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="right_sleeve_back_cap", piece_name="right_sleeve",
            source_view="back", role="sleeve_cap",
            landmark_path=("armpit_r", "shoulder_r"),
            geometry="curve", geometry_source="construction_inference",
        ),
        PatternEdgeDefinition(
            name="right_sleeve_front_underarm", piece_name="right_sleeve",
            source_view="front", role="underarm_seam",
            landmark_path=("armpit_r", "sleeve_r_inner_edge", "cuff_r_inner"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="right_sleeve_back_underarm", piece_name="right_sleeve",
            source_view="back", role="underarm_seam",
            landmark_path=("cuff_r_inner", "sleeve_r_inner_edge", "armpit_r"),
            geometry="curve", geometry_source="landmark_path",
        ),
        PatternEdgeDefinition(
            name="right_sleeve_front_outline", piece_name="right_sleeve",
            source_view="front", role="outer_sleeve_outline",
            landmark_path=("shoulder_r", "sleeve_r_outer_edge_mid", "cuff_r"),
            geometry="curve", geometry_source="silhouette",
        ),
        PatternEdgeDefinition(
            name="right_sleeve_back_outline", piece_name="right_sleeve",
            source_view="back", role="outer_sleeve_outline",
            landmark_path=("shoulder_r", "sleeve_r_outer_edge_mid", "cuff_r"),
            geometry="curve", geometry_source="silhouette",
        ),
        PatternEdgeDefinition(
            name="right_sleeve_front_cuff", piece_name="right_sleeve",
            source_view="front", role="cuff",
            landmark_path=("cuff_r", "cuff_r_inner"),
            geometry="curve", geometry_source="silhouette",
        ),
        PatternEdgeDefinition(
            name="right_sleeve_back_cuff", piece_name="right_sleeve",
            source_view="back", role="cuff",
            landmark_path=("cuff_r_inner", "cuff_r"),
            geometry="curve", geometry_source="silhouette",
        ),
    ),
    seams=(
        SewingSeamDefinition("left_front_armhole", "front_left_armhole", "left_sleeve_front_cap", "armhole"),
        SewingSeamDefinition("left_back_armhole", "back_left_armhole", "left_sleeve_back_cap", "armhole"),
        SewingSeamDefinition("right_front_armhole", "front_right_armhole", "right_sleeve_front_cap", "armhole"),
        SewingSeamDefinition("right_back_armhole", "back_right_armhole", "right_sleeve_back_cap", "armhole"),
        SewingSeamDefinition("left_shoulder", "front_left_shoulder", "back_left_shoulder", "shoulder"),
        SewingSeamDefinition("right_shoulder", "front_right_shoulder", "back_right_shoulder", "shoulder"),
        SewingSeamDefinition("left_side", "front_left_side", "back_left_side", "side"),
        SewingSeamDefinition("right_side", "front_right_side", "back_right_side", "side"),
        SewingSeamDefinition("left_sleeve_underarm", "left_sleeve_front_underarm", "left_sleeve_back_underarm", "sleeve_underarm"),
        SewingSeamDefinition("right_sleeve_underarm", "right_sleeve_front_underarm", "right_sleeve_back_underarm", "sleeve_underarm"),
    ),
)


SHORT_SLEEVE_SHIRT = _profile(
    name="short_sleeve_shirt",
    segmentation=UPPER_CLOTHING_SEGMENTATION,
    garmentiq_class="short sleeve top",
    landmark_names=(
        "collar_center_outer",
        "collar_l",
        "collar_inner_edge_anchor_1",
        "collar_center_inner",
        "collar_inner_edge_anchor_2",
        "collar_r",
        "shoulder_l",
        "sleeve_l_outer_edge_mid",
        "cuff_l",
        "cuff_l_inner",
        "sleeve_l_inner_edge",
        "armpit_l",
        "side_seam_l_upper",
        "side_seam_l_mid",
        "hem_l_corner",
        "hem_center",
        "body_length_hem",
        "hem_r_corner",
        "side_seam_r_mid",
        "side_seam_r_upper",
        "armpit_r",
        "sleeve_r_inner_edge",
        "cuff_r_inner",
        "cuff_r",
        "sleeve_r_outer_edge_mid",
        "shoulder_r",
    ),
    landmark_mappings=_both_view_mappings(
        "short sleeve top",
        _SHORT_SLEEVE_TOP_MAPPINGS,
    ),
    # Armpits are internal construction junctions, not silhouette anchors.
    construction_junction_landmarks=("armpit_l", "armpit_r"),
    construction=SHORT_SLEEVE_SHIRT_CONSTRUCTION,
    # Only anchors that describe the visible outer contour belong here.
    # The disputed collar_center_outer mapping remains excluded pending validation.
    outer_boundary_landmarks=(
        "collar_l",
        "shoulder_l",
        "sleeve_l_outer_edge_mid",
        "cuff_l",
        "cuff_l_inner",
        "hem_l_corner",
        "hem_center",
        "hem_r_corner",
        "cuff_r_inner",
        "cuff_r",
        "sleeve_r_outer_edge_mid",
        "shoulder_r",
        "collar_r",
    ),
    # Only these two displaced front hem anchors are approved for bounded
    # nearest-contour correction. The back detections remain unmodified.
    front_outer_boundary_correction_limits=(
        ("hem_l_corner", 0.05),
        ("hem_r_corner", 0.05),
    ),
    # These anchors describe internal openings or construction/sewing paths,
    # not points on the outer silhouette of the photographed garment.
    internal_landmarks=(
        "collar_inner_edge_anchor_1",
        "collar_center_inner",
        "collar_inner_edge_anchor_2",
        "sleeve_l_inner_edge",
        "side_seam_l_upper",
        "side_seam_l_mid",
        "side_seam_r_mid",
        "side_seam_r_upper",
        "sleeve_r_inner_edge",
    ),
    # Inner cuff corners are visible outer-silhouette junctions and also
    # terminate the sleeve cuff and underarm construction edges.
    seams=_paired_seams(
        ("shoulder_l", "collar_l"),
        ("collar_r", "shoulder_r"),
        ("armpit_r", "hem_r_corner"),
        ("armpit_l", "hem_l_corner"),
        ("shoulder_l", "cuff_l"),
        ("cuff_l_inner", "armpit_l"),
        ("shoulder_r", "cuff_r"),
        ("cuff_r_inner", "armpit_r"),
    ),
    front_openings=(
        ("collar_inner_edge_anchor_1", "collar_center_inner"),
        ("collar_center_inner", "collar_inner_edge_anchor_2"),
        ("hem_l_corner", "hem_center"),
        ("hem_center", "hem_r_corner"),
        ("cuff_l", "cuff_l_inner"),
        ("cuff_r_inner", "cuff_r"),
    ),
    back_openings=(
        ("collar_inner_edge_anchor_1", "collar_center_inner"),
        ("collar_center_inner", "collar_inner_edge_anchor_2"),
        ("hem_l_corner", "hem_center"),
        ("hem_center", "hem_r_corner"),
        ("cuff_l", "cuff_l_inner"),
        ("cuff_r_inner", "cuff_r"),
    ),
)


LONG_SLEEVE_SHIRT = _profile(
    name="long_sleeve_shirt",
    segmentation=UPPER_CLOTHING_SEGMENTATION,
    garmentiq_class="long sleeve top",
    landmark_names=(
        "shoulder_l",
        "collar_l",
        "collar_r",
        "shoulder_r",
        "cuff_r",
        "armpit_r",
        "hem_r",
        "hem_l",
        "armpit_l",
        "cuff_l",
    ),
    landmark_mappings=_both_view_mappings(
        "long sleeve top",
        _LONG_SLEEVE_TOP_MAPPINGS,
    ),
    seams=_paired_seams(
        ("shoulder_l", "collar_l"),
        ("collar_r", "shoulder_r"),
        ("shoulder_l", "cuff_l"),
        ("cuff_l", "armpit_l"),
        ("shoulder_r", "cuff_r"),
        ("cuff_r", "armpit_r"),
        ("armpit_l", "hem_l"),
        ("armpit_r", "hem_r"),
    ),
    front_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
        ("cuff_l", "shoulder_l"),
        ("cuff_r", "shoulder_r"),
    ),
    back_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
        ("cuff_l", "shoulder_l"),
        ("cuff_r", "shoulder_r"),
    ),
)




_GOWN_LANDMARK_NAMES = (
    "shoulder_l",
    "collar_l",
    "collar_r",
    "shoulder_r",
    "armpit_r",
    "waist_r",
    "hem_r",
    "hem_l",
    "waist_l",
    "armpit_l",
)

_GOWN_SEAMS = _paired_seams(
    ("shoulder_l", "collar_l"),
    ("collar_r", "shoulder_r"),
    ("armpit_l", "hem_l"),
    ("armpit_r", "hem_r"),
)

_GOWN_OPENINGS = (
    ("collar_l", "collar_r"),
    ("hem_l", "hem_r"),
)


SLEEVELESS_GOWN = _profile(
    name="sleeveless_gown",
    segmentation=FULL_BODY_CLOTHING_SEGMENTATION,
    garmentiq_class="vest dress",
    landmark_names=_GOWN_LANDMARK_NAMES,
    landmark_mappings=_both_view_mappings("vest dress", _VEST_DRESS_MAPPINGS),
    seams=_GOWN_SEAMS,
    front_openings=_GOWN_OPENINGS,
    back_openings=_GOWN_OPENINGS,
)


SHORT_SLEEVE_GOWN = _profile(
    name="short_sleeve_gown",
    segmentation=FULL_BODY_CLOTHING_SEGMENTATION,
    garmentiq_class="short sleeve dress",
    landmark_names=_GOWN_LANDMARK_NAMES,
    landmark_mappings=_both_view_mappings(
        "short sleeve dress",
        _SHORT_SLEEVE_DRESS_MAPPINGS,
    ),
    seams=_GOWN_SEAMS,
    front_openings=_GOWN_OPENINGS,
    back_openings=_GOWN_OPENINGS,
)


LONG_SLEEVE_GOWN = _profile(
    name="long_sleeve_gown",
    segmentation=FULL_BODY_CLOTHING_SEGMENTATION,
    garmentiq_class="long sleeve dress",
    landmark_names=_GOWN_LANDMARK_NAMES,
    landmark_mappings=_both_view_mappings(
        "long sleeve dress",
        _LONG_SLEEVE_DRESS_MAPPINGS,
    ),
    seams=_GOWN_SEAMS,
    front_openings=_GOWN_OPENINGS,
    back_openings=_GOWN_OPENINGS,
)


SHORT_SLEEVE_JACKET = _profile(
    name="short_sleeve_jacket",
    segmentation=UPPER_CLOTHING_SEGMENTATION,
    garmentiq_class="short sleeve top",
    landmark_names=SHORT_SLEEVE_SHIRT.panels[0].landmark_names,
    landmark_mappings=_both_view_mappings(
        "short sleeve top",
        _SHORT_SLEEVE_TOP_MAPPINGS,
    ),
    seams=SHORT_SLEEVE_SHIRT.seams,
    front_openings=(
        ("collar_inner_edge_anchor_1", "collar_center_inner"),
        ("collar_center_inner", "collar_inner_edge_anchor_2"),
        ("collar_center_inner", "hem_center"),
        ("hem_l_corner", "hem_center"),
        ("hem_center", "hem_r_corner"),
        ("cuff_l", "cuff_l_inner"),
        ("cuff_r_inner", "cuff_r"),
    ),
    back_openings=(
        ("collar_inner_edge_anchor_1", "collar_center_inner"),
        ("collar_center_inner", "collar_inner_edge_anchor_2"),
        ("hem_l_corner", "hem_center"),
        ("hem_center", "hem_r_corner"),
        ("cuff_l", "cuff_l_inner"),
        ("cuff_r_inner", "cuff_r"),
    ),
)


LONG_SLEEVE_JACKET = _profile(
    name="long_sleeve_jacket",
    segmentation=UPPER_CLOTHING_SEGMENTATION,
    garmentiq_class="long sleeve top",
    landmark_names=LONG_SLEEVE_SHIRT.panels[0].landmark_names,
    landmark_mappings=_both_view_mappings(
        "long sleeve top",
        _LONG_SLEEVE_TOP_MAPPINGS,
    ),
    seams=LONG_SLEEVE_SHIRT.seams,
    front_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
        ("cuff_l", "shoulder_l"),
        ("cuff_r", "shoulder_r"),
    ),
    back_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
        ("cuff_l", "shoulder_l"),
        ("cuff_r", "shoulder_r"),
    ),
)

SKIRT = _profile(
    name="skirt",
    segmentation=LOWER_CLOTHING_SEGMENTATION,
    garmentiq_class="skirt",
    landmark_names=(
        "waist_l",
        "waist_r",
        "hem_r",
        "hem_l",
    ),
    landmark_mappings=_both_view_mappings(
        "skirt",
        _SKIRT_MAPPINGS,
    ),
    seams=_paired_seams(
        ("waist_l", "hem_l"),
        ("waist_r", "hem_r"),
    ),
    front_openings=(
        ("waist_l", "waist_r"),
        ("hem_l", "hem_r"),
    ),
    back_openings=(
        ("waist_l", "waist_r"),
        ("hem_l", "hem_r"),
    ),
)


TROUSERS = _profile(
    name="trousers",
    segmentation=LOWER_CLOTHING_SEGMENTATION,
    garmentiq_class="trousers",
    landmark_names=(
        "waist_l",
        "waist_r",
        "hip_r",
        "crotch",
        "hip_l",
        "ankle_l_out",
        "ankle_l_in",
        "ankle_r_in",
        "ankle_r_out",
    ),
    landmark_mappings=_both_view_mappings(
        "trousers",
        _TROUSERS_MAPPINGS,
    ),
    seams=_paired_seams(
        ("waist_r", "ankle_r_out"),
        ("waist_l", "ankle_l_out"),
        ("crotch", "ankle_r_in"),
        ("crotch", "ankle_l_in"),
    ),
    front_openings=(
        ("waist_l", "waist_r"),
        ("ankle_l_in", "ankle_l_out"),
        ("ankle_r_in", "ankle_r_out"),
    ),
    back_openings=(
        ("waist_l", "waist_r"),
        ("ankle_l_in", "ankle_l_out"),
        ("ankle_r_in", "ankle_r_out"),
    ),
)


SHORTS = _profile(
    name="shorts",
    segmentation=LOWER_CLOTHING_SEGMENTATION,
    garmentiq_class="shorts",
    landmark_names=(
        "waist_l",
        "waist_r",
        "hip_r",
        "crotch",
        "hip_l",
        "hem_l_out",
        "hem_l_in",
        "hem_r_in",
        "hem_r_out",
    ),
    landmark_mappings=_both_view_mappings(
        "shorts",
        _SHORTS_MAPPINGS,
    ),
    seams=_paired_seams(
        ("waist_r", "hem_r_out"),
        ("waist_l", "hem_l_out"),
        ("crotch", "hem_r_in"),
        ("crotch", "hem_l_in"),
    ),
    front_openings=(
        ("waist_l", "waist_r"),
        ("hem_l_in", "hem_l_out"),
        ("hem_r_in", "hem_r_out"),
    ),
    back_openings=(
        ("waist_l", "waist_r"),
        ("hem_l_in", "hem_l_out"),
        ("hem_r_in", "hem_r_out"),
    ),
)


SHORTS_3_4 = _profile(
    name="shorts_3_4",
    segmentation=LOWER_CLOTHING_SEGMENTATION,
    # GarmentIQ's shorts class is not yet a verified
    # one-to-one match for this separate FITTED profile.
    garmentiq_class=None,
    landmark_names=(
        "waist_l",
        "waist_r",
        "hip_r",
        "crotch",
        "hip_l",
        "hem_l_out",
        "hem_l_in",
        "hem_r_in",
        "hem_r_out",
    ),
    landmark_mappings=(),
    seams=_paired_seams(
        ("waist_r", "hem_r_out"),
        ("waist_l", "hem_l_out"),
        ("crotch", "hem_r_in"),
        ("crotch", "hem_l_in"),
    ),
    front_openings=(
        ("waist_l", "waist_r"),
        ("hem_l_in", "hem_l_out"),
        ("hem_r_in", "hem_r_out"),
    ),
    back_openings=(
        ("waist_l", "waist_r"),
        ("hem_l_in", "hem_l_out"),
        ("hem_r_in", "hem_r_out"),
    ),
    mapping_status="unsupported",
)


GARMENT_PROFILE_MAP: dict[str, GarmentProfile] = {
    "sleeveless_shirt": SLEEVELESS_SHIRT,
    "short_sleeve_shirt": SHORT_SLEEVE_SHIRT,
    "long_sleeve_shirt": LONG_SLEEVE_SHIRT,
    "short_sleeve_jacket": SHORT_SLEEVE_JACKET,
    "long_sleeve_jacket": LONG_SLEEVE_JACKET,
    "sleeveless_gown": SLEEVELESS_GOWN,
    "short_sleeve_gown": SHORT_SLEEVE_GOWN,
    "long_sleeve_gown": LONG_SLEEVE_GOWN,
    "skirt": SKIRT,
    "trousers": TROUSERS,
    "shorts": SHORTS,
    "shorts_3_4": SHORTS_3_4,
}


def get_garment_profile(name: str) -> GarmentProfile:
    """
    Retrieve a FITTED garment profile by its registered name.
    """

    try:
        return GARMENT_PROFILE_MAP[name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported garment profile '{name}'. "
            f"Available profiles: {tuple(GARMENT_PROFILE_MAP)}"
        ) from exc


__all__ = [
    "Edge",
    "GarmentProfile",
    "Garment3DPanel",
    "Garment3D",
    "FittedPanel",
    "FittedGarment",
    "SLEEVELESS_SHIRT",
    "SHORT_SLEEVE_SHIRT",
    "SHORT_SLEEVE_SHIRT_CONSTRUCTION",
    "LONG_SLEEVE_SHIRT",
    "SHORT_SLEEVE_JACKET",
    "LONG_SLEEVE_JACKET",
    "SLEEVELESS_GOWN",
    "SHORT_SLEEVE_GOWN",
    "LONG_SLEEVE_GOWN",
    "SKIRT",
    "TROUSERS",
    "SHORTS",
    "SHORTS_3_4",
    "GARMENT_PROFILE_MAP",
    "get_garment_profile",
]
