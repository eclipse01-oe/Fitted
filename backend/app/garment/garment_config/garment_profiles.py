from .garment_types import (
    Edge,
    FittedGarment,
    FittedPanel,
    Garment3D,
    Garment3DPanel,
    GarmentProfile,
    GarmentView,
    LandmarkMapping,
    MappingStatus,
    PanelDefinition,
)


def _panels(
    landmark_names: tuple[str, ...],
) -> tuple[PanelDefinition, ...]:
    """
    Create the front and back panel definitions.

    Both views currently share the same FITTED landmark
    vocabulary. Their detected coordinates remain separate.
    Boundary geometry will be defined independently.
    """

    return (
        PanelDefinition(
            name="front",
            view="front",
            landmark_names=landmark_names,
            boundary_segments=(),
        ),
        PanelDefinition(
            name="back",
            view="back",
            landmark_names=landmark_names,
            boundary_segments=(),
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
    Create corresponding front/back seam edges.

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
    Build opening-boundary edges for the front and back panels.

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
    garmentiq_classes: tuple[str, ...],
    landmark_names: tuple[str, ...],
    landmark_mappings: tuple[LandmarkMapping, ...],
    seams: tuple[tuple[Edge, Edge], ...],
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
        garmentiq_classes=garmentiq_classes,
        panels=_panels(landmark_names),
        landmark_mappings=landmark_mappings,
        seams=seams,
        front_openings=front_edges,
        back_openings=back_edges,
        mapping_status=mapping_status,
    )


# ============================================================
# GARMENTIQ LANDMARK MAPPING DEFINITIONS
# ============================================================

# GarmentIQ supplies stable numeric keypoint IDs and coordinates.
# FITTED assigns construction-oriented semantic names to those IDs,
# including IDs that GarmentIQ itself leaves unnamed.
#
# These mappings remain candidates until their geometry and the
# left/right convention are checked against the mannequin coordinate system.


_VEST_MAPPINGS = (
    (2, "neck_left_outer", "collar_l"),
    (7, "shoulder_left_top", "shoulder_l"),
    (8, "side_seam_left_upper", "armpit_l"),
    (14, "side_seam_right_upper", "armpit_r"),
    (15, "shoulder_right", "shoulder_r"),
)

_SHORT_SLEEVE_TOP_MAPPINGS = (
    # Neckline / collar boundary anchors.
    (1, None, "collar_center_outer"),
    (2, "neck_left_outer", "collar_l"),
    # This inner-neck pair is named neutrally: its left/right correspondence
    # is not consistent enough across the inspected front/back samples.
    (3, None, "collar_inner_edge_anchor_1"),
    (4, None, "collar_center_inner"),
    (5, None, "collar_inner_edge_anchor_2"),
    (6, None, "collar_r"),

    # Shoulder and sleeve boundaries.
    (7, "shoulder_left_top", "shoulder_l"),
    (8, None, "sleeve_l_outer_edge_mid"),
    (9, None, "cuff_l"),
    (10, None, "cuff_l_inner"),
    (11, None, "sleeve_l_inner_edge"),
    (12, "armpit_left", "armpit_l"),
    (13, None, "side_seam_l_upper"),
    (14, None, "side_seam_l_mid"),

    # Bottom hem and the wearer's right side.
    (15, None, "hem_l_corner"),
    (16, None, "hem_center"),
    (17, None, "hem_r_corner"),
    (18, None, "side_seam_r_mid"),
    (19, None, "side_seam_r_upper"),
    (20, "armpit_right", "armpit_r"),
    (21, None, "sleeve_r_inner_edge"),
    (22, None, "cuff_r_inner"),
    (23, "cuff_right_outer", "cuff_r"),
    (24, None, "sleeve_r_outer_edge_mid"),
    (25, "shoulder_right_top", "shoulder_r"),
)

_LONG_SLEEVE_TOP_MAPPINGS = (
    (2, "neck_left_outer", "collar_l"),
    (7, "shoulder_left_top", "shoulder_l"),
    (16, "armpit_left", "armpit_l"),
    (24, "armpit_right", "armpit_r"),
    (29, "cuff_right_outer", "cuff_r"),
    (33, "shoulder_right_top", "shoulder_r"),
)

_VEST_DRESS_MAPPINGS = (
    (2, "neck_left_outer", "collar_l"),
    (8, "side_seam_left_upper", "armpit_l"),
    (9, "waist_left", "waist_l"),
    (10, "hip_left", None),
    (16, "hip_right", None),
    (17, "wast_right", "waist_r"),
    (18, "side_seam_right_upper", "armpit_r"),
)

_SHORT_SLEEVE_DRESS_MAPPINGS = (
    (2, "neck_left_outer", "collar_l"),
    (12, "armpit_left", "armpit_l"),
    (14, "side_seam_left_upper_mid", None),
    (15, "waist_left", "waist_l"),
    (21, "waist_right", "waist_r"),
    (22, "side_seam_right_upper_mid", None),
    (24, "armpit_right", "armpit_r"),
    (27, "cuff_right_outer", None),
    (29, "shoulder_right_top", "shoulder_r"),
)

_LONG_SLEEVE_DRESS_MAPPINGS = (
    (2, "neck_left_outer", "collar_l"),
    (16, "armpit_left", "armpit_l"),
    (18, "side_seam_left_upper_mid", None),
    (19, "waist_left", "waist_l"),
    (25, "waist_right", "waist_r"),
    (26, "side_seam_right_upper_mid", None),
    (28, "armpit_right", "armpit_r"),
    (33, "cuff_right_outer", None),
    (37, "shoulder_right_top", "shoulder_r"),
)

_TROUSERS_MAPPINGS = (
    (1, "waist_left", "waist_l"),
    (2, "waist_center", None),
    (3, "waist_right", "waist_r"),
    (4, "side_seam_left_upper", "hip_l"),
    (6, "hem_left_outer", "ankle_l_out"),
    (9, "crotch_apex", "crotch"),
    (14, "outer_right_seam_upper", "hip_r"),
)

_SHORTS_MAPPINGS = (
    (1, "waist_left", "waist_l"),
    (2, "waist_center", None),
    (3, "waist_right", "waist_r"),
    (4, "side_seam_left_mid", "hip_l"),
    (5, "hem_left_outer", "hem_l_out"),
    (7, "crotch_apex", "crotch"),
    (10, "side_seam_right_mid", "hip_r"),
)

_SKIRT_MAPPINGS = (
    (1, "waist_left", "waist_l"),
    (2, "waist_center", None),
    (3, "waist_right", "waist_r"),
    (4, "side_seam_left", None),
    (6, "hem_center", None),
    (8, "side_seam_right", None),
)


SLEEVELESS_SHIRT = _profile(
    name="sleeveless_shirt",
    garmentiq_classes=("vest",),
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


SHORT_SLEEVE_SHIRT = _profile(
    name="short_sleeve_shirt",
    garmentiq_classes=("short sleeve top",),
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
    garmentiq_classes=("long sleeve top",),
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


JACKET = _profile(
    name="jacket",
    garmentiq_classes=(),
    landmark_names=(
        "shoulder_l",
        "collar_l",
        "collar_r",
        "shoulder_r",
        "sleeve_cuff_r",
        "armpit_r",
        "hem_r",
        "hem_l",
        "armpit_l",
        "sleeve_cuff_l",
    ),
    landmark_mappings=(),
    seams=_paired_seams(
        ("shoulder_l", "collar_l"),
        ("collar_r", "shoulder_r"),
        ("shoulder_l", "sleeve_cuff_l"),
        ("sleeve_cuff_l", "armpit_l"),
        ("shoulder_r", "sleeve_cuff_r"),
        ("sleeve_cuff_r", "armpit_r"),
        ("armpit_l", "hem_l"),
        ("armpit_r", "hem_r"),
    ),
    front_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
        ("shoulder_l", "shoulder_r"),
    ),
    back_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
        ("shoulder_l", "shoulder_r"),
    ),
    mapping_status="unsupported",
)


GOWN = _profile(
    name="gown",
    garmentiq_classes=(
        "vest dress",
        "short sleeve dress",
        "long sleeve dress",
    ),
    landmark_names=(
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
    ),
    landmark_mappings=(
        *_both_view_mappings(
            "vest dress",
            _VEST_DRESS_MAPPINGS,
        ),
        *_both_view_mappings(
            "short sleeve dress",
            _SHORT_SLEEVE_DRESS_MAPPINGS,
        ),
        *_both_view_mappings(
            "long sleeve dress",
            _LONG_SLEEVE_DRESS_MAPPINGS,
        ),
    ),
    seams=_paired_seams(
        ("shoulder_l", "collar_l"),
        ("collar_r", "shoulder_r"),
        ("armpit_l", "hem_l"),
        ("armpit_r", "hem_r"),
    ),
    front_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
    ),
    back_openings=(
        ("collar_l", "collar_r"),
        ("hem_l", "hem_r"),
    ),
)


SKIRT = _profile(
    name="skirt",
    garmentiq_classes=("skirt",),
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
    garmentiq_classes=("trousers",),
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
    garmentiq_classes=("shorts",),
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
    # GarmentIQ's shorts class is not yet a verified
    # one-to-one match for this separate FITTED profile.
    garmentiq_classes=(),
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
    "jacket": JACKET,
    "gown": GOWN,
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
    "LONG_SLEEVE_SHIRT",
    "JACKET",
    "GOWN",
    "SKIRT",
    "TROUSERS",
    "SHORTS",
    "SHORTS_3_4",
    "GARMENT_PROFILE_MAP",
    "get_garment_profile",
]
