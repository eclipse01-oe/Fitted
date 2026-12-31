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
    # IDs 10 and 22 are HRNet interior predictions on the inspected shirt,\n    # not reliable cuff/silhouette junctions. FITTED derives these endpoints\n    # from the refined underarm junctions and the garment silhouette.\n    (10, None, None),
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
    (22, None, None),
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