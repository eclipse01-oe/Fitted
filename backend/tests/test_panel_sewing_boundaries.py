import numpy as np
import pytest
from types import SimpleNamespace
import cv2

from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.utils.panel_sewing_boundaries import (
    PanelBoundaryError,
    build_two_panel_geometry,
)


def _view():
    image = np.zeros((160, 140, 4), dtype=np.uint8)
    polygon = np.array([
        [48, 22], [92, 22], [104, 34], [132, 48], [124, 70],
        [108, 62], [104, 82], [104, 140], [36, 140], [36, 82],
        [32, 62], [16, 70], [8, 48], [36, 34],
    ], dtype=np.int32)
    cv2.fillPoly(image, [polygon], (120, 120, 120, 255))
    landmarks = {
        "collar_l": (48, 22), "collar_r": (92, 22),
        "collar_center_outer": (70, 18),
        "collar_inner_edge_anchor_1": (56, 28),
        "collar_center_inner": (70, 32),
        "collar_inner_edge_anchor_2": (84, 28),
        "shoulder_l": (36, 34), "shoulder_r": (104, 34),
        "sleeve_l_outer_edge_mid": (22, 42),
        "sleeve_r_outer_edge_mid": (118, 42),
        "cuff_l": (8, 48), "cuff_r": (132, 48),
        "cuff_l_inner": (16, 70), "cuff_r_inner": (124, 70),
        "sleeve_l_inner_edge": (28, 66),
        "sleeve_r_inner_edge": (112, 66),
        "armpit_l": (36, 82), "armpit_r": (104, 82),
        "side_seam_l_upper": (36, 92),
        "side_seam_r_upper": (104, 92),
        "side_seam_l_mid": (36, 116),
        "side_seam_r_mid": (104, 116),
        "hem_l_corner": (36, 140), "hem_center": (70, 140),
        "hem_r_corner": (104, 140),
    }
    return SimpleNamespace(image_rgba=image, landmarks=landmarks)


def _garment():
    front = _view()
    back = _view()
    back.image_rgba = cv2.flip(front.image_rgba, 1)
    from app.garment.utils.preprocess_garment_image import PreprocessGarmentImage
    back.landmarks = PreprocessGarmentImage._mirror_landmarks_to_back_view(
        front.landmarks, image_width=back.image_rgba.shape[1]
    )
    return SimpleNamespace(
        profile_name="short_sleeve_shirt",
        front=front,
        back=back,
    )


def test_short_sleeve_profile_defines_two_continuous_panels_and_seams():
    profile = get_garment_profile("short_sleeve_shirt")

    assert [piece.name for piece in profile.construction.pieces] == [
        "front_panel", "back_panel"
    ]
    assert all(piece.kind == "panel" for piece in profile.construction.pieces)
    assert len(profile.construction.seams) == 4
    assert all(seam.seam_type == "panel_join" for seam in profile.construction.seams)
    assert len(profile.panels[0].boundary_segments) == 24
    assert len(profile.panels[1].boundary_segments) == 24


def test_traces_profile_defined_sewing_boundaries_for_two_panels():
    result = build_two_panel_geometry(_garment())

    assert result.status == "pass", [(pair.name, pair.relative_length_difference, pair.normalized_shape_difference) for pair in result.sewing_pairs]
    assert len(result.front.boundaries) == 4
    assert len(result.back.boundaries) == 4
    assert len(result.sewing_pairs) == 4
    assert {pair.name for pair in result.sewing_pairs} == {
        "left_upper_panel_join",
        "right_upper_panel_join",
        "left_lower_panel_join",
        "right_lower_panel_join",
    }
    assert all(pair.status == "pass" for pair in result.sewing_pairs)
    pairs = {pair.name: pair for pair in result.sewing_pairs}
    assert pairs["left_upper_panel_join"].back.name == "back_right_upper_join"
    assert pairs["right_upper_panel_join"].back.name == "back_left_upper_join"
    assert pairs["left_lower_panel_join"].back.name == "back_right_lower_join"
    assert pairs["right_lower_panel_join"].back.name == "back_left_lower_join"
    assert result.front.open_edges == ("neckline", "left_cuff", "right_cuff", "hem")
    assert result.back.open_edges == ("neckline", "left_cuff", "right_cuff", "hem")



def test_front_uses_inner_neckline_while_back_uses_outer_neckline():
    from app.garment.utils.panel_sewing import _neckline_landmark_path

    garment = _garment()
    front = _neckline_landmark_path(garment.front, view_name="front")
    back = _neckline_landmark_path(garment.back, view_name="back")

    assert front.shape[1] == back.shape[1] == 2
    mirrored_width = garment.back.image_rgba.shape[1]
    assert back[0, 0] == pytest.approx(mirrored_width - 1 - front[-1, 0])
    assert back[-1, 0] == pytest.approx(mirrored_width - 1 - front[0, 0])
    assert front[len(front) // 2, 1] > back[len(back) // 2, 1]
    assert len(front) >= 24
    assert len(back) >= 24



def test_missing_profile_landmark_fails_instead_of_inventing_boundary():
    garment = _garment()
    del garment.front.landmarks["armpit_l"]

    with pytest.raises(PanelBoundaryError, match="armpit_l"):
        build_two_panel_geometry(garment)


def test_boundary_projection_rejects_landmark_far_from_silhouette():
    garment = _garment()
    # cuff_l is a true outer-contour anchor; armpit_l is an internal
    # construction junction and is intentionally not projection-validated.
    garment.front.landmarks["cuff_l"] = (1.0, 1.0)

    with pytest.raises(PanelBoundaryError, match="silhouette"):
        build_two_panel_geometry(garment, max_projection_px=5.0)
