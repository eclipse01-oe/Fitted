import numpy as np
import pytest
from types import SimpleNamespace

from app.garment.utils.panel_sewing_boundaries import (
    PanelBoundaryError,
    build_two_panel_geometry,
)


def _view():
    image = np.zeros((160, 140, 4), dtype=np.uint8)
    # T-shirt-like continuous silhouette with short sleeve extensions.
    polygon = np.array([
        [48, 22], [92, 22], [104, 34], [132, 48], [124, 70],
        [108, 62], [104, 82], [104, 140], [36, 140], [36, 82],
        [32, 62], [16, 70], [8, 48], [36, 34],
    ], dtype=np.int32)
    import cv2
    cv2.fillPoly(image, [polygon], (120, 120, 120, 255))
    landmarks = {
        "collar_l": (48, 22), "collar_r": (92, 22),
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
        "hem_l_corner": (36, 140), "hem_r_corner": (104, 140),
    }
    return SimpleNamespace(image_rgba=image, landmarks=landmarks)


def test_traces_eight_sewing_boundaries_for_two_continuous_panels():
    front = _view()
    back = _view()
    garment = SimpleNamespace(front=front, back=back)

    result = build_two_panel_geometry(garment)

    assert result.status == "pass"
    assert len(result.front.boundaries) == 8
    assert len(result.back.boundaries) == 8
    assert len(result.sewing_pairs) == 8
    assert all(pair.status == "pass" for pair in result.sewing_pairs)
    assert result.front.open_edges == ("neckline", "left_cuff", "right_cuff", "hem")


def test_missing_landmark_fails_instead_of_inventing_boundary():
    front = _view()
    del front.landmarks["armpit_l"]
    garment = SimpleNamespace(front=front, back=_view())

    with pytest.raises(PanelBoundaryError, match="armpit_l"):
        build_two_panel_geometry(garment)


def test_boundary_projection_rejects_landmark_far_from_silhouette():
    front = _view()
    front.landmarks["armpit_l"] = (1.0, 1.0)
    garment = SimpleNamespace(front=front, back=_view())

    with pytest.raises(PanelBoundaryError, match="silhouette"):
        build_two_panel_geometry(garment, max_projection_px=5.0)
