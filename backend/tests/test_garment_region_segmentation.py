import numpy as np
import pytest

from app.garment.utils.garment_region_segmentation import (
    REGION_LEFT_SLEEVE,
    REGION_LOWER_TORSO,
    REGION_RIGHT_SLEEVE,
    REGION_TORSO,
    build_garment_region_map,
)


def _fixture():
    image = np.zeros((220, 240, 4), dtype=np.uint8)
    image[10:210, 10:230, 3] = 255
    landmarks = {
        "collar_l": (95, 15), "collar_r": (145, 15),
        "shoulder_l": (65, 35), "shoulder_r": (175, 35),
        "armpit_l": (70, 90), "armpit_r": (170, 90),
        "side_seam_l_mid": (75, 145), "side_seam_r_mid": (165, 145),
        "hem_l_corner": (75, 205), "hem_center": (120, 205),
        "hem_r_corner": (165, 205),
        "sleeve_l_outer_edge_mid": (30, 55), "cuff_l": (10, 75),
        "cuff_l_inner": (45, 100), "sleeve_l_inner_edge": (55, 85),
        "sleeve_r_outer_edge_mid": (210, 55), "cuff_r": (230, 75),
        "cuff_r_inner": (195, 100), "sleeve_r_inner_edge": (185, 85),
    }
    return image, landmarks


def test_region_map_labels_torso_and_both_sleeves_on_one_shared_domain():
    image, landmarks = _fixture()
    result = build_garment_region_map(image, landmarks)

    assert result.labels.shape == image.shape[:2]
    assert set(np.unique(result.labels)) >= {
        0, REGION_TORSO, REGION_LEFT_SLEEVE, REGION_RIGHT_SLEEVE
    }
    assert result.mask(REGION_TORSO).any()
    assert result.mask(REGION_LOWER_TORSO).any()
    assert result.labels[110, 120] == REGION_TORSO
    assert result.labels[180, 120] == REGION_LOWER_TORSO
    assert result.mask(REGION_LEFT_SLEEVE).any()
    assert result.mask(REGION_RIGHT_SLEEVE).any()
    assert not np.any((result.labels > 0) & (image[:, :, 3] == 0))
    assert 0.0 < result.coverage <= 1.0


def test_region_segmentation_rejects_missing_landmarks_instead_of_guessing():
    image, landmarks = _fixture()
    del landmarks["armpit_l"]
    with pytest.raises(ValueError, match="missing semantic landmarks"):
        build_garment_region_map(image, landmarks)


def test_region_segmentation_rejects_empty_mask():
    image, landmarks = _fixture()
    image[:, :, 3] = 0
    with pytest.raises(ValueError, match="empty garment mask"):
        build_garment_region_map(image, landmarks)
