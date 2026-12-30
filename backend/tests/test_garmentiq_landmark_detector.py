from types import SimpleNamespace

import numpy as np
import pytest

from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.utils.garmentiq_landmark_detector import GarmentIQLandmarkDetector


def test_maps_one_based_garmentiq_ids_to_fitted_names_for_selected_view():
    profile = get_garment_profile("short_sleeve_shirt")
    mappings = tuple(
        item for item in profile.landmark_mappings
        if item.view == "front" and item.fitted_name is not None
    )
    coordinates = np.zeros((1, 25, 2), dtype=np.float32)
    for keypoint_id in range(1, 26):
        coordinates[0, keypoint_id - 1] = (keypoint_id * 2, keypoint_id * 3)

    landmarks = GarmentIQLandmarkDetector._map_coordinates(
        coordinates,
        mappings,
        image_shape=(100, 100),
    )

    assert landmarks["collar_center_outer"] == (2.0, 3.0)
    assert landmarks["collar_l"] == (4.0, 6.0)
    assert landmarks["shoulder_l"] == (14.0, 21.0)
    assert landmarks["armpit_l"] == (24.0, 36.0)
    assert landmarks["shoulder_r"] == (50.0, 75.0)
    assert "collar_center_outer" not in {
        item.fitted_name for item in profile.landmark_mappings if item.view == "back"
    } or "collar_center_outer" in landmarks


def test_skips_low_confidence_and_out_of_image_points():
    profile = get_garment_profile("short_sleeve_shirt")
    mappings = tuple(
        item for item in profile.landmark_mappings
        if item.view == "front" and item.fitted_name is not None
    )
    coordinates = np.full((25, 2), 20.0, dtype=np.float32)
    confidence = np.ones((25, 1), dtype=np.float32)
    confidence[0, 0] = 0.1
    coordinates[1] = (150.0, 20.0)

    landmarks = GarmentIQLandmarkDetector._map_coordinates(
        coordinates,
        mappings,
        image_shape=(100, 100),
        confidences=confidence,
        minimum_confidence=0.5,
    )

    assert "collar_center_outer" not in landmarks
    assert "collar_l" not in landmarks
    assert "shoulder_l" in landmarks


def test_rejects_unexpected_hrnet_batch_size():
    profile = get_garment_profile("short_sleeve_shirt")
    mappings = tuple(
        item for item in profile.landmark_mappings
        if item.view == "front" and item.fitted_name is not None
    )

    with pytest.raises(ValueError, match="batch size"):
        GarmentIQLandmarkDetector._map_coordinates(
            np.zeros((2, 25, 2)),
            mappings,
            image_shape=(100, 100),
        )


def test_rejects_mapping_ids_outside_hrnet_output():
    mapping = SimpleNamespace(landmark_id=26, fitted_name="unknown_point")

    with pytest.raises(ValueError, match="outside"):
        GarmentIQLandmarkDetector._map_coordinates(
            np.zeros((25, 2)),
            (mapping,),
            image_shape=(100, 100),
        )
