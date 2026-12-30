from types import ModuleType, SimpleNamespace
import sys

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


def test_detector_calls_garmentiq_and_reuses_loaded_model(tmp_path, monkeypatch):
    calls = {"loads": 0, "detections": 0}
    model_path = tmp_path / "hrnet.pth"
    model_path.write_bytes(b"test checkpoint")

    def load_model(**kwargs):
        calls["loads"] += 1
        assert kwargs["model_path"] == str(model_path)
        assert kwargs["device"] == "cpu"
        return object()

    def detect(**kwargs):
        calls["detections"] += 1
        assert kwargs["class_name"] == "short sleeve top"
        assert kwargs["resize_dim"] == [288, 384]
        assert kwargs["device"] == "cpu"
        points = np.zeros((1, 25, 2), dtype=np.float32)
        points[0, 6] = (45.0, 30.0)
        points[0, 11] = (40.0, 65.0)
        return points, np.ones((1, 25, 1), dtype=np.float32), {}

    giq = ModuleType("garmentiq")
    giq.__path__ = []
    landmark = ModuleType("garmentiq.landmark")
    landmark.__path__ = []
    detection = ModuleType("garmentiq.landmark.detection")
    detection.__path__ = []
    detection.load_model = load_model
    landmark.detection = detection
    landmark.detect = detect
    giq.landmark = landmark

    classes_module = ModuleType("garmentiq.garment_classes")
    classes_module.garment_classes = {"short sleeve top": {}}
    model_definition = ModuleType("garmentiq.landmark.detection.model_definition")
    model_definition.PoseHighResolutionNet = lambda: object()

    monkeypatch.setitem(sys.modules, "garmentiq", giq)
    monkeypatch.setitem(sys.modules, "garmentiq.landmark", landmark)
    monkeypatch.setitem(sys.modules, "garmentiq.landmark.detection", detection)
    monkeypatch.setitem(sys.modules, "garmentiq.garment_classes", classes_module)
    monkeypatch.setitem(
        sys.modules,
        "garmentiq.landmark.detection.model_definition",
        model_definition,
    )

    detector = GarmentIQLandmarkDetector(model_path)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    first = detector(image, view="front", profile_name="short_sleeve_shirt")
    second = detector(image, view="front", profile_name="short_sleeve_shirt")

    assert first["shoulder_l"] == (45.0, 30.0)
    assert first["armpit_l"] == (40.0, 65.0)
    assert second == first
    assert calls == {"loads": 1, "detections": 2}
