from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest

from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.utils.garmentiq_landmark_detector import GarmentIQLandmarkDetector


def test_maps_all_fitted_semantic_names_from_one_based_garmentiq_ids():
    profile = get_garment_profile("short_sleeve_shirt")
    mappings = tuple(
        item for item in profile.landmark_mappings
        if item.view == "front"
        and item.fitted_name is not None
    )
    coordinates = np.zeros((1, 25, 2), dtype=np.float32)
    for keypoint_id in range(1, 26):
        coordinates[0, keypoint_id - 1] = (keypoint_id * 2, keypoint_id * 3)

    landmarks = GarmentIQLandmarkDetector._map_coordinates(
        coordinates,
        mappings,
        image_shape=(100, 100),
    )

    assert landmarks == {
        "collar_center_outer": (2.0, 3.0),
        "collar_l": (4.0, 6.0),
        "collar_inner_edge_anchor_1": (6.0, 9.0),
        "collar_center_inner": (8.0, 12.0),
        "collar_inner_edge_anchor_2": (10.0, 15.0),
        "collar_r": (12.0, 18.0),
        "shoulder_l": (14.0, 21.0),
        "sleeve_l_outer_edge_mid": (16.0, 24.0),
        "cuff_l": (18.0, 27.0),
        "sleeve_l_inner_edge": (22.0, 33.0),
        "armpit_l": (24.0, 36.0),
        "side_seam_l_upper": (26.0, 39.0),
        "side_seam_l_mid": (28.0, 42.0),
        "hem_l_corner": (30.0, 45.0),
        "hem_center": (32.0, 48.0),
        "hem_r_corner": (34.0, 51.0),
        "side_seam_r_mid": (36.0, 54.0),
        "side_seam_r_upper": (38.0, 57.0),
        "armpit_r": (40.0, 60.0),
        "sleeve_r_inner_edge": (42.0, 63.0),
        "cuff_r": (46.0, 69.0),
        "sleeve_r_outer_edge_mid": (48.0, 72.0),
        "shoulder_r": (50.0, 75.0),
    }


def test_short_sleeve_inner_cuff_ids_are_not_treated_as_semantic_anchors():
    profile = get_garment_profile("short_sleeve_shirt")
    mapped_ids = {
        item.landmark_id
        for item in profile.landmark_mappings
        if item.view == "front" and item.fitted_name is not None
    }

    # Interior HRNet predictions 10/22 remain explicitly unmapped; preprocessing
    # derives these endpoints geometrically instead of assigning semantic names.
    assert 10 not in mapped_ids
    assert 22 not in mapped_ids


def test_preserves_raw_hrnet_scores_above_one_without_probability_filtering():
    profile = get_garment_profile("short_sleeve_shirt")
    mappings = tuple(
        item for item in profile.landmark_mappings
        if item.view == "front"
        and item.fitted_name is not None
    )
    confidence = np.ones((1, 25, 1), dtype=np.float32)
    confidence[0, 22, 0] = 1.0076

    scores = GarmentIQLandmarkDetector._map_confidences(
        confidence,
        mappings,
        coordinate_count=25,
    )

    assert scores["cuff_r"] == pytest.approx(1.0076)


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
    calls = {"loads": 0, "detections": 0, "state_dict": None, "model": None}
    model_path = tmp_path / "hrnet.pth"
    model_path.write_bytes(b"test checkpoint")

    class FakeModel:
        def load_state_dict(self, state_dict):
            calls["state_dict"] = state_dict

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            calls["model"] = self
            return self

    def torch_load(path, *, map_location, weights_only):
        calls["loads"] += 1
        assert path == str(model_path)
        assert map_location == "cpu"
        assert weights_only is False
        return {"test.weight": np.array([1.0])}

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
    landmark.detection = detection
    landmark.detect = detect
    giq.landmark = landmark

    classes_module = ModuleType("garmentiq.garment_classes")
    classes_module.garment_classes = {"short sleeve top": {}}
    model_definition = ModuleType("garmentiq.landmark.detection.model_definition")
    model_definition.PoseHighResolutionNet = FakeModel

    torch_module = ModuleType("torch")
    torch_module.load = torch_load
    monkeypatch.setitem(sys.modules, "torch", torch_module)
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
    second = detector(image, view="back", profile_name="short_sleeve_shirt")

    assert first["shoulder_l"] == (45.0, 30.0)
    assert first["armpit_l"] == (40.0, 65.0)
    assert second == first
    assert set(detector.detections_by_view) == {"front", "back"}
    front_detection = detector.detections_by_view["front"]
    assert front_detection["raw_coordinates"].shape == (25, 2)
    assert front_detection["raw_coordinates"][6].tolist() == [45.0, 30.0]
    assert 10 in front_detection["unmapped_keypoint_ids"]
    assert 22 in front_detection["unmapped_keypoint_ids"]
    assert all(
        item["fitted_name"] not in {"cuff_l_inner", "cuff_r_inner"}
        for item in front_detection["mappings"]
    )
    assert calls["loads"] == 1
    assert calls["detections"] == 2
    assert calls["state_dict"]["test.weight"].tolist() == [1.0]
    assert calls["model"] is detector._model
