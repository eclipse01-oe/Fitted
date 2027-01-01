from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.garment.utils.preprocess_garment_image import PreprocessGarmentImage


class FixedDetector:
    def __call__(self, image_rgb, *, view, profile_name):
        height, width = image_rgb.shape[:2]
        return {
            "collar_l": (width * 0.4, height * 0.12),
            "collar_r": (width * 0.6, height * 0.12),
            "armpit_l": (width * 0.2, height * 0.45),
            "armpit_r": (width * 0.8, height * 0.45),
            "shoulder_l": (width * 0.28, height * 0.2),
            "shoulder_r": (width * 0.72, height * 0.2),
            "cuff_r": (width * 0.88, height * 0.404),
            "cuff_l": (width * 0.12, height * 0.404),
            "cuff_l_inner": (width * 0.18, height * 0.45),
            "cuff_r_inner": (width * 0.82, height * 0.45),
        }


def _input(front_path, back_path=None):
    images = {"front": {"path": str(front_path), "source_type": "user_upload"}}
    if back_path:
        images["back"] = {"path": str(back_path), "source_type": "user_upload"}
    return {
        "garment_id": "test-shirt",
        "profile_name": "short_sleeve_shirt",
        "images": images,
        "measurements": {
            "finished_garment": [
                {"name": "flat_chest_width", "value": 9.6, "unit": "cm"},
                {"name": "body_length", "value": 17.5, "unit": "cm"},
                {"name": "shoulder_width", "value": 7.04, "unit": "cm"},
                {"name": "sleeve_length", "value": 4.8166, "unit": "cm"},
            ]
        },
        "scale_references": [
            {"view": view, "start_landmark": "armpit_l", "end_landmark": "armpit_r",
             "measurement_name": "flat_chest_width", "physical_axis": "horizontal"}
            for view in ("front", "back")
        ] + [
            {"view": view, "start_landmark": "high_point_shoulder_center",
             "end_landmark": "hem_center", "measurement_name": "body_length",
             "physical_axis": "vertical"}
            for view in ("front", "back")
        ],
    }


def test_high_point_shoulder_center_is_derived_from_outer_neckline_midpoint():
    landmarks = {
        "collar_l": (30.0, 18.0),
        "collar_r": (70.0, 20.0),
        "shoulder_l": (20.0, 30.0),
        "shoulder_r": (80.0, 30.0),
    }

    anchored = PreprocessGarmentImage._anchor_high_point_shoulder_center(
        landmarks, view="front"
    )

    assert anchored["high_point_shoulder_center"] == (50.0, 24.5)
    assert "high_point_shoulder_center" not in landmarks



def test_short_sleeve_inner_cuff_endpoints_are_derived_from_refined_underarms():
    landmarks = {
        "armpit_l": (98.7, 319.8),
        "armpit_r": (687.9, 326.4),
        # Deliberately wrong detector predictions must not be used.
        "cuff_l_inner": (172.3, 321.9),
        "cuff_r_inner": (638.2, 328.0),
    }

    anchored = PreprocessGarmentImage._anchor_cuff_inner_from_underarm(
        landmarks, view="front"
    )

    assert anchored["cuff_l_inner"] == landmarks["armpit_l"]
    assert anchored["cuff_r_inner"] == landmarks["armpit_r"]
    assert landmarks["cuff_l_inner"] == (172.3, 321.9)


def test_cv2_derives_hem_center_from_bottom_silhouette():
    rgba = np.zeros((120, 100, 4), dtype=np.uint8)
    rgba[12:109, 22:79, 3] = 255
    landmarks = {
        "hem_l_corner": (22.0, 108.0),
        "hem_r_corner": (78.0, 108.0),
    }

    anchored = PreprocessGarmentImage._anchor_hem_center(
        rgba, landmarks, view="front"
    )

    assert abs(anchored["hem_center"][0] - 50.0) <= 2.0
    assert anchored["hem_center"][1] == 108.0
    assert "hem_center" not in landmarks


def test_input_validation_requires_front():
    processor = PreprocessGarmentImage(FixedDetector())
    try:
        processor.process({"garment_id": "x"})
    except ValueError as exc:
        assert "profile_name" in str(exc) or "images" in str(exc)
    else:
        raise AssertionError("Invalid input should fail.")



def test_synthetic_back_removes_inner_front_neckline_trace_without_changing_alpha():
    rgb = np.full((80, 80, 3), 180, dtype=np.uint8)
    points = np.asarray([[20, 20], [40, 32], [60, 20]], dtype=np.int32)
    cv2.polylines(rgb, [points.reshape(-1, 1, 2)], False, (20, 20, 20), 2)
    rgba = np.dstack((rgb, np.full((80, 80), 255, dtype=np.uint8)))
    landmarks = {
        "collar_inner_edge_anchor_1": (20.0, 20.0),
        "collar_center_inner": (40.0, 32.0),
        "collar_inner_edge_anchor_2": (60.0, 20.0),
    }

    repaired = PreprocessGarmentImage._remove_inner_neckline_trace(rgba, landmarks)

    assert np.array_equal(repaired[:, :, 3], rgba[:, :, 3])
    assert float(repaired[32, 40, :3].mean()) > float(rgba[32, 40, :3].mean()) + 50.0



def test_missing_back_is_explicitly_synthesized_from_front(tmp_path, monkeypatch):
    front = np.full((200, 160, 3), 180, dtype=np.uint8)
    front_path = tmp_path / "front.png"
    Image.fromarray(front).save(front_path)

    processor = PreprocessGarmentImage(FixedDetector(), target_pixels_per_mm=1.0)

    def fake_segment(rgb):
        rgba = np.dstack((rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)))
        return rgba, (0, 0, rgb.shape[1], rgb.shape[0])

    monkeypatch.setattr(processor, "_segment_and_crop", fake_segment)
    result = processor.process(_input(front_path))

    assert result.synthetic_back is True
    assert result.back.source_type == "synthetic_estimated"
    assert result.back.image_rgba.shape == result.front.image_rgba.shape
    assert np.array_equal(result.back.image_rgba, np.flip(result.front.image_rgba, axis=1))
    # Coordinates and view-relative side names must both be mirrored.
    assert result.back.landmarks["shoulder_r"] == (
        float(result.back.image_rgba.shape[1] - 1 - result.front.landmarks["shoulder_l"][0]),
        result.front.landmarks["shoulder_l"][1],
    )
    assert result.back.landmarks["shoulder_l"] == (
        float(result.back.image_rgba.shape[1] - 1 - result.front.landmarks["shoulder_r"][0]),
        result.front.landmarks["shoulder_r"][1],
    )
    assert result.front.pixels_per_mm == 1.0
    assert result.back.pixels_per_mm == 1.0


def test_landmark_detection_runs_on_original_image_before_segmentation(tmp_path, monkeypatch):
    front_path = tmp_path / "front.png"
    Image.fromarray(np.full((200, 160, 3), 100, dtype=np.uint8)).save(front_path)
    calls = []

    class OrderedDetector(FixedDetector):
        def __call__(self, image_rgb, *, view, profile_name):
            calls.append("landmarks")
            return super().__call__(image_rgb, view=view, profile_name=profile_name)

    processor = PreprocessGarmentImage(OrderedDetector())
    monkeypatch.setattr(
        processor,
        "_segment_and_crop",
        lambda rgb: (np.dstack((rgb, np.full(rgb.shape[:2], 255, np.uint8))),
                     (0, 0, rgb.shape[1], rgb.shape[0])),
    )
    original_segment = processor._segment_and_crop

    def ordered_segment(rgb):
        calls.append("segmentation")
        return original_segment(rgb)

    monkeypatch.setattr(processor, "_segment_and_crop", ordered_segment)
    processor.process(_input(front_path))
    assert calls[:2] == ["landmarks", "segmentation"]

def test_mirror_landmarks_reflects_coordinates_and_swaps_view_relative_sides():
    landmarks = {
        "shoulder_l": (12.0, 20.0),
        "shoulder_r": (88.0, 24.0),
        "collar_l": (30.0, 10.0),
        "collar_r": (70.0, 11.0),
        "sleeve_l_outer_edge_mid": (14.0, 30.0),
        "sleeve_r_outer_edge_mid": (86.0, 32.0),
        "sleeve_l_inner_edge": (18.0, 40.0),
        "side_seam_l_upper": (20.0, 60.0),
        "cuff_l_inner": (16.0, 65.0),
        "hem_l_corner": (12.0, 90.0),
        "collar_center_outer": (50.0, 5.0),
        "hem_center": (50.0, 90.0),
    }

    mirrored = PreprocessGarmentImage._mirror_landmarks_to_back_view(
        landmarks, image_width=101
    )

    assert mirrored["shoulder_r"] == (88.0, 20.0)
    assert mirrored["shoulder_l"] == (12.0, 24.0)
    assert mirrored["collar_r"] == (70.0, 10.0)
    assert mirrored["collar_l"] == (30.0, 11.0)
    assert mirrored["sleeve_r_outer_edge_mid"] == (86.0, 30.0)
    assert mirrored["sleeve_l_outer_edge_mid"] == (14.0, 32.0)
    assert mirrored["sleeve_r_inner_edge"] == (82.0, 40.0)
    assert mirrored["side_seam_r_upper"] == (80.0, 60.0)
    assert mirrored["cuff_r_inner"] == (84.0, 65.0)
    assert mirrored["hem_r_corner"] == (88.0, 90.0)
    assert mirrored["collar_center_outer"] == (50.0, 5.0)
    assert mirrored["hem_center"] == (50.0, 90.0)

