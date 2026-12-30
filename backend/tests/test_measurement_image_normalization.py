import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.garment.pattern.measurement_image_normalization import (
    build_measurement_warp,
    transform_measurement_point,
    warp_image_to_measurements,
)


class MeasurementImageNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.landmarks = {
            "shoulder_l": (220.0, 100.0),
            "shoulder_r": (780.0, 100.0),
            "collar_l": (330.0, 130.0),
            "collar_r": (670.0, 130.0),
            "armpit_l": (205.0, 300.0),
            "armpit_r": (795.0, 300.0),
            "cuff_l": (20.0, 260.0),
            "cuff_l_inner": (80.0, 300.0),
            "cuff_r": (920.0, 260.0),
            "cuff_r_inner": (980.0, 300.0),
            "sleeve_l_outer_edge_mid": (130.0, 190.0),
            "sleeve_r_outer_edge_mid": (870.0, 190.0),
            "sleeve_l_inner_edge": (190.0, 260.0),
            "sleeve_r_inner_edge": (810.0, 260.0),
            "high_point_shoulder_center": (500.0, 100.0),
            "hem_center": (500.0, 820.0),
        }
        self.warp = build_measurement_warp(
            self.landmarks,
            shoulder_width_mm=480.0,
            sleeve_length_mm=220.0,
            pixels_per_mm=1.0,
        )

    def test_shoulder_width_is_enforced_without_changing_chest_or_body_anchors(self):
        left = transform_measurement_point(self.landmarks["shoulder_l"], self.warp)
        right = transform_measurement_point(self.landmarks["shoulder_r"], self.warp)
        self.assertAlmostEqual(np.linalg.norm(np.subtract(right, left)), 480.0, places=5)

        armpit_left = transform_measurement_point(self.landmarks["armpit_l"], self.warp)
        armpit_right = transform_measurement_point(self.landmarks["armpit_r"], self.warp)
        self.assertAlmostEqual(np.linalg.norm(np.subtract(armpit_right, armpit_left)), 590.0, places=5)

    def test_sleeve_chords_are_enforced(self):
        for side in ("l", "r"):
            shoulder = transform_measurement_point(self.landmarks[f"shoulder_{side}"], self.warp)
            cuff_a = transform_measurement_point(self.landmarks[f"cuff_{side}"], self.warp)
            cuff_b = transform_measurement_point(self.landmarks[f"cuff_{side}_inner"], self.warp)
            cuff_center = ((cuff_a[0] + cuff_b[0]) / 2.0,
                           (cuff_a[1] + cuff_b[1]) / 2.0)
            self.assertAlmostEqual(np.linalg.norm(np.subtract(cuff_center, shoulder)), 220.0, places=5)

    def test_high_point_and_hem_center_remain_fixed(self):
        for name in ("high_point_shoulder_center", "hem_center"):
            actual = transform_measurement_point(self.landmarks[name], self.warp)
            self.assertAlmostEqual(actual[0], self.landmarks[name][0], places=6)
            self.assertAlmostEqual(actual[1], self.landmarks[name][1], places=6)

    def test_excessive_adjustment_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "automatic limit"):
            build_measurement_warp(
                self.landmarks,
                shoulder_width_mm=300.0,
                sleeve_length_mm=220.0,
                pixels_per_mm=1.0,
            )

    def test_identity_warp_preserves_image_pixels(self):
        exact = dict(self.landmarks)
        exact["shoulder_l"] = (260.0, 100.0)
        exact["shoulder_r"] = (740.0, 100.0)
        exact["cuff_l"] = (108.0, 256.0)
        exact["cuff_l_inner"] = (148.0, 296.0)
        exact["cuff_r"] = (852.0, 256.0)
        exact["cuff_r_inner"] = (892.0, 296.0)
        # The chord is 220 mm for both sleeves.
        warp = build_measurement_warp(
            exact, shoulder_width_mm=480.0, sleeve_length_mm=220.0
        )
        image = np.full((1000, 1000, 3), 127, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "identity.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            warp_image_to_measurements(path, warp)
            result = cv2.imread(str(path), cv2.IMREAD_COLOR)
        self.assertTrue(np.array_equal(result, image))


if __name__ == "__main__":
    unittest.main()
