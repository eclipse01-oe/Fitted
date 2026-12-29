from __future__ import annotations

import unittest

import cv2
import numpy as np

from .feature_path_detection import trace_dark_ridge_path


class FeaturePathDetectionTests(unittest.TestCase):
    def test_traces_a_visible_curved_dark_seam(self) -> None:
        height, width = 240, 220
        image = np.full((height, width, 3), 190, dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[12:228, 12:208] = 255

        expected = []
        for y in range(20, 221, 2):
            fraction = (y - 20) / 200.0
            x = 105.0 + 15.0 * np.sin(np.pi * fraction)
            expected.append((int(round(x)), y))
        cv2.polylines(
            image,
            [np.asarray(expected, dtype=np.int32)],
            isClosed=False,
            color=(65, 65, 65),
            thickness=3,
        )

        candidate = trace_dark_ridge_path(
            image,
            mask,
            name="front_left_armhole",
            start=(105.0, 20.0),
            end=(105.0, 220.0),
        )

        self.assertTrue(candidate.accepted)
        self.assertGreaterEqual(candidate.confidence, 0.72)
        self.assertEqual(candidate.points[0], (105.0, 20.0))
        self.assertEqual(candidate.points[-1], (105.0, 220.0))

        errors = []
        for x, y in candidate.points:
            expected_x = 105.0 + 15.0 * np.sin(np.pi * ((y - 20.0) / 200.0))
            errors.append(abs(x - expected_x))
        self.assertLess(float(np.mean(errors)), 4.0)

    def test_traces_an_armhole_curve_beyond_the_old_straight_chord_band(self) -> None:
        height, width = 280, 260
        image = np.full((height, width, 3), 190, dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[8:272, 8:252] = 255

        expected = []
        for y in range(20, 261, 2):
            fraction = (y - 20) / 240.0
            x = 110.0 + 36.0 * np.sin(np.pi * fraction)
            expected.append((int(round(x)), y))
        cv2.polylines(
            image,
            [np.asarray(expected, dtype=np.int32)],
            isClosed=False,
            color=(55, 55, 55),
            thickness=3,
        )

        candidate = trace_dark_ridge_path(
            image,
            mask,
            name="front_left_armhole",
            start=(110.0, 20.0),
            end=(110.0, 260.0),
            band_px=48,
            sample_count=160,
        )

        self.assertTrue(candidate.accepted)
        self.assertEqual(candidate.curve_type, "cubic_bezier")
        self.assertEqual(len(candidate.control_points), 2)
        self.assertLessEqual(candidate.curve_fit_max_deviation_px, 3.0)
        errors = []
        for x, y in candidate.points:
            expected_x = 110.0 + 36.0 * np.sin(np.pi * ((y - 20.0) / 240.0))
            errors.append(abs(x - expected_x))
        self.assertLess(float(np.mean(errors)), 6.0)

    def test_rejects_a_uniform_image_without_a_seam_ridge(self) -> None:
        image = np.full((240, 220, 3), 190, dtype=np.uint8)
        mask = np.zeros((240, 220), dtype=np.uint8)
        mask[12:228, 12:208] = 255

        candidate = trace_dark_ridge_path(
            image,
            mask,
            name="front_right_armhole",
            start=(105.0, 20.0),
            end=(105.0, 220.0),
        )

        self.assertFalse(candidate.accepted)
        self.assertLess(candidate.confidence, 0.72)

    def test_rejects_mask_with_wrong_dimensions(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.zeros((80, 100), dtype=np.uint8)
        with self.assertRaises(ValueError):
            trace_dark_ridge_path(
                image,
                mask,
                name="front_left_armhole",
                start=(50.0, 10.0),
                end=(50.0, 90.0),
            )


if __name__ == "__main__":
    unittest.main()
