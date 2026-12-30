from __future__ import annotations

import unittest

import cv2
import numpy as np

from .boundary_tracing import (
    normalized_pixel_to_pattern_cm,
    trace_contour_path,
)


class NormalizedBoundaryTracingTests(unittest.TestCase):
    def test_trace_uses_local_contour_arc_not_full_perimeter(self):
        mask = np.zeros((120, 160), dtype=np.uint8)
        cv2.rectangle(mask, (20, 20), (140, 100), 255, thickness=-1)
        points, report = trace_contour_path(
            mask,
            [(20, 20), (140, 20)],
            ["top_left", "top_right"],
            simplify_epsilon_px=0.5,
        )
        self.assertGreaterEqual(len(points), 2)
        self.assertLess(report["trace_length_px"], 130.0)
        self.assertIn(report["traversal_direction"], (-1, 1))

    def test_normalized_pixels_map_to_centimetres_from_shoulder_origin(self):
        point = normalized_pixel_to_pattern_cm(
            (600, 500),
            shoulder_origin_px=(500, 200),
            shoulder_slope_cm=3.0,
            pixels_per_mm=1.0,
        )
        self.assertAlmostEqual(point[0], 10.0)
        self.assertAlmostEqual(point[1], 33.0)

    def test_back_view_horizontal_axis_is_flipped_into_shared_frame(self):
        point = normalized_pixel_to_pattern_cm(
            (400, 200),
            shoulder_origin_px=(500, 200),
            shoulder_slope_cm=3.0,
            pixels_per_mm=1.0,
            horizontal_sign=-1.0,
        )
        self.assertAlmostEqual(point[0], 10.0)
        self.assertAlmostEqual(point[1], 3.0)

    def test_internal_start_prefers_contour_direction_toward_next_landmark(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (90, 90), 255, thickness=-1)
        points, report = trace_contour_path(
            mask,
            [(12, 50), (50, 10), (88, 50)],
            ["underarm_internal_anchor", "sleeve_edge", "cuff_edge"],
            internal_at_start=True,
        )
        self.assertGreaterEqual(len(points), 2)
        self.assertTrue(report["internal_at_start"])
        self.assertGreater(report["initial_direction_alignment"], 0.0)

    def test_internal_anchor_is_projected_to_segmentation_boundary(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (90, 90), 255, thickness=-1)
        points, report = trace_contour_path(
            mask,
            [(50, 12), (50, 35), (50, 88)],
            ["upper", "internal", "lower"],
        )
        self.assertGreaterEqual(len(points), 2)
        self.assertGreater(report["anchor_projections"][1]["distance_px"], 0.0)
        self.assertLess(report["anchor_projections"][1]["distance_px"], 30.0)


if __name__ == "__main__":
    unittest.main()
