from __future__ import annotations

import unittest

import cv2
import numpy as np

from .boundary_tracing import (
    normalized_pixel_to_pattern_cm,
    select_nearest_contour_landmark,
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

    def test_selects_nearest_named_underarm_junction(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (90, 90), 255, thickness=-1)
        selected, distances = select_nearest_contour_landmark(
            mask,
            {"side_seam_l_upper": (50, 50), "sleeve_l_inner_edge": (12, 50)},
            ("side_seam_l_upper", "sleeve_l_inner_edge"),
            maximum_distance_px=30.0,
        )
        self.assertEqual(selected, "sleeve_l_inner_edge")
        self.assertLess(distances[selected], distances["side_seam_l_upper"])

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
