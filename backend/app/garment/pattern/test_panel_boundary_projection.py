"""Tests for mapping independently directed sewing paths to panel perimeters."""
from __future__ import annotations

import unittest

from app.garment.pattern.panel_boundary_projection import (
    EdgeBoundaryProjectionError,
    project_edges_to_outline,
    snap_edge_endpoints_to_outline,
)


class PanelBoundaryProjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.outline = (
            (0.0, 0.0),
            (100.0, 0.0),
            (100.0, 100.0),
            (0.0, 100.0),
        )

    def test_inserts_edge_samples_without_using_edge_order_as_polygon_order(self):
        projected = project_edges_to_outline(
            self.outline,
            {
                "top": ((0.0, 1.0), (25.0, 1.0), (50.0, 1.0), (75.0, 1.0), (100.0, 1.0)),
                "right": ((99.0, 0.0), (99.0, 50.0), (99.0, 100.0)),
            },
            max_distance_mm=2.0,
        )

        self.assertEqual(projected.edge_points["top"][2], (50.0, 0.0))
        self.assertIn((25.0, 0.0), projected.outline)
        self.assertIn((75.0, 0.0), projected.outline)
        self.assertTrue(
            any(
                abs(point[0] - 100.0) < 1e-9
                and abs(point[1] - 50.0) < 1e-9
                for point in projected.outline
            )
        )
        self.assertLessEqual(projected.diagnostics["top"].max_distance_mm, 1.0)

    def test_preserves_reverse_sewing_edge_direction(self):
        projected = project_edges_to_outline(
            self.outline,
            {"bottom_reversed": ((10.0, 99.0), (50.0, 99.0), (90.0, 99.0))},
            max_distance_mm=2.0,
        )
        self.assertEqual(projected.edge_points["bottom_reversed"][0], (10.0, 100.0))
        self.assertEqual(projected.edge_points["bottom_reversed"][-1], (90.0, 100.0))
        self.assertEqual(projected.diagnostics["bottom_reversed"].direction, "reverse")

    def test_snaps_only_named_edge_endpoints_before_strict_projection(self):
        adjusted, diagnostics = snap_edge_endpoints_to_outline(
            self.outline,
            {"armhole": ((20.0, 10.0), (50.0, 2.0), (80.0, 10.0))},
            edge_names=("armhole",),
            max_endpoint_distance_mm=12.0,
        )
        self.assertEqual(adjusted["armhole"][0], (20.0, 0.0))
        self.assertEqual(adjusted["armhole"][1], (50.0, 2.0))
        self.assertEqual(adjusted["armhole"][-1], (80.0, 0.0))
        self.assertAlmostEqual(diagnostics["armhole"][0]["distance_mm"], 10.0)
        projected = project_edges_to_outline(
            self.outline, adjusted, max_distance_mm=10.0
        )
        self.assertEqual(adjusted["armhole"][1], (50.0, 2.0))
        self.assertEqual(projected.edge_points["armhole"][1], (50.0, 0.0))

    def test_rejects_armhole_endpoint_beyond_local_snap_limit(self):
        with self.assertRaisesRegex(EdgeBoundaryProjectionError, "endpoint snap limit"):
            snap_edge_endpoints_to_outline(
                self.outline,
                {"armhole": ((20.0, 13.0), (50.0, 2.0), (80.0, 0.0))},
                edge_names=("armhole",),
                max_endpoint_distance_mm=12.0,
            )

    def test_rejects_edge_that_is_not_on_its_panel_boundary(self):
        with self.assertRaisesRegex(EdgeBoundaryProjectionError, "away from its panel outline"):
            project_edges_to_outline(
                self.outline,
                {"internal_wrong_path": ((20.0, 20.0), (50.0, 50.0), (80.0, 80.0))},
                max_distance_mm=5.0,
            )

    def test_rejects_edge_that_reverses_direction_midway(self):
        with self.assertRaisesRegex(EdgeBoundaryProjectionError, "doubles back"):
            project_edges_to_outline(
                self.outline,
                {"zigzag": ((0.0, 0.0), (50.0, 0.0), (100.0, 0.0), (50.0, 0.0), (0.0, 0.0))},
                max_distance_mm=1.0,
            )


if __name__ == "__main__":
    unittest.main()
