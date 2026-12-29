"""Regression tests for the isolated two-panel cut-on-sleeve experiment."""
import json
import unittest
from pathlib import Path

from app.garment.pattern.two_panel_cut_on_sleeve import (
    build_two_panel_cut_on_sleeve_tshirt_pattern,
    validate_two_panel_pattern,
)


PROFILE = (
    Path(__file__).resolve().parents[1]
    / "garment_config"
    / "measurement_profiles"
    / "mens_xl_regular_fit_tshirt.json"
)


class TwoPanelCutOnSleeveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = json.loads(PROFILE.read_text(encoding="utf-8"))
        cls.pattern = build_two_panel_cut_on_sleeve_tshirt_pattern(cls.profile)
        cls.report = validate_two_panel_pattern(cls.pattern)

    def test_pattern_contains_only_front_and_back_continuous_panels(self):
        self.assertEqual(
            {piece.name for piece in self.pattern.pieces},
            {"front_panel", "back_panel"},
        )
        self.assertEqual(len(self.pattern.pieces), 2)
        self.assertTrue(all(piece.cut_quantity == 1 for piece in self.pattern.pieces))

    def test_all_front_back_sewing_edges_validate(self):
        self.assertEqual(self.report["status"], "pass")
        self.assertEqual(self.report["seam_count"], 8)
        self.assertTrue(
            all(check["status"] == "pass" for check in self.report["checks"])
        )

    def test_side_seams_preserve_supplied_finished_measurement(self):
        for piece in self.pattern.pieces:
            edges = {edge.name: edge for edge in piece.boundary}
            for name in ("left_side_seam", "right_side_seam"):
                edge = edges[name]
                points = (edge.start, *edge.control_points, edge.end)
                length = sum(
                    ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                    for a, b in zip(points, points[1:])
                )
                self.assertAlmostEqual(length, 49.0, places=5)

    def test_neckline_cuffs_and_bottom_hems_remain_open(self):
        self.assertEqual(len(self.pattern.openings), 8)
        names = {opening.name for opening in self.pattern.openings}
        self.assertIn("front_neckline", names)
        self.assertIn("back_neckline", names)
        self.assertIn("front_left_cuff", names)
        self.assertIn("front_right_cuff", names)
        self.assertIn("back_left_cuff", names)
        self.assertIn("back_right_cuff", names)
        self.assertIn("front_bottom_hem", names)
        self.assertIn("back_bottom_hem", names)

    def test_cutting_outlines_are_generated_without_replacing_stitch_lines(self):
        for piece in self.pattern.pieces:
            self.assertGreater(len(piece.cut_boundary), 4)
            self.assertTrue(piece.cut_boundary[0] == piece.cut_boundary[-1])
            self.assertTrue(piece.seam_allowances)


if __name__ == "__main__":
    unittest.main()
