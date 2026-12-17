"""Tests for the calibrated image-to-physical-pattern bridge."""

import unittest

from app.garment.garment_config.garment_profiles import (
    SHORT_SLEEVE_SHIRT_CONSTRUCTION,
)
from app.garment.pattern.coordinate_calibration import ViewScaleReference
from app.garment.pattern.image_guided_pattern_bridge import (
    ImageGuidedPatternBridge,
)
from app.garment.pattern.test_panel_geometry_reconstruction import (
    make_reconstruction,
)


def calibrated_references():
    return (
        ViewScaleReference(
            view="front",
            start_landmark="shoulder_l",
            end_landmark="shoulder_r",
            physical_length=400.0,
            unit="mm",
            label="front shoulder width",
        ),
        ViewScaleReference(
            view="front",
            start_landmark="armpit_l",
            end_landmark="armpit_r",
            physical_length=320.0,
            unit="mm",
            label="front underarm width",
        ),
        ViewScaleReference(
            view="back",
            start_landmark="shoulder_l",
            end_landmark="shoulder_r",
            physical_length=400.0,
            unit="mm",
            label="back shoulder width",
        ),
        ViewScaleReference(
            view="back",
            start_landmark="armpit_l",
            end_landmark="armpit_r",
            physical_length=320.0,
            unit="mm",
            label="back underarm width",
        ),
    )


class ImageGuidedPatternBridgeTests(unittest.TestCase):
    def setUp(self):
        self.reconstruction = make_reconstruction()
        self.construction = SHORT_SLEEVE_SHIRT_CONSTRUCTION
        self.references = calibrated_references()
        self.document = ImageGuidedPatternBridge().build_document(
            self.reconstruction,
            self.construction,
            self.references,
        )
        self.pieces = {
            piece["name"]: piece
            for piece in self.document["pieces"]
        }

    def test_requires_independently_calibrated_front_and_back_views(self):
        with self.assertRaisesRegex(ValueError, "requires calibrated front and back"):
            ImageGuidedPatternBridge().build_document(
                self.reconstruction,
                self.construction,
                self.references[:2],
            )

    def test_rejects_inconsistent_reference_scales(self):
        inconsistent = (
            ViewScaleReference(
                "front", "shoulder_l", "shoulder_r", 400.0, "mm",
                "front shoulder width",
            ),
            ViewScaleReference(
                "front", "armpit_l", "armpit_r", 160.0, "mm",
                "front underarm width",
            ),
            *self.references[2:],
        )
        with self.assertRaisesRegex(ValueError, "requires calibrated front and back"):
            ImageGuidedPatternBridge().build_document(
                self.reconstruction,
                self.construction,
                inconsistent,
            )

    def test_exports_four_distinct_panels_in_millimetres(self):
        self.assertEqual(self.document["units"], "mm")
        self.assertEqual(self.document["physical_scale"]["status"], "calibrated")
        self.assertEqual(
            set(self.pieces),
            {
                "front_bodice",
                "back_bodice",
                "left_sleeve",
                "right_sleeve",
            },
        )
        for piece in self.pieces.values():
            self.assertEqual(piece["coordinate_space"], "physical_pattern_mm")
            self.assertGreater(len(piece["outline"]), 20)
            self.assertTrue(all(len(point) == 2 for point in piece["outline"]))

    def test_bodice_shoulder_line_is_normalized_to_thirty_millimetres(self):
        front = self.pieces["front_bodice"]
        edges = {edge["name"]: edge for edge in front["edges"]}
        left_shoulder_point = edges["front_left_shoulder"]["points"][-1]
        right_shoulder_point = edges["front_right_shoulder"]["points"][0]
        self.assertAlmostEqual(left_shoulder_point[1], 30.0, places=6)
        self.assertAlmostEqual(right_shoulder_point[1], 30.0, places=6)

    def test_sleeve_cuff_is_centered_and_below_the_shoulder(self):
        sleeve = self.pieces["left_sleeve"]
        edges = {edge["name"]: edge for edge in sleeve["edges"]}
        cuff_points = edges["left_sleeve_front_cuff"]["points"]
        cuff_center_x = sum(point[0] for point in cuff_points) / len(cuff_points)
        shoulder = edges["left_sleeve_front_cap"]["points"][-1]
        cuff_center_y = sum(point[1] for point in cuff_points) / len(cuff_points)

        self.assertAlmostEqual(cuff_center_x, 0.0, places=6)
        self.assertAlmostEqual(shoulder[1], 30.0, places=6)
        self.assertGreater(cuff_center_y, 30.0)

    def test_every_configured_seam_has_a_length_compatibility_check(self):
        checks = self.document["sewing_validation"]["checks"]
        self.assertEqual(len(checks), len(self.construction.seams))
        for check in checks:
            self.assertGreater(check["length_a_mm"], 0.0)
            self.assertGreater(check["length_b_mm"], 0.0)
            self.assertGreaterEqual(check["relative_difference"], 0.0)
            self.assertIn(check["status"], {"within_tolerance", "mismatch"})

    def test_inferred_geometry_is_disclosed(self):
        self.assertGreater(self.document["inferred_edge_count"], 0)
        self.assertTrue(self.document["requires_visual_review"])


if __name__ == "__main__":
    unittest.main()
