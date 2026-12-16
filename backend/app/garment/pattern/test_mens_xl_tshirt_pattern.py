"""Tests for measurement-driven men's XL T-shirt bodice geometry."""

import unittest
from math import hypot

from app.garment.pattern.mens_xl_tshirt_pattern import (
    build_mens_xl_regular_fit_tshirt_pattern,
    load_mens_xl_measurement_profile,
    load_mens_xl_regular_fit_tshirt_pattern,
)


class MensXLTShirtPatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.measurement_profile = load_mens_xl_measurement_profile()
        cls.pattern = load_mens_xl_regular_fit_tshirt_pattern()
        cls.pieces = {piece.name: piece for piece in cls.pattern.pieces}

    def test_generates_front_and_back_bodice_pieces(self) -> None:
        self.assertEqual(
            set(self.pieces),
            {"front_bodice", "back_bodice"},
        )
        self.assertEqual(self.pattern.profile_name, "mens_xl_regular_fit_tshirt")
        self.assertEqual(self.pattern.unit, "cm")
        self.assertEqual(self.pieces["front_bodice"].cut_quantity, 1)
        self.assertEqual(self.pieces["back_bodice"].cut_quantity, 1)

    def test_bodice_landmarks_match_finished_garment_widths_and_lengths(self) -> None:
        front = self.pieces["front_bodice"].landmarks
        back = self.pieces["back_bodice"].landmarks

        self.assertAlmostEqual(
            abs(front["left_underarm"][0] - front["right_underarm"][0]),
            59.0,
        )
        self.assertAlmostEqual(
            abs(front["left_waist"][0] - front["right_waist"][0]),
            57.0,
        )
        self.assertAlmostEqual(
            abs(front["left_hem"][0] - front["right_hem"][0]),
            58.0,
        )
        self.assertAlmostEqual(front["center_hem"][1], 74.0)
        self.assertAlmostEqual(back["center_hem"][1], 76.0)
        self.assertAlmostEqual(front["left_shoulder"][0], -25.0)
        self.assertAlmostEqual(front["right_shoulder"][0], 25.0)
        self.assertAlmostEqual(front["left_neck"][0], -9.75)
        self.assertAlmostEqual(front["right_neck"][0], 9.75)

    def test_side_seams_match_the_supplied_49_cm_length(self) -> None:
        for piece in self.pieces.values():
            points = piece.landmarks
            for side in ("left", "right"):
                upper_length = hypot(
                    points[f"{side}_underarm"][0] - points[f"{side}_waist"][0],
                    points[f"{side}_underarm"][1] - points[f"{side}_waist"][1],
                )
                lower_length = hypot(
                    points[f"{side}_waist"][0] - points[f"{side}_hem"][0],
                    points[f"{side}_waist"][1] - points[f"{side}_hem"][1],
                )
                self.assertAlmostEqual(upper_length + lower_length, 49.0, places=6)

        front_depth = self.pieces["front_bodice"].landmarks["left_underarm"][1]
        back_depth = self.pieces["back_bodice"].landmarks["left_underarm"][1]
        self.assertAlmostEqual((front_depth + back_depth) / 2, 26.0, delta=0.1)

    def test_front_and_back_neckline_curves_use_their_own_depths(self) -> None:
        front = self.pieces["front_bodice"].landmarks
        back = self.pieces["back_bodice"].landmarks
        self.assertAlmostEqual(front["neckline_control"][1] / 2, 9.0)
        self.assertAlmostEqual(back["neckline_control"][1] / 2, 2.5)

    def test_defines_shoulder_and_side_seams_and_keeps_neck_and_hems_open(self) -> None:
        self.assertEqual(len(self.pattern.seams), 6)
        self.assertEqual(
            {seam.name for seam in self.pattern.seams},
            {
                "left_shoulder",
                "right_shoulder",
                "left_side_upper",
                "left_side_lower",
                "right_side_upper",
                "right_side_lower",
            },
        )
        self.assertTrue(all(seam.reverse_b for seam in self.pattern.seams))
        self.assertEqual(
            {opening.name for opening in self.pattern.openings},
            {
                "front_neckline",
                "front_bottom_hem",
                "back_neckline",
                "back_bottom_hem",
            },
        )

    def test_rejects_inconsistent_flat_width_and_circumference(self) -> None:
        invalid_profile = {
            **self.measurement_profile,
            "finished_garment_measurements": {
                **self.measurement_profile["finished_garment_measurements"],
                "chest_circumference": 120,
            },
        }
        with self.assertRaisesRegex(ValueError, "chest flat width and circumference"):
            build_mens_xl_regular_fit_tshirt_pattern(invalid_profile)

    def test_rejects_measurements_that_disagree_on_armhole_depth(self) -> None:
        invalid_profile = {
            **self.measurement_profile,
            "finished_garment_measurements": {
                **self.measurement_profile["finished_garment_measurements"],
                "armhole_depth": 30,
            },
        }
        with self.assertRaisesRegex(ValueError, "average armhole depth"):
            build_mens_xl_regular_fit_tshirt_pattern(invalid_profile)


if __name__ == "__main__":
    unittest.main()
