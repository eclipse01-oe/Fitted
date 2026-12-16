"""Tests for measurement-driven men's XL T-shirt bodice geometry."""

import unittest
from math import hypot

from app.garment.pattern.pattern_types import PatternEdge


def cubic_bezier_length(edge: PatternEdge, samples: int = 4096) -> float:
    p0 = edge.start
    p1, p2 = edge.control_points
    p3 = edge.end
    previous = p0
    length = 0.0

    for index in range(1, samples + 1):
        t = index / samples
        one_minus_t = 1.0 - t
        point = (
            one_minus_t**3 * p0[0]
            + 3 * one_minus_t**2 * t * p1[0]
            + 3 * one_minus_t * t**2 * p2[0]
            + t**3 * p3[0],
            one_minus_t**3 * p0[1]
            + 3 * one_minus_t**2 * t * p1[1]
            + 3 * one_minus_t * t**2 * p2[1]
            + t**3 * p3[1],
        )
        length += hypot(point[0] - previous[0], point[1] - previous[1])
        previous = point

    return length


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
            {"front_bodice", "back_bodice", "sleeve"},
        )
        self.assertEqual(self.pattern.profile_name, "mens_xl_regular_fit_tshirt")
        self.assertEqual(self.pattern.unit, "cm")
        self.assertEqual(self.pieces["front_bodice"].cut_quantity, 1)
        self.assertEqual(self.pieces["back_bodice"].cut_quantity, 1)
        self.assertEqual(self.pieces["sleeve"].cut_quantity, 2)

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
        for piece_name in ("front_bodice", "back_bodice"):
            piece = self.pieces[piece_name]
            edges = {edge.name: edge for edge in piece.boundary}
            for side in ("left", "right"):
                edge = edges[f"{side}_side_seam"]
                points = (edge.start, *edge.control_points, edge.end)
                seam_length = sum(
                    hypot(
                        following[0] - current[0],
                        following[1] - current[1],
                    )
                    for current, following in zip(points, points[1:])
                )
                self.assertAlmostEqual(seam_length, 49.0, places=6)

        front_depth = self.pieces["front_bodice"].landmarks["left_underarm"][1]
        back_depth = self.pieces["back_bodice"].landmarks["left_underarm"][1]
        self.assertAlmostEqual((front_depth + back_depth) / 2, 26.0, delta=0.1)

    def test_front_and_back_neckline_curves_use_their_own_depths(self) -> None:
        front = self.pieces["front_bodice"].landmarks
        back = self.pieces["back_bodice"].landmarks
        self.assertAlmostEqual(front["neckline_control"][1] / 2, 9.0)
        self.assertAlmostEqual(back["neckline_control"][1] / 2, 2.5)

    def test_defines_shoulder_and_side_seams_and_keeps_neck_and_hems_open(self) -> None:
        self.assertEqual(len(self.pattern.seams), 7)
        self.assertEqual(
            {seam.name for seam in self.pattern.seams},
            {
                "left_shoulder",
                "right_shoulder",
                "left_side_seam",
                "right_side_seam",
                "front_sleeve_armhole",
                "back_sleeve_armhole",
                "sleeve_underarm",
            },
        )
        seams = {seam.name: seam for seam in self.pattern.seams}
        self.assertTrue(
            all(
                seams[name].reverse_b
                for name in (
                    "left_shoulder",
                    "right_shoulder",
                    "left_side_seam",
                    "right_side_seam",
                    "back_sleeve_armhole",
                    "sleeve_underarm",
                )
            )
        )
        self.assertFalse(seams["front_sleeve_armhole"].reverse_b)
        self.assertEqual(
            seams["front_sleeve_armhole"].edge_a.piece_name,
            "front_bodice",
        )
        self.assertEqual(
            seams["front_sleeve_armhole"].edge_b.piece_name,
            "sleeve",
        )
        self.assertEqual(
            seams["back_sleeve_armhole"].edge_a.piece_name,
            "back_bodice",
        )
        self.assertEqual(
            seams["back_sleeve_armhole"].edge_b.piece_name,
            "sleeve",
        )
        self.assertEqual(
            {opening.name for opening in self.pattern.openings},
            {
                "front_neckline",
                "front_bottom_hem",
                "back_neckline",
                "back_bottom_hem",
                "sleeve_hem",
            },
        )


    def test_sleeve_cap_matches_front_and_back_bodice_armholes(self) -> None:
        sleeve = self.pieces["sleeve"]
        front = self.pieces["front_bodice"]
        back = self.pieces["back_bodice"]
        sleeve_edges = {edge.name: edge for edge in sleeve.boundary}
        front_edges = {edge.name: edge for edge in front.boundary}
        back_edges = {edge.name: edge for edge in back.boundary}

        self.assertAlmostEqual(
            cubic_bezier_length(sleeve_edges["front_sleeve_cap"]),
            cubic_bezier_length(front_edges["left_armhole"]),
            delta=0.005,
        )
        self.assertAlmostEqual(
            cubic_bezier_length(sleeve_edges["back_sleeve_cap"]),
            cubic_bezier_length(back_edges["left_armhole"]),
            delta=0.005,
        )

        landmarks = sleeve.landmarks
        self.assertAlmostEqual(
            landmarks["right_underarm"][0] - landmarks["left_underarm"][0],
            46.0,
        )
        self.assertAlmostEqual(
            landmarks["right_hem"][0] - landmarks["left_hem"][0],
            38.0,
        )
        self.assertAlmostEqual(
            landmarks["center_hem"][1] - landmarks["sleeve_cap_top"][1],
            24.0,
        )
        self.assertAlmostEqual(-landmarks["sleeve_cap_top"][1], 5.365, delta=0.01)
        self.assertEqual(sleeve.cut_quantity, 2)

    def test_sleeve_underarm_seam_edges_have_equal_lengths(self) -> None:
        sleeve_edges = {
            edge.name: edge for edge in self.pieces["sleeve"].boundary
        }
        left = sleeve_edges["left_underarm_seam"]
        right = sleeve_edges["right_underarm_seam"]
        left_length = hypot(
            left.end[0] - left.start[0],
            left.end[1] - left.start[1],
        )
        right_length = hypot(
            right.end[0] - right.start[0],
            right.end[1] - right.start[1],
        )
        self.assertAlmostEqual(left_length, right_length, places=6)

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
