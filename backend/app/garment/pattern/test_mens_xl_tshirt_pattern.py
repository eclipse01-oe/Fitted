"""Tests for measurement-driven men's XL T-shirt pattern geometry."""

import unittest
from math import hypot
from pathlib import Path

from app.garment.pattern.pattern_cutting import apply_seam_allowances
from app.garment.pattern.pattern_types import PatternEdge, PatternPiece

from app.garment.pattern.mens_xl_tshirt_pattern import (
    build_measurement_driven_short_sleeve_tshirt_pattern,
    build_mens_xl_regular_fit_tshirt_pattern,
    load_mens_xl_measurement_profile,
    load_mens_xl_regular_fit_tshirt_pattern,
)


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


def bezier_point_and_tangent(
    edge: PatternEdge,
    t: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Evaluate a quadratic or cubic Bézier point and its tangent."""
    one_minus_t = 1.0 - t
    p0 = edge.start
    p3 = edge.end

    if edge.curve_type == "quadratic_bezier":
        control = edge.control_points[0]
        point = (
            one_minus_t**2 * p0[0]
            + 2 * one_minus_t * t * control[0]
            + t**2 * p3[0],
            one_minus_t**2 * p0[1]
            + 2 * one_minus_t * t * control[1]
            + t**2 * p3[1],
        )
        tangent = (
            2 * one_minus_t * (control[0] - p0[0])
            + 2 * t * (p3[0] - control[0]),
            2 * one_minus_t * (control[1] - p0[1])
            + 2 * t * (p3[1] - control[1]),
        )
        return point, tangent

    if edge.curve_type == "cubic_bezier":
        control_1, control_2 = edge.control_points
        point = (
            one_minus_t**3 * p0[0]
            + 3 * one_minus_t**2 * t * control_1[0]
            + 3 * one_minus_t * t**2 * control_2[0]
            + t**3 * p3[0],
            one_minus_t**3 * p0[1]
            + 3 * one_minus_t**2 * t * control_1[1]
            + 3 * one_minus_t * t**2 * control_2[1]
            + t**3 * p3[1],
        )
        tangent = (
            3 * one_minus_t**2 * (control_1[0] - p0[0])
            + 6 * one_minus_t * t * (control_2[0] - control_1[0])
            + 3 * t**2 * (p3[0] - control_2[0]),
            3 * one_minus_t**2 * (control_1[1] - p0[1])
            + 6 * one_minus_t * t * (control_2[1] - control_1[1])
            + 3 * t**2 * (p3[1] - control_2[1]),
        )
        return point, tangent

    raise ValueError(f"Expected a Bézier edge, received '{edge.curve_type}'.")


def nearest_point_on_polyline(
    point: tuple[float, float],
    polyline: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], float]:
    """Return the nearest point and distance on a closed polyline."""
    nearest = None
    minimum_distance = float("inf")

    for start, end in zip(polyline, polyline[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        squared_length = dx * dx + dy * dy
        if squared_length <= 1e-18:
            continue

        projection = (
            (point[0] - start[0]) * dx
            + (point[1] - start[1]) * dy
        ) / squared_length
        projection = max(0.0, min(1.0, projection))
        candidate = (
            start[0] + projection * dx,
            start[1] + projection * dy,
        )
        distance = hypot(
            point[0] - candidate[0],
            point[1] - candidate[1],
        )
        if distance < minimum_distance:
            nearest = candidate
            minimum_distance = distance

    if nearest is None:
        raise ValueError("Cannot measure distance to an empty polyline.")

    return nearest, minimum_distance


def sampled_piece_orientation(piece: PatternPiece, samples: int = 128) -> float:
    """Return the signed orientation of the original piece boundary."""
    points: list[tuple[float, float]] = []
    for edge in piece.boundary:
        if edge.curve_type == "line":
            sampled = [edge.start, edge.end]
        elif edge.curve_type == "polyline":
            sampled = [edge.start, *edge.control_points, edge.end]
        else:
            sampled = [
                bezier_point_and_tangent(edge, index / samples)[0]
                for index in range(samples + 1)
            ]
        points.extend(sampled[:-1])

    doubled_area = sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )
    if abs(doubled_area) <= 1e-9:
        raise ValueError(f"Pattern piece '{piece.name}' has zero area.")
    return 1.0 if doubled_area > 0 else -1.0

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


    def test_generates_closed_cutting_lines_with_profile_allowances(self) -> None:
        expected_pieces = {
            "front_bodice": {
                "hem": 2.5,
                "left_side_seam": 1.0,
                "left_armhole": 1.0,
                "neckline": 1.0,
            },
            "back_bodice": {
                "hem": 2.5,
                "right_side_seam": 1.0,
                "right_armhole": 1.0,
                "neckline": 1.0,
            },
            "sleeve": {
                "front_sleeve_cap": 1.0,
                "back_sleeve_cap": 1.0,
                "left_underarm_seam": 1.0,
                "sleeve_hem": 2.0,
            },
        }

        for piece_name, expected_allowances in expected_pieces.items():
            piece = self.pieces[piece_name]
            self.assertGreaterEqual(len(piece.cut_boundary), 4)
            self.assertEqual(piece.cut_boundary[0], piece.cut_boundary[-1])
            for edge_name, allowance in expected_allowances.items():
                self.assertAlmostEqual(piece.seam_allowances[edge_name], allowance)
            self.assertEqual(
                set(piece.seam_allowances),
                {edge.name for edge in piece.boundary},
            )

        self.assertAlmostEqual(
            max(point[1] for point in self.pieces["front_bodice"].cut_boundary),
            76.5,
            delta=0.01,
        )
        self.assertAlmostEqual(
            max(point[1] for point in self.pieces["back_bodice"].cut_boundary),
            78.5,
            delta=0.01,
        )

    def test_seam_allowance_offset_preserves_the_original_stitch_line(self) -> None:
        piece = PatternPiece(
            name="test_rectangle",
            boundary=(
                PatternEdge("bottom", (0.0, 0.0), (10.0, 0.0)),
                PatternEdge("right", (10.0, 0.0), (10.0, 10.0)),
                PatternEdge("top", (10.0, 10.0), (0.0, 10.0)),
                PatternEdge("left", (0.0, 10.0), (0.0, 0.0)),
            ),
        )

        cut_piece = apply_seam_allowances(
            piece,
            {
                "bottom": 1.0,
                "right": 1.0,
                "top": 1.0,
                "left": 1.0,
            },
        )

        self.assertEqual(piece.cut_boundary, ())
        self.assertEqual(cut_piece.boundary, piece.boundary)
        self.assertAlmostEqual(min(point[0] for point in cut_piece.cut_boundary), -1.0)
        self.assertAlmostEqual(max(point[0] for point in cut_piece.cut_boundary), 11.0)
        self.assertAlmostEqual(min(point[1] for point in cut_piece.cut_boundary), -1.0)
        self.assertAlmostEqual(max(point[1] for point in cut_piece.cut_boundary), 11.0)


    def test_curved_cutting_lines_keep_one_centimetre_allowance_outward(self) -> None:
        curved_edges = (
            ("front_bodice", "neckline"),
            ("front_bodice", "left_armhole"),
            ("front_bodice", "right_armhole"),
            ("back_bodice", "neckline"),
            ("back_bodice", "left_armhole"),
            ("back_bodice", "right_armhole"),
            ("sleeve", "front_sleeve_cap"),
            ("sleeve", "back_sleeve_cap"),
        )

        for piece_name, edge_name in curved_edges:
            with self.subTest(piece=piece_name, edge=edge_name):
                piece = self.pieces[piece_name]
                edge = next(
                    edge for edge in piece.boundary if edge.name == edge_name
                )
                allowance = piece.seam_allowances[edge_name]
                orientation = sampled_piece_orientation(piece)

                for t in (0.2, 0.35, 0.5, 0.65, 0.8):
                    stitch_point, tangent = bezier_point_and_tangent(edge, t)
                    cut_point, distance = nearest_point_on_polyline(
                        stitch_point,
                        piece.cut_boundary,
                    )
                    outward_normal = (
                        orientation * tangent[1],
                        -orientation * tangent[0],
                    )
                    cut_offset = (
                        cut_point[0] - stitch_point[0],
                        cut_point[1] - stitch_point[1],
                    )
                    outward_dot = (
                        cut_offset[0] * outward_normal[0]
                        + cut_offset[1] * outward_normal[1]
                    )

                    self.assertAlmostEqual(
                        distance,
                        allowance,
                        delta=0.05,
                        msg=f"{piece_name}.{edge_name} at t={t}",
                    )
                    self.assertGreater(
                        outward_dot,
                        0.0,
                        msg=f"{piece_name}.{edge_name} offset is not outward at t={t}",
                    )

    def test_generates_a_distinct_oversized_drop_shoulder_tshirt_from_measurements(self) -> None:
        profile_path = (
            Path(__file__).resolve().parents[1]
            / "garment_config"
            / "measurement_profiles"
            / "mens_xl_oversized_drop_shoulder_tshirt.json"
        )
        profile = load_mens_xl_measurement_profile(profile_path)
        pattern = build_measurement_driven_short_sleeve_tshirt_pattern(profile)
        pieces = {piece.name: piece for piece in pattern.pieces}

        self.assertEqual(
            pattern.profile_name,
            "mens_xl_oversized_drop_shoulder_tshirt",
        )
        self.assertAlmostEqual(
            abs(
                pieces["front_bodice"].landmarks["left_underarm"][0]
                - pieces["front_bodice"].landmarks["right_underarm"][0]
            ),
            62.0,
        )
        self.assertAlmostEqual(
            abs(
                pieces["front_bodice"].landmarks["left_shoulder"][0]
                - pieces["front_bodice"].landmarks["right_shoulder"][0]
            ),
            54.0,
        )
        self.assertAlmostEqual(
            pieces["front_bodice"].landmarks["center_hem"][1],
            72.0,
        )
        self.assertAlmostEqual(
            pieces["back_bodice"].landmarks["center_hem"][1],
            74.0,
        )
        self.assertAlmostEqual(
            pieces["sleeve"].landmarks["right_underarm"][0]
            - pieces["sleeve"].landmarks["left_underarm"][0],
            50.0,
        )
        self.assertAlmostEqual(
            pieces["sleeve"].landmarks["center_hem"][1]
            - pieces["sleeve"].landmarks["sleeve_cap_top"][1],
            21.5,
        )
        self.assertAlmostEqual(
            pieces["front_bodice"].landmarks["left_underarm"][1]
            - pieces["front_bodice"].landmarks["left_shoulder"][1],
            24.5284,
            delta=0.1,
        )
        self.assertAlmostEqual(
            pieces["back_bodice"].landmarks["left_underarm"][1]
            - pieces["back_bodice"].landmarks["left_shoulder"][1],
            26.5284,
            delta=0.1,
        )
        self.assertEqual(
            {piece.cut_quantity for piece in pattern.pieces},
            {1, 2},
        )

    def test_rejects_non_tshirt_measurement_profiles(self) -> None:
        invalid_profile = {
            **self.measurement_profile,
            "profile": {
                **self.measurement_profile["profile"],
                "garment_type": "trousers",
            },
        }
        with self.assertRaisesRegex(ValueError, "garment_type='short_sleeve_tshirt'"):
            build_measurement_driven_short_sleeve_tshirt_pattern(invalid_profile)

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
