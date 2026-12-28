"""Tests for closed 2D pattern-piece outline reconstruction."""

import unittest
from dataclasses import replace
from math import hypot, sqrt
from types import SimpleNamespace

from app.garment.garment_config.garment_profiles import (
    SHORT_SLEEVE_SHIRT_CONSTRUCTION,
)
from app.garment.pattern.panel_boundary_projection import project_edges_to_outline
from app.garment.pattern.panel_geometry_reconstruction import (
    PatternPanelGeometryReconstructor,
    PatternGeometryIncompleteError,
    _polygon_self_intersects,
    _simplify_polyline,
    _transform_path,
)
from app.garment.pattern.reconstruction_types import (
    GarmentReconstruction,
    GarmentViewReconstruction,
    ReconstructedBoundarySegment,
    ObservedFeaturePath,
    to_processed_feature_paths,
)


_BASE_LANDMARKS = {
    "collar_l": (42.0, 10.0),
    "collar_r": (58.0, 10.0),
    "collar_inner_edge_anchor_1": (45.0, 14.0),
    "collar_center_inner": (50.0, 15.0),
    "collar_inner_edge_anchor_2": (55.0, 14.0),
    "shoulder_l": (30.0, 20.0),
    "shoulder_r": (70.0, 20.0),
    "armpit_l": (34.0, 42.0),
    "armpit_r": (66.0, 42.0),
    "side_seam_l_upper": (32.0, 55.0),
    "side_seam_l_mid": (33.0, 72.0),
    "side_seam_r_upper": (68.0, 55.0),
    "side_seam_r_mid": (67.0, 72.0),
    "hem_l_corner": (37.0, 90.0),
    "hem_center": (50.0, 92.0),
    "hem_r_corner": (63.0, 90.0),
    "sleeve_l_outer_edge_mid": (14.0, 27.0),
    "sleeve_l_inner_edge": (28.0, 46.0),
    "cuff_l": (10.0, 45.0),
    "cuff_l_inner": (22.0, 48.0),
    "sleeve_r_outer_edge_mid": (86.0, 27.0),
    "sleeve_r_inner_edge": (72.0, 46.0),
    "cuff_r": (90.0, 45.0),
    "cuff_r_inner": (78.0, 48.0),
}


def _curve_path(
    start: tuple[float, float],
    end: tuple[float, float],
    bend: float,
) -> tuple[tuple[float, float], ...]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    normal = (-dy / length, dx / length)
    points = []
    for index in range(9):
        t = index / 8
        bulge = 4.0 * bend * t * (1.0 - t)
        points.append((
            start[0] + dx * t + normal[0] * bulge,
            start[1] + dy * t + normal[1] * bulge,
        ))
    return tuple(points)


def make_view(view: str, scale: float, offset: tuple[float, float]):
    landmarks = {
        name: (point[0] * scale + offset[0], point[1] * scale + offset[1])
        for name, point in _BASE_LANDMARKS.items()
    }
    silhouette_pairs = (
        ("shoulder_l", "sleeve_l_outer_edge_mid"),
        ("sleeve_l_outer_edge_mid", "cuff_l"),
        ("cuff_l", "cuff_l_inner"),
        ("shoulder_r", "sleeve_r_outer_edge_mid"),
        ("sleeve_r_outer_edge_mid", "cuff_r"),
        ("cuff_r", "cuff_r_inner"),
        ("hem_l_corner", "hem_center"),
        ("hem_center", "hem_r_corner"),
    )
    segments = tuple(
        ReconstructedBoundarySegment(
            start_landmark=start,
            end_landmark=end,
            connection="line",
            contour_index=0,
            points=(landmarks[start], landmarks[end]),
            max_deviation_px=0.0,
            geometry_source="silhouette",
        )
        for start, end in silhouette_pairs
    )
    feature_paths = []
    bends = (
        {"l": 5.0, "r": -3.0}
        if view == "front"
        else {"l": 7.0, "r": -6.0}
    )
    for side in ("l", "r"):
        base_path = _curve_path(
            _BASE_LANDMARKS[f"shoulder_{side}"],
            _BASE_LANDMARKS[f"armpit_{side}"],
            bends[side],
        )
        path = tuple(
            (point[0] * scale + offset[0], point[1] * scale + offset[1])
            for point in base_path
        )
        side_name = "left" if side == "l" else "right"
        feature_paths.extend((
            ObservedFeaturePath(
                name=f"{view}_{side_name}_armhole",
                points=path,
                source="synthetic_ground_truth",
            ),
        ))

    return GarmentViewReconstruction(
        view=view,
        silhouette_contours=(
            (
                (0.0, 0.0),
                (150.0, 0.0),
                (150.0, 150.0),
                (0.0, 150.0),
            ),
        ),
        silhouette_hole_contours=(),
        landmarks=landmarks,
        regions=(),
        construction_junctions={
            "armpit_l": landmarks["armpit_l"],
            "armpit_r": landmarks["armpit_r"],
        },
        landmark_contour_projections={},
        original_shape=(150, 150),
        processed_shape=(150, 150),
        coordinate_scale=(1.0, 1.0),
        outer_boundary_segments=segments,
        observed_feature_paths=tuple(feature_paths),
    )


def make_reconstruction() -> GarmentReconstruction:
    front = make_view("front", 1.0, (0.0, 0.0))
    back = make_view("back", 1.05, (4.0, 3.0))

    # Give the back-view underarm midpoint a small independent observation
    # offset. The six-point sleeve alignment must not erase this local shape
    # difference, and seam validation must retain it instead of averaging it
    # away and reporting an automatic zero-percent mismatch.
    back_landmarks = dict(back.landmarks)
    inner_x, inner_y = back_landmarks["sleeve_l_inner_edge"]
    back_landmarks["sleeve_l_inner_edge"] = (inner_x + 2.0, inner_y + 3.0)
    back = replace(back, landmarks=back_landmarks)

    return GarmentReconstruction(
        garment_id="panel-geometry-test",
        profile_name="short_sleeve_shirt",
        source_images=SimpleNamespace(front=b"", back=b""),
        views={"front": front, "back": back},
    )


class PatternPanelGeometryReconstructionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reconstruction = make_reconstruction()
        self.pieces = PatternPanelGeometryReconstructor().reconstruct(
            self.reconstruction,
            SHORT_SLEEVE_SHIRT_CONSTRUCTION,
        )
        self.piece_map = {piece.piece_name: piece for piece in self.pieces}

    def test_reconstructs_four_closed_pattern_piece_outlines(self) -> None:
        self.assertEqual(
            set(self.piece_map),
            {
                "front_bodice",
                "back_bodice",
                "left_sleeve",
                "right_sleeve",
            },
        )
        for piece in self.pieces:
            self.assertGreaterEqual(len(piece.outline), 20)
            self.assertGreater(len(piece.edge_map), 0)

    def test_bodice_armhole_and_sleeve_cap_preserve_the_same_traced_curve(self) -> None:
        front_bodice = self.piece_map["front_bodice"].edge_map
        left_sleeve = self.piece_map["left_sleeve"].edge_map

        self.assertEqual(
            front_bodice["front_left_armhole"],
            tuple(reversed(left_sleeve["left_sleeve_front_cap"])),
        )
        self.assertGreater(
            len(front_bodice["front_left_armhole"]),
            2,
        )
        self.assertNotIn(
            "front_left_armhole",
            self.piece_map["front_bodice"].inferred_edges,
        )
        self.assertIn(
            ("front_left_armhole", "observed_synthetic_ground_truth"),
            self.piece_map["front_bodice"].edge_sources,
        )

    def test_sleeve_underarm_keeps_independent_front_and_back_sewing_edges(self) -> None:
        sleeve_edges = self.piece_map["left_sleeve"].edge_map
        front_underarm = sleeve_edges["left_sleeve_front_underarm"]
        back_underarm_reversed = tuple(
            reversed(sleeve_edges["left_sleeve_back_underarm"])
        )

        # The endpoints should remain close enough to sew, but the observed
        # paths must remain independent rather than being copied from an
        # averaged curve. Alignment may leave small endpoint drift.
        for front_point, back_point in (
            (front_underarm[0], back_underarm_reversed[0]),
            (front_underarm[-1], back_underarm_reversed[-1]),
        ):
            self.assertLess(hypot(
                front_point[0] - back_point[0],
                front_point[1] - back_point[1],
            ), 2.0)
        self.assertNotEqual(front_underarm, back_underarm_reversed)

        # The closed sleeve outline may use adjusted/averaged paths, but its
        # named source-view edges must retain their own reconstructed shapes.
        self.assertNotEqual(
            sleeve_edges["left_sleeve_front_outline"],
            sleeve_edges["left_sleeve_back_outline"],
        )
        self.assertNotEqual(
            sleeve_edges["left_sleeve_front_cuff"],
            tuple(reversed(sleeve_edges["left_sleeve_back_cuff"])),
        )

    def test_synthetic_back_sleeve_is_derived_from_front_and_projects_cleanly(self) -> None:
        pieces = PatternPanelGeometryReconstructor().reconstruct(
            self.reconstruction,
            SHORT_SLEEVE_SHIRT_CONSTRUCTION,
            source_types_by_view={
                "front": "catalog_product_image",
                "back": "synthetic_estimated",
            },
        )
        piece_map = {piece.piece_name: piece for piece in pieces}
        for side in ("left", "right"):
            sleeve = piece_map[f"{side}_sleeve"]
            edges = sleeve.edge_map
            back_bodice_edges = piece_map["back_bodice"].edge_map
            # The synthetic back bodice armhole and its sleeve-cap mate must
            # use the same constrained trace, with opposite sewing direction.
            side_code = "l" if side == "left" else "r"
            back_to_front, _ = PatternPanelGeometryReconstructor._fit_back_to_front(
                side_code,
                self.reconstruction.views["front"],
                self.reconstruction.views["back"],
            )
            registered_back_armhole = _transform_path(
                back_bodice_edges[f"back_{side}_armhole"],
                back_to_front,
            )
            self.assertEqual(
                registered_back_armhole,
                tuple(reversed(edges[f"{side}_sleeve_back_cap"])),
            )
            # Front and back remain separate pattern-coordinate paths because
            # the latter is expressed in its registered back-view frame.
            # A synthetic back must not alias the front cap, or Blender maps
            # both armhole seams onto the same sleeve vertices.
            self.assertNotEqual(
                edges[f"{side}_sleeve_front_cap"],
                edges[f"{side}_sleeve_back_cap"],
            )
            self.assertEqual(
                edges[f"{side}_sleeve_front_outline"],
                edges[f"{side}_sleeve_back_outline"],
            )
            self.assertEqual(
                edges[f"{side}_sleeve_front_cuff"],
                tuple(reversed(edges[f"{side}_sleeve_back_cuff"])),
            )
            self.assertEqual(
                edges[f"{side}_sleeve_front_underarm"],
                tuple(reversed(edges[f"{side}_sleeve_back_underarm"])),
            )
            projected = project_edges_to_outline(
                sleeve.outline,
                edges,
                max_distance_mm=10.0,
            )
            self.assertEqual(set(projected.edge_points), set(edges))
            self.assertLessEqual(
                max(item.max_distance_mm for item in projected.diagnostics.values()),
                10.0,
            )

    def test_low_confidence_back_neckline_remains_an_explicit_landmark_polyline(self) -> None:
        back_bodice = self.piece_map["back_bodice"]
        neckline = back_bodice.edge_map["back_neckline"]
        landmarks = self.reconstruction.views["back"].geometry_landmarks

        expected = tuple(
            landmarks[name]
            for name in (
                "collar_l",
                "collar_inner_edge_anchor_1",
                "collar_center_inner",
                "collar_inner_edge_anchor_2",
                "collar_r",
            )
        )
        self.assertEqual(neckline, expected)
        self.assertNotIn("back_neckline", back_bodice.inferred_edges)
        self.assertIn("back_neckline", back_bodice.provisional_edges)

    def test_missing_internal_seam_evidence_blocks_pattern_reconstruction(self) -> None:
        front = replace(
            self.reconstruction.views["front"],
            observed_feature_paths=(),
        )
        reconstruction = replace(
            self.reconstruction,
            views={**self.reconstruction.views, "front": front},
        )
        with self.assertRaises(PatternGeometryIncompleteError) as context:
            PatternPanelGeometryReconstructor().reconstruct(
                reconstruction,
                SHORT_SLEEVE_SHIRT_CONSTRUCTION,
            )
        unresolved_names = {
            edge.name for edge in context.exception.unresolved_edges
        }
        self.assertIn("front_left_armhole", unresolved_names)
        self.assertIn("left_sleeve_front_cap", unresolved_names)

    def test_feature_trace_coordinates_convert_from_original_to_processed_pixels(self) -> None:
        original = ObservedFeaturePath(
            name="front_left_armhole",
            points=((200.0, 300.0), (240.0, 360.0)),
            source="manual_trace",
        )
        processed = to_processed_feature_paths(
            (original,),
            (2.0, 3.0),
        )
        self.assertEqual(
            processed[0].points,
            ((100.0, 100.0), (120.0, 120.0)),
        )
        self.assertEqual(processed[0].source, "manual_trace")

    def test_left_and_right_sleeve_caps_keep_their_distinct_observed_curves(self) -> None:
        left = self.piece_map["left_sleeve"].edge_map["left_sleeve_front_cap"]
        right = self.piece_map["right_sleeve"].edge_map["right_sleeve_front_cap"]
        self.assertNotEqual(left, right)
        self.assertEqual(len(left), 9)
        self.assertEqual(len(right), 9)

    def test_sleeve_alignment_reports_ranked_six_landmark_residuals(self) -> None:
        for piece_name, side in (("left_sleeve", "left"), ("right_sleeve", "right")):
            diagnostics = self.piece_map[piece_name].alignment_diagnostics
            self.assertIsNotNone(diagnostics)
            self.assertEqual(diagnostics.side, side)
            self.assertEqual(len(diagnostics.landmarks), 6)

            residuals = [item.residual_px for item in diagnostics.landmarks]
            self.assertEqual(residuals, sorted(residuals, reverse=True))
            self.assertAlmostEqual(
                diagnostics.rms_residual_px,
                sqrt(sum(value * value for value in residuals) / 6),
            )
            self.assertAlmostEqual(diagnostics.max_residual_px, max(residuals))
            self.assertEqual(
                diagnostics.largest_residual_landmark,
                diagnostics.landmarks[0].landmark_name,
            )
            if sum(value * value for value in residuals) > 0:
                self.assertAlmostEqual(
                    sum(item.squared_error_share for item in diagnostics.landmarks),
                    1.0,
                )

            side_code = "l" if side == "left" else "r"
            self.assertEqual(
                {item.landmark_name for item in diagnostics.landmarks},
                {
                    f"shoulder_{side_code}",
                    f"armpit_{side_code}",
                    f"sleeve_{side_code}_outer_edge_mid",
                    f"sleeve_{side_code}_inner_edge",
                    f"cuff_{side_code}",
                    f"cuff_{side_code}_inner",
                },
            )

    def test_outline_simplification_reduces_raster_noise_without_mutating_source_path(self) -> None:
        noisy = tuple(
            (float(index), float((index % 2) * 0.2))
            for index in range(101)
        )
        simplified = _simplify_polyline(noisy, maximum_deviation=1.0)

        self.assertEqual(simplified, (noisy[0], noisy[-1]))
        self.assertEqual(len(noisy), 101)

        curved = _curve_path((0.0, 0.0), (100.0, 0.0), bend=12.0)
        curved_simplified = _simplify_polyline(curved, maximum_deviation=1.0)
        self.assertGreater(len(curved_simplified), 2)
        self.assertEqual(curved_simplified[0], curved[0])
        self.assertEqual(curved_simplified[-1], curved[-1])

    def test_polygon_validator_detects_self_intersections(self) -> None:
        self.assertTrue(
            _polygon_self_intersects(
                (
                    (0.0, 0.0),
                    (4.0, 4.0),
                    (0.0, 4.0),
                    (4.0, 0.0),
                    (3.0, -1.0),
                )
            )
        )
        self.assertFalse(
            _polygon_self_intersects(
                (
                    (0.0, 0.0),
                    (4.0, 0.0),
                    (4.0, 4.0),
                    (0.0, 4.0),
                )
            )
        )

    def test_sleeve_uses_both_views_but_outputs_in_front_image_coordinates(self) -> None:
        sleeve = self.piece_map["right_sleeve"]
        self.assertEqual(sleeve.source_views, ("front", "back"))
        self.assertEqual(sleeve.coordinate_space, "front_image_pixels")
        self.assertEqual(
            self.piece_map["front_bodice"].coordinate_space,
            "front_image_pixels",
        )
        self.assertEqual(
            self.piece_map["back_bodice"].coordinate_space,
            "back_image_pixels",
        )


if __name__ == "__main__":
    unittest.main()
