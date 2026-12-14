"""Unit tests for image-guided outer-boundary reconstruction."""

import unittest

from ..garment_config.garment_profiles import SHORT_SLEEVE_SHIRT
from .image_guided_reconstruction import ImageGuidedGarmentReconstructor
from .reconstruction_types import (
    ContourProjection,
    GarmentViewReconstruction,
)


class OuterBoundaryReconstructionTests(unittest.TestCase):
    @staticmethod
    def _rectangle_contour() -> tuple[tuple[float, float], ...]:
        return (
            tuple((float(x), 0.0) for x in range(0, 101, 10))
            + tuple((100.0, float(y)) for y in range(10, 101, 10))
            + tuple((float(x), 100.0) for x in range(90, -1, -10))
            + tuple((0.0, float(y)) for y in range(90, 0, -10))
        )

    def test_traces_landmarks_in_contour_orientation(self) -> None:
        contour = (
            (0.0, 0.0),
            (5.0, 0.0),
            (10.0, 0.0),
            (10.0, 5.0),
            (10.0, 10.0),
            (5.0, 10.0),
            (0.0, 10.0),
            (0.0, 5.0),
        )
        landmarks = {
            "top_left": (0.0, 0.0),
            "top_right": (10.0, 0.0),
            "bottom_right": (10.0, 10.0),
            "bottom_left": (0.0, 10.0),
        }

        segments, missing = ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
            landmarks=landmarks,
            landmark_names=(
                "top_left",
                "top_right",
                "bottom_right",
                "bottom_left",
            ),
            contours=(contour,),
        )

        self.assertEqual(missing, ())
        self.assertEqual(len(segments), 4)
        self.assertEqual(segments[0].geometry_source, "silhouette")
        self.assertEqual(segments[0].points[1], (5.0, 0.0))
        self.assertEqual(segments[0].points[-1], (10.0, 0.0))

    def test_reverses_traversal_when_landmark_order_is_opposite(self) -> None:
        contour = (
            (0.0, 0.0),
            (5.0, 0.0),
            (10.0, 0.0),
            (10.0, 5.0),
            (10.0, 10.0),
            (5.0, 10.0),
            (0.0, 10.0),
            (0.0, 5.0),
        )
        landmarks = {
            "top_left": (0.0, 0.0),
            "top_right": (10.0, 0.0),
            "bottom_right": (10.0, 10.0),
            "bottom_left": (0.0, 10.0),
        }

        segments, missing = ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
            landmarks=landmarks,
            landmark_names=(
                "top_left",
                "bottom_left",
                "bottom_right",
                "top_right",
            ),
            contours=(contour,),
        )

        self.assertEqual(missing, ())
        self.assertEqual(len(segments), 4)
        self.assertEqual(segments[0].geometry_source, "silhouette")
        self.assertEqual(segments[0].points[1], (0.0, 5.0))
        self.assertEqual(segments[0].points[-1], (0.0, 10.0))

    def test_classifies_straight_and_curved_contour_sections(self) -> None:
        contour = (
            (0.0, 0.0),
            (2.0, -2.0),
            (4.0, -3.0),
            (6.0, -3.0),
            (8.0, -2.0),
            (10.0, 0.0),
            (10.0, 2.0),
            (10.0, 4.0),
            (10.0, 6.0),
            (10.0, 8.0),
            (10.0, 10.0),
            (8.0, 10.0),
            (6.0, 10.0),
            (4.0, 10.0),
            (2.0, 10.0),
            (0.0, 10.0),
            (0.0, 8.0),
            (0.0, 6.0),
            (0.0, 4.0),
            (0.0, 2.0),
        )
        landmarks = {
            "top_left": (0.0, 0.0),
            "top_right": (10.0, 0.0),
            "bottom_right": (10.0, 10.0),
            "bottom_left": (0.0, 10.0),
        }

        segments, missing = ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
            landmarks=landmarks,
            landmark_names=(
                "top_left",
                "top_right",
                "bottom_right",
                "bottom_left",
            ),
            contours=(contour,),
        )

        self.assertEqual(missing, ())
        self.assertEqual(segments[0].connection, "curve")
        self.assertEqual(segments[0].geometry_source, "silhouette")
        self.assertEqual(segments[1].connection, "line")
        self.assertEqual(segments[1].geometry_source, "silhouette")

    def test_displaced_landmarks_use_their_detected_coordinates(self) -> None:
        contour = self._rectangle_contour()
        landmarks = {
            "top_left": (0.0, 0.0),
            "underarm": (50.0, 40.0),
            "top_right": (100.0, 0.0),
            "bottom_right": (100.0, 100.0),
            "bottom_left": (0.0, 100.0),
        }

        segments, missing = ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
            landmarks=landmarks,
            landmark_names=(
                "top_left",
                "underarm",
                "top_right",
                "bottom_right",
                "bottom_left",
            ),
            contours=(contour,),
        )

        self.assertEqual(missing, ())
        self.assertEqual(segments[0].geometry_source, "landmark_bridge")
        self.assertEqual(segments[1].geometry_source, "landmark_bridge")
        self.assertEqual(segments[0].points, ((0.0, 0.0), (50.0, 40.0)))
        self.assertEqual(segments[0].points[-1], segments[1].points[0])
        self.assertEqual(segments[2].geometry_source, "silhouette")

    def test_long_out_of_order_contour_jumps_become_landmark_bridges(self) -> None:
        contour = self._rectangle_contour()
        landmarks = {
            "top_left": (0.0, 0.0),
            "top_right": (100.0, 0.0),
            "bottom_right": (100.0, 100.0),
            # This point is on the top edge but appears in the lower-edge order.
            "misordered": (50.0, 0.0),
            "bottom_left": (0.0, 100.0),
        }

        segments, missing = ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
            landmarks=landmarks,
            landmark_names=(
                "top_left",
                "top_right",
                "bottom_right",
                "misordered",
                "bottom_left",
            ),
            contours=(contour,),
        )

        self.assertEqual(missing, ())
        self.assertEqual(segments[0].geometry_source, "silhouette")
        self.assertEqual(segments[1].geometry_source, "silhouette")
        self.assertEqual(segments[2].geometry_source, "landmark_bridge")
        self.assertEqual(segments[3].geometry_source, "landmark_bridge")
        self.assertEqual(segments[4].geometry_source, "silhouette")

    def test_armpits_are_construction_junctions_not_outer_boundary_points(self) -> None:
        for panel in SHORT_SLEEVE_SHIRT.panels:
            self.assertIn("armpit_l", panel.construction_junction_landmarks)
            self.assertIn("armpit_r", panel.construction_junction_landmarks)
            self.assertNotIn("armpit_l", panel.outer_boundary_landmarks)
            self.assertNotIn("armpit_r", panel.outer_boundary_landmarks)

    def test_short_sleeve_profile_separates_outer_and_internal_landmarks(self) -> None:
        expected_outer = (
            "collar_l",
            "shoulder_l",
            "sleeve_l_outer_edge_mid",
            "cuff_l",
            "cuff_l_inner",
            "hem_l_corner",
            "hem_center",
            "hem_r_corner",
            "cuff_r_inner",
            "cuff_r",
            "sleeve_r_outer_edge_mid",
            "shoulder_r",
            "collar_r",
        )
        expected_internal = {
            "collar_inner_edge_anchor_1",
            "collar_center_inner",
            "collar_inner_edge_anchor_2",
            "sleeve_l_inner_edge",
            "side_seam_l_upper",
            "side_seam_l_mid",
            "side_seam_r_mid",
            "side_seam_r_upper",
            "sleeve_r_inner_edge",
        }

        for panel in SHORT_SLEEVE_SHIRT.panels:
            self.assertEqual(panel.outer_boundary_landmarks, expected_outer)
            self.assertEqual(set(panel.internal_landmarks), expected_internal)
            self.assertTrue(
                set(panel.outer_boundary_landmarks).isdisjoint(panel.internal_landmarks)
            )
            self.assertNotIn("collar_center_outer", panel.outer_boundary_landmarks)
            self.assertIn("cuff_l_inner", panel.outer_boundary_landmarks)
            self.assertIn("cuff_r_inner", panel.outer_boundary_landmarks)
            self.assertNotIn("cuff_l_inner", panel.internal_landmarks)
            self.assertNotIn("cuff_r_inner", panel.internal_landmarks)
            self.assertIn("armpit_l", panel.construction_junction_landmarks)
            self.assertIn("armpit_r", panel.construction_junction_landmarks)

        front = next(
            panel for panel in SHORT_SLEEVE_SHIRT.panels if panel.view == "front"
        )
        back = next(
            panel for panel in SHORT_SLEEVE_SHIRT.panels if panel.view == "back"
        )
        self.assertEqual(
            front.outer_boundary_correction_limits,
            (("hem_l_corner", 0.05), ("hem_r_corner", 0.05)),
        )
        self.assertEqual(back.outer_boundary_correction_limits, ())

    def test_only_whitelisted_landmarks_receive_bounded_corrections(self):
        contour = self._rectangle_contour()
        landmarks = {
            "hem_l_corner": (20.0, -6.0),
            "hem_r_corner": (80.0, -12.0),
            "unlisted_anchor": (50.0, -4.0),
        }
        projections = {
            name: ImageGuidedGarmentReconstructor._project_to_contours(
                point=point,
                contours=(contour,),
            )
            for name, point in landmarks.items()
        }
        corrections = ImageGuidedGarmentReconstructor._build_boundary_corrections(
            landmarks=landmarks,
            projections=projections,
            contours=(contour,),
            correction_limits=(
                ("hem_l_corner", 0.05),
                ("hem_r_corner", 0.05),
            ),
        )
        geometry = GarmentViewReconstruction(
            view="front",
            silhouette_contours=(contour,),
            silhouette_hole_contours=(),
            landmarks=landmarks,
            regions=(),
            construction_junctions={},
            landmark_contour_projections=projections,
            original_shape=(120, 120),
            processed_shape=(120, 120),
            coordinate_scale=(1.0, 1.0),
            landmark_corrections=corrections,
        )

        self.assertEqual(corrections["hem_l_corner"].status, "accepted")
        self.assertEqual(corrections["hem_r_corner"].status, "rejected")
        self.assertNotIn("unlisted_anchor", corrections)
        self.assertEqual(geometry.landmarks["hem_l_corner"], (20.0, -6.0))
        self.assertEqual(geometry.geometry_landmarks["hem_l_corner"], (20.0, 0.0))
        self.assertEqual(geometry.geometry_landmarks["hem_r_corner"], (80.0, -12.0))
        self.assertEqual(geometry.geometry_landmarks["unlisted_anchor"], (50.0, -4.0))

    def test_missing_landmarks_prevent_partial_boundary(self) -> None:
        segments, missing = ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
            landmarks={"top_left": (0.0, 0.0)},
            landmark_names=("top_left", "top_right", "bottom_right"),
            contours=(((0.0, 0.0), (10.0, 0.0), (10.0, 10.0)),),
        )

        self.assertEqual(segments, ())
        self.assertEqual(missing, ("top_right", "bottom_right"))


if __name__ == "__main__":
    unittest.main()
