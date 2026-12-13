"""Unit tests for image-guided outer-boundary reconstruction."""

import unittest

from .image_guided_reconstruction import ImageGuidedGarmentReconstructor


class OuterBoundaryReconstructionTests(unittest.TestCase):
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
        self.assertEqual(segments[0].points[1], (0.0, 5.0))
        self.assertEqual(segments[0].points[-1], (0.0, 10.0))

    def test_classifies_straight_and_curved_contour_sections(self) -> None:
        contour = (
            (0.0, 0.0),
            (5.0, -4.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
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
        self.assertEqual(segments[1].connection, "line")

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
