"""Tests for landmark quality diagnostics."""

import unittest

from app.garment.pattern.landmark_quality import LandmarkQualityAssessor
from app.garment.pattern.reconstruction_types import (
    ContourProjection,
    GarmentViewReconstruction,
)


def make_geometry(
    view="front",
    landmarks=None,
    confidences=None,
    projections=None,
):
    return GarmentViewReconstruction(
        view=view,
        silhouette_contours=(
            ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)),
        ),
        silhouette_hole_contours=(),
        landmarks=landmarks or {},
        regions=(),
        construction_junctions={},
        landmark_contour_projections=projections or {},
        original_shape=(120, 120),
        processed_shape=(120, 120),
        coordinate_scale=(1.0, 1.0),
        landmark_confidences=confidences or {},
    )


class LandmarkQualityAssessorTests(unittest.TestCase):
    def setUp(self):
        self.assessor = LandmarkQualityAssessor()

    def test_flags_outer_boundary_landmark_far_from_silhouette(self):
        geometry = make_geometry(
            landmarks={"hem_l_corner": (50.0, -12.0)},
            confidences={"hem_l_corner": 0.95},
            projections={
                "hem_l_corner": ContourProjection(
                    contour_index=0,
                    segment_index=0,
                    point=(50.0, 0.0),
                    distance_px=12.0,
                )
            },
        )

        report = self.assessor.assess(
            geometry,
            outer_boundary_landmarks=("hem_l_corner",),
        )

        assessment = report.assessments[0]
        self.assertEqual(assessment.status, "review")
        self.assertIn("boundary_offset", assessment.issues)
        self.assertIn("outside_silhouette", assessment.issues)
        self.assertEqual(assessment.nearest_boundary_point, (50.0, 0.0))
        self.assertEqual(assessment.point, (50.0, -12.0))

    def test_does_not_flag_internal_construction_junction_for_boundary_distance(self):
        geometry = make_geometry(
            landmarks={"armpit_l": (12.0, 50.0)},
            confidences={"armpit_l": 0.95},
        )

        report = self.assessor.assess(
            geometry,
            outer_boundary_landmarks=(),
            construction_junction_landmarks=("armpit_l",),
        )

        assessment = report.assessments[0]
        self.assertEqual(assessment.status, "ok")
        self.assertTrue(assessment.is_construction_junction)
        self.assertFalse(assessment.is_outer_boundary)
        self.assertIsNone(assessment.boundary_distance_px)

    def test_internal_landmark_is_not_compared_to_outer_silhouette(self):
        geometry = make_geometry(
            landmarks={"side_seam_l_upper": (50.0, 50.0)},
            confidences={"side_seam_l_upper": 0.95},
        )

        report = self.assessor.assess(
            geometry,
            outer_boundary_landmarks=(),
            internal_landmarks=("side_seam_l_upper",),
        )

        assessment = report.assessments[0]
        self.assertEqual(assessment.status, "ok")
        self.assertTrue(assessment.is_internal_landmark)
        self.assertFalse(assessment.is_outer_boundary)
        self.assertIsNone(assessment.boundary_distance_px)
        self.assertIsNone(assessment.nearest_boundary_point)

    def test_internal_landmark_cannot_also_be_outer_boundary(self):
        geometry = make_geometry(
            landmarks={"side_seam_l_upper": (50.0, 50.0)},
        )

        with self.assertRaises(ValueError):
            self.assessor.assess(
                geometry,
                outer_boundary_landmarks=("side_seam_l_upper",),
                internal_landmarks=("side_seam_l_upper",),
            )

    def test_flags_low_detector_confidence(self):
        geometry = make_geometry(
            landmarks={"shoulder_l": (25.0, 0.0)},
            confidences={"shoulder_l": 0.2},
            projections={
                "shoulder_l": ContourProjection(
                    contour_index=0,
                    segment_index=0,
                    point=(25.0, 0.0),
                    distance_px=0.0,
                )
            },
        )

        report = self.assessor.assess(
            geometry,
            outer_boundary_landmarks=("shoulder_l",),
        )

        self.assertIn("low_confidence", report.assessments[0].issues)

    def test_nearby_boundary_landmark_is_accepted_without_moving_it(self):
        point = (50.0, 3.0)
        geometry = make_geometry(
            landmarks={"hem_center": point},
            confidences={"hem_center": 0.9},
            projections={
                "hem_center": ContourProjection(
                    contour_index=0,
                    segment_index=0,
                    point=(50.0, 0.0),
                    distance_px=3.0,
                )
            },
        )

        report = self.assessor.assess(
            geometry,
            outer_boundary_landmarks=("hem_center",),
        )

        assessment = report.assessments[0]
        self.assertEqual(assessment.status, "ok")
        self.assertEqual(assessment.point, point)
        self.assertEqual(assessment.nearest_boundary_point, (50.0, 0.0))

    def test_rejects_missing_projection_for_external_boundary_landmark(self):
        geometry = make_geometry(
            landmarks={"hem_center": (50.0, 0.0)},
        )

        report = self.assessor.assess(
            geometry,
            outer_boundary_landmarks=("hem_center",),
        )

        self.assertIn(
            "missing_boundary_projection",
            report.assessments[0].issues,
        )

    def test_rejects_unknown_landmark_names(self):
        geometry = make_geometry(landmarks={"shoulder_l": (10.0, 10.0)})
        with self.assertRaises(ValueError):
            self.assessor.assess(
                geometry,
                outer_boundary_landmarks=("hem_center",),
            )


if __name__ == "__main__":
    unittest.main()
