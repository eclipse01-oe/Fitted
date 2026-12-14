"""Tests for front/back physical coordinate calibration."""

import unittest

from app.garment.garment_panel.garment_instance import GarmentImages
from app.garment.pattern.coordinate_calibration import (
    FrontBackCoordinateCalibrator,
    ViewScaleReference,
)
from app.garment.pattern.reconstruction_types import (
    ContourProjection,
    GarmentReconstruction,
    GarmentViewReconstruction,
    LandmarkCorrection,
)


def make_view(view, landmarks, projections=None, corrections=None):
    return GarmentViewReconstruction(
        view=view,
        silhouette_contours=(
            ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0)),
        ),
        silhouette_hole_contours=(),
        landmarks=landmarks,
        regions=(),
        construction_junctions={},
        landmark_contour_projections=projections or {},
        original_shape=(120, 120),
        processed_shape=(120, 120),
        coordinate_scale=(1.0, 1.0),
        landmark_corrections=corrections or {},
    )


def make_reconstruction(front, back):
    return GarmentReconstruction(
        garment_id="scale-test",
        profile_name="short_sleeve_shirt",
        source_images=GarmentImages(front=b"", back=b""),
        views={
            "front": make_view("front", front),
            "back": make_view("back", back),
        },
    )


class FrontBackCoordinateCalibratorTests(unittest.TestCase):
    def setUp(self):
        self.calibrator = FrontBackCoordinateCalibrator()

    def test_without_physical_references_both_views_remain_uncalibrated(self):
        reconstruction = make_reconstruction(
            {"a": (0.0, 0.0), "b": (100.0, 0.0)},
            {"a": (0.0, 0.0), "b": (80.0, 0.0)},
        )

        report = self.calibrator.calibrate(reconstruction, ())

        self.assertFalse(report.is_calibrated)
        self.assertEqual(report.views["front"].status, "uncalibrated")
        self.assertEqual(report.views["back"].status, "uncalibrated")
        with self.assertRaises(ValueError):
            report.length_to_mm("front", 100.0)

    def test_uses_accepted_geometry_corrections_for_scale_reference(self):
        corrected_front = make_view(
            "front",
            {"start": (10.0, 0.0), "end": (100.0, 0.0)},
            projections={
                "start": ContourProjection(0, 0, (0.0, 0.0), 10.0),
            },
            corrections={
                "start": LandmarkCorrection(
                    original_point=(10.0, 0.0),
                    candidate_point=(0.0, 0.0),
                    distance_px=10.0,
                    maximum_distance_px=12.0,
                    status="accepted",
                ),
            },
        )
        reconstruction = make_reconstruction(
            corrected_front.landmarks,
            {"start": (0.0, 0.0), "end": (80.0, 0.0)},
        )
        reconstruction = GarmentReconstruction(
            garment_id=reconstruction.garment_id,
            profile_name=reconstruction.profile_name,
            source_images=reconstruction.source_images,
            views={
                "front": corrected_front,
                "back": reconstruction.views["back"],
            },
        )

        report = self.calibrator.calibrate(
            reconstruction,
            (
                ViewScaleReference(
                    "front", "start", "end", 500.0, "mm", "corrected front span"
                ),
            ),
        )

        self.assertEqual(report.views["front"].status, "provisional")
        self.assertAlmostEqual(report.views["front"].pixels_per_mm, 0.2)

    def test_one_reference_per_view_is_only_provisional(self):
        reconstruction = make_reconstruction(
            {"a": (0.0, 0.0), "b": (100.0, 0.0)},
            {"a": (0.0, 0.0), "b": (80.0, 0.0)},
        )
        references = (
            ViewScaleReference("front", "a", "b", 50.0, "cm", "front width"),
            ViewScaleReference("back", "a", "b", 40.0, "cm", "back width"),
        )

        report = self.calibrator.calibrate(reconstruction, references)

        self.assertEqual(report.views["front"].status, "provisional")
        self.assertEqual(report.views["back"].status, "provisional")
        self.assertAlmostEqual(report.views["front"].pixels_per_mm, 0.2)
        self.assertAlmostEqual(report.views["back"].pixels_per_mm, 0.2)

    def test_consistent_multiple_references_calibrate_each_view_independently(self):
        reconstruction = make_reconstruction(
            {
                "a": (0.0, 0.0), "b": (100.0, 0.0),
                "c": (0.0, 0.0), "d": (0.0, 200.0),
            },
            {
                "a": (0.0, 0.0), "b": (80.0, 0.0),
                "c": (0.0, 0.0), "d": (0.0, 160.0),
            },
        )
        references = (
            ViewScaleReference("front", "a", "b", 50.0, "cm", "front width"),
            ViewScaleReference("front", "c", "d", 100.0, "cm", "front length"),
            ViewScaleReference("back", "a", "b", 40.0, "cm", "back width"),
            ViewScaleReference("back", "c", "d", 80.0, "cm", "back length"),
        )

        report = self.calibrator.calibrate(reconstruction, references)

        self.assertTrue(report.is_calibrated)
        self.assertEqual(report.views["front"].status, "calibrated")
        self.assertEqual(report.views["back"].status, "calibrated")
        self.assertAlmostEqual(report.length_to_mm("front", 100.0), 500.0)
        self.assertAlmostEqual(report.length_to_mm("back", 80.0), 400.0)

    def test_inconsistent_references_require_review(self):
        reconstruction = make_reconstruction(
            {
                "a": (0.0, 0.0), "b": (100.0, 0.0),
                "c": (0.0, 0.0), "d": (0.0, 200.0),
            },
            {"a": (0.0, 0.0), "b": (80.0, 0.0)},
        )
        references = (
            ViewScaleReference("front", "a", "b", 50.0, "cm", "width"),
            ViewScaleReference("front", "c", "d", 80.0, "cm", "length"),
        )

        report = self.calibrator.calibrate(reconstruction, references)

        self.assertEqual(report.views["front"].status, "provisional")
        self.assertGreater(report.views["front"].relative_spread, 0.05)
        self.assertEqual(report.views["back"].status, "uncalibrated")

    def test_missing_reference_landmarks_are_reported(self):
        reconstruction = make_reconstruction(
            {"a": (0.0, 0.0), "b": (100.0, 0.0)},
            {"a": (0.0, 0.0), "b": (80.0, 0.0)},
        )
        references = (
            ViewScaleReference("front", "a", "missing", 20.0, "cm", "bad ref"),
        )

        report = self.calibrator.calibrate(reconstruction, references)

        self.assertEqual(report.views["front"].status, "uncalibrated")
        self.assertTrue(any("missing landmark" in issue for issue in report.views["front"].issues))


if __name__ == "__main__":
    unittest.main()
