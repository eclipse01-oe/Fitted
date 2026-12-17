"""Tests for two-axis affine coordinate calibration."""

import unittest
from types import SimpleNamespace

from app.garment.pattern.coordinate_calibration import (
    FrontBackCoordinateCalibrator,
    ViewScaleReference,
)
from app.garment.pattern.reconstruction_types import (
    GarmentReconstruction,
    GarmentViewReconstruction,
)


def make_view(view, landmarks):
    return GarmentViewReconstruction(
        view=view,
        silhouette_contours=(((0.0, 0.0), (100.0, 0.0), (100.0, 100.0)),),
        silhouette_hole_contours=(),
        landmarks=landmarks,
        regions=(),
        construction_junctions={},
        landmark_contour_projections={},
        original_shape=(120, 120),
        processed_shape=(120, 120),
        coordinate_scale=(1.0, 1.0),
    )


def make_reconstruction(front, back):
    return GarmentReconstruction(
        garment_id="affine-test",
        profile_name="short_sleeve_shirt",
        source_images=SimpleNamespace(front=b"", back=b""),
        views={"front": make_view("front", front), "back": make_view("back", back)},
    )


class AffineCoordinateCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.calibrator = FrontBackCoordinateCalibrator()

    def test_no_references_are_uncalibrated(self):
        report = self.calibrator.calibrate(
            make_reconstruction({"a": (0, 0)}, {"a": (0, 0)}), ()
        )
        self.assertFalse(report.has_transform)
        self.assertEqual(report.views["front"].status, "uncalibrated")

    def test_one_reference_cannot_define_two_axes(self):
        reconstruction = make_reconstruction(
            {"a": (0, 0), "b": (100, 0)},
            {"a": (0, 0), "b": (80, 0)},
        )
        refs = (
            ViewScaleReference("front", "a", "b", 50, "cm", "front width"),
            ViewScaleReference("back", "a", "b", 40, "cm", "back width"),
        )
        report = self.calibrator.calibrate(reconstruction, refs)
        self.assertFalse(report.has_transform)
        self.assertEqual(report.views["front"].status, "provisional")
        self.assertAlmostEqual(report.views["front"].pixels_per_mm, 0.2)

    def test_affine_fit_handles_different_horizontal_and_vertical_scales(self):
        reconstruction = make_reconstruction(
            {"fl": (0, 0), "fr": (84, 0), "ft": (0, 0), "fb": (0, 74)},
            {"bl": (10, 10), "br": (96, 13), "bt": (10, 10), "bb": (13, 87)},
        )
        refs = (
            ViewScaleReference("front", "fl", "fr", 50, "cm", "width", "horizontal"),
            ViewScaleReference("front", "ft", "fb", 74, "cm", "length", "vertical"),
            ViewScaleReference("back", "bl", "br", 50, "cm", "width", "horizontal"),
            ViewScaleReference("back", "bt", "bb", 74, "cm", "length", "vertical"),
        )
        report = self.calibrator.calibrate(reconstruction, refs)
        self.assertTrue(report.has_transform)
        self.assertFalse(report.is_calibrated)
        self.assertEqual(report.views["front"].status, "affine_estimated")
        self.assertAlmostEqual(report.vector_to_mm("front", (84, 0))[0], 500, places=6)
        self.assertAlmostEqual(report.vector_to_mm("front", (84, 0))[1], 0, places=6)
        self.assertAlmostEqual(report.vector_to_mm("front", (0, 74))[0], 0, places=6)
        self.assertAlmostEqual(report.vector_to_mm("front", (0, 74))[1], 740, places=6)
        self.assertNotAlmostEqual(
            report.views["front"].horizontal_pixels_per_mm,
            report.views["front"].vertical_pixels_per_mm,
            places=2,
        )

    def test_repeated_references_per_axis_validate_the_transform(self):
        reconstruction = make_reconstruction(
            {
                "l": (0, 0), "r": (100, 0), "ul": (10, 20), "ur": (90, 20),
                "t": (0, 0), "b": (0, 200), "t2": (30, 10), "b2": (30, 210),
            },
            {
                "l": (0, 0), "r": (80, 0), "ul": (10, 20), "ur": (74, 20),
                "t": (0, 0), "b": (0, 160), "t2": (30, 10), "b2": (30, 170),
            },
        )
        refs = (
            ViewScaleReference("front", "l", "r", 50, "cm", "h1", "horizontal"),
            ViewScaleReference("front", "ul", "ur", 40, "cm", "h2", "horizontal"),
            ViewScaleReference("front", "t", "b", 100, "cm", "v1", "vertical"),
            ViewScaleReference("front", "t2", "b2", 100, "cm", "v2", "vertical"),
            ViewScaleReference("back", "l", "r", 40, "cm", "h1", "horizontal"),
            ViewScaleReference("back", "ul", "ur", 32, "cm", "h2", "horizontal"),
            ViewScaleReference("back", "t", "b", 80, "cm", "v1", "vertical"),
            ViewScaleReference("back", "t2", "b2", 80, "cm", "v2", "vertical"),
        )
        report = self.calibrator.calibrate(reconstruction, refs)
        self.assertTrue(report.has_transform)
        self.assertTrue(report.is_calibrated)

    def test_repeated_same_axis_disagreement_blocks_transform(self):
        reconstruction = make_reconstruction(
            {
                "l": (0, 0), "r": (100, 0), "ul": (10, 20), "ur": (90, 20),
                "t": (0, 0), "b": (0, 200),
            },
            {"l": (0, 0), "r": (80, 0), "t": (0, 0), "b": (0, 160)},
        )
        refs = (
            ViewScaleReference("front", "l", "r", 50, "cm", "h1", "horizontal"),
            ViewScaleReference("front", "ul", "ur", 20, "cm", "h2", "horizontal"),
            ViewScaleReference("front", "t", "b", 100, "cm", "v", "vertical"),
            ViewScaleReference("back", "l", "r", 40, "cm", "h", "horizontal"),
            ViewScaleReference("back", "t", "b", 80, "cm", "v", "vertical"),
        )
        report = self.calibrator.calibrate(reconstruction, refs)
        self.assertFalse(report.views["front"].has_transform)
        self.assertTrue(any("Repeated references" in issue for issue in report.views["front"].issues))
        self.assertTrue(report.views["back"].has_transform)

    def test_collinear_references_do_not_define_affine_transform(self):
        reconstruction = make_reconstruction(
            {"a": (0, 0), "b": (100, 0), "c": (0, 20), "d": (80, 20)},
            {"a": (0, 0), "b": (80, 0), "c": (0, 20), "d": (64, 20)},
        )
        refs = (
            ViewScaleReference("front", "a", "b", 50, "cm", "h1"),
            ViewScaleReference("front", "c", "d", 40, "cm", "h2"),
            ViewScaleReference("back", "a", "b", 40, "cm", "h1"),
            ViewScaleReference("back", "c", "d", 32, "cm", "h2"),
        )
        report = self.calibrator.calibrate(reconstruction, refs)
        self.assertFalse(report.has_transform)
        self.assertTrue(any("missing vertical" in issue for issue in report.views["front"].issues))


if __name__ == "__main__":
    unittest.main()
