"""Tests for exporting reconstructed pattern geometry to Blender JSON."""

import json
import tempfile
import unittest
from pathlib import Path

from app.garment.garment_config.garment_profiles import (
    SHORT_SLEEVE_SHIRT_CONSTRUCTION,
)
from app.garment.pattern.coordinate_calibration import (
    CoordinateCalibrationReport,
    ViewScaleEstimate,
)
from app.garment.pattern.pattern_geometry_export import (
    build_pattern_geometry_document,
    save_pattern_geometry_document,
)
from app.garment.pattern.panel_geometry_reconstruction import (
    PatternPanelGeometryReconstructor,
)
from app.garment.pattern.test_panel_geometry_reconstruction import (
    make_reconstruction,
)


def make_calibration(
    front_status: str = "calibrated",
    back_status: str = "calibrated",
) -> CoordinateCalibrationReport:
    return CoordinateCalibrationReport(
        views={
            "front": ViewScaleEstimate(
                view="front",
                status=front_status,
                pixels_per_mm=2.0,
                reference_count=2,
                relative_spread=0.01,
                reference_scales_px_per_mm=(2.0, 2.02),
                issues=(),
            ),
            "back": ViewScaleEstimate(
                view="back",
                status=back_status,
                pixels_per_mm=4.0,
                reference_count=2,
                relative_spread=0.01,
                reference_scales_px_per_mm=(4.0, 4.04),
                issues=(),
            ),
        },
        consistency_tolerance=0.05,
    )


class PatternGeometryExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometries = PatternPanelGeometryReconstructor().reconstruct(
            make_reconstruction(),
            SHORT_SLEEVE_SHIRT_CONSTRUCTION,
        )

    def test_uncalibrated_export_preserves_pixels_and_seam_topology(self) -> None:
        document = build_pattern_geometry_document(
            self.geometries,
            SHORT_SLEEVE_SHIRT_CONSTRUCTION,
            profile_name="short_sleeve_shirt",
        )
        self.assertEqual(document["units"], "px")
        self.assertEqual(document["physical_scale"]["status"], "not_calibrated")
        self.assertEqual(len(document["pieces"]), 4)
        self.assertEqual(len(document["seams"]), 10)

    def test_calibrated_export_uses_each_panel_source_view_scale(self) -> None:
        document = build_pattern_geometry_document(
            self.geometries,
            SHORT_SLEEVE_SHIRT_CONSTRUCTION,
            profile_name="short_sleeve_shirt",
            calibration=make_calibration(),
        )
        self.assertEqual(document["units"], "mm")
        self.assertEqual(document["physical_scale"]["status"], "calibrated")

        pieces = {piece["name"]: piece for piece in document["pieces"]}
        front_point_px = self.geometries[0].outline[0]
        back_point_px = self.geometries[1].outline[0]
        sleeve_point_px = self.geometries[2].outline[0]

        self.assertAlmostEqual(
            pieces["front_bodice"]["outline"][0][0],
            front_point_px[0] / 2.0,
        )
        self.assertAlmostEqual(
            pieces["back_bodice"]["outline"][0][0],
            back_point_px[0] / 4.0,
        )
        self.assertAlmostEqual(
            pieces["left_sleeve"]["outline"][0][0],
            sleeve_point_px[0] / 2.0,
        )

    def test_refuses_to_label_provisional_scale_as_physical_mm(self) -> None:
        with self.assertRaisesRegex(ValueError, "both views are calibrated"):
            build_pattern_geometry_document(
                self.geometries,
                SHORT_SLEEVE_SHIRT_CONSTRUCTION,
                profile_name="short_sleeve_shirt",
                calibration=make_calibration(back_status="provisional"),
            )

    def test_saves_json_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            destination = Path(temporary_dir) / "pattern_geometry.json"
            saved = save_pattern_geometry_document(
                self.geometries,
                SHORT_SLEEVE_SHIRT_CONSTRUCTION,
                destination,
                profile_name="short_sleeve_shirt",
            )
            document = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(saved, destination)
            self.assertEqual(document["profile_name"], "short_sleeve_shirt")
            self.assertEqual(len(document["pieces"]), 4)


if __name__ == "__main__":
    unittest.main()
