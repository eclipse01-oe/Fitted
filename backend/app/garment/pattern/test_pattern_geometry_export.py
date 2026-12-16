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
    build_garment_pattern_document,
    build_pattern_geometry_document,
    save_garment_pattern_document,
    save_pattern_geometry_document,
)
from app.garment.pattern.mens_xl_tshirt_pattern import (
    load_mens_xl_regular_fit_tshirt_pattern,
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
        self.measured_pattern = load_mens_xl_regular_fit_tshirt_pattern()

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


    def test_measured_pattern_export_uses_cut_outline_and_stitch_guides(self) -> None:
        document = build_garment_pattern_document(self.measured_pattern)

        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(document["units"], "mm")
        self.assertEqual(
            document["physical_scale"]["status"],
            "pattern_unit_conversion",
        )
        self.assertEqual(document["physical_scale"]["source_unit"], "cm")
        self.assertEqual(len(document["pieces"]), 3)
        self.assertEqual(len(document["seams"]), 7)
        self.assertEqual(len(document["openings"]), 5)

        pieces = {piece["name"]: piece for piece in document["pieces"]}
        for name, source_piece in (
            ("front_bodice", self.measured_pattern.pieces[0]),
            ("back_bodice", self.measured_pattern.pieces[1]),
            ("sleeve", self.measured_pattern.pieces[2]),
        ):
            exported = pieces[name]
            self.assertEqual(exported["cut_quantity"], source_piece.cut_quantity)
            self.assertEqual(len(exported["outline"]), len(source_piece.cut_boundary) - 1)
            self.assertEqual(
                exported["outline"][0],
                [
                    source_piece.cut_boundary[0][0] * 10.0,
                    source_piece.cut_boundary[0][1] * 10.0,
                ],
            )
            self.assertEqual(
                exported["edges"][-1]["name"],
                "cut_line",
            )
            self.assertEqual(
                exported["edges"][-1]["points"][0],
                exported["edges"][-1]["points"][-1],
            )
            self.assertEqual(
                set(exported["seam_allowances_mm"]),
                set(source_piece.seam_allowances),
            )

        front = pieces["front_bodice"]
        sleeve = pieces["sleeve"]
        front_edges = {edge["name"]: edge for edge in front["edges"]}
        sleeve_edges = {edge["name"]: edge for edge in sleeve["edges"]}
        self.assertEqual(front_edges["left_armhole"]["role"], "armhole")
        self.assertEqual(sleeve_edges["front_sleeve_cap"]["role"], "sleeve_cap")
        self.assertEqual(sleeve_edges["back_sleeve_cap"]["role"], "sleeve_cap")
        self.assertEqual(sleeve_edges["sleeve_hem"]["role"], "cuff")
        self.assertAlmostEqual(front["seam_allowances_mm"]["hem"], 25.0)
        self.assertAlmostEqual(sleeve["seam_allowances_mm"]["sleeve_hem"], 20.0)

    def test_saves_measured_pattern_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            destination = Path(temporary_dir) / "mens_xl_pattern_geometry.json"
            saved = save_garment_pattern_document(
                self.measured_pattern,
                destination,
            )
            document = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(saved, destination)
            self.assertEqual(document["profile_name"], "mens_xl_regular_fit_tshirt")
            self.assertEqual(document["units"], "mm")
            self.assertEqual(len(document["pieces"]), 3)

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
