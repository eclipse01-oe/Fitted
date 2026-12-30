"""Tests for the versioned garment input contract and normalization."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from app.garment.pattern.garment_input import (
    GarmentInputValidationError,
    normalize_garment_manifest,
)


_CAPTURE = {
    "garment_laid_flat": True,
    "not_stretched": True,
    "no_major_folds": True,
    "whole_garment_visible": True,
    "camera_perpendicular": True,
    "no_overlap_or_occlusion": True,
}


def _manifest(front: str, back: str) -> dict:
    return {
        "schema_version": 1,
        "garment_id": "fixture-shirt",
        "profile_name": "short_sleeve_shirt",
        "garment_spec": {
            "category": "t_shirt",
            "style": "crew_neck_short_sleeve",
            "fabric": {"construction": "knit"},
        },
        "images": {
            "front": {"garment_face": "front", "path": front, "source_type": "flat_lay", "capture": dict(_CAPTURE)},
            "back": {"garment_face": "back", "path": back, "source_type": "flat_lay", "capture": dict(_CAPTURE)},
        },
        "measurements": {
            "body": [
                {"name": "chest_circumference", "value": 100, "unit": "cm", "source": "tape_measure"}
            ],
            "finished_garment": [
                {"name": "flat_chest_width", "value": 60.96, "unit": "cm", "source": "size_chart"},
                {"name": "body_length", "value": 78.74, "unit": "cm", "source": "manufacturer_spec"},
                {"name": "shoulder_width", "value": 48, "unit": "cm", "source": "tape_measure"},
                {"name": "sleeve_length", "value": 21, "unit": "cm", "source": "tape_measure"},
            ],
            "pattern": [
                {"name": "front_chest_width", "value": 27.5, "unit": "cm", "source": "pattern_measurement"}
            ],
        },
        "scale_references": [
            {
                "view": view,
                "start_landmark": "shoulder_l",
                "end_landmark": "shoulder_r",
                "measurement_name": "shoulder_width",
                "physical_axis": "horizontal",
            }
            for view in ("front", "back")
        ] + [
            {
                "view": view,
                "start_landmark": "armpit_l",
                "end_landmark": "armpit_r",
                "measurement_name": "flat_chest_width",
                "physical_axis": "horizontal",
            }
            for view in ("front", "back")
        ] + [
            {
                "view": view,
                "start_landmark": "high_point_shoulder_center",
                "end_landmark": "hem_center",
                "measurement_name": "body_length",
                "physical_axis": "vertical",
            }
            for view in ("front", "back")
        ],
    }


class GarmentInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.front = self.directory / "front.png"
        self.back = self.directory / "back.png"
        Image.new("RGB", (1000, 1400), "white").save(self.front)
        Image.new("RGB", (1000, 1400), "white").save(self.back)
        self.manifest = self.directory / "input.json"
        self.document = _manifest("front.png", "back.png")
        self._segmentation_patch = patch(
            "app.garment.garment_utils.garment_img_preprocessing.process_garment_img",
            side_effect=self._segmented_front_fixture,
        )
        self._segmentation_patch.start()

    @staticmethod
    def _segmented_front_fixture(*args, **kwargs):
        """Deterministic alpha cutout for manifest tests; no ML model required."""
        bgra = np.zeros((1000, 800, 4), dtype=np.uint8)
        yy, xx = np.indices(bgra.shape[:2])
        bgra[:, :, 0] = (xx % 256).astype(np.uint8)
        bgra[:, :, 1] = (yy % 256).astype(np.uint8)
        bgra[:, :, 2] = ((xx + yy) % 256).astype(np.uint8)
        bgra[145:821, 100:701, 3] = 255
        return bgra

    def tearDown(self) -> None:
        self._segmentation_patch.stop()
        self.temporary.cleanup()

    def _write(self) -> None:
        self.manifest.write_text(json.dumps(self.document), encoding="utf-8")

    def test_normalizes_units_and_keeps_measurement_categories_separate(self):
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        self.assertEqual(
            normalized.measurements["finished_garment"]["flat_chest_width"]["value_mm"],
            609.6,
        )
        self.assertEqual(
            normalized.measurements["body"]["chest_circumference"]["value_mm"],
            1000.0,
        )
        self.assertEqual(
            normalized.measurements["pattern"]["front_chest_width"]["value_mm"],
            275.0,
        )
        self.assertEqual(
            normalized.measurements["finished_garment"]["flat_chest_width"]["measurement_kind"],
            "flat_width",
        )
        self.assertEqual(
            normalized.measurements["body"]["chest_circumference"]["measurement_kind"],
            "circumference",
        )
        self.assertEqual(
            normalized.measurements["pattern"]["front_chest_width"]["measurement_basis"],
            "pattern",
        )
        self.assertEqual(len(normalized.scale_references), 6)
        validation = normalized.to_document()["validation"]
        self.assertFalse(validation["can_reconstruct"])
        self.assertEqual(validation["status"], "feature_traces_required")
        self.assertEqual(len(validation["missing_feature_seams"]), 4)

    def test_measurement_completeness_separates_2d_reconstruction_from_fitting(self):
        self._write()
        document = normalize_garment_manifest(self.manifest).to_document()
        completeness = document["validation"]["measurement_completeness"]

        reconstruction = completeness["two_dimensional_reconstruction"]
        fitting = completeness["mannequin_fitting"]
        self.assertTrue(reconstruction["measurements_ready"])
        self.assertEqual(reconstruction["missing_required"], [])
        self.assertFalse(fitting["measurements_ready"])
        self.assertIn("body.shoulder_width", fitting["missing_required"])
        self.assertIn("body.upper_arm_circumference", fitting["missing_required"])
        self.assertIn("finished_garment.upper_sleeve_flat_width", fitting["missing_required"])
        self.assertIn("finished_garment.front_neck_depth", fitting["missing_required"])
        self.assertNotIn("body.chest_circumference", fitting["missing_required"])
        self.assertEqual(len(completeness["conditional"]), 2)

    def test_complete_core_tshirt_measurements_enable_mannequin_fitting_readiness(self):
        self.document["measurements"]["body"].extend([
            {"name": "shoulder_width", "value": 44, "unit": "cm", "source": "tape_measure"},
            {"name": "upper_arm_circumference", "value": 31, "unit": "cm", "source": "tape_measure"},
            {"name": "armhole_depth", "value": 22, "unit": "cm", "source": "tape_measure"},
        ])
        self.document["measurements"]["finished_garment"].extend([
            {"name": "upper_sleeve_flat_width", "value": 19, "unit": "cm", "source": "tape_measure"},
            {"name": "sleeve_opening_flat_width", "value": 16, "unit": "cm", "source": "tape_measure"},
            {"name": "neck_opening_width", "value": 18, "unit": "cm", "source": "tape_measure"},
            {"name": "front_neck_depth", "value": 8, "unit": "cm", "source": "tape_measure"},
            {"name": "back_neck_depth", "value": 2, "unit": "cm", "source": "tape_measure"},
        ])
        self._write()
        completeness = normalize_garment_manifest(self.manifest).to_document()[
            "validation"
        ]["measurement_completeness"]
        self.assertTrue(completeness["mannequin_fitting"]["measurements_ready"])
        self.assertEqual(completeness["mannequin_fitting"]["missing_required"], [])

    def test_complete_internal_seam_traces_make_the_input_reconstruction_ready(self):
        self.document["images"]["front"]["feature_paths"] = [
            {
                "name": "front_left_armhole",
                "source": "manual_trace",
                "points": [[250, 300], [265, 325]],
            },
            {
                "name": "front_right_armhole",
                "source": "manual_trace",
                "points": [[750, 300], [735, 325]],
            },
        ]
        self.document["images"]["back"]["feature_paths"] = [
            {
                "name": "back_left_armhole",
                "source": "manual_trace",
                "points": [[248, 298], [262, 324]],
            },
            {
                "name": "back_right_armhole",
                "source": "manual_trace",
                "points": [[752, 298], [738, 324]],
            },
        ]
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        validation = normalized.to_document()["validation"]

        self.assertTrue(validation["can_reconstruct"])
        self.assertEqual(validation["status"], "ready")
        self.assertEqual(validation["missing_feature_seams"], [])

    def test_auto_added_feature_paths_clear_stale_missing_trace_warning(self):
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        self.assertTrue(any(
            warning.startswith("Complete 2D panel reconstruction requires")
            for warning in normalized.to_document()["validation"]["warnings"]
        ))

        normalized.images["front"]["feature_paths"] = [
            {"name": "front_left_armhole", "source": "image_trace", "points": [[250, 300], [265, 325]]},
            {"name": "front_right_armhole", "source": "image_trace", "points": [[750, 300], [735, 325]]},
        ]
        normalized.images["back"]["feature_paths"] = [
            {"name": "back_left_armhole", "source": "synthetic_estimate", "points": [[248, 298], [262, 324]]},
            {"name": "back_right_armhole", "source": "synthetic_estimate", "points": [[752, 298], [738, 324]]},
        ]
        validation = normalized.to_document()["validation"]

        self.assertTrue(validation["can_reconstruct"])
        self.assertEqual(validation["missing_feature_seams"], [])
        self.assertFalse(any(
            warning.startswith("Complete 2D panel reconstruction requires")
            for warning in validation["warnings"]
        ))

    def test_resolves_image_paths_relative_to_the_manifest_directory(self):
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        self.assertEqual(normalized.images["front"]["path"], self.front.resolve())
        self.assertEqual(normalized.images["back"]["path"], self.back.resolve())

    def test_accepts_original_image_feature_traces_and_preserves_their_provenance(self):
        self.document["images"]["front"]["feature_paths"] = [
            {
                "name": "front_left_armhole",
                "source": "manual_trace",
                "points": [[250, 300], [265, 325], [282, 350]],
                "confidence": 0.9,
            }
        ]
        self.document["images"]["back"]["feature_paths"] = [
            {
                "name": "back_left_armhole",
                "source": "image_trace",
                "points": [[248, 298], [262, 324], [281, 352]],
            }
        ]
        self._write()
        normalized = normalize_garment_manifest(self.manifest)

        self.assertEqual(
            normalized.images["front"]["feature_paths"][0]["points"],
            [[250.0, 300.0], [265.0, 325.0], [282.0, 350.0]],
        )
        self.assertEqual(
            normalized.images["front"]["feature_paths"][0]["source"],
            "manual_trace",
        )
        self.assertEqual(
            normalized.to_document()["image_capture"]["front"]["feature_paths"][0]["name"],
            "front_left_armhole",
        )

    def test_rejects_feature_paths_assigned_to_the_wrong_view(self):
        self.document["images"]["front"]["feature_paths"] = [
            {
                "name": "back_left_armhole",
                "source": "manual_trace",
                "points": [[250, 300], [265, 325]],
            }
        ]
        self._write()
        with self.assertRaisesRegex(
            GarmentInputValidationError,
            "not a recognized feature path for the front view",
        ):
            normalize_garment_manifest(self.manifest)

    def test_rejects_feature_points_outside_the_original_image(self):
        self.document["images"]["front"]["feature_paths"] = [
            {
                "name": "front_left_armhole",
                "source": "manual_trace",
                "points": [[250, 300], [1200, 325]],
            }
        ]
        self._write()
        with self.assertRaisesRegex(
            GarmentInputValidationError,
            "lies outside the original front image",
        ):
            normalize_garment_manifest(self.manifest)

    def test_rejects_a_missing_back_image_before_reconstruction(self):
        self.back.unlink()
        self._write()
        with self.assertRaisesRegex(GarmentInputValidationError, "Back image does not exist"):
            normalize_garment_manifest(self.manifest)

    def test_body_measurement_cannot_replace_finished_garment_measurement(self):
        self.document["measurements"]["finished_garment"] = [
            item for item in self.document["measurements"]["finished_garment"]
            if item["name"] != "body_length"
        ]
        self._write()
        with self.assertRaisesRegex(GarmentInputValidationError, "finished_garment.*body_length"):
            normalize_garment_manifest(self.manifest)


    def test_rejects_face_identity_that_does_not_match_the_image_slot(self):
        self.document["images"]["back"]["garment_face"] = "front"
        self._write()
        with self.assertRaisesRegex(
            GarmentInputValidationError,
            "images.back.garment_face must be 'back'",
        ):
            normalize_garment_manifest(self.manifest)


    def test_canonicalizes_measurement_names_from_existing_tshirt_profile(self):
        self.document["measurements"]["finished_garment"] = [
            {"name": "chest_flat_width", "value": 55, "unit": "cm", "source": "tape_measure"},
            {"name": "front_body_length", "value": 72, "unit": "cm", "source": "tape_measure"},
            {"name": "body_length", "value": 72, "unit": "cm", "source": "tape_measure"},
        ]
        self.document["scale_references"] = [
            {
                "view": view,
                "start_landmark": "armpit_l",
                "end_landmark": "armpit_r",
                "measurement_name": "chest_flat_width",
                "physical_axis": "horizontal",
            }
            for view in ("front", "back")
        ] + [
            {
                "view": view,
                "start_landmark": "collar_center_outer",
                "end_landmark": "hem_center",
                "measurement_name": "body_length",
                "physical_axis": "vertical",
            }
            for view in ("front", "back")
        ]
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        self.assertIn(
            "flat_chest_width",
            normalized.measurements["finished_garment"],
        )
        self.assertIn(
            "front_body_length",
            normalized.measurements["finished_garment"],
        )
        self.assertEqual(
            normalized.measurements["finished_garment"]["flat_chest_width"]["value_mm"],
            550.0,
        )


    def test_preserves_tshirt_style_and_known_fabric_construction(self):
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        self.assertEqual(normalized.garment_spec["category"], "t_shirt")
        self.assertEqual(
            normalized.garment_spec["style"],
            "crew_neck_short_sleeve",
        )
        self.assertEqual(
            normalized.garment_spec["fabric"]["construction"],
            "knit",
        )
        self.assertNotIn("fiber_content", normalized.garment_spec["fabric"])
        self.assertNotIn("weight_gsm", normalized.garment_spec["fabric"])

    def test_rejects_invalid_fabric_stretch_percentage(self):
        self.document["garment_spec"]["fabric"]["stretch_percentage"] = 125
        self._write()
        with self.assertRaisesRegex(
            GarmentInputValidationError,
            "stretch_percentage must be between 0 and 100",
        ):
            normalize_garment_manifest(self.manifest)

    def test_rejects_unknown_image_source_type(self):
        self.document["images"]["front"]["source_type"] = "product_catalog"
        self._write()
        with self.assertRaisesRegex(GarmentInputValidationError, "source_type must be one of"):
            normalize_garment_manifest(self.manifest)

    def test_accepts_catalog_front_and_synthetic_back_with_explicit_provenance(self):
        self.document["images"]["front"] = {
            "garment_face": "front",
            "path": "front.png",
            "source_type": "catalog_product_image",
            "capture": {},
            "provenance": {"method": "existing_project_asset"},
        }
        self.document["images"]["back"] = {
            "garment_face": "back",
            "path": "generated:horizontal_flip_of_normalized_front_cutout",
            "source_type": "synthetic_estimated",
            "capture": {},
            "provenance": {
                "method": "horizontal_flip_of_normalized_front_cutout",
                "is_photographic_observation": False,
                "confidence": "low",
            },
        }
        # Shoulder width remains a finished-garment constraint, but only the
        # direct underarm width and body length define the two-axis image scale.
        self.document["scale_references"] = [
            item for item in self.document["scale_references"]
            if item["measurement_name"] != "shoulder_width"
        ]
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        document = normalized.to_document()
        self.assertEqual(
            document["image_capture"]["back"]["source_type"],
            "synthetic_estimated",
        )
        self.assertFalse(
            document["image_capture"]["back"]["provenance"]["is_photographic_observation"]
        )
        self.assertTrue(normalized.images["back"]["path"].is_file())
        self.assertEqual(normalized.images["back"]["format"], "PNG")
        self.assertEqual(normalized.images["back"]["mode"], "RGBA")
        self.assertIn("armpit_l", normalized.images["back"]["semantic_landmarks"])
        self.assertIn(
            "semantic_landmarks",
            document["image_capture"]["back"],
        )
        self.assertEqual(len(normalized.scale_references), 4)
        self.assertIn(
            "shoulder_width",
            normalized.measurements["finished_garment"],
        )
        self.assertTrue(any("affine estimates" in warning for warning in normalized.warnings))
        self.assertTrue(any("catalog-style product image" in warning for warning in normalized.warnings))
        self.assertTrue(any("synthetic horizontal flip of the front cutout" in warning for warning in normalized.warnings))

    def test_synthetic_back_mirrors_segmented_front_pixels_and_alpha_mask(self):
        self.document["images"]["back"] = {
            "garment_face": "back",
            "path": "generated:horizontal_flip_of_normalized_front_cutout",
            "source_type": "synthetic_estimated",
            "capture": {},
            "provenance": {
                "method": "mirrored segmented front garment",
                "is_photographic_observation": False,
            },
        }
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        actual = cv2.imread(str(normalized.images["back"]["path"]), cv2.IMREAD_UNCHANGED)
        expected = cv2.flip(self._segmented_front_fixture(), 1)
        expected[expected[:, :, 3] == 0, :3] = 255
        np.testing.assert_array_equal(actual, expected)

    def test_rejects_synthetic_back_without_explicit_non_photographic_provenance(self):
        self.document["images"]["back"]["source_type"] = "synthetic_estimated"
        self.document["images"]["back"]["capture"] = {}
        self.document["images"]["back"]["provenance"] = {
            "method": "ai_generated_estimate",
            "is_photographic_observation": True,
        }
        self._write()
        with self.assertRaisesRegex(
            GarmentInputValidationError,
            "is_photographic_observation must be false",
        ):
            normalize_garment_manifest(self.manifest)

    def test_rejects_synthetic_back_that_would_fall_through_to_photo_models(self):
        self.document["images"]["back"]["source_type"] = "synthetic_estimated"
        self.document["images"]["back"]["capture"] = {}
        self.document["images"]["back"]["provenance"] = {
            "method": "horizontal_flip_of_normalized_front_cutout",
            "is_photographic_observation": False,
        }
        self._write()
        with self.assertRaisesRegex(
            GarmentInputValidationError,
            "only through a named generated: template path",
        ):
            normalize_garment_manifest(self.manifest)

    def test_rejects_missing_capture_attestation(self):
        self.document["images"]["back"]["capture"]["camera_perpendicular"] = False
        self._write()
        with self.assertRaisesRegex(GarmentInputValidationError, "camera_perpendicular must be true"):
            normalize_garment_manifest(self.manifest)

    def test_accepts_manufacturer_dimensions_and_marks_scale_as_estimated(self):
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        self.assertTrue(any("reference estimate" in item for item in normalized.warnings))

    def test_rejects_an_image_below_minimum_resolution(self):
        Image.new("RGB", (500, 900), "white").save(self.front)
        self._write()
        with self.assertRaisesRegex(GarmentInputValidationError, "minimum is 640x640"):
            normalize_garment_manifest(self.manifest)

    def test_requires_two_axes_for_both_views(self):
        self.document["scale_references"] = [
            item for item in self.document["scale_references"]
            if not (
                item["view"] == "back"
                and item["measurement_name"] == "body_length"
            )
        ]
        self._write()
        with self.assertRaisesRegex(GarmentInputValidationError, "vertical physical reference for the back"):
            normalize_garment_manifest(self.manifest)

    def test_rejects_invalid_unit(self):
        self.document["measurements"]["finished_garment"][0]["unit"] = "yards"
        self._write()
        with self.assertRaisesRegex(GarmentInputValidationError, "unit must be one of"):
            normalize_garment_manifest(self.manifest)


    def test_synthetic_back_generates_bootstrap_only_low_confidence_seam_paths(self):
        self.document["images"]["front"]["feature_paths"] = [
            {
                "name": "front_left_armhole",
                "source": "manual_trace",
                "points": [[250, 300], [270, 330], [290, 360]],
            },
            {
                "name": "front_right_armhole",
                "source": "manual_trace",
                "points": [[750, 300], [730, 330], [710, 360]],
            },
        ]
        self.document["images"]["back"] = {
            "garment_face": "back",
            "path": "generated:horizontal_flip_of_normalized_front_cutout",
            "source_type": "synthetic_estimated",
            "provenance": {
                "method": "horizontal-flip bootstrap proxy with low-confidence semantic anchors",
                "is_photographic_observation": False,
            },
            "capture": {},
        }
        self._write()
        normalized = normalize_garment_manifest(self.manifest)
        paths = normalized.images["back"]["feature_paths"]
        by_name = {item["name"]: item for item in paths}

        self.assertEqual(set(by_name), {
            "back_left_armhole",
            "back_right_armhole",
            "left_sleeve_back_cap",
            "right_sleeve_back_cap",
        })
        for item in paths:
            self.assertEqual(item["source"], "synthetic_estimate")
            self.assertEqual(item["confidence"], 0.25)
            self.assertEqual(len(item["points"]), 17)
            self.assertNotEqual(item["source"], "image_trace")

        self.assertEqual(
            by_name["left_sleeve_back_cap"]["points"],
            list(reversed(by_name["back_left_armhole"]["points"])),
        )
        self.assertEqual(
            by_name["right_sleeve_back_cap"]["points"],
            list(reversed(by_name["back_right_armhole"]["points"])),
        )
        validation = normalized.to_document()["validation"]
        self.assertTrue(validation["can_reconstruct"])
        self.assertEqual(validation["status"], "review_required")
        self.assertEqual(len(validation["estimated_feature_seams"]), 4)
        self.assertEqual(validation["missing_feature_seams"], [])


    def test_synthetic_back_geometry_uses_explicit_back_view_measurements(self):
        self.document["images"]["front"] = {
            "garment_face": "front",
            "path": "front.png",
            "source_type": "flat_lay",
            "capture": dict(_CAPTURE),
        }
        self.document["images"]["back"] = {
            "garment_face": "back",
            "path": "generated:horizontal_flip_of_normalized_front_cutout",
            "source_type": "synthetic_estimated",
            "capture": {},
            "provenance": {
                "method": "horizontal_flip_of_normalized_front_cutout",
                "is_photographic_observation": False,
            },
        }
        self.document["measurements"]["back_view"] = [
            {"name": "chest_width", "value": 58, "unit": "cm", "source": "tape_measure"},
            {"name": "body_length", "value": 76, "unit": "cm", "source": "tape_measure"},
            {"name": "shoulder_width", "value": 43, "unit": "cm", "source": "tape_measure"},
            {"name": "neck_depth", "value": 3, "unit": "cm", "source": "tape_measure"},
            {"name": "armhole_depth", "value": 24, "unit": "cm", "source": "tape_measure"},
        ]
        self._write()

        normalized = normalize_garment_manifest(self.manifest)
        landmarks = normalized.images["back"]["semantic_landmarks"]
        shared = normalized.measurements["finished_garment"]
        back = normalized.measurements["back_view"]
        mm_per_x_px = shared["flat_chest_width"]["value_mm"] / 340.0
        mm_per_y_px = shared["body_length"]["value_mm"] / 675.0

        shoulder_width = abs(landmarks["shoulder_r"][0] - landmarks["shoulder_l"][0]) * mm_per_x_px
        chest_width = abs(landmarks["armpit_r"][0] - landmarks["armpit_l"][0]) * mm_per_x_px
        body_length = abs(landmarks["hem_center"][1] - landmarks["collar_center_outer"][1]) * mm_per_y_px
        neck_depth = abs(landmarks["collar_center_inner"][1] - landmarks["collar_center_outer"][1]) * mm_per_y_px
        armhole_depth = abs(landmarks["armpit_l"][1] - landmarks["shoulder_l"][1]) * mm_per_y_px

        self.assertAlmostEqual(shoulder_width, back["shoulder_width"]["value_mm"], places=5)
        self.assertAlmostEqual(chest_width, back["chest_width"]["value_mm"], places=5)
        self.assertAlmostEqual(body_length, back["body_length"]["value_mm"], places=5)
        self.assertAlmostEqual(neck_depth, back["neck_depth"]["value_mm"], places=5)
        self.assertAlmostEqual(armhole_depth, back["armhole_depth"]["value_mm"], places=5)
        self.assertTrue(normalized.images["back"]["path"].is_file())
        self.assertEqual(normalized.images["back"]["source_type"], "synthetic_estimated")
        back_constraints = normalized.to_document()["validation"]["back_view_geometry_constraints"]
        self.assertEqual(back_constraints["shoulder_width"]["source_status"], "back_view_measurement")
        self.assertTrue(normalized.measurements["back_view"]["shoulder_width"]["apply_to_geometry"])
        self.assertEqual(back_constraints["chest_width"]["source_status"], "back_view_measurement")



    def test_back_specific_scale_measurements_override_shared_values_only_for_back(self):
        self.document["measurements"]["back_view"] = [
            {"name": "chest_width", "value": 52, "unit": "cm", "source": "tape_measure"},
            {"name": "body_length", "value": 70, "unit": "cm", "source": "tape_measure"},
        ]
        self.document["images"]["back"] = {
            "garment_face": "back",
            "path": "generated:horizontal_flip_of_normalized_front_cutout",
            "source_type": "synthetic_estimated",
            "capture": {},
            "provenance": {
                "method": "horizontal_flip_of_normalized_front_cutout",
                "is_photographic_observation": False,
            },
        }
        self._write()
        normalized = normalize_garment_manifest(self.manifest)

        references = {
            (item["view"], item["physical_axis"]): item
            for item in normalized.scale_references
        }
        self.assertEqual(references[("front", "horizontal")]["physical_length_mm"], 609.6)
        self.assertEqual(references[("front", "vertical")]["physical_length_mm"], 787.4)
        self.assertEqual(references[("back", "horizontal")]["physical_length_mm"], 520.0)
        self.assertEqual(references[("back", "vertical")]["physical_length_mm"], 700.0)
        self.assertEqual(references[("back", "horizontal")]["measurement_group"], "back_view")
        self.assertEqual(references[("back", "horizontal")]["selected_measurement_name"], "chest_width")
        self.assertEqual(references[("front", "horizontal")]["measurement_group"], "finished_garment")


    def test_synthetic_back_uses_shared_finished_garment_measurements_as_fallbacks(self):
        self.document["images"]["back"] = {
            "garment_face": "back",
            "path": "generated:horizontal_flip_of_normalized_front_cutout",
            "source_type": "synthetic_estimated",
            "capture": {},
            "provenance": {
                "method": "horizontal_flip_of_normalized_front_cutout",
                "is_photographic_observation": False,
            },
        }
        for item in self.document["measurements"]["finished_garment"]:
            if item["name"] == "shoulder_width":
                item["apply_to_geometry"] = True
        self.document["measurements"]["finished_garment"].extend([
            {"name": "back_neck_depth", "value": 2, "unit": "cm", "source": "tape_measure", "apply_to_geometry": True},
            {"name": "armhole_depth", "value": 22, "unit": "cm", "source": "tape_measure", "apply_to_geometry": True},
        ])
        self._write()

        normalized = normalize_garment_manifest(self.manifest)
        landmarks = normalized.images["back"]["semantic_landmarks"]
        shared = normalized.measurements["finished_garment"]
        mm_per_x_px = shared["flat_chest_width"]["value_mm"] / 340.0
        mm_per_y_px = shared["body_length"]["value_mm"] / 675.0

        shoulder_width = abs(landmarks["shoulder_r"][0] - landmarks["shoulder_l"][0]) * mm_per_x_px
        neck_depth = abs(landmarks["collar_center_inner"][1] - landmarks["collar_center_outer"][1]) * mm_per_y_px
        armhole_depth = abs(landmarks["armpit_l"][1] - landmarks["shoulder_l"][1]) * mm_per_y_px

        self.assertAlmostEqual(shoulder_width, shared["shoulder_width"]["value_mm"], places=5)
        self.assertAlmostEqual(neck_depth, shared["back_neck_depth"]["value_mm"], places=5)
        self.assertAlmostEqual(armhole_depth, shared["armhole_depth"]["value_mm"], places=5)
        back_constraints = normalized.to_document()["validation"]["back_view_geometry_constraints"]
        self.assertEqual(back_constraints["shoulder_width"]["source_status"], "shared_finished_garment_measurement")
        self.assertEqual(back_constraints["chest_width"]["source_status"], "shared_finished_garment_measurement")
        self.assertEqual(back_constraints["body_length"]["source_status"], "shared_finished_garment_measurement")
        self.assertEqual(back_constraints["neck_depth"]["source_status"], "shared_finished_garment_measurement")
        self.assertEqual(back_constraints["armhole_depth"]["source_status"], "shared_finished_garment_measurement")


if __name__ == "__main__":
    unittest.main()
