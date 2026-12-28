"""Tests for the non-ML reconstruction path used by synthetic garment views."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.garment_panel.synthetic_panel import create_synthetic_panel
from app.garment.pattern.garment_input import (
    _render_synthetic_back_proxy,
    _synthetic_back_template_landmarks,
)


class SyntheticPanelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        unique_garment_id = Path(self.temporary.name).name
        self.front_path = Path(self.temporary.name) / "front.png"
        Image.new("RGB", (800, 1000), "white").save(self.front_path)
        self.front_bgra = np.zeros((1000, 800, 4), dtype=np.uint8)
        self.front_bgra[145:821, 100:701, :3] = (190, 190, 195)
        self.front_bgra[145:821, 100:701, 3] = 255
        self.segmentation_patch = patch(
            "app.garment.garment_utils.garment_img_preprocessing.process_garment_img",
            return_value=self.front_bgra,
        )
        self.segmentation_patch.start()
        self.image_path, self.rendered_landmarks = _render_synthetic_back_proxy(
            unique_garment_id,
            "plain_short_sleeve_crew_neck_v1",
            front_image_path=self.front_path,
        )
        self.profile = get_garment_profile("short_sleeve_shirt")
        self.landmarks = _synthetic_back_template_landmarks(
            "plain_short_sleeve_crew_neck_v1"
        )

    def tearDown(self) -> None:
        self.segmentation_patch.stop()
        self.image_path.unlink(missing_ok=True)
        self.temporary.cleanup()

    def test_uses_alpha_silhouette_and_template_landmarks_without_ml_inference(self):
        result = create_synthetic_panel(
            self.image_path,
            view="back",
            profile=self.profile,
            semantic_landmarks=self.landmarks,
        )

        boundary = result["boundary"]
        detection = result["landmark_detection"]
        self.assertEqual(result["source_type"], "synthetic_estimated")
        self.assertEqual(len(boundary.components), 1)
        self.assertGreater(boundary.components[0].area, 100_000)
        self.assertEqual(boundary.coordinate_scale, (1.0, 1.0))
        self.assertTrue(detection["is_synthetic_estimate"])
        self.assertEqual(detection["device"], "procedural_template")
        self.assertEqual(detection["landmark_count"], len(self.profile.panels[0].landmark_names))
        self.assertEqual(len(result["landmarks_in_boundary_space"]), detection["landmark_count"])
        self.assertAlmostEqual(
            self.profile_landmark(result, "shoulder_l")["x"],
            self.landmarks["shoulder_l"][0],
        )
        self.assertAlmostEqual(
            self.profile_landmark(result, "armpit_r")["y"],
            self.landmarks["armpit_r"][1],
        )
        self.assertTrue(
            all(
                item["is_synthetic_estimate"] and item["confidence"] == 0.1
                for item in detection["landmarks"]
            )
        )

    def test_rejects_incomplete_template_landmark_contract(self):
        landmarks = dict(self.landmarks)
        del landmarks["armpit_l"]
        with self.assertRaisesRegex(ValueError, "missing mapped semantic landmarks"):
            create_synthetic_panel(
                self.image_path,
                view="back",
                profile=self.profile,
                semantic_landmarks=landmarks,
            )

    @staticmethod
    def profile_landmark(result, name):
        profile = get_garment_profile("short_sleeve_shirt")
        mapping = next(
            item for item in profile.landmark_mappings
            if item.view == "back" and item.fitted_name == name
        )
        return next(
            item for item in result["landmarks_in_boundary_space"]
            if item["landmark_id"] == mapping.landmark_id
        )


if __name__ == "__main__":
    unittest.main()
