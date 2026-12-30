import unittest

from app.garment.pattern.mannequin_frame_normalization import (
    build_mannequin_frame_normalization,
)


class MannequinFrameNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "measurements": {
                "finished_garment": [
                    {"name": "flat_chest_width", "value": 59, "unit": "cm"},
                    {"name": "body_length", "value": 72, "unit": "cm"},
                    {"name": "shoulder_width", "value": 48, "unit": "cm"},
                    {"name": "sleeve_length", "value": 22, "unit": "cm"},
                ],
                # Body measurements must not override finished-garment values.
                "body": [{"name": "chest_circumference", "value": 100, "unit": "cm"}],
            }
        }

    def test_converts_physical_measurements_to_mannequin_scale(self):
        result = build_mannequin_frame_normalization(
            self.manifest,
            mannequin_height_mm=1600,
            mannequin_height_world=1.6,
        )
        self.assertAlmostEqual(result.world_units_per_mm, 0.001)
        self.assertAlmostEqual(result.parts[0].dimensions_mannequin["chest_width"], 0.295)
        self.assertAlmostEqual(result.parts[0].dimensions_mannequin["body_length"], 0.72)
        self.assertAlmostEqual(result.parts[0].dimensions_mannequin["shoulder_half_width"], 0.24)
        self.assertAlmostEqual(
            result.parts[2].dimensions_mannequin["shoulder_to_cuff_chord"], 0.22
        )

    def test_round_trip_point_conversion(self):
        result = build_mannequin_frame_normalization(
            self.manifest,
            mannequin_height_mm=1600,
            mannequin_height_world=1.6,
        )
        point = (480.0, 125.0, 720.0)
        converted = result.to_world(point)
        restored = result.to_mm(converted)
        for expected, actual in zip(point, restored):
            self.assertAlmostEqual(expected, actual)

    def test_missing_finished_measurement_is_not_guessed(self):
        incomplete = {"measurements": {"finished_garment": [
            {"name": "flat_chest_width", "value": 59, "unit": "cm"},
            {"name": "body_length", "value": 72, "unit": "cm"},
        ]}}
        with self.assertRaisesRegex(ValueError, "shoulder_width, sleeve_length"):
            build_mannequin_frame_normalization(
                incomplete,
                mannequin_height_mm=1600,
                mannequin_height_world=1.6,
            )


if __name__ == "__main__":
    unittest.main()
