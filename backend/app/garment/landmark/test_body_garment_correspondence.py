import unittest

import numpy as np

from app.garment.landmark.body_garment_correspondence import (
    LandmarkPair,
    deform_vertices_by_landmarks,
)


class BodyGarmentCorrespondenceTests(unittest.TestCase):
    def test_exact_garment_landmarks_reach_ease_adjusted_targets(self):
        vertices = np.array([[0., 0., 0.], [2., 0., 0.], [1., 0., 0.]])
        source = {"neckline": [0., 0., 0.], "shoulder_l": [2., 0., 0.]}
        # The one-unit offset is intentional garment ease, not body contact.
        target = {"neckline": [0., 1., 0.], "shoulder_l": [2., 1., 0.]}

        result = deform_vertices_by_landmarks(vertices, source, target)

        np.testing.assert_allclose(result[0], target["neckline"])
        np.testing.assert_allclose(result[1], target["shoulder_l"])
        np.testing.assert_allclose(result[2], [1., 1., 0.])

    def test_target_order_does_not_change_correspondence(self):
        vertices = np.array([[0., 0., 0.], [2., 0., 0.]])
        source = {"neckline": [0., 0., 0.], "shoulder_l": [2., 0., 0.]}
        target_a = {"neckline": [0., 1., 0.], "shoulder_l": [2., 2., 0.]}
        target_b = {"shoulder_l": [2., 2., 0.], "neckline": [0., 1., 0.]}

        np.testing.assert_allclose(
            deform_vertices_by_landmarks(vertices, source, target_a),
            deform_vertices_by_landmarks(vertices, source, target_b),
        )

    def test_mismatched_semantic_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Landmark keys differ"):
            deform_vertices_by_landmarks(
                [[0., 0., 0.]],
                {"neckline": [0., 0., 0.]},
                {"collar": [0., 0., 0.]},
            )

    def test_landmark_pair_requires_semantic_names(self):
        with self.assertRaises(ValueError):
            LandmarkPair("", "neck_base", "upper_torso")


if __name__ == "__main__":
    unittest.main()
