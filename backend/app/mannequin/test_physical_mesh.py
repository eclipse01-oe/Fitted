"""Tests for converting HMR2 vertices into a physical mannequin mesh."""

import unittest

import numpy as np

from app.mannequin.physical_mesh import create_physical_mannequin_mesh


class PhysicalMannequinMeshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vertices = np.array([
            [-1.0, -1.0, -0.5],
            [1.0, 1.0, 0.5],
            [0.0, 0.0, 0.0],
        ])
        self.faces = np.array([[0, 1, 2]], dtype=np.int64)

    def test_creates_uniformly_scaled_metre_mesh_without_camera_offset(self) -> None:
        mesh = create_physical_mannequin_mesh(
            vertices=self.vertices,
            faces=self.faces,
            height_cm=160.0,
        )

        self.assertEqual(mesh.vertices.shape, (3, 3))
        self.assertEqual(mesh.faces.shape, (1, 3))
        self.assertAlmostEqual(float(mesh.extents[1]), 1.6, places=6)
        self.assertAlmostEqual(float(mesh.extents[0]), 1.6, places=6)
        self.assertAlmostEqual(float(mesh.extents[2]), 0.8, places=6)

        # The source origin is retained and no camera translation is applied.
        np.testing.assert_allclose(mesh.vertices[2], np.zeros(3), atol=1e-7)
        np.testing.assert_allclose(
            mesh.bounds,
            np.array([
                [-0.8, -0.8, -0.4],
                [0.8, 0.8, 0.4],
            ]),
            atol=1e-6,
        )

        # The source HMR2 data is not mutated by the export.
        np.testing.assert_allclose(
            self.vertices,
            np.array([
                [-1.0, -1.0, -0.5],
                [1.0, 1.0, 0.5],
                [0.0, 0.0, 0.0],
            ]),
        )

    def test_rejects_non_positive_height(self) -> None:
        with self.assertRaisesRegex(ValueError, "height_cm"):
            create_physical_mannequin_mesh(
                vertices=self.vertices,
                faces=self.faces,
                height_cm=0.0,
            )

    def test_rejects_non_finite_vertices(self) -> None:
        invalid_vertices = self.vertices.copy()
        invalid_vertices[0, 0] = float("nan")

        with self.assertRaisesRegex(ValueError, "non-finite"):
            create_physical_mannequin_mesh(
                vertices=invalid_vertices,
                faces=self.faces,
                height_cm=160.0,
            )

    def test_rejects_invalid_face_indices(self) -> None:
        invalid_faces = np.array([[0, 1, 3]], dtype=np.int64)

        with self.assertRaisesRegex(ValueError, "outside the vertex array"):
            create_physical_mannequin_mesh(
                vertices=self.vertices,
                faces=invalid_faces,
                height_cm=160.0,
            )


if __name__ == "__main__":
    unittest.main()
