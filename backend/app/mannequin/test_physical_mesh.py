"""Tests for exporting HMR2 vertices as a physical mannequin mesh."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from app.mannequin.hmr2.hmr2_mesh_service import Render


class PhysicalMannequinMeshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.render = Render.__new__(Render)
        self.render.renderer = SimpleNamespace(
            faces=np.array([[0, 1, 2]], dtype=np.int64),
        )
        self.vertices = torch.tensor(
            [[
                [-1.0, -1.0, -0.5],
                [1.0, 1.0, 0.5],
                [0.0, 0.0, 0.0],
            ]],
            dtype=torch.float32,
        )

    def test_creates_uniformly_scaled_metre_mesh_without_camera_offset(self) -> None:
        mesh = self.render.create_physical_mesh(
            pred_vertices=self.vertices,
            height_cm=160.0,
        )

        bounds = mesh.bounds
        extents = mesh.extents

        self.assertEqual(mesh.vertices.shape, (3, 3))
        self.assertEqual(mesh.faces.shape, (1, 3))
        self.assertAlmostEqual(float(extents[1]), 1.6, places=6)
        self.assertAlmostEqual(float(extents[0]), 1.6, places=6)
        self.assertAlmostEqual(float(extents[2]), 0.8, places=6)

        # The original model origin is retained; no camera translation is added.
        np.testing.assert_allclose(
            mesh.vertices[2],
            np.zeros(3),
            atol=1e-7,
        )
        self.assertGreater(float(bounds[0][2]), -1.0)
        self.assertLess(float(bounds[1][2]), 1.0)

        # The source HMR2 tensor is not mutated by the export.
        np.testing.assert_allclose(
            self.vertices[0].cpu().numpy(),
            np.array([
                [-1.0, -1.0, -0.5],
                [1.0, 1.0, 0.5],
                [0.0, 0.0, 0.0],
            ]),
        )

    def test_rejects_non_positive_height(self) -> None:
        with self.assertRaisesRegex(ValueError, "height_cm"):
            self.render.create_physical_mesh(
                pred_vertices=self.vertices,
                height_cm=0.0,
            )

    def test_rejects_non_finite_vertices(self) -> None:
        invalid_vertices = self.vertices.clone()
        invalid_vertices[0, 0, 0] = float("nan")

        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.render.create_physical_mesh(
                pred_vertices=invalid_vertices,
                height_cm=160.0,
            )


if __name__ == "__main__":
    unittest.main()
