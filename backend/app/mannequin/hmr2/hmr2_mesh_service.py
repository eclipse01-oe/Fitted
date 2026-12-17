import numpy as np
import torch
import trimesh

from app.utils.scale import height_scale
from models.hmr2.hmr2.utils.renderer import Renderer


class Render:

    def __init__(self, config, faces):
        self.renderer = Renderer(config, faces)

    @staticmethod
    def _prepare(
        pred_vertices: torch.Tensor,
        pred_cam_t: torch.Tensor,
    ):
        vertices = (
            pred_vertices[0]
            .detach()
            .cpu()
            .numpy()
        )

        camera_translation = (
            pred_cam_t[0]
            .detach()
            .cpu()
            .numpy()
        )

        return vertices, camera_translation

    @torch.no_grad()
    def create_mesh(
        self,
        pred_vertices: torch.Tensor,
        pred_cam_t: torch.Tensor,
    ) -> trimesh.Trimesh:

        vertices, camera_translation = self._prepare(
            pred_vertices,
            pred_cam_t,
        )

        return self.renderer.vertices_to_trimesh(
            vertices=vertices,
            camera_translation=camera_translation,
        )

    @torch.no_grad()
    def create_physical_mesh(
        self,
        pred_vertices: torch.Tensor,
        height_cm: float,
    ) -> trimesh.Trimesh:
        """Create a metre-scaled mannequin in FITTED's body coordinate space.

        HMR2 vertices are model-space geometry. Camera translation belongs to
        image rendering and must not be applied to the physical collision mesh.
        FITTED uses Y as its vertical axis and rotates the HMR2 mesh 180 degrees
        around X so the head is at minimum Y and the feet at maximum Y.
        """
        vertices = (
            pred_vertices[0]
            .detach()
            .cpu()
            .numpy()
        )

        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
            raise ValueError("pred_vertices must contain a non-empty (N, 3) mesh.")

        if not np.isfinite(vertices).all():
            raise ValueError("pred_vertices contains non-finite coordinates.")

        if not np.isfinite(height_cm) or height_cm <= 0:
            raise ValueError("height_cm must be a positive finite value.")

        # height_scale returns centimetres per HMR2 model unit.
        # Blender uses metres, so convert the scale factor by 100.
        metres_per_model_unit = height_scale(vertices, height_cm) / 100.0

        mesh = trimesh.Trimesh(
            vertices=vertices.copy(),
            faces=self.renderer.faces.copy(),
            process=False,
        )

        rotation = trimesh.transformations.rotation_matrix(
            np.radians(180.0),
            [1.0, 0.0, 0.0],
        )
        mesh.apply_transform(rotation)
        mesh.apply_scale(metres_per_model_unit)

        expected_height_m = height_cm / 100.0
        actual_height_m = float(np.ptp(mesh.vertices[:, 1]))

        if not np.isclose(
            actual_height_m,
            expected_height_m,
            rtol=1e-6,
            atol=1e-8,
        ):
            raise RuntimeError(
                "Physical mannequin height validation failed: "
                f"expected {expected_height_m:.6f} m, "
                f"got {actual_height_m:.6f} m."
            )

        return mesh

    @torch.no_grad()
    def render_mesh(
        self,
        pred_vertices: torch.Tensor,
        pred_cam_t: torch.Tensor,
        batch_image: torch.Tensor,
    ) -> np.ndarray:

        vertices, camera_translation = self._prepare(
            pred_vertices,
            pred_cam_t,
        )

        return self.renderer(
            vertices=vertices,
            camera_translation=camera_translation,
            image=batch_image[0],
        )

    @torch.no_grad()
    def render_mannequin(
        self,
        pred_vertices: torch.Tensor,
        pred_cam_t: torch.Tensor,
        **kwargs,
    ) -> np.ndarray:

        vertices, camera_translation = self._prepare(
            pred_vertices,
            pred_cam_t,
        )

        return self.renderer.render_rgba(
            vertices=vertices,
            cam_t=camera_translation,
            **kwargs,
        )

    @staticmethod
    def save_mesh(
        mesh: trimesh.Trimesh,
        output_path: str,
    ) -> None:

        mesh.export(output_path)
