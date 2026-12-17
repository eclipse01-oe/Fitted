import numpy as np
import torch
import trimesh

from app.mannequin.physical_mesh import create_physical_mannequin_mesh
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
        """Create a metre-scaled mannequin without camera-space translation."""
        vertices = (
            pred_vertices[0]
            .detach()
            .cpu()
            .numpy()
        )

        return create_physical_mannequin_mesh(
            vertices=vertices,
            faces=self.renderer.faces,
            height_cm=height_cm,
        )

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
