"""Build a unified image-space garment representation from a prepared instance."""

from __future__ import annotations

import numpy as np

from ..garment_config.garment_types import GarmentView
from ..garment_panel.garment_instance import GarmentInstance, GarmentPanelInstance
from .reconstruction_types import (
    ContourProjection,
    GarmentReconstruction,
    GarmentRegionName,
    GarmentRegionTrack,
    GarmentViewReconstruction,
    Point2D,
)


# These are semantic anchor groups, not image crops or closed panel outlines.
_REGION_ANCHORS: dict[str, dict[GarmentRegionName, tuple[str, ...]]] = {
    "short_sleeve_shirt": {
        "body": (
            "collar_l", "collar_r", "shoulder_l", "shoulder_r",
            "armpit_l", "armpit_r", "side_seam_l_upper", "side_seam_l_mid",
            "side_seam_r_upper", "side_seam_r_mid", "hem_l_corner",
            "hem_center", "hem_r_corner",
        ),
        "left_sleeve": (
            "shoulder_l", "sleeve_l_outer_edge_mid", "cuff_l",
            "cuff_l_inner", "sleeve_l_inner_edge", "armpit_l",
        ),
        "right_sleeve": (
            "shoulder_r", "sleeve_r_outer_edge_mid", "cuff_r",
            "cuff_r_inner", "sleeve_r_inner_edge", "armpit_r",
        ),
    }
}


class ImageGuidedGarmentReconstructor:
    """Combine both prepared views without separating their source images.

    Landmark-to-contour projections provide geometric correspondence and a
    measurable distance. They are diagnostics, not assumed seam curves:
    interior landmarks can legitimately project a long way from the silhouette.
    """

    def reconstruct(self, garment: GarmentInstance) -> GarmentReconstruction:
        if garment.source_images is None:
            raise ValueError(
                "The garment instance does not retain its source images. "
                "Create it through CreateGarment before reconstruction."
            )

        region_definitions = _REGION_ANCHORS.get(garment.profile.name)
        if region_definitions is None:
            raise ValueError(
                f"No region anchor definitions exist for profile "
                f"'{garment.profile.name}'."
            )

        views: dict[GarmentView, GarmentViewReconstruction] = {}
        for view in ("front", "back"):
            views[view] = self._reconstruct_view(
                garment.panels[view],
                region_definitions,
            )

        return GarmentReconstruction(
            garment_id=garment.id,
            profile_name=garment.profile.name,
            source_images=garment.source_images,
            views=views,
        )

    @staticmethod
    def _reconstruct_view(
        panel: GarmentPanelInstance,
        region_definitions: dict[GarmentRegionName, tuple[str, ...]],
    ) -> GarmentViewReconstruction:
        if not panel.boundary.components:
            raise ValueError(f"No silhouette components found for {panel.view} view.")

        contours: list[tuple[Point2D, ...]] = []
        hole_contours: list[tuple[Point2D, ...]] = []
        for component in panel.boundary.components:
            outer_points = np.asarray(component.outer_contour).reshape(-1, 2)
            contours.append(
                tuple((float(x), float(y)) for x, y in outer_points)
            )
            for hole in component.hole_contours:
                hole_points = np.asarray(hole).reshape(-1, 2)
                hole_contours.append(
                    tuple((float(x), float(y)) for x, y in hole_points)
                )

        landmarks = {
            name: (float(item["x"]), float(item["y"]))
            for name, item in panel.mapped_landmarks.items()
        }
        regions = tuple(
            ImageGuidedGarmentReconstructor._track_region(
                name=name,
                anchor_names=anchor_names,
                landmarks=landmarks,
            )
            for name, anchor_names in region_definitions.items()
        )
        projections = {
            name: ImageGuidedGarmentReconstructor._project_to_contours(
                point=point,
                contours=contours,
            )
            for name, point in landmarks.items()
        }

        boundary = panel.boundary
        return GarmentViewReconstruction(
            view=panel.view,
            silhouette_contours=tuple(contours),
            silhouette_hole_contours=tuple(hole_contours),
            landmarks=landmarks,
            regions=regions,
            landmark_contour_projections=projections,
            original_shape=boundary.original_shape,
            processed_shape=boundary.processed_shape,
            coordinate_scale=boundary.coordinate_scale,
        )

    @staticmethod
    def _track_region(
        *,
        name: GarmentRegionName,
        anchor_names: tuple[str, ...],
        landmarks: dict[str, Point2D],
    ) -> GarmentRegionTrack:
        anchors = {
            anchor_name: landmarks[anchor_name]
            for anchor_name in anchor_names
            if anchor_name in landmarks
        }
        missing = tuple(
            anchor_name for anchor_name in anchor_names
            if anchor_name not in landmarks
        )
        return GarmentRegionTrack(
            name=name,
            anchor_names=anchor_names,
            anchors=anchors,
            missing_anchors=missing,
        )

    @staticmethod
    def _project_to_contours(
        *,
        point: Point2D,
        contours: tuple[tuple[Point2D, ...], ...],
    ) -> ContourProjection:
        """Project a landmark onto the nearest segment of all closed contours."""
        source = np.asarray(point, dtype=np.float64)
        best: tuple[float, int, int, np.ndarray] | None = None

        for contour_index, contour in enumerate(contours):
            vertices = np.asarray(contour, dtype=np.float64)
            starts = vertices
            ends = np.roll(vertices, -1, axis=0)
            vectors = ends - starts
            lengths_squared = np.einsum("ij,ij->i", vectors, vectors)

            parameters = np.zeros_like(lengths_squared)
            nonzero = lengths_squared > 0
            parameters[nonzero] = (
                np.einsum("ij,ij->i", source - starts[nonzero], vectors[nonzero])
                / lengths_squared[nonzero]
            )
            parameters = np.clip(parameters, 0.0, 1.0)
            candidates = starts + parameters[:, None] * vectors
            offsets = candidates - source
            distances_squared = np.einsum("ij,ij->i", offsets, offsets)

            segment_index = int(np.argmin(distances_squared))
            distance = float(np.sqrt(distances_squared[segment_index]))
            candidate = (
                distance,
                contour_index,
                segment_index,
                candidates[segment_index],
            )
            if best is None or candidate[0] < best[0]:
                best = candidate

        if best is None:
            raise ValueError("Cannot project a landmark without silhouette contours.")

        distance, contour_index, segment_index, projected = best
        return ContourProjection(
            contour_index=contour_index,
            segment_index=segment_index,
            point=(float(projected[0]), float(projected[1])),
            distance_px=distance,
        )


__all__ = ["ImageGuidedGarmentReconstructor"]
