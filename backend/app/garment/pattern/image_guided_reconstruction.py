"""Build a unified image-space garment representation from a prepared instance."""

from __future__ import annotations

import numpy as np

from ..garment_config.garment_types import GarmentView
from ..garment_panel.garment_instance import GarmentInstance, GarmentPanelInstance
from .reconstruction_types import (
    GarmentReconstruction,
    GarmentRegionName,
    GarmentRegionTrack,
    GarmentViewReconstruction,
    Point2D,
)


# These are semantic anchor groups, not image crops or closed panel outlines.
# The profile supplies the coordinates; this table says which anchors help
# track each construction region for the initial short-sleeve-shirt workflow.
_REGION_ANCHORS: dict[str, dict[GarmentRegionName, tuple[str, ...]]] = {
    "short_sleeve_shirt": {
        "body": (
            "collar_l",
            "collar_r",
            "shoulder_l",
            "shoulder_r",
            "armpit_l",
            "armpit_r",
            "side_seam_l_upper",
            "side_seam_l_mid",
            "side_seam_r_upper",
            "side_seam_r_mid",
            "hem_l_corner",
            "hem_center",
            "hem_r_corner",
        ),
        "left_sleeve": (
            "shoulder_l",
            "sleeve_l_outer_edge_mid",
            "cuff_l",
            "cuff_l_inner",
            "sleeve_l_inner_edge",
            "armpit_l",
        ),
        "right_sleeve": (
            "shoulder_r",
            "sleeve_r_outer_edge_mid",
            "cuff_r",
            "cuff_r_inner",
            "sleeve_r_inner_edge",
            "armpit_r",
        ),
    }
}


class ImageGuidedGarmentReconstructor:
    """Combine both prepared views without separating their source images.

    The result preserves each complete silhouette and all mapped landmarks.
    Body and sleeve regions are tracked through semantic anchor groups. Their
    actual internal boundaries are intentionally left for a later geometry
    reconstruction step; landmarks alone are not treated as boundary curves.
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
            panel = garment.panels[view]
            views[view] = self._reconstruct_view(panel, region_definitions)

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
        for component in panel.boundary.components:
            points = np.asarray(component.outer_contour).reshape(-1, 2)
            contours.append(
                tuple((float(point[0]), float(point[1])) for point in points)
            )

        landmarks: dict[str, Point2D] = {}
        for name, item in panel.mapped_landmarks.items():
            landmarks[name] = (float(item["x"]), float(item["y"]))

        regions = tuple(
            ImageGuidedGarmentReconstructor._track_region(
                name=name,
                anchor_names=anchor_names,
                landmarks=landmarks,
            )
            for name, anchor_names in region_definitions.items()
        )

        boundary = panel.boundary
        return GarmentViewReconstruction(
            view=panel.view,
            silhouette_contours=tuple(contours),
            landmarks=landmarks,
            regions=regions,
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
            anchor_name
            for anchor_name in anchor_names
            if anchor_name not in landmarks
        )
        return GarmentRegionTrack(
            name=name,
            anchor_names=anchor_names,
            anchors=anchors,
            missing_anchors=missing,
        )


__all__ = ["ImageGuidedGarmentReconstructor"]
