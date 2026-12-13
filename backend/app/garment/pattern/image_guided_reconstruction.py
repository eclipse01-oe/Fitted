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
    ReconstructedBoundarySegment,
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
            panel_definition = next(
                panel for panel in garment.profile.panels if panel.view == view
            )
            views[view] = self._reconstruct_view(
                garment.panels[view],
                region_definitions,
                panel_definition.outer_boundary_landmarks,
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
        outer_boundary_landmarks: tuple[str, ...],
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
        outer_boundary_segments, outer_boundary_missing = (
            ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
                landmarks=landmarks,
                landmark_names=outer_boundary_landmarks,
                contours=tuple(contours),
            )
        )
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
            outer_boundary_segments=outer_boundary_segments,
            outer_boundary_missing_landmarks=outer_boundary_missing,
        )

    @staticmethod
    def _reconstruct_outer_boundary(
        *,
        landmarks: dict[str, Point2D],
        landmark_names: tuple[str, ...],
        contours: tuple[tuple[Point2D, ...], ...],
    ) -> tuple[tuple[ReconstructedBoundarySegment, ...], tuple[str, ...]]:
        """Trace ordered profile landmarks along the best matching silhouette.

        A complete outline is emitted only when every required profile anchor
        exists. This avoids silently skipping a missing anchor and connecting
        unrelated parts of the garment.
        """
        if not landmark_names:
            return (), ()

        missing = tuple(name for name in landmark_names if name not in landmarks)
        if missing:
            return (), missing
        if not contours:
            return (), landmark_names

        best_contour_index = -1
        best_projections: list[tuple[ContourProjection, float]] = []
        best_total_distance = float("inf")
        for contour_index, contour in enumerate(contours):
            projections = [
                ImageGuidedGarmentReconstructor._project_point_to_contour(
                    landmarks[name], contour, contour_index
                )
                for name in landmark_names
            ]
            total_distance = sum(item[0].distance_px for item in projections)
            if total_distance < best_total_distance:
                best_total_distance = total_distance
                best_contour_index = contour_index
                best_projections = projections

        if best_contour_index < 0:
            return (), landmark_names

        contour = contours[best_contour_index]
        positions = [item[1] for item in best_projections]
        perimeter = float(
            np.sum(
                np.linalg.norm(
                    np.roll(np.asarray(contour, dtype=np.float64), -1, axis=0)
                    - np.asarray(contour, dtype=np.float64),
                    axis=1,
                )
            )
        )
        arc_positions = [
            ImageGuidedGarmentReconstructor._contour_arc_length(position, contour)
            for position in positions
        ]
        forward_distance = sum(
            (arc_positions[(index + 1) % len(arc_positions)] - position) % perimeter
            for index, position in enumerate(arc_positions)
        )
        reverse_distance = sum(
            (position - arc_positions[(index + 1) % len(arc_positions)]) % perimeter
            for index, position in enumerate(arc_positions)
        )
        direction = 1 if forward_distance <= reverse_distance else -1

        segments: list[ReconstructedBoundarySegment] = []
        for index, start_name in enumerate(landmark_names):
            next_index = (index + 1) % len(landmark_names)
            end_name = landmark_names[next_index]
            start_projection, start_position = best_projections[index]
            end_projection, end_position = best_projections[next_index]
            points = ImageGuidedGarmentReconstructor._trace_contour_arc(
                contour=contour,
                start=start_projection.point,
                start_position=start_position,
                end=end_projection.point,
                end_position=end_position,
                direction=direction,
            )
            deviation = ImageGuidedGarmentReconstructor._max_chord_deviation(points)
            segments.append(
                ReconstructedBoundarySegment(
                    start_landmark=start_name,
                    end_landmark=end_name,
                    connection="line" if deviation <= 2.0 else "curve",
                    contour_index=best_contour_index,
                    points=points,
                    max_deviation_px=deviation,
                )
            )

        return tuple(segments), ()

    @staticmethod
    def _project_point_to_contour(
        point: Point2D,
        contour: tuple[Point2D, ...],
        contour_index: int,
    ) -> tuple[ContourProjection, float]:
        """Return the nearest contour projection and its fractional vertex index."""
        source = np.asarray(point, dtype=np.float64)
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
        projected = candidates[segment_index]
        distance = float(np.sqrt(distances_squared[segment_index]))
        position = segment_index + float(parameters[segment_index])
        return (
            ContourProjection(
                contour_index=contour_index,
                segment_index=segment_index,
                point=(float(projected[0]), float(projected[1])),
                distance_px=distance,
            ),
            position,
        )

    @staticmethod
    def _contour_arc_length(
        position: float,
        contour: tuple[Point2D, ...],
    ) -> float:
        """Convert a fractional contour vertex index into physical pixel arc length."""
        vertices = np.asarray(contour, dtype=np.float64)
        vectors = np.roll(vertices, -1, axis=0) - vertices
        lengths = np.linalg.norm(vectors, axis=1)
        segment_index = int(np.floor(position)) % len(contour)
        fraction = position - np.floor(position)
        return float(np.sum(lengths[:segment_index]) + fraction * lengths[segment_index])

    @staticmethod
    def _trace_contour_arc(
        *,
        contour: tuple[Point2D, ...],
        start: Point2D,
        start_position: float,
        end: Point2D,
        end_position: float,
        direction: int,
    ) -> tuple[Point2D, ...]:
        """Sample one directed arc between two fractional contour positions."""
        count = len(contour)
        points: list[Point2D] = [start]
        if direction > 0:
            adjusted_end = end_position
            while adjusted_end <= start_position + 1e-9:
                adjusted_end += count
            vertex_index = int(np.floor(start_position)) + 1
            while vertex_index < adjusted_end - 1e-9:
                points.append(contour[vertex_index % count])
                vertex_index += 1
        else:
            adjusted_end = end_position
            while adjusted_end >= start_position - 1e-9:
                adjusted_end -= count
            vertex_index = int(np.ceil(start_position)) - 1
            while vertex_index > adjusted_end + 1e-9:
                points.append(contour[vertex_index % count])
                vertex_index -= 1
        points.append(end)
        return tuple(points)

    @staticmethod
    def _max_chord_deviation(points: tuple[Point2D, ...]) -> float:
        """Measure maximum distance of sampled contour points from the chord."""
        start = np.asarray(points[0], dtype=np.float64)
        end = np.asarray(points[-1], dtype=np.float64)
        chord = end - start
        length = float(np.linalg.norm(chord))
        if length <= 1e-9:
            return 0.0
        samples = np.asarray(points, dtype=np.float64)
        offsets = samples - start
        distances = np.abs(chord[0] * offsets[:, 1] - chord[1] * offsets[:, 0]) / length
        return float(np.max(distances))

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
