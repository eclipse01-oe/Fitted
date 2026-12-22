"""Build a unified image-space garment representation from a prepared instance."""

from __future__ import annotations

import numpy as np

from ..garment_config.garment_types import GarmentView
from ..garment_panel.garment_instance import GarmentInstance, GarmentPanelInstance
from .reconstruction_types import (
    ContourProjection,
    GarmentReconstruction,
    ObservedFeaturePath,
    GarmentRegionName,
    GarmentRegionTrack,
    GarmentViewReconstruction,
    LandmarkCorrection,
    Point2D,
    ReconstructedBoundarySegment,
)


# Landmark detections can legitimately sit inside the extracted silhouette,
# especially around sleeve/underarm joins that are occluded in worn photos.
_BOUNDARY_PROJECTION_TOLERANCE_RATIO = 0.015
_MIN_BOUNDARY_PROJECTION_TOLERANCE_PX = 6.0
_MAX_BOUNDARY_PROJECTION_TOLERANCE_PX = 16.0
_MAX_SILHOUETTE_ARC_FRACTION = 0.30
_MIN_DIRECTION_CONSENSUS = 0.70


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

    Silhouette projections are used only when the detected landmark is close
    enough to the contour and its neighbouring anchors support one consistent
    traversal direction. A profile may explicitly approve bounded corrections
    for named landmarks; their detector coordinates remain available unchanged.
    """

    def reconstruct(
        self,
        garment: GarmentInstance,
        *,
        feature_paths_by_view: dict[str, tuple[ObservedFeaturePath, ...]] | None = None,
    ) -> GarmentReconstruction:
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

        feature_paths_by_view = feature_paths_by_view or {}
        unknown_views = set(feature_paths_by_view) - {"front", "back"}
        if unknown_views:
            raise ValueError(
                "Feature paths reference unsupported view(s): "
                + ", ".join(sorted(unknown_views))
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
                panel_definition.construction_junction_landmarks,
                panel_definition.outer_boundary_correction_limits,
                feature_paths_by_view.get(view, ()),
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
        construction_junction_landmarks: tuple[str, ...],
        outer_boundary_correction_limits: tuple[tuple[str, float], ...] = (),
        feature_paths: tuple[ObservedFeaturePath, ...] = (),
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
        # Only external-boundary landmarks are projected onto the outer
        # silhouette. Construction junctions such as the armpits remain in
        # image coordinates and are stored separately below.
        projections = {
            name: ImageGuidedGarmentReconstructor._project_to_contours(
                point=landmarks[name],
                contours=tuple(contours),
            )
            for name in outer_boundary_landmarks
            if name in landmarks
        }
        landmark_corrections = (
            ImageGuidedGarmentReconstructor._build_boundary_corrections(
                landmarks=landmarks,
                projections=projections,
                contours=tuple(contours),
                correction_limits=outer_boundary_correction_limits,
            )
        )
        geometry_landmarks = dict(landmarks)
        geometry_landmarks.update({
            name: correction.candidate_point
            for name, correction in landmark_corrections.items()
            if correction.accepted
        })

        boundary = panel.boundary
        processed_feature_paths = (
            ImageGuidedGarmentReconstructor._to_processed_feature_paths(
                feature_paths,
                boundary.coordinate_scale,
            )
        )
        outer_boundary_segments, outer_boundary_missing = (
            ImageGuidedGarmentReconstructor._reconstruct_outer_boundary(
                landmarks=geometry_landmarks,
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
            construction_junctions={
                name: landmarks[name]
                for name in construction_junction_landmarks
                if name in landmarks
            },
            landmark_contour_projections=projections,
            original_shape=boundary.original_shape,
            processed_shape=boundary.processed_shape,
            coordinate_scale=boundary.coordinate_scale,
            landmark_confidences={
                name: float(item["confidence"])
                for name, item in panel.mapped_landmarks.items()
                if name in landmarks and item.get("confidence") is not None
            },
            outer_boundary_segments=outer_boundary_segments,
            observed_feature_paths=processed_feature_paths,
            outer_boundary_missing_landmarks=outer_boundary_missing,
            landmark_corrections=landmark_corrections,
        )

    @staticmethod
    def _to_processed_feature_paths(
        feature_paths: tuple[ObservedFeaturePath, ...],
        coordinate_scale: tuple[float, float],
    ) -> tuple[ObservedFeaturePath, ...]:
        """Convert original-image trace points to processed-image coordinates."""
        scale_x, scale_y = coordinate_scale
        if scale_x <= 0 or scale_y <= 0:
            raise ValueError("Feature-path coordinate scales must be positive.")
        return tuple(
            ObservedFeaturePath(
                name=feature.name,
                points=tuple(
                    (point[0] / scale_x, point[1] / scale_y)
                    for point in feature.points
                ),
                source=feature.source,
                confidence=feature.confidence,
            )
            for feature in feature_paths
        )

    @staticmethod
    def _build_boundary_corrections(
        *,
        landmarks: dict[str, Point2D],
        projections: dict[str, ContourProjection],
        contours: tuple[tuple[Point2D, ...], ...],
        correction_limits: tuple[tuple[str, float], ...],
    ) -> dict[str, LandmarkCorrection]:
        """Accept only profile-whitelisted candidates within their size-relative limits."""
        corrections: dict[str, LandmarkCorrection] = {}
        for name, maximum_offset_ratio in correction_limits:
            projection = projections.get(name)
            original_point = landmarks.get(name)
            if projection is None or original_point is None:
                continue

            contour = np.asarray(
                contours[projection.contour_index],
                dtype=np.float64,
            )
            bounding_diagonal = float(np.linalg.norm(np.ptp(contour, axis=0)))
            maximum_distance = bounding_diagonal * maximum_offset_ratio
            status = (
                "accepted"
                if projection.distance_px <= maximum_distance
                else "rejected"
            )
            corrections[name] = LandmarkCorrection(
                original_point=original_point,
                candidate_point=projection.point,
                distance_px=projection.distance_px,
                maximum_distance_px=maximum_distance,
                status=status,
            )
        return corrections

    @staticmethod
    def _reconstruct_outer_boundary(
        *,
        landmarks: dict[str, Point2D],
        landmark_names: tuple[str, ...],
        contours: tuple[tuple[Point2D, ...], ...],
    ) -> tuple[tuple[ReconstructedBoundarySegment, ...], tuple[str, ...]]:
        """Trace trustworthy local contour arcs and bridge unsupported sections.

        A contour arc is used only when both adjacent landmarks project close to
        the same contour, the ordered anchors agree on one traversal direction,
        and that directed arc is local. Otherwise the original landmark
        coordinates are connected directly. This avoids routing a short
        sleeve/underarm section around most of the garment perimeter.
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
        contour_count = len(contour)
        contour_vertices = np.asarray(contour, dtype=np.float64)
        bounding_diagonal = float(np.linalg.norm(np.ptp(contour_vertices, axis=0)))
        projection_tolerance = min(
            _MAX_BOUNDARY_PROJECTION_TOLERANCE_PX,
            max(
                _MIN_BOUNDARY_PROJECTION_TOLERANCE_PX,
                bounding_diagonal * _BOUNDARY_PROJECTION_TOLERANCE_RATIO,
            ),
        )
        max_local_arc_steps = contour_count * _MAX_SILHOUETTE_ARC_FRACTION

        # A displaced anchor stays at its detected coordinate. A nearby anchor
        # may be snapped to the contour for a continuous silhouette trace.
        effective_anchor_points: dict[str, Point2D] = {}
        projection_distances: list[float] = []
        positions: list[float] = []
        for name, (projection, position) in zip(landmark_names, best_projections):
            projection_distances.append(projection.distance_px)
            positions.append(position)
            effective_anchor_points[name] = (
                projection.point
                if projection.distance_px <= projection_tolerance
                else landmarks[name]
            )

        # Infer a single traversal direction from reliable adjacent landmark
        # pairs. Do not use polygon area: interior/displaced points can invert
        # the area even when most of the anchors follow the contour correctly.
        direction_votes = {1: 0, -1: 0}
        for index in range(len(landmark_names)):
            next_index = (index + 1) % len(landmark_names)
            if (
                projection_distances[index] > projection_tolerance
                or projection_distances[next_index] > projection_tolerance
            ):
                continue

            forward_steps = (
                positions[next_index] - positions[index]
            ) % contour_count
            reverse_steps = (
                positions[index] - positions[next_index]
            ) % contour_count
            shortest_steps = min(forward_steps, reverse_steps)
            if (
                shortest_steps <= 1e-6
                or shortest_steps > max_local_arc_steps
                or abs(forward_steps - reverse_steps) <= 1e-6
            ):
                continue

            direction = 1 if forward_steps < reverse_steps else -1
            direction_votes[direction] += 1

        total_votes = direction_votes[1] + direction_votes[-1]
        traversal_direction: int | None = None
        if total_votes:
            winning_votes = max(direction_votes.values())
            if winning_votes / total_votes >= _MIN_DIRECTION_CONSENSUS:
                traversal_direction = (
                    1 if direction_votes[1] > direction_votes[-1] else -1
                )

        segments: list[ReconstructedBoundarySegment] = []
        for index, start_name in enumerate(landmark_names):
            next_index = (index + 1) % len(landmark_names)
            end_name = landmark_names[next_index]
            start_projection, start_position = best_projections[index]
            end_projection, end_position = best_projections[next_index]

            geometry_source = "landmark_bridge"
            points = (
                effective_anchor_points[start_name],
                effective_anchor_points[end_name],
            )
            connection = "line"
            deviation = 0.0

            if (
                traversal_direction is not None
                and start_projection.distance_px <= projection_tolerance
                and end_projection.distance_px <= projection_tolerance
            ):
                if traversal_direction > 0:
                    directed_steps = (end_position - start_position) % contour_count
                else:
                    directed_steps = (start_position - end_position) % contour_count

                if (
                    1e-6 < directed_steps <= max_local_arc_steps
                ):
                    points = ImageGuidedGarmentReconstructor._trace_contour_arc(
                        contour=contour,
                        start=start_projection.point,
                        start_position=start_position,
                        end=end_projection.point,
                        end_position=end_position,
                        direction=traversal_direction,
                    )
                    deviation = ImageGuidedGarmentReconstructor._max_chord_deviation(
                        points
                    )
                    connection = "line" if deviation <= 2.0 else "curve"
                    geometry_source = "silhouette"

            segments.append(
                ReconstructedBoundarySegment(
                    start_landmark=start_name,
                    end_landmark=end_name,
                    connection=connection,
                    contour_index=best_contour_index,
                    points=points,
                    max_deviation_px=deviation,
                    geometry_source=geometry_source,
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
