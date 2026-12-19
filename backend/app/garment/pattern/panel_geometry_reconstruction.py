"""Create approximate, closed 2D pattern-piece outlines from garment views."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from typing import Literal

import numpy as np

from ..garment_config.garment_types import (
    GarmentConstruction,
    PatternEdgeDefinition,
)
from .coordinate_calibration import CoordinateCalibrationReport
from .edge_geometry_reconstruction import PatternEdgeGeometryReconstructor
from .reconstruction_types import (
    GarmentReconstruction,
    GarmentViewReconstruction,
    Point2D,
)

PatternPieceKind = Literal["bodice", "sleeve"]


@dataclass(frozen=True)
class LandmarkAlignmentResidual:
    """Residual for one back-view landmark after rigid registration into the front view."""

    landmark_name: str
    back_source_px: Point2D
    front_target_px: Point2D
    aligned_front_px: Point2D
    residual_vector_px: Point2D
    residual_px: float
    squared_error_share: float

    def to_document(self) -> dict[str, object]:
        return {
            "name": self.landmark_name,
            "back_source_px": list(self.back_source_px),
            "front_target_px": list(self.front_target_px),
            "aligned_front_px": list(self.aligned_front_px),
            "residual_vector_px": list(self.residual_vector_px),
            "residual_px": self.residual_px,
            "squared_error_share": self.squared_error_share,
        }


@dataclass(frozen=True)
class SleeveAlignmentDiagnostics:
    """In-sample residuals from rigid six-landmark view registration."""

    side: str
    landmarks: tuple[LandmarkAlignmentResidual, ...]
    rms_residual_px: float
    max_residual_px: float
    largest_residual_landmark: str
    method: str = "six_point_rigid_pixels"
    fit_space: str = "front_image_pixels"

    def to_document(self) -> dict[str, object]:
        return {
            "method": self.method,
            "fit_space": self.fit_space,
            "source_view": "back",
            "target_view": "front",
            "residual_units": "front_image_pixels",
            "side": self.side,
            "landmark_count": len(self.landmarks),
            "rms_residual_px": self.rms_residual_px,
            "max_residual_px": self.max_residual_px,
            "largest_residual_landmark": self.largest_residual_landmark,
            "landmarks_ranked_by_residual": [
                landmark.to_document() for landmark in self.landmarks
            ],
            "interpretation": (
                "A proper rigid transform registers the back view without applying "
                "additional scale or shear. When calibration is supplied, fitting is "
                "performed in per-view physical millimetres; otherwise it uses image "
                "pixels for a geometry-only preview. Residuals are in-sample values "
                "for the same six correspondences and are not independent validation."
            ),
        }


@dataclass(frozen=True)
class PatternPieceGeometry:
    """A closed 2D outline and its named boundary/sewing paths."""

    piece_name: str
    kind: PatternPieceKind
    source_views: tuple[str, ...]
    coordinate_space: str
    outline: tuple[Point2D, ...]
    edges: tuple[tuple[str, tuple[Point2D, ...]], ...]
    inferred_edges: tuple[str, ...] = ()
    alignment_diagnostics: SleeveAlignmentDiagnostics | None = None

    def __post_init__(self) -> None:
        if not self.piece_name or len(self.outline) < 3:
            raise ValueError("A pattern piece requires a name and at least three outline points.")
        if not self.source_views:
            raise ValueError("A pattern piece must identify its source views.")
        if self.alignment_diagnostics is not None and self.kind != "sleeve":
            raise ValueError("View-alignment diagnostics can only be attached to sleeve pieces.")
        if len({name for name, _ in self.edges}) != len(self.edges):
            raise ValueError(f"Pattern piece '{self.piece_name}' has duplicate edge names.")

        for point in self.outline:
            _validate_point(point, self.piece_name)
        for edge_name, points in self.edges:
            if not edge_name or len(points) < 2:
                raise ValueError("Every pattern edge requires a name and at least two points.")
            for point in points:
                _validate_point(point, edge_name)

        area = _polygon_area(self.outline)
        if area <= 1e-6:
            raise ValueError(f"Pattern piece '{self.piece_name}' has a degenerate outline.")
        if _polygon_self_intersects(self.outline):
            raise ValueError(
                f"Pattern piece '{self.piece_name}' has a self-intersecting outline."
            )

        unknown_inferred = set(self.inferred_edges) - {
            name for name, _ in self.edges
        }
        if unknown_inferred:
            raise ValueError(
                f"Pattern piece '{self.piece_name}' marks unknown inferred edges: "
                f"{sorted(unknown_inferred)}."
            )

    @property
    def edge_map(self) -> dict[str, tuple[Point2D, ...]]:
        return dict(self.edges)


class PatternPanelGeometryReconstructor:
    """Build closed bodice and sleeve outlines from the configured construction.

    The result is deliberately approximate. Visible edges follow the image
    silhouette where available; hidden armhole curves use a small, inward
    quadratic bend between their detected endpoints. Sleeve views are aligned
    into a shared coordinate space. Averages may close the constructed sleeve
    outline, but named source-view edges remain independent for sewing and
    validation.
    """

    _ARMHOLE_SAMPLES = 17
    _SLEEVE_EDGE_SAMPLES = 24
    _MAX_JOIN_GAP_PX = 24.0

    def __init__(self) -> None:
        self._edge_reconstructor = PatternEdgeGeometryReconstructor()

    def reconstruct(
        self,
        reconstruction: GarmentReconstruction,
        construction: GarmentConstruction,
        *,
        calibration: CoordinateCalibrationReport | None = None,
    ) -> tuple[PatternPieceGeometry, ...]:
        """Return one closed 2D geometry for every configured physical piece."""
        edge_definitions = {edge.name: edge for edge in construction.edges}
        geometries: list[PatternPieceGeometry] = []

        for piece in construction.pieces:
            if piece.kind == "bodice":
                if len(piece.source_views) != 1:
                    raise ValueError(
                        f"Bodice '{piece.name}' must use exactly one source view."
                    )
                geometries.append(
                    self._reconstruct_bodice(
                        piece.name,
                        piece.source_views[0],
                        edge_definitions,
                        reconstruction,
                    )
                )
            elif piece.kind == "sleeve":
                side = "l" if "shoulder_l" in piece.landmark_names else "r"
                geometries.append(
                    self._reconstruct_sleeve(
                        piece.name,
                        side,
                        edge_definitions,
                        reconstruction,
                        calibration,
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported pattern piece kind '{piece.kind}' for '{piece.name}'."
                )

        return tuple(geometries)

    def _edge_points(
        self,
        edge_name: str,
        edge_definitions: dict[str, PatternEdgeDefinition],
        reconstruction: GarmentReconstruction,
    ) -> tuple[Point2D, ...]:
        edge = edge_definitions[edge_name]
        view = reconstruction.views[edge.source_view]

        if edge.role in {"armhole", "sleeve_cap"}:
            points = self._infer_armhole_edge(edge, view)
        elif edge.role == "neckline" and edge.source_view == "back" and (
            self._should_infer_back_neckline(edge, view)
        ):
            points = self._infer_back_neckline(edge, view)
        else:
            resolved = self._edge_reconstructor.resolve_edge(edge, view)
            points = resolved.points or resolved.anchor_points

        if len(points) < 2:
            raise ValueError(
                f"Could not create usable geometry for pattern edge '{edge_name}'."
            )
        return tuple(points)

    @staticmethod
    def _should_infer_back_neckline(
        edge: PatternEdgeDefinition,
        view: GarmentViewReconstruction,
        confidence_threshold: float = 0.55,
    ) -> bool:
        """Replace a noisy back neckline trace when its interior anchors are weak."""
        return any(
            view.landmark_confidences.get(name, 0.0) < confidence_threshold
            for name in edge.landmark_path[1:-1]
        )

    @staticmethod
    def _infer_back_neckline(
        edge: PatternEdgeDefinition,
        view: GarmentViewReconstruction,
    ) -> tuple[Point2D, ...]:
        """Build a shallow, smooth back neckline when detector anchors are weak."""
        landmarks = view.geometry_landmarks
        start_name, end_name = edge.landmark_path[0], edge.landmark_path[-1]
        try:
            start = landmarks[start_name]
            end = landmarks[end_name]
        except KeyError as exc:
            raise ValueError(
                f"Cannot infer '{edge.name}': missing endpoint landmark '{exc.args[0]}'."
            ) from exc

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        chord_length = hypot(dx, dy)
        if chord_length <= 1e-6:
            raise ValueError(f"Cannot infer '{edge.name}' from coincident endpoints.")

        baseline_y = (start[1] + end[1]) / 2.0
        center_name = edge.landmark_path[len(edge.landmark_path) // 2]
        center = landmarks.get(center_name)
        center_confidence = view.landmark_confidences.get(center_name, 0.0)
        if center is not None and center_confidence >= 0.55:
            depth = center[1] - baseline_y
            if depth <= 0:
                depth = max(3.0, chord_length * 0.035)
        else:
            depth = max(3.0, chord_length * 0.035)

        control_y = baseline_y + depth / 0.75
        control_1 = (start[0] + dx / 3.0, control_y)
        control_2 = (start[0] + 2.0 * dx / 3.0, control_y)
        points: list[Point2D] = []
        for index in range(33):
            t = index / 32.0
            inverse = 1.0 - t
            x = (
                inverse ** 3 * start[0]
                + 3.0 * inverse ** 2 * t * control_1[0]
                + 3.0 * inverse * t ** 2 * control_2[0]
                + t ** 3 * end[0]
            )
            y = (
                inverse ** 3 * start[1]
                + 3.0 * inverse ** 2 * t * control_1[1]
                + 3.0 * inverse * t ** 2 * control_2[1]
                + t ** 3 * end[1]
            )
            points.append((float(x), float(y)))
        return tuple(points)

    def _infer_armhole_edge(
        self,
        edge: PatternEdgeDefinition,
        view: GarmentViewReconstruction,
    ) -> tuple[Point2D, ...]:
        """Approximate a hidden armhole with a shallow curve toward the torso."""
        start_name, end_name = edge.landmark_path[0], edge.landmark_path[-1]
        landmarks = view.geometry_landmarks
        try:
            start = landmarks[start_name]
            end = landmarks[end_name]
        except KeyError as exc:
            raise ValueError(
                f"Cannot infer '{edge.name}': missing endpoint landmark '{exc.args[0]}'."
            ) from exc

        center = (
            landmarks.get("hem_center")
            or landmarks.get("collar_center_inner")
        )
        if center is None:
            center_x = (
                landmarks.get("shoulder_l", start)[0]
                + landmarks.get("shoulder_r", end)[0]
            ) / 2.0
        else:
            center_x = center[0]

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        chord_length = hypot(dx, dy)
        if chord_length <= 1e-6:
            raise ValueError(f"Cannot infer '{edge.name}' from coincident endpoints.")

        midpoint_x = (start[0] + end[0]) / 2.0
        midpoint_y = (start[1] + end[1]) / 2.0
        direction = 1.0 if center_x >= midpoint_x else -1.0
        control = (
            midpoint_x + direction * chord_length * 0.14,
            midpoint_y,
        )

        points: list[Point2D] = []
        for index in range(self._ARMHOLE_SAMPLES):
            t = index / (self._ARMHOLE_SAMPLES - 1)
            inverse = 1.0 - t
            x = (
                inverse * inverse * start[0]
                + 2.0 * inverse * t * control[0]
                + t * t * end[0]
            )
            y = (
                inverse * inverse * start[1]
                + 2.0 * inverse * t * control[1]
                + t * t * end[1]
            )
            points.append((float(x), float(y)))
        return tuple(points)

    def _reconstruct_bodice(
        self,
        piece_name: str,
        view: str,
        edge_definitions: dict[str, PatternEdgeDefinition],
        reconstruction: GarmentReconstruction,
    ) -> PatternPieceGeometry:
        prefix = view
        edge_names = (
            f"{prefix}_left_shoulder",
            f"{prefix}_left_armhole",
            f"{prefix}_left_side",
            f"{prefix}_hem",
            f"{prefix}_right_side",
            f"{prefix}_right_armhole",
            f"{prefix}_right_shoulder",
            f"{prefix}_neckline",
        )
        paths = {
            name: self._edge_points(name, edge_definitions, reconstruction)
            for name in edge_names
        }

        if view == "front":
            outline_order = (
                (f"{prefix}_left_shoulder", False),
                (f"{prefix}_left_armhole", False),
                (f"{prefix}_left_side", False),
                (f"{prefix}_hem", False),
                (f"{prefix}_right_side", True),
                (f"{prefix}_right_armhole", True),
                (f"{prefix}_right_shoulder", False),
                (f"{prefix}_neckline", True),
            )
        else:
            outline_order = (
                (f"{prefix}_left_shoulder", True),
                (f"{prefix}_left_armhole", False),
                (f"{prefix}_left_side", True),
                (f"{prefix}_hem", True),
                (f"{prefix}_right_side", False),
                (f"{prefix}_right_armhole", True),
                (f"{prefix}_right_shoulder", True),
                (f"{prefix}_neckline", True),
            )

        outline = _join_paths(
            tuple(
                tuple(reversed(paths[name])) if reverse else paths[name]
                for name, reverse in outline_order
            ),
            self._MAX_JOIN_GAP_PX,
            piece_name,
        )
        inferred = tuple(
            name
            for name in edge_names
            if edge_definitions[name].role == "armhole"
            or (
                name == f"{prefix}_neckline"
                and view == "back"
                and self._should_infer_back_neckline(
                    edge_definitions[name],
                    reconstruction.views[view],
                )
            )
        )
        return PatternPieceGeometry(
            piece_name=piece_name,
            kind="bodice",
            source_views=(view,),
            coordinate_space=f"{view}_image_pixels",
            outline=outline,
            edges=tuple((name, paths[name]) for name in edge_names),
            inferred_edges=inferred,
        )

    def _reconstruct_sleeve(
        self,
        piece_name: str,
        side: str,
        edge_definitions: dict[str, PatternEdgeDefinition],
        reconstruction: GarmentReconstruction,
        calibration: CoordinateCalibrationReport | None,
    ) -> PatternPieceGeometry:
        front = reconstruction.views["front"]
        back = reconstruction.views["back"]
        transform, alignment_diagnostics = self._fit_back_to_front(
            side,
            front,
            back,
            calibration=calibration,
        )

        edge_names = {
            "front_cap": f"{piece_name}_front_cap",
            "back_cap": f"{piece_name}_back_cap",
            "front_outline": f"{piece_name}_front_outline",
            "back_outline": f"{piece_name}_back_outline",
            "front_cuff": f"{piece_name}_front_cuff",
            "back_cuff": f"{piece_name}_back_cuff",
            "front_underarm": f"{piece_name}_front_underarm",
            "back_underarm": f"{piece_name}_back_underarm",
        }
        front_paths = {
            key: self._edge_points(name, edge_definitions, reconstruction)
            for key, name in edge_names.items()
            if key.startswith("front_")
        }
        back_paths = {
            key: _transform_path(
                self._edge_points(name, edge_definitions, reconstruction),
                transform,
            )
            for key, name in edge_names.items()
            if key.startswith("back_")
        }

        # The profile stores the back cuff and underarm observations in the
        # reverse direction so their sewing paths oppose the front edges.
        back_paths["back_cuff"] = tuple(reversed(back_paths["back_cuff"]))
        back_paths["back_underarm"] = tuple(reversed(back_paths["back_underarm"]))

        landmark_names = (
            f"armpit_{side}",
            f"shoulder_{side}",
            f"cuff_{side}",
            f"cuff_{side}_inner",
        )
        aligned_landmarks = {
            name: (
                front.geometry_landmarks[name],
                _transform_path((back.geometry_landmarks[name],), transform)[0],
            )
            for name in landmark_names
        }

        cap = _average_paths(
            front_paths["front_cap"],
            back_paths["back_cap"],
            self._SLEEVE_EDGE_SAMPLES,
            _midpoint(*aligned_landmarks[f"armpit_{side}"]),
            _midpoint(*aligned_landmarks[f"shoulder_{side}"]),
        )
        outline_edge = _average_paths(
            front_paths["front_outline"],
            back_paths["back_outline"],
            self._SLEEVE_EDGE_SAMPLES,
            _midpoint(*aligned_landmarks[f"shoulder_{side}"]),
            _midpoint(*aligned_landmarks[f"cuff_{side}"]),
        )
        cuff = _average_paths(
            front_paths["front_cuff"],
            back_paths["back_cuff"],
            self._SLEEVE_EDGE_SAMPLES,
            _midpoint(*aligned_landmarks[f"cuff_{side}"]),
            _midpoint(*aligned_landmarks[f"cuff_{side}_inner"]),
        )
        underarm = _average_paths(
            front_paths["front_underarm"],
            back_paths["back_underarm"],
            self._SLEEVE_EDGE_SAMPLES,
            _midpoint(*aligned_landmarks[f"armpit_{side}"]),
            _midpoint(*aligned_landmarks[f"cuff_{side}_inner"]),
        )

        # The averaged cap is only used to close the approximate sleeve
        # outline. Keep each view's original inferred cap as its sewing edge:
        # the front bodice mates to the front cap, and the back bodice to the
        # aligned back cap. Do not replace either seam with the average.
        boundary = _join_paths(
            (
                cap,
                outline_edge,
                cuff,
                tuple(reversed(underarm)),
            ),
            self._MAX_JOIN_GAP_PX,
            piece_name,
        )
        # Named edges are the independently reconstructed source-view paths.
        # Averaging is permitted only for the closed preview/cutting outline
        # above; it must never replace the paths used for sewing or diagnostics.
        named_edges = (
            (edge_names["front_cap"], front_paths["front_cap"]),
            (edge_names["back_cap"], back_paths["back_cap"]),
            (edge_names["front_outline"], front_paths["front_outline"]),
            (edge_names["back_outline"], back_paths["back_outline"]),
            (edge_names["front_cuff"], front_paths["front_cuff"]),
            (edge_names["back_cuff"], tuple(reversed(back_paths["back_cuff"]))),
            (edge_names["front_underarm"], front_paths["front_underarm"]),
            (
                edge_names["back_underarm"],
                tuple(reversed(back_paths["back_underarm"])),
            ),
        )
        inferred = (
            edge_names["front_cap"],
            edge_names["back_cap"],
        )
        return PatternPieceGeometry(
            piece_name=piece_name,
            kind="sleeve",
            source_views=("front", "back"),
            coordinate_space="front_image_pixels",
            outline=boundary,
            edges=named_edges,
            inferred_edges=inferred,
            alignment_diagnostics=alignment_diagnostics,
        )

    @staticmethod
    def _fit_back_to_front(
        side: str,
        front: GarmentViewReconstruction,
        back: GarmentViewReconstruction,
        *,
        calibration: CoordinateCalibrationReport | None = None,
    ) -> tuple[np.ndarray, SleeveAlignmentDiagnostics]:
        """Register the back view with a rigid transform, never scale or shear it.

        With calibration, each view is first mapped into its own physical
        millimetre coordinate system. A proper rigid transform then establishes
        the shared frame. The returned matrix maps back-image pixels into
        front-image pixels so the sleeve outline remains in one coordinate space.
        """
        names = (
            f"shoulder_{side}",
            f"armpit_{side}",
            f"sleeve_{side}_outer_edge_mid",
            f"sleeve_{side}_inner_edge",
            f"cuff_{side}",
            f"cuff_{side}_inner",
        )
        try:
            source_pixels = np.asarray(
                [back.geometry_landmarks[name] for name in names],
                dtype=np.float64,
            )
            target_pixels = np.asarray(
                [front.geometry_landmarks[name] for name in names],
                dtype=np.float64,
            )
        except KeyError as exc:
            raise ValueError(
                f"Cannot align the {side} sleeve views: missing landmark '{exc.args[0]}'."
            ) from exc

        if (
            not np.isfinite(source_pixels).all()
            or not np.isfinite(target_pixels).all()
        ):
            raise ValueError(
                f"Cannot align the {side} sleeve views: landmark coordinates must be finite."
            )

        method = "six_point_rigid_pixels"
        fit_space = "front_image_pixels"
        source_fit = source_pixels
        target_fit = target_pixels
        transform_back_to_front = None

        if calibration is not None:
            back_matrix = calibration.views["back"].pixel_to_mm_matrix
            front_matrix = calibration.views["front"].pixel_to_mm_matrix
            if back_matrix is None or front_matrix is None:
                raise ValueError(
                    "Calibrated sleeve alignment requires usable physical transforms "
                    "for both front and back views."
                )

            back_matrix_array = np.asarray(back_matrix, dtype=np.float64)
            front_matrix_array = np.asarray(front_matrix, dtype=np.float64)
            for view_name, matrix in (
                ("back", back_matrix_array),
                ("front", front_matrix_array),
            ):
                if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
                    raise ValueError(
                        f"Cannot align sleeve views: the {view_name} pixel-to-mm "
                        "matrix must be finite and 2x2."
                    )
                if abs(float(np.linalg.det(matrix))) <= 1e-12:
                    raise ValueError(
                        f"Cannot align sleeve views: the {view_name} pixel-to-mm "
                        "matrix is singular."
                    )

            source_fit = source_pixels @ back_matrix_array.T
            target_fit = target_pixels @ front_matrix_array.T
            method = "six_point_rigid_per_view_mm"
            fit_space = "per_view_mm_from_references"
            transform_back_to_front = (
                back_matrix_array,
                front_matrix_array,
            )

        source_center = np.mean(source_fit, axis=0)
        target_center = np.mean(target_fit, axis=0)
        source_centered = source_fit - source_center
        target_centered = target_fit - target_center

        if (
            np.linalg.matrix_rank(source_centered) < 2
            or np.linalg.matrix_rank(target_centered) < 2
        ):
            raise ValueError(
                f"Cannot align the {side} sleeve views from collinear landmarks."
            )

        # Row-vector Kabsch fit: source @ rotation + translation ~= target.
        left_vectors, _, right_vectors = np.linalg.svd(
            source_centered.T @ target_centered,
            full_matrices=False,
        )
        rotation = left_vectors @ right_vectors
        if np.linalg.det(rotation) < 0:
            right_vectors[-1, :] *= -1
            rotation = left_vectors @ right_vectors
        translation = target_center - source_center @ rotation

        if transform_back_to_front is None:
            transform = np.vstack((rotation, translation))
        else:
            back_matrix_array, front_matrix_array = transform_back_to_front
            front_inverse_transpose = np.linalg.inv(front_matrix_array.T)
            pixel_linear = (
                back_matrix_array.T
                @ rotation
                @ front_inverse_transpose
            )
            pixel_translation = translation @ front_inverse_transpose
            transform = np.vstack((pixel_linear, pixel_translation))

        if not np.isfinite(transform).all():
            raise ValueError(
                f"Cannot align the {side} sleeve views: rigid registration "
                "produced a non-finite transform."
            )

        design = np.column_stack((source_pixels, np.ones(len(source_pixels))))
        aligned_front_pixels = design @ transform
        residual_vectors = aligned_front_pixels - target_pixels
        residual_lengths = np.linalg.norm(residual_vectors, axis=1)
        if not np.isfinite(residual_lengths).all():
            raise ValueError(
                f"Cannot align the {side} sleeve views: residuals are non-finite."
            )

        squared_errors = np.square(residual_lengths)
        total_squared_error = float(np.sum(squared_errors))
        residuals = []
        for index, name in enumerate(names):
            residual_vector = residual_vectors[index]
            residuals.append(
                LandmarkAlignmentResidual(
                    landmark_name=name,
                    back_source_px=(
                        float(source_pixels[index, 0]),
                        float(source_pixels[index, 1]),
                    ),
                    front_target_px=(
                        float(target_pixels[index, 0]),
                        float(target_pixels[index, 1]),
                    ),
                    aligned_front_px=(
                        float(aligned_front_pixels[index, 0]),
                        float(aligned_front_pixels[index, 1]),
                    ),
                    residual_vector_px=(
                        float(residual_vector[0]),
                        float(residual_vector[1]),
                    ),
                    residual_px=float(residual_lengths[index]),
                    squared_error_share=(
                        float(squared_errors[index] / total_squared_error)
                        if total_squared_error > 0
                        else 0.0
                    ),
                )
            )

        worst_index = int(np.argmax(residual_lengths))
        diagnostics = SleeveAlignmentDiagnostics(
            side="left" if side == "l" else "right",
            landmarks=tuple(
                sorted(residuals, key=lambda item: item.residual_px, reverse=True)
            ),
            rms_residual_px=float(sqrt(float(np.mean(squared_errors)))),
            max_residual_px=float(residual_lengths[worst_index]),
            largest_residual_landmark=names[worst_index],
            method=method,
            fit_space=fit_space,
        )
        return transform, diagnostics

def _transform_path(
    points: tuple[Point2D, ...],
    transform: np.ndarray,
) -> tuple[Point2D, ...]:
    values = np.asarray(points, dtype=np.float64)
    design = np.column_stack((values, np.ones(len(values))))
    mapped = design @ transform
    return tuple((float(x), float(y)) for x, y in mapped)


def _average_paths(
    first: tuple[Point2D, ...],
    second: tuple[Point2D, ...],
    sample_count: int,
    start: Point2D,
    end: Point2D,
) -> tuple[Point2D, ...]:
    a = np.asarray(_resample_path(first, sample_count), dtype=np.float64)
    b = np.asarray(_resample_path(second, sample_count), dtype=np.float64)
    averaged = (a + b) / 2.0
    averaged[0] = start
    averaged[-1] = end
    return tuple((float(x), float(y)) for x, y in averaged)


def _resample_path(
    points: tuple[Point2D, ...],
    sample_count: int,
) -> tuple[Point2D, ...]:
    if len(points) < 2:
        raise ValueError("Cannot resample a path with fewer than two points.")
    values = np.asarray(points, dtype=np.float64)
    lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total <= 1e-8:
        raise ValueError("Cannot resample a zero-length path.")

    samples = np.linspace(0.0, total, sample_count)
    result = []
    for distance in samples:
        segment = min(
            int(np.searchsorted(cumulative, distance, side="right") - 1),
            len(lengths) - 1,
        )
        segment_length = lengths[segment]
        ratio = (
            0.0
            if segment_length <= 1e-8
            else (distance - cumulative[segment]) / segment_length
        )
        point = values[segment] + ratio * (values[segment + 1] - values[segment])
        result.append((float(point[0]), float(point[1])))
    return tuple(result)


def _join_paths(
    paths: tuple[tuple[Point2D, ...], ...],
    maximum_gap: float,
    piece_name: str,
) -> tuple[Point2D, ...]:
    joined: list[Point2D] = []
    for path in paths:
        if len(path) < 2:
            raise ValueError(f"Pattern piece '{piece_name}' contains an incomplete edge.")
        if joined:
            gap = hypot(
                joined[-1][0] - path[0][0],
                joined[-1][1] - path[0][1],
            )
            if gap > maximum_gap:
                raise ValueError(
                    f"Pattern piece '{piece_name}' has a {gap:.1f}px gap "
                    "between adjacent boundary edges."
                )
            joined.extend(path[1:])
        else:
            joined.extend(path)

    closing_gap = hypot(
        joined[-1][0] - joined[0][0],
        joined[-1][1] - joined[0][1],
    )
    if closing_gap > maximum_gap:
        raise ValueError(
            f"Pattern piece '{piece_name}' does not close "
            f"(gap {closing_gap:.1f}px)."
        )
    joined.pop()
    return tuple(joined)


def _midpoint(first: Point2D, second: Point2D) -> Point2D:
    return (
        (first[0] + second[0]) / 2.0,
        (first[1] + second[1]) / 2.0,
    )


def _polygon_self_intersects(
    points: tuple[Point2D, ...],
    tolerance: float = 1e-9,
) -> bool:
    """Return whether a closed polygon crosses or touches itself non-adjacently."""
    count = len(points)
    for first_index in range(count):
        a = points[first_index]
        b = points[(first_index + 1) % count]
        for second_index in range(first_index + 1, count):
            if second_index == first_index + 1:
                continue
            if first_index == 0 and second_index == count - 1:
                continue
            c = points[second_index]
            d = points[(second_index + 1) % count]
            if _segments_intersect(a, b, c, d, tolerance):
                return True
    return False


def _segments_intersect(
    a: Point2D,
    b: Point2D,
    c: Point2D,
    d: Point2D,
    tolerance: float,
) -> bool:
    def cross(first: Point2D, second: Point2D, third: Point2D) -> float:
        return (
            (second[0] - first[0]) * (third[1] - first[1])
            - (second[1] - first[1]) * (third[0] - first[0])
        )

    def on_segment(first: Point2D, point: Point2D, second: Point2D) -> bool:
        return (
            min(first[0], second[0]) - tolerance
            <= point[0]
            <= max(first[0], second[0]) + tolerance
            and min(first[1], second[1]) - tolerance
            <= point[1]
            <= max(first[1], second[1]) + tolerance
        )

    orientation_1 = cross(a, b, c)
    orientation_2 = cross(a, b, d)
    orientation_3 = cross(c, d, a)
    orientation_4 = cross(c, d, b)

    if (
        ((orientation_1 > tolerance and orientation_2 < -tolerance)
         or (orientation_1 < -tolerance and orientation_2 > tolerance))
        and
        ((orientation_3 > tolerance and orientation_4 < -tolerance)
         or (orientation_3 < -tolerance and orientation_4 > tolerance))
    ):
        return True

    return (
        (abs(orientation_1) <= tolerance and on_segment(a, c, b))
        or (abs(orientation_2) <= tolerance and on_segment(a, d, b))
        or (abs(orientation_3) <= tolerance and on_segment(c, a, d))
        or (abs(orientation_4) <= tolerance and on_segment(c, b, d))
    )


def _polygon_area(points: tuple[Point2D, ...]) -> float:
    twice_area = sum(
        start[0] * end[1] - end[0] * start[1]
        for start, end in zip(points, points[1:] + points[:1])
    )
    return abs(twice_area) / 2.0


def _validate_point(point: Point2D, label: str) -> None:
    if len(point) != 2 or not all(isfinite(value) for value in point):
        raise ValueError(f"'{label}' contains an invalid 2D point: {point}.")


__all__ = [
    "LandmarkAlignmentResidual",
    "SleeveAlignmentDiagnostics",
    "PatternPieceGeometry",
    "PatternPanelGeometryReconstructor",
]
