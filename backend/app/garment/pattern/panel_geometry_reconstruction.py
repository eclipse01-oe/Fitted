"""Build garment-specific 2D panels from traced boundaries and feature paths.

Hidden construction seams are not guessed from category-level constants.
They must arrive as explicit feature traces; landmark-only edges remain
provisional and unverified.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot, isfinite, sqrt
from typing import Literal

import numpy as np

from ..garment_config.garment_types import (
    GarmentConstruction,
    PatternEdgeDefinition,
)
from .coordinate_calibration import CoordinateCalibrationReport
from .edge_geometry_reconstruction import (
    PatternEdgeGeometryReconstructor,
    ResolvedPatternEdge,
)
from .reconstruction_types import (
    GarmentReconstruction,
    ObservedFeaturePath,
    GarmentViewReconstruction,
    Point2D,
)

PatternPieceKind = Literal["bodice", "sleeve"]


class PatternGeometryIncompleteError(ValueError):
    """Raised when required panel edges have no geometric evidence."""

    def __init__(self, unresolved_edges: tuple[ResolvedPatternEdge, ...]) -> None:
        self.unresolved_edges = unresolved_edges
        details = "; ".join(
            f"{edge.name}: {edge.reason or 'no observed geometry'}"
            for edge in unresolved_edges
        )
        super().__init__(
            "Cannot reconstruct complete 2D pattern geometry without additional "
            f"edge evidence. Unresolved edges: {details}"
        )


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
    provisional_edges: tuple[str, ...] = ()
    edge_sources: tuple[tuple[str, str], ...] = ()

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

        unknown_provisional = set(self.provisional_edges) - {
            name for name, _ in self.edges
        }
        if unknown_provisional:
            raise ValueError(
                f"Pattern piece '{self.piece_name}' marks unknown provisional edges: "
                f"{sorted(unknown_provisional)}."
            )

        edge_source_names = [name for name, _ in self.edge_sources]
        if len(edge_source_names) != len(set(edge_source_names)):
            raise ValueError(
                f"Pattern piece '{self.piece_name}' has duplicate edge provenance entries."
            )
        unknown_sources = set(edge_source_names) - {name for name, _ in self.edges}
        if unknown_sources:
            raise ValueError(
                f"Pattern piece '{self.piece_name}' has provenance for unknown edges: "
                f"{sorted(unknown_sources)}."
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
    """Build panels from resolved view geometry without inventing hidden seams.

    Every required construction edge must be resolved by image evidence,
    an explicit feature trace, or an explicitly provisional landmark path.
    Front/back paths remain separately named for sewing and validation. A
    preview outline may combine aligned observations, but that display outline
    never replaces the source-view sewing edges.
    """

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
        source_types_by_view: dict[str, str] | None = None,
    ) -> tuple[PatternPieceGeometry, ...]:
        """Return one closed 2D geometry for every configured physical piece."""
        edge_definitions = {edge.name: edge for edge in construction.edges}
        source_types_by_view = source_types_by_view or {}
        source_views = reconstruction.views
        if source_types_by_view.get("back") == "synthetic_estimated":
            # A synthetic back is a construction choice, not an independent
            # observation. Derive each back armhole from the front armhole in
            # the registered back-view coordinate frame. The bodice armhole
            # and sleeve-cap mate then resolve from the exact same path.
            source_views = self._constrain_synthetic_back_armholes(
                source_views,
                calibration=calibration,
            )
        resolved_views = self._share_observed_seam_traces(
            source_views,
            construction,
            edge_definitions,
        )
        resolved_edges = {
            edge.name: self._edge_reconstructor.resolve_edge(
                edge,
                resolved_views[edge.source_view],
            )
            for edge in construction.edges
        }
        unresolved = tuple(
            edge for edge in resolved_edges.values()
            if edge.status == "unresolved"
        )
        if unresolved:
            raise PatternGeometryIncompleteError(unresolved)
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
                        resolved_edges,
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
                        resolved_edges,
                        synthetic_back=(
                            bool(source_types_by_view)
                            and source_types_by_view.get("back") == "synthetic_estimated"
                        ),
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported pattern piece kind '{piece.kind}' for '{piece.name}'."
                )

        return tuple(geometries)

    @classmethod
    def _constrain_synthetic_back_armholes(
        cls,
        views: dict[str, GarmentViewReconstruction],
        *,
        calibration: CoordinateCalibrationReport | None,
    ) -> dict[str, GarmentViewReconstruction]:
        """Construct synthetic back armholes from mirrored front evidence.

        When the normalized back is an exact horizontal flip, prefer the
        already mirrored back-view feature path. The rigid six-landmark
        registration remains a fallback for older callers that provide only
        front-view paths.
        """
        front = views["front"]
        back = views["back"]
        back_paths = dict(back.observed_feature_path_map)

        for side in ("l", "r"):
            front_name = f"front_{'left' if side == 'l' else 'right'}_armhole"
            front_path = front.observed_feature_path_map.get(front_name)
            if front_path is None:
                raise PatternGeometryIncompleteError((
                    ResolvedPatternEdge(
                        name=front_name,
                        piece_name="front_bodice",
                        source_view="front",
                        role="armhole",
                        geometry="curve",
                        geometry_source="construction_inference",
                        status="unresolved",
                        reason="Synthetic back construction requires the front armhole trace.",
                    ),
                ))

            back_name = f"back_{'left' if side == 'l' else 'right'}_armhole"
            back_path = back_paths.get(back_name)
            back_landmarks = back.geometry_landmarks
            if back_path is not None:
                constrained_points = _fit_path_endpoints(
                    back_path.points,
                    (
                        back_landmarks[f"shoulder_{side}"],
                        back_landmarks[f"armpit_{side}"],
                    ),
                )
                back_paths[back_name] = ObservedFeaturePath(
                    name=back_name,
                    points=constrained_points,
                    source=back_path.source,
                    confidence=back_path.confidence,
                    assumption=back_path.assumption,
                )
                continue

            back_to_front, _ = cls._fit_back_to_front(
                side,
                front,
                back,
                calibration=calibration,
            )
            front_to_back = _invert_row_affine_transform(back_to_front)
            constrained_points = _transform_path(front_path.points, front_to_back)
            constrained_points = _fit_path_endpoints(
                constrained_points,
                (
                    back_landmarks[f"shoulder_{side}"],
                    back_landmarks[f"armpit_{side}"],
                ),
            )
            back_paths[back_name] = ObservedFeaturePath(
                name=back_name,
                points=constrained_points,
                source="synthetic_estimate",
                confidence=front_path.confidence,
                assumption=(
                    "Constructed from the front armhole using rigid six-landmark "
                    "registration; not an independent back-view detection."
                ),
            )

        return {
            **views,
            "back": replace(
                back,
                observed_feature_paths=tuple(back_paths.values()),
            ),
        }

    @staticmethod
    def _share_observed_seam_traces(
        views: dict[str, GarmentViewReconstruction],
        construction: GarmentConstruction,
        edge_definitions: dict[str, PatternEdgeDefinition],
    ) -> dict[str, GarmentViewReconstruction]:
        """Share one traced seam path across its two physical pattern edges.

        An armhole seam is one physical curve used by the bodice and sleeve.
        If only one of the paired construction-inference edges is traced,
        reuse that path for its mate. If both are supplied independently,
        retain both so their disagreement remains measurable.
        """

        paths_by_view = {
            view_name: dict(view.observed_feature_path_map)
            for view_name, view in views.items()
        }
        for seam in construction.seams:
            edge_a = edge_definitions[seam.edge_a]
            edge_b = edge_definitions[seam.edge_b]
            if (
                edge_a.geometry_source != "construction_inference"
                or edge_b.geometry_source != "construction_inference"
                or edge_a.source_view != edge_b.source_view
            ):
                continue

            paths = paths_by_view[edge_a.source_view]
            path_a = paths.get(edge_a.name)
            path_b = paths.get(edge_b.name)
            if path_a is not None and path_b is None:
                paths[edge_b.name] = ObservedFeaturePath(
                    name=edge_b.name,
                    points=path_a.points,
                    source=path_a.source,
                    confidence=path_a.confidence,
                )
            elif path_b is not None and path_a is None:
                paths[edge_a.name] = ObservedFeaturePath(
                    name=edge_a.name,
                    points=path_b.points,
                    source=path_b.source,
                    confidence=path_b.confidence,
                )

        return {
            view_name: replace(
                view,
                observed_feature_paths=tuple(paths_by_view[view_name].values()),
            )
            for view_name, view in views.items()
        }

    @staticmethod
    def _edge_points(
        edge_name: str,
        resolved_edges: dict[str, ResolvedPatternEdge],
    ) -> tuple[Point2D, ...]:
        resolved = resolved_edges[edge_name]
        if resolved.status == "unresolved" or len(resolved.points) < 2:
            raise PatternGeometryIncompleteError((resolved,))
        return resolved.points

    def _reconstruct_bodice(
        self,
        piece_name: str,
        view: str,
        edge_definitions: dict[str, PatternEdgeDefinition],
        reconstruction: GarmentReconstruction,
        resolved_edges: dict[str, ResolvedPatternEdge],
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
            name: self._edge_points(name, resolved_edges)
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

        # Keep the source sewing edges untouched, but simplify raster-derived
        # silhouette paths for the closed panel outline. Segmentation contours can
        # contain hundreds of sub-pixel/stair-step points along an otherwise smooth
        # hem. RDP is bounded by a 1 px maximum deviation and preserves endpoints.
        outline = _join_paths(
            tuple(
                (
                    tuple(reversed(_simplify_polyline(paths[name], 1.0)))
                    if reverse
                    else _simplify_polyline(paths[name], 1.0)
                )
                if edge_definitions[name].geometry_source == "silhouette"
                else (tuple(reversed(paths[name])) if reverse else paths[name])
                for name, reverse in outline_order
            ),
            self._MAX_JOIN_GAP_PX,
            piece_name,
        )
        inferred = tuple(
            name for name in edge_names
            if resolved_edges[name].geometry_source == "construction_inference"
        )
        provisional = tuple(
            name for name in edge_names
            if resolved_edges[name].status == "provisional"
        )
        edge_sources = tuple(
            (name, resolved_edges[name].geometry_source)
            for name in edge_names
        )
        return PatternPieceGeometry(
            piece_name=piece_name,
            kind="bodice",
            source_views=(view,),
            coordinate_space=f"{view}_image_pixels",
            outline=outline,
            edges=tuple((name, paths[name]) for name in edge_names),
            inferred_edges=inferred,
            provisional_edges=provisional,
            edge_sources=edge_sources,
        )

    def _reconstruct_sleeve(
        self,
        piece_name: str,
        side: str,
        edge_definitions: dict[str, PatternEdgeDefinition],
        reconstruction: GarmentReconstruction,
        calibration: CoordinateCalibrationReport | None,
        resolved_edges: dict[str, ResolvedPatternEdge],
        *,
        synthetic_back: bool = False,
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
            key: self._edge_points(name, resolved_edges)
            for key, name in edge_names.items()
            if key.startswith("front_")
        }
        back_paths = {
            key: _transform_path(
                self._edge_points(name, resolved_edges),
                transform,
            )
            for key, name in edge_names.items()
            if key.startswith("back_")
        }

        # The profile stores the back cuff and underarm observations in the
        # reverse direction so their sewing paths oppose the front edges.
        back_paths["back_cuff"] = tuple(reversed(back_paths["back_cuff"]))
        back_paths["back_underarm"] = tuple(reversed(back_paths["back_underarm"]))

        if synthetic_back:
            # The synthetic back is already derived in its own normalized
            # back-view frame. Keep its cap observation distinct: the front
            # and back bodice armholes are different sewing curves and must
            # not collapse onto one sleeve boundary. The cap is registered
            # below before it contributes to the closed sleeve outline.
            # The remaining perimeter edges describe the same physical cuff
            # and underarm boundaries in this proxy, so retain the shared
            # front-derived paths for those edges.
            back_paths["back_outline"] = front_paths["front_outline"]
            back_paths["back_cuff"] = front_paths["front_cuff"]
            back_paths["back_underarm"] = front_paths["front_underarm"]

        landmark_names = (
            f"armpit_{side}",
            f"shoulder_{side}",
            f"cuff_{side}",
            f"cuff_{side}_inner",
        )
        aligned_landmarks = {
            name: (
                front.geometry_landmarks[name],
                (
                    _transform_path((back.geometry_landmarks[name],), transform)[0]
                ),
            )
            for name in landmark_names
        }

        back_cap_for_outline = _orient_path_like(
            front_paths["front_cap"],
            back_paths["back_cap"],
        )
        cap = _average_paths(
            front_paths["front_cap"],
            back_cap_for_outline,
            self._SLEEVE_EDGE_SAMPLES,
            _midpoint(*aligned_landmarks[f"armpit_{side}"]),
            _midpoint(*aligned_landmarks[f"shoulder_{side}"]),
        )
        if synthetic_back:
            # These three perimeter paths are explicitly inherited from the
            # front proxy above. Do not re-average them against synthetic-back
            # landmarks: the rigid six-landmark registration can leave those
            # anchors displaced from the inherited front paths, and forcing
            # midpoint endpoints would introduce artificial spikes/folds into
            # an otherwise identical contour. The back sleeve cap remains a
            # separate registered estimate and is handled independently.
            outline_edge = front_paths["front_outline"]
            cuff = front_paths["front_cuff"]
            underarm = front_paths["front_underarm"]
        else:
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

        # The averaged cap is only a candidate for the approximate sleeve
        # outline. When the two source-view curves diverge, their midpoint can
        # fold through the sleeve body. Validate the closed polygon and fall
        # back to either registered source cap rather than accepting a
        # self-intersection. The independently observed front/back sewing
        # edges below are never replaced by this outline-only choice.
        if synthetic_back:
            # A synthetic back is a registered proxy, not a second observation
            # of the physical sleeve cap. Its shoulder/armpit anchors can differ
            # from the front image's actual cap-to-outline junctions. Use the
            # front-observed cap unchanged for the closed preview outline so
            # its endpoints remain coincident with the front outer-edge path.
            # Keep the registered back cap in named_edges below as a distinct,
            # explicitly synthetic sewing estimate.
            cap_candidates = (front_paths["front_cap"],)
        else:
            cap_candidates = (
                cap,
                _average_paths(
                    front_paths["front_cap"],
                    front_paths["front_cap"],
                    self._SLEEVE_EDGE_SAMPLES,
                    _midpoint(*aligned_landmarks[f"armpit_{side}"]),
                    _midpoint(*aligned_landmarks[f"shoulder_{side}"]),
                ),
                _average_paths(
                    back_cap_for_outline,
                    back_cap_for_outline,
                    self._SLEEVE_EDGE_SAMPLES,
                    _midpoint(*aligned_landmarks[f"armpit_{side}"]),
                    _midpoint(*aligned_landmarks[f"shoulder_{side}"]),
                ),
            )
        boundary = None
        for cap_candidate in cap_candidates:
            candidate_boundary = _join_paths(
                (
                    cap_candidate,
                    outline_edge,
                    cuff,
                    tuple(reversed(underarm)),
                ),
                self._MAX_JOIN_GAP_PX,
                piece_name,
            )
            if not _polygon_self_intersects(candidate_boundary):
                boundary = candidate_boundary
                break
        if boundary is None:
            candidate_diagnostics = []
            for candidate_name, cap_candidate in zip(
                ("averaged", "front", "back"), cap_candidates
            ):
                candidate_boundary = _join_paths(
                    (
                        cap_candidate,
                        outline_edge,
                        cuff,
                        tuple(reversed(underarm)),
                    ),
                    self._MAX_JOIN_GAP_PX,
                    piece_name,
                )
                candidate_diagnostics.append({
                    "cap": candidate_name,
                    "point_count": len(candidate_boundary),
                    "area_px2": _polygon_area(candidate_boundary),
                    "intersections": _polygon_intersection_diagnostics(candidate_boundary)[:8],
                })
            component_diagnostics = {
                "landmarks": {
                    name: [list(front_point), list(back_point)]
                    for name, (front_point, back_point) in aligned_landmarks.items()
                },
                "outline_edge": {
                    "start": list(outline_edge[0]),
                    "end": list(outline_edge[-1]),
                    "first_samples": [list(point) for point in outline_edge[:4]],
                    "last_samples": [list(point) for point in outline_edge[-4:]],
                },
                "cuff": {
                    "start": list(cuff[0]),
                    "end": list(cuff[-1]),
                    "first_samples": [list(point) for point in cuff[:4]],
                    "last_samples": [list(point) for point in cuff[-4:]],
                },
                "underarm": {
                    "start": list(underarm[0]),
                    "end": list(underarm[-1]),
                    "first_samples": [list(point) for point in underarm[:4]],
                    "last_samples": [list(point) for point in underarm[-4:]],
                },
                "front_outline_source": front_paths["front_outline"][:2] + front_paths["front_outline"][-2:],
                "front_cuff_source": front_paths["front_cuff"][:2] + front_paths["front_cuff"][-2:],
            }
            raise ValueError(
                f"Cannot form a simple sleeve outline for '{piece_name}'. "
                f"Boundary intersection diagnostics: {candidate_diagnostics}; "
                f"component diagnostics: {component_diagnostics}"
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
        piece_edge_names = tuple(edge_names.values())
        inferred = tuple(
            name for name in piece_edge_names
            if resolved_edges[name].geometry_source == "construction_inference"
        )
        provisional = tuple(
            name for name in piece_edge_names
            if resolved_edges[name].status == "provisional"
        )
        edge_sources = tuple(
            (name, resolved_edges[name].geometry_source)
            for name in piece_edge_names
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
            provisional_edges=provisional,
            edge_sources=edge_sources,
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

def _invert_row_affine_transform(transform: np.ndarray) -> np.ndarray:
    """Invert a 3x2 row-vector affine transform without introducing shear."""
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = transform[:2, :]
    matrix[2, :2] = transform[2, :]
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Cannot invert a non-finite affine transform.")
    if abs(float(np.linalg.det(matrix))) <= 1e-12:
        raise ValueError("Cannot invert a singular affine transform.")
    inverse = np.linalg.inv(matrix)
    return inverse[:, :2]


def _fit_path_endpoints(
    points: tuple[Point2D, ...],
    endpoints: tuple[Point2D, Point2D],
) -> tuple[Point2D, ...]:
    """Smoothly fit a synthetic curve onto its declared endpoint anchors."""
    values = np.asarray(points, dtype=np.float64)
    if len(values) < 2:
        raise ValueError("Endpoint fitting requires at least two path points.")
    lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total <= 1e-12:
        raise ValueError("Endpoint fitting requires a non-degenerate path.")
    t = cumulative / total
    start_weight = (1.0 - t) ** 2 * (1.0 + 2.0 * t)
    end_weight = t ** 2 * (3.0 - 2.0 * t)
    start_delta = np.asarray(endpoints[0], dtype=np.float64) - values[0]
    end_delta = np.asarray(endpoints[1], dtype=np.float64) - values[-1]
    fitted = values + start_weight[:, None] * start_delta + end_weight[:, None] * end_delta
    fitted[0] = endpoints[0]
    fitted[-1] = endpoints[1]
    return tuple((float(x), float(y)) for x, y in fitted)

def _transform_path(
    points: tuple[Point2D, ...],
    transform: np.ndarray,
) -> tuple[Point2D, ...]:
    values = np.asarray(points, dtype=np.float64)
    design = np.column_stack((values, np.ones(len(values))))
    mapped = design @ transform
    return tuple((float(x), float(y)) for x, y in mapped)


def _orient_path_like(
    reference: tuple[Point2D, ...],
    candidate: tuple[Point2D, ...],
) -> tuple[Point2D, ...]:
    """Orient a corresponding path to minimize endpoint registration error."""
    direct = (
        hypot(reference[0][0] - candidate[0][0], reference[0][1] - candidate[0][1])
        + hypot(reference[-1][0] - candidate[-1][0], reference[-1][1] - candidate[-1][1])
    )
    reversed_candidate = tuple(reversed(candidate))
    reverse = (
        hypot(reference[0][0] - reversed_candidate[0][0], reference[0][1] - reversed_candidate[0][1])
        + hypot(reference[-1][0] - reversed_candidate[-1][0], reference[-1][1] - reversed_candidate[-1][1])
    )
    return reversed_candidate if reverse < direct else candidate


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
    previous_path_index = -1
    for path_index, path in enumerate(paths):
        if len(path) < 2:
            raise ValueError(f"Pattern piece '{piece_name}' contains an incomplete edge.")
        if joined:
            previous_endpoint = joined[-1]
            next_endpoint = path[0]
            gap = hypot(
                previous_endpoint[0] - next_endpoint[0],
                previous_endpoint[1] - next_endpoint[1],
            )
            if gap > maximum_gap:
                raise ValueError(
                    f"Pattern piece '{piece_name}' has a {gap:.1f}px gap "
                    f"between boundary path {previous_path_index} and {path_index}; "
                    f"endpoints {previous_endpoint} -> {next_endpoint}."
                )
            joined.extend(path[1:])
        else:
            joined.extend(path)
        previous_path_index = path_index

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


def _simplify_polyline(
    points: tuple[Point2D, ...],
    maximum_deviation: float,
) -> tuple[Point2D, ...]:
    """Simplify a polyline with iterative Ramer-Douglas-Peucker.

    The endpoints are preserved and every removed point is within the requested
    perpendicular-distance bound of the retained segment. This is for display/
    triangulation outlines only; named sewing edges keep their original samples.
    """
    if maximum_deviation < 0:
        raise ValueError("Maximum polyline deviation cannot be negative.")
    if len(points) <= 2 or maximum_deviation == 0:
        return points

    def distance_to_segment(point: Point2D, start: Point2D, end: Point2D) -> float:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        denominator = dx * dx + dy * dy
        if denominator <= 1e-12:
            return hypot(point[0] - start[0], point[1] - start[1])
        ratio = max(
            0.0,
            min(
                1.0,
                ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy)
                / denominator,
            ),
        )
        projection = (start[0] + ratio * dx, start[1] + ratio * dy)
        return hypot(point[0] - projection[0], point[1] - projection[1])

    retained = {0, len(points) - 1}
    pending = [(0, len(points) - 1)]
    while pending:
        start_index, end_index = pending.pop()
        start = points[start_index]
        end = points[end_index]
        maximum_distance = -1.0
        maximum_index = -1
        for index in range(start_index + 1, end_index):
            distance = distance_to_segment(points[index], start, end)
            if distance > maximum_distance:
                maximum_distance = distance
                maximum_index = index
        if maximum_distance > maximum_deviation and maximum_index >= 0:
            retained.add(maximum_index)
            pending.append((start_index, maximum_index))
            pending.append((maximum_index, end_index))

    return tuple(points[index] for index in sorted(retained))


def _midpoint(first: Point2D, second: Point2D) -> Point2D:
    return (
        (first[0] + second[0]) / 2.0,
        (first[1] + second[1]) / 2.0,
    )


def _polygon_intersection_diagnostics(
    points: tuple[Point2D, ...],
    tolerance: float = 1e-9,
) -> list[dict[str, object]]:
    """Return non-adjacent crossing edge indices and their endpoint coordinates."""
    count = len(points)
    found: list[dict[str, object]] = []
    for first_index in range(count):
        a, b = points[first_index], points[(first_index + 1) % count]
        for second_index in range(first_index + 1, count):
            if second_index == first_index + 1:
                continue
            if first_index == 0 and second_index == count - 1:
                continue
            c, d = points[second_index], points[(second_index + 1) % count]
            if _segments_intersect(a, b, c, d, tolerance):
                found.append({
                    "segments": [first_index, second_index],
                    "a": [round(a[0], 2), round(a[1], 2)],
                    "b": [round(b[0], 2), round(b[1], 2)],
                    "c": [round(c[0], 2), round(c[1], 2)],
                    "d": [round(d[0], 2), round(d[1], 2)],
                })
    return found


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
