"""Data structures for physical 2D garment sewing patterns.

These types are deliberately separate from ``GarmentProfile``:
- GarmentProfile describes reusable garment construction rules and image views.
- GarmentPattern stores the actual 2D pattern geometry generated for one garment.

All point coordinates are physical pattern coordinates in ``unit`` (not image pixels).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose, isfinite
from typing import Literal, TypeAlias


Point2D: TypeAlias = tuple[float, float]
PatternUnit: TypeAlias = Literal["mm", "cm", "m", "in"]
CurveType: TypeAlias = Literal["line", "quadratic_bezier", "cubic_bezier", "polyline"]


@dataclass(frozen=True)
class PatternEdge:
    """One ordered geometric edge of a physical pattern piece."""

    name: str
    start: Point2D
    end: Point2D
    curve_type: CurveType = "line"
    control_points: tuple[Point2D, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Pattern edge name cannot be empty.")

        if self.curve_type == "polyline":
            if len(self.control_points) < 2:
                raise ValueError(
                    f"Polyline edge '{self.name}' requires at least "
                    "two intermediate points."
                )
        else:
            expected_controls = {
                "line": 0,
                "quadratic_bezier": 1,
                "cubic_bezier": 2,
            }[self.curve_type]
            if len(self.control_points) != expected_controls:
                raise ValueError(
                    f"{self.curve_type} edge '{self.name}' requires "
                    f"{expected_controls} control point(s); "
                    f"received {len(self.control_points)}."
                )

        for point in (self.start, *self.control_points, self.end):
            if len(point) != 2 or not all(isfinite(value) for value in point):
                raise ValueError(
                    f"Edge '{self.name}' contains an invalid 2D point: {point}."
                )


@dataclass(frozen=True)
class PatternPiece:
    """A single physical fabric piece, such as front bodice or sleeve.

    ``boundary`` must follow the piece perimeter in order and form a closed loop.
    ``landmarks`` stores named construction points in the same physical units.
    ``cut_quantity`` indicates how many copies are cut from the fabric.
    """

    name: str
    boundary: tuple[PatternEdge, ...]
    landmarks: dict[str, Point2D] = field(default_factory=dict)
    cut_quantity: int = 1
    # boundary remains the stitch-line perimeter; cut_boundary includes allowances.
    cut_boundary: tuple[Point2D, ...] = ()
    seam_allowances: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Pattern piece name cannot be empty.")
        if not self.boundary:
            raise ValueError(f"Pattern piece '{self.name}' has no boundary edges.")
        if self.cut_quantity < 1:
            raise ValueError("cut_quantity must be at least 1.")

        edge_names = [edge.name for edge in self.boundary]
        if len(edge_names) != len(set(edge_names)):
            raise ValueError(f"Pattern piece '{self.name}' has duplicate edge names.")

        for current, following in zip(
            self.boundary,
            (*self.boundary[1:], self.boundary[0]),
        ):
            if not (
                isclose(current.end[0], following.start[0], abs_tol=1e-6)
                and isclose(current.end[1], following.start[1], abs_tol=1e-6)
            ):
                raise ValueError(
                    f"Boundary of '{self.name}' is not connected between "
                    f"'{current.name}' and '{following.name}'."
                )

        unknown_allowance_edges = set(self.seam_allowances) - set(edge_names)
        if unknown_allowance_edges:
            raise ValueError(
                f"Pattern piece '{self.name}' has seam allowances for unknown "
                f"edges: {sorted(unknown_allowance_edges)}."
            )

        for edge_name, allowance in self.seam_allowances.items():
            if not isfinite(allowance) or allowance < 0:
                raise ValueError(
                    f"Seam allowance for '{edge_name}' on '{self.name}' "
                    "must be a finite, non-negative number."
                )

        if self.cut_boundary:
            if len(self.cut_boundary) < 4:
                raise ValueError(
                    f"Cut boundary for '{self.name}' must contain at least "
                    "three vertices and a closing point."
                )
            for point in self.cut_boundary:
                if len(point) != 2 or not all(isfinite(value) for value in point):
                    raise ValueError(
                        f"Cut boundary for '{self.name}' contains an invalid "
                        f"2D point: {point}."
                    )
            if not (
                isclose(self.cut_boundary[0][0], self.cut_boundary[-1][0], abs_tol=1e-6)
                and isclose(self.cut_boundary[0][1], self.cut_boundary[-1][1], abs_tol=1e-6)
            ):
                raise ValueError(f"Cut boundary for '{self.name}' is not closed.")

        for landmark_name, point in self.landmarks.items():
            if not landmark_name:
                raise ValueError("Pattern landmark names cannot be empty.")
            if len(point) != 2 or not all(isfinite(value) for value in point):
                raise ValueError(
                    f"Pattern landmark '{landmark_name}' has invalid point {point}."
                )


@dataclass(frozen=True)
class PatternEdgeRef:
    """Reference to an edge on a named pattern piece."""

    piece_name: str
    edge_name: str


@dataclass(frozen=True)
class PatternSeam:
    """Two pattern edges that must be sewn together.

    Set ``reverse_b=True`` when the second edge must be traversed in the
    opposite direction to match the first edge's endpoints.
    """

    name: str
    edge_a: PatternEdgeRef
    edge_b: PatternEdgeRef
    reverse_b: bool = False


@dataclass(frozen=True)
class PatternOpening:
    """A perimeter edge that must remain unsewn, such as a neckline or hem."""

    name: str
    edge: PatternEdgeRef


@dataclass(frozen=True)
class GarmentPattern:
    """Generated 2D sewing pattern for one garment instance."""

    profile_name: str
    pieces: tuple[PatternPiece, ...]
    seams: tuple[PatternSeam, ...]
    openings: tuple[PatternOpening, ...]
    unit: PatternUnit = "cm"

    def __post_init__(self) -> None:
        if not self.profile_name:
            raise ValueError("profile_name cannot be empty.")
        if not self.pieces:
            raise ValueError("A garment pattern must contain at least one piece.")

        piece_map = {piece.name: piece for piece in self.pieces}
        if len(piece_map) != len(self.pieces):
            raise ValueError("Garment pattern contains duplicate piece names.")

        def validate_edge_ref(ref: PatternEdgeRef) -> None:
            piece = piece_map.get(ref.piece_name)
            if piece is None:
                raise ValueError(f"Unknown pattern piece: {ref.piece_name}.")
            if ref.edge_name not in {edge.name for edge in piece.boundary}:
                raise ValueError(
                    f"Unknown edge '{ref.edge_name}' on piece '{ref.piece_name}'."
                )

        assigned_edges: set[tuple[str, str]] = set()

        for seam in self.seams:
            if not seam.name:
                raise ValueError("Pattern seam name cannot be empty.")
            if seam.edge_a == seam.edge_b:
                raise ValueError(f"Seam '{seam.name}' cannot join an edge to itself.")

            for ref in (seam.edge_a, seam.edge_b):
                validate_edge_ref(ref)
                key = (ref.piece_name, ref.edge_name)
                if key in assigned_edges:
                    raise ValueError(
                        f"Pattern edge {key} is assigned to more than one seam/opening."
                    )
                assigned_edges.add(key)

        for opening in self.openings:
            if not opening.name:
                raise ValueError("Pattern opening name cannot be empty.")
            validate_edge_ref(opening.edge)
            key = (opening.edge.piece_name, opening.edge.edge_name)
            if key in assigned_edges:
                raise ValueError(
                    f"Pattern edge {key} is assigned to more than one seam/opening."
                )
            assigned_edges.add(key)


__all__ = [
    "Point2D",
    "PatternUnit",
    "CurveType",
    "PatternEdge",
    "PatternPiece",
    "PatternEdgeRef",
    "PatternSeam",
    "PatternOpening",
    "GarmentPattern",
]
