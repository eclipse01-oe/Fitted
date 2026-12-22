"""Assemble the image-guided four-panel pattern on an HMR2 mannequin in Blender.

The input is the image-guided pattern JSON produced by scripts/build_garment_pattern.py.
Panel outlines define the mesh perimeter; named sewing-edge paths are independently
projected onto those outlines and then connected using the profile's seam topology.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.garment.pattern.panel_boundary_projection import project_edges_to_outline


def _load_xl_assembly_helpers():
    helper_path = Path(__file__).with_name("assemble_mens_xl_shirt.py")
    spec = importlib.util.spec_from_file_location(
        "_fitted_existing_assembly_helpers",
        helper_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared Blender helpers from {helper_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_helpers = _load_xl_assembly_helpers()
BodySurface = _helpers.BodySurface
transform_metadata_vertices = _helpers.transform_metadata_vertices
import_obj = _helpers.import_obj
validate_mannequin_mesh = _helpers.validate_mannequin_mesh
orient_edge_pair = _helpers.orient_edge_pair
horizontal_bounds = _helpers.horizontal_bounds
place_shoulder_seam = _helpers.place_shoulder_seam
align_body_seams = _helpers.align_body_seams
align_sleeve_underarm_seam = _helpers.align_sleeve_underarm_seam
map_sleeve_vertices = _helpers.map_sleeve_vertices
build_sleeve_cap_profile = _helpers.build_sleeve_cap_profile
interpolate_scalar = _helpers.interpolate_scalar
rebuild_panel_edge_vertices = _helpers.rebuild_panel_edge_vertices
create_material = _helpers.create_material
export_obj = _helpers.export_obj


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Sew and drape the image-guided four-panel garment."
    )
    parser.add_argument("--mannequin", required=True, help="Physical Y-up mannequin OBJ in metres.")
    parser.add_argument("--metadata", required=True, help="Matching HMR2 metadata JSON.")
    parser.add_argument("--pattern", required=True, help="Image-guided four-panel pattern JSON in mm.")
    parser.add_argument("--segments", default="models/hmr2/data/smpl_vert_seg.json")
    parser.add_argument("--output", required=True, help="Draped garment OBJ output path.")
    parser.add_argument("--blend-output", help="Optional Blender scene output path.")
    parser.add_argument("--report-output", help="Optional assembly report JSON path.")
    parser.add_argument("--frames", type=int, default=28)
    parser.add_argument("--gravity-scale", type=float, default=0.0)
    parser.add_argument("--sewing-force", type=float, default=30.0)
    parser.add_argument("--collision-distance", type=float, default=0.006)
    parser.add_argument("--surface-clearance", type=float, default=0.014)
    parser.add_argument("--edge-snap-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--seam-length-tolerance", type=float, default=0.15)
    parser.add_argument("--subdivision-cuts", type=int, default=2)
    parser.add_argument("--no-simulate", action="store_true")
    parser.add_argument(
        "--visual-preview-only",
        action="store_true",
        help=(
            "Export a smooth visual preview even when open-boundary topology "
            "checks fail. Requires --no-simulate; this is not a validated garment."
        ),
    )
    parser.add_argument(
        "--confirm-pattern-review",
        action="store_true",
        help="Confirm that the 2D panel outlines and sewing paths were visually reviewed.",
    )
    args = parser.parse_args(argv)

    if args.frames < 1:
        parser.error("--frames must be at least 1.")
    if args.gravity_scale < 0:
        parser.error("--gravity-scale cannot be negative.")
    if args.sewing_force <= 0:
        parser.error("--sewing-force must be positive.")
    if args.collision_distance <= 0 or args.surface_clearance < 0:
        parser.error("Collision distance must be positive and clearance non-negative.")
    if args.edge_snap_tolerance_mm <= 0:
        parser.error("--edge-snap-tolerance-mm must be positive.")
    if not 0 <= args.seam_length_tolerance < 1:
        parser.error("--seam-length-tolerance must be in [0, 1).")
    if not 0 <= args.subdivision_cuts <= 3:
        parser.error("--subdivision-cuts must be between 0 and 3.")
    if args.visual_preview_only and not args.no_simulate:
        parser.error("--visual-preview-only requires --no-simulate.")
    return args


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return document


def polyline_length(points: list[list[float]]) -> float:
    return sum(
        math.hypot(
            float(b[0]) - float(a[0]),
            float(b[1]) - float(a[1]),
        )
        for a, b in zip(points[:-1], points[1:])
    )


def resample_polyline(
    points: list[list[float]],
    count: int,
) -> list[tuple[float, float]]:
    if len(points) < 2 or count < 2:
        raise ValueError("An edge requires at least two source and output points.")
    source = [(float(point[0]), float(point[1])) for point in points]
    cumulative = [0.0]
    for a, b in zip(source[:-1], source[1:]):
        cumulative.append(
            cumulative[-1] + math.hypot(b[0] - a[0], b[1] - a[1])
        )
    total = cumulative[-1]
    if total <= 1e-8:
        raise ValueError("Cannot resample a zero-length edge.")

    result: list[tuple[float, float]] = []
    segment = 0
    for sample_index in range(count):
        target = total * sample_index / (count - 1)
        while segment < len(cumulative) - 2 and cumulative[segment + 1] < target:
            segment += 1
        segment_start = cumulative[segment]
        segment_end = cumulative[segment + 1]
        factor = (
            0.0
            if segment_end - segment_start <= 1e-10
            else (target - segment_start) / (segment_end - segment_start)
        )
        a, b = source[segment], source[segment + 1]
        result.append((
            a[0] + (b[0] - a[0]) * factor,
            a[1] + (b[1] - a[1]) * factor,
        ))
    return result


def _edge_lookup(document: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    lookup = {}
    for piece in document.get("pieces", []):
        for edge in piece.get("edges", []):
            key = (piece["name"], edge["name"])
            if key in lookup:
                raise ValueError(f"Duplicate pattern edge: {key}.")
            lookup[key] = edge
    return lookup


def _seam_length_mm(edge: dict[str, Any]) -> float:
    return polyline_length(edge["points"])


def _build_edge_counts(
    document: dict[str, Any],
    seam_tolerance: float,
) -> tuple[dict[tuple[str, str], int], list[dict[str, Any]]]:
    lookup = _edge_lookup(document)
    counts: dict[tuple[str, str], int] = {}
    seam_checks = []

    for seam in document.get("seams", []):
        key_a = (seam["edge_a"]["piece"], seam["edge_a"]["name"])
        key_b = (seam["edge_b"]["piece"], seam["edge_b"]["name"])
        if key_a not in lookup or key_b not in lookup:
            raise ValueError(f"Seam {seam.get('name')} references a missing edge.")
        edge_a, edge_b = lookup[key_a], lookup[key_b]
        length_a = _seam_length_mm(edge_a)
        length_b = _seam_length_mm(edge_b)
        if length_a <= 1e-6 or length_b <= 1e-6:
            raise ValueError(f"Seam {seam.get('name')} contains a zero-length edge.")
        mean_length = (length_a + length_b) / 2.0
        difference = abs(length_a - length_b) / mean_length
        seam_checks.append({
            "name": seam["name"],
            "type": seam["type"],
            "edge_a": key_a,
            "edge_b": key_b,
            "length_a_mm": length_a,
            "length_b_mm": length_b,
            "relative_difference": difference,
            "status": "within_tolerance" if difference <= seam_tolerance else "mismatch",
        })
        if difference > seam_tolerance:
            raise ValueError(
                f"Sewing edges for {seam['name']} differ by {difference:.1%}; "
                f"limit is {seam_tolerance:.1%}."
            )
        count = max(
            24,
            len(edge_a["points"]),
            len(edge_b["points"]),
            int(math.ceil(max(length_a, length_b) / 9.0)) + 1,
        )
        counts[key_a] = count
        counts[key_b] = count

    for piece in document.get("pieces", []):
        for edge in piece.get("edges", []):
            key = (piece["name"], edge["name"])
            if key not in counts:
                length = _seam_length_mm(edge)
                counts[key] = max(
                    16,
                    len(edge["points"]),
                    int(math.ceil(length / 14.0)) + 1,
                )

    return counts, seam_checks


_SEWN_ROLES = {
    "shoulder_seam", "armhole", "side_seam", "sleeve_cap", "underarm_seam",
}


def _keep_only_seam_samples(
    polygon: list[tuple[float, float]],
    edge_xy: dict[str, list[tuple[float, float]]],
    sewn_edges: list[str],
) -> list[tuple[float, float]]:
    """Drop outline vertices that fall between two consecutive seam samples.

    Both sides of a seam get the same number of samples. Any extra outline
    vertex on one side has no partner, so welding would leave a slit there.
    """
    size = len(polygon)

    def index_of(point):
        return min(range(size), key=lambda i: math.dist(polygon[i], point))

    def between(start, end):
        inside = []
        i = (start + 1) % size
        while i != end:
            inside.append(i)
            i = (i + 1) % size
        path = [start, *inside, end]
        length = sum(math.dist(polygon[a], polygon[b]) for a, b in zip(path, path[1:]))
        return inside, length

    dropped: set[int] = set()
    for name in sewn_edges:
        indices = [index_of(point) for point in edge_xy[name]]
        for first, second in zip(indices, indices[1:]):
            if first != second:
                dropped.update(min(
                    between(first, second), between(second, first),
                    key=lambda item: item[1],
                )[0])
    samples = {index_of(point) for points in edge_xy.values() for point in points}
    return [p for i, p in enumerate(polygon) if i not in dropped - samples]


def _triangulate_panel(
    polygon: list[tuple[float, float]],
    spacing_mm: float,
) -> tuple[list[tuple[float, float]], list[list[int]]]:
    """Constrained Delaunay triangulation with evenly spaced interior points.

    The polygon points come first in the result and no boundary point is added,
    so seam samples keep their positions and counts.
    """
    size = len(polygon)
    boundary = [Vector(point) for point in polygon]
    edges = [(i, (i + 1) % size) for i in range(size)]

    def clear_of_boundary(x: float, y: float) -> bool:
        inside = False
        for i, j in edges:
            a, b = boundary[i], boundary[j]
            if (a.y > y) != (b.y > y):
                if x < a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y):
                    inside = not inside
            span = b - a
            along = 0.0
            if span.length_squared > 0:
                along = max(0.0, min(1.0, (Vector((x, y)) - a).dot(span) / span.length_squared))
            if (Vector((x, y)) - (a + span * along)).length < spacing_mm * 0.5:
                return False
        return inside

    xs, ys = [p.x for p in boundary], [p.y for p in boundary]
    row_height = spacing_mm * math.sqrt(3.0) / 2.0
    interior = []
    for row in range(1, int((max(ys) - min(ys)) / row_height) + 1):
        y = min(ys) + row * row_height
        x = min(xs) + (row % 2) * spacing_mm / 2.0
        while x < max(xs):
            if clear_of_boundary(x, y):
                interior.append(Vector((x, y)))
            x += spacing_mm

    # Output type 1 keeps only the triangles inside the constraint polygon.
    points, _, faces, *_ = delaunay_2d_cdt(
        boundary + interior, edges, [], 1, 1e-6
    )
    if len(points) != size + len(interior):
        raise ValueError(
            "Panel triangulation merged or added points; check the outline for "
            "duplicate points or crossing edges."
        )
    return [(point.x, point.y) for point in points], [list(face) for face in faces]


def _build_projected_panel(
    bm: bmesh.types.BMesh,
    piece: dict[str, Any],
    panel_id: int,
    edge_counts: dict[tuple[str, str], int],
    xy_layer: Any,
    panel_layer: Any,
    snap_tolerance_mm: float,
    spacing_mm: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    piece_edges = piece.get("edges", [])

    # Outer sleeve observations already contribute to the averaged closed
    # outline. They are not independent sewing guides.
    source_edges = {
        edge["name"]: resample_polyline(
            edge["points"],
            edge_counts[(piece["name"], edge["name"])],
        )
        for edge in piece_edges
        if edge.get("role") not in {"outer_sleeve_outline", "cuff"}
    }

    # Sleeves must be full unfolded pieces: each cuff half and underarm edge
    # is a separate part of the boundary and must not be averaged together.
    if piece.get("kind") == "sleeve":
        if not piece.get("unfolded"):
            raise ValueError(
                f"Sleeve '{piece['name']}' is a folded half piece. Regenerate the "
                "pattern, or run: python -m app.garment.pattern.sleeve_unfold FILE"
            )
        source_edges.update({
            edge["name"]: resample_polyline(
                edge["points"], edge_counts[(piece["name"], edge["name"])]
            )
            for edge in piece_edges
            if edge.get("role") == "cuff"
        })

    projected = project_edges_to_outline(
        piece["outline"],
        source_edges,
        max_distance_mm=snap_tolerance_mm,
    )

    polygon = list(projected.outline)
    edge_xy = {
        name: list(points)
        for name, points in projected.edge_points.items()
    }
    polygon = _keep_only_seam_samples(
        polygon,
        edge_xy,
        [e["name"] for e in piece_edges if e.get("role") in _SEWN_ROLES],
    )
    points, faces = _triangulate_panel(polygon, spacing_mm)
    panel_verts = []
    for x_mm, y_mm in points:
        vertex = bm.verts.new(Vector((x_mm / 1000.0, y_mm / 1000.0, 0.0)))
        vertex[xy_layer] = Vector((x_mm, y_mm, 0.0))
        vertex[panel_layer] = panel_id
        panel_verts.append(vertex)

    try:
        for face in faces:
            bm.faces.new([panel_verts[index] for index in face])
    except ValueError as exc:
        raise ValueError(
            f"Could not build the mesh for pattern piece '{piece['name']}': {exc}"
        ) from exc

    panel = {
        "name": piece["name"],
        "source_piece": piece["name"],
        "kind": piece["kind"],
        "panel_id": panel_id,
        "polygon": polygon,
        "edge_xy": edge_xy,
        "edge_verts": {},
        "mirror_x": False,
        "edge_roles": {
            edge["name"]: edge["role"]
            for edge in piece.get("edges", [])
        },
        "edge_source_views": {
            edge["name"]: (
                edge.get("provenance", {}).get("source_view")
                or (
                    "front" if "_front_" in edge["name"]
                    else "back" if "_back_" in edge["name"]
                    else None
                )
            )
            for edge in piece.get("edges", [])
        },
    }
    diagnostics = {
        name: {
            "max_distance_mm": item.max_distance_mm,
            "mean_distance_mm": item.mean_distance_mm,
            "backtrack_fraction": item.backtrack_fraction,
            "direction": item.direction,
            "projected_length_mm": item.projected_length_mm,
        }
        for name, item in projected.diagnostics.items()
    }
    return panel, diagnostics


def _edge_vertices(
    panels: dict[str, dict[str, Any]],
    edge_ref: dict[str, str],
) -> list[bmesh.types.BMVert]:
    piece_name, edge_name = edge_ref["piece"], edge_ref["name"]
    try:
        return panels[piece_name]["edge_verts"][edge_name]
    except KeyError as exc:
        raise ValueError(
            f"Pattern seam references unavailable edge {piece_name}.{edge_name}."
        ) from exc


def _deduplicate_vertices(
    vertices: list[bmesh.types.BMVert],
) -> list[bmesh.types.BMVert]:
    seen = set()
    result = []
    for vertex in vertices:
        if vertex.index not in seen:
            seen.add(vertex.index)
            result.append(vertex)
    return result


def _role_edges(
    panel: dict[str, Any],
    role: str,
) -> list[str]:
    return sorted(
        name for name, edge_role in panel["edge_roles"].items()
        if edge_role == role
    )


RELAX_ITERATIONS = 1200


def _ellipse_point(
    half_width: float, half_depth: float, fraction: float,
) -> tuple[float, float]:
    """Return (x, depth) at an arc-length fraction of a half ellipse.

    Fraction 0 is the negative-x side, 0.5 the centre line, 1 the positive-x side.
    """
    steps = 180
    points = [
        (-half_width * math.cos(math.pi * i / steps),
         half_depth * math.sin(math.pi * i / steps))
        for i in range(steps + 1)
    ]
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(a, b))
    target = max(0.0, min(1.0, fraction)) * lengths[-1]
    for i in range(1, len(points)):
        if lengths[i] >= target:
            t = (target - lengths[i - 1]) / max(lengths[i] - lengths[i - 1], 1e-12)
            a, b = points[i - 1], points[i]
            return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
    return points[-1]


def _place_bodices(
    bm: bmesh.types.BMesh,
    panels: dict[str, dict[str, Any]],
    xy_layer: Any,
    panel_layer: Any,
    body: Any,
) -> dict[str, Vector]:
    """Wrap both bodices on a smooth tube that keeps the pattern's own lengths.

    Below the armpit each row is an ellipse, shaped like the torso, whose
    perimeter is the combined flat width of front and back (never smaller than
    the body). Above it the cloth blends up to the shoulder seam and neckline.
    Returns the outer end of each shoulder seam, keyed by body side.
    """
    info = {}
    for name in ("front_bodice", "back_bodice"):
        panel = panels[name]
        edges, roles = panel["edge_xy"], panel["edge_roles"]
        by_role = lambda role: [edges[n] for n, r in roles.items() if r == role]
        neck = by_role("neckline")[0]
        ends = sorted((neck[0], neck[-1]))
        center = (ends[0][0] + ends[1][0]) / 2.0
        neck_y = (ends[0][1] + ends[1][1]) / 2.0
        shoulders = by_role("shoulder_seam")
        length = sum(math.dist(e[0], e[-1]) for e in shoulders) / len(shoulders)
        tips = [max((e[0], e[-1]), key=lambda q: abs(q[0] - center)) for e in shoulders]
        info[name] = {
            "center": center,
            "neck_y": neck_y,
            "neck_half": (ends[1][0] - ends[0][0]) / 2.0,
            "tip_half": sum(abs(t[0] - center) for t in tips) / len(tips),
            "tip_y": sum(t[1] for t in tips) / len(tips),
            "shoulder_length": length,
            "armpit_y": sum(
                max(q[1] for q in e) for e in by_role("armhole")
            ) / 2.0,
            "hem_y": max(q[1] for q in panel["polygon"]),
        }

    length = sum(i["shoulder_length"] for i in info.values()) / 2.0 / 1000.0
    neck_points = body.neck_side_points
    shoulder_tips = {}
    for side in ("left", "right"):
        direction = body.shoulder_surface_points[side] - neck_points[side]
        shoulder_tips[side] = neck_points[side] + direction.normalized() * length

    anchor_y = (neck_points["left"].y + neck_points["right"].y) / 2.0
    anchor_z = (neck_points["left"].z + neck_points["right"].z) / 2.0
    neck_depth = (neck_points["left"] - neck_points["right"]).length / 2.0

    def width(name: str, y_mm: float) -> tuple[float, float]:
        return horizontal_bounds(panels[name]["polygon"], y_mm)

    def tube(name: str, x_mm: float, y_mm: float, sign: int) -> Vector:
        own = info[name]
        other_name = "back_bodice" if name == "front_bodice" else "front_bodice"
        other = info[other_name]
        down = (y_mm - own["armpit_y"]) / max(own["hem_y"] - own["armpit_y"], 1.0)
        down = max(0.0, min(0.98, down))
        # Sample just below the armpit so the armhole curve does not narrow it.
        row = own["armpit_y"] + 2.0 + down * (own["hem_y"] - own["armpit_y"] - 2.0)
        other_row = other["armpit_y"] + 2.0 + down * (
            other["hem_y"] - other["armpit_y"] - 2.0
        )
        low, high = width(name, row)
        other_low, other_high = width(other_name, other_row)
        circumference = (high - low + other_high - other_low) / 1000.0

        world_y = anchor_y - (y_mm - own["neck_y"]) / 1000.0
        radius_x, z_front, z_back = body.profile_at(world_y)
        a = radius_x + body.clearance
        b = max((z_front - z_back) / 2.0, 0.035) + body.clearance
        perimeter = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
        scale = max(circumference / perimeter, 1.0)
        x, depth = _ellipse_point(
            a * scale, b * scale, (x_mm - low) / max(high - low, 1.0)
        )
        return Vector((body.center_x + x, world_y, (z_front + z_back) / 2.0 + sign * depth))

    for vertex in bm.verts:
        panel_id = vertex[panel_layer]
        if panel_id not in (0, 1):
            continue
        name = "front_bodice" if panel_id == 0 else "back_bodice"
        sign = 1 if panel_id == 0 else -1
        own = info[name]
        x_mm, y_mm = float(vertex[xy_layer].x), float(vertex[xy_layer].y)
        if y_mm >= own["armpit_y"]:
            vertex.co = tube(name, x_mm, y_mm, sign)
            continue

        offset = x_mm - own["center"]
        side = "right" if offset < 0 else "left"
        reach = abs(offset)
        if reach <= own["neck_half"]:
            # Neckline: from the shoulder-seam neck point round the neck.
            ratio = offset / max(own["neck_half"], 1.0)
            top = neck_points["right"].lerp(neck_points["left"], (ratio + 1.0) / 2.0)
            top.z = anchor_z + sign * neck_depth * math.sqrt(max(0.0, 1.0 - ratio * ratio))
            top_y_mm = own["neck_y"]
        else:
            along = min(1.0, (reach - own["neck_half"])
                        / max(own["tip_half"] - own["neck_half"], 1.0))
            top = neck_points[side].lerp(shoulder_tips[side], along)
            top_y_mm = own["neck_y"] + along * (own["tip_y"] - own["neck_y"])
        bottom = tube(name, x_mm, own["armpit_y"], sign)
        t = (y_mm - top_y_mm) / max(own["armpit_y"] - top_y_mm, 1.0)
        t = max(0.0, min(1.0, t))
        point = top.lerp(bottom, t)
        point.z = top.z + (bottom.z - top.z) * math.sin(t * math.pi / 2.0)
        vertex.co = point

    return shoulder_tips


def _relax_to_pattern(
    bm: bmesh.types.BMesh,
    rest_layer: Any,
    body: Any,
    iterations: int,
) -> None:
    """Pull edges back toward their flat lengths without entering the body.

    Deterministic position-based relaxation: welded seam vertices are single
    vertices here, so seams stay closed.
    """
    bm.verts.index_update()
    positions = np.array([vertex.co[:] for vertex in bm.verts])
    ends = np.array([[v.index for v in edge.verts] for edge in bm.edges])
    rest = np.array([edge[rest_layer] for edge in bm.edges])
    degree = np.bincount(ends.ravel(), minlength=len(positions))[:, None]

    def push_out(indices):
        for i in indices:
            point = Vector(positions[i])
            location, normal, _face, _distance = body.bvh.find_nearest(point)
            if (point - location).dot(normal) < body.clearance:
                positions[i] = (location + normal * body.clearance)[:]

    for step in range(iterations):
        delta = positions[ends[:, 1]] - positions[ends[:, 0]]
        length = np.linalg.norm(delta, axis=1)
        move = delta * (0.5 * (length - rest) / np.maximum(length, 1e-9))[:, None]
        change = np.zeros_like(positions)
        np.add.at(change, ends[:, 0], move)
        np.add.at(change, ends[:, 1], -move)
        positions += 1.5 * change / np.maximum(degree, 1)
        if step % 5 == 4 or step == iterations - 1:
            push_out(range(len(positions)))

    for vertex, position in zip(bm.verts, positions):
        vertex.co = Vector(position)


def _place_image_guided_shoulder_seam(
    front_edge: list[bmesh.types.BMVert],
    back_edge: list[bmesh.types.BMVert],
    *,
    neck_anchor: Vector,
    shoulder_anchor: Vector,
) -> None:
    """Place front/back image edges onto one shared neck-to-shoulder seam.

    Front and back photographs have independent pixel coordinates, so an X
    coordinate measured in one view must never position the other view.
    Correspondence is established by endpoint orientation and normalized
    arc-length sampling, then both edges are assigned identical 3D points.
    """
    if len(front_edge) != len(back_edge) or len(front_edge) < 2:
        raise ValueError(
            "Front and back shoulder seams must have equal sample counts of at least two."
        )

    front_ordered = (
        front_edge
        if (front_edge[0].co - neck_anchor).length
        <= (front_edge[-1].co - neck_anchor).length
        else list(reversed(front_edge))
    )
    back_ordered = orient_edge_pair(front_ordered, back_edge)
    if len(back_ordered) != len(front_ordered):
        raise ValueError("Front and back shoulder seam sample counts do not match.")

    denominator = len(front_ordered) - 1
    for index, (front_vertex, back_vertex) in enumerate(
        zip(front_ordered, back_ordered)
    ):
        target = neck_anchor.lerp(shoulder_anchor, index / denominator)
        front_vertex.co = target
        back_vertex.co = target


def _map_image_guided_sleeve(
    bm: bmesh.types.BMesh,
    panel: dict[str, Any],
    xy_layer: Any,
    panel_layer: Any,
    joints: dict[str, Vector],
) -> None:
    cap_names = _role_edges(panel, "sleeve_cap")
    cuff_names = _role_edges(panel, "cuff")
    if len(cap_names) != 2 or not cuff_names:
        raise ValueError(
            f"Sleeve {panel['name']} requires two cap edges and at least one cuff edge; "
            f"found {len(cap_names)} and {len(cuff_names)}."
        )
    cap_names.sort(
        key=lambda name: 0 if panel["edge_source_views"].get(name) == "front" else 1
    )
    cap_front = panel["edge_verts"][cap_names[0]]
    cap_back = panel["edge_verts"][cap_names[1]]
    cuff_vertices = _deduplicate_vertices([
        vertex
        for name in cuff_names
        for vertex in panel["edge_verts"][name]
    ])
    if len(cuff_vertices) < 2:
        raise ValueError(f"Sleeve {panel['name']} has an incomplete cuff edge.")

    adapter = {
        **panel,
        "edge_verts": {
            "front_sleeve_cap": cap_front,
            "back_sleeve_cap": cap_back,
            "sleeve_hem": cuff_vertices,
        },
    }
    cap_y_profile, _cap_3d = build_sleeve_cap_profile(adapter, xy_layer)
    shoulder_y = interpolate_scalar(cap_y_profile, 0.5)
    cuff_y = sum(float(vertex[xy_layer].y) for vertex in cuff_vertices) / len(cuff_vertices)
    sleeve_length = (cuff_y - shoulder_y) / 1000.0
    if not math.isfinite(sleeve_length) or sleeve_length < 0.04:
        raise ValueError(
            f"Sleeve {panel['name']} has invalid reconstructed length {sleeve_length:.4f} m."
        )

    # The front and back cap paths together describe the complete armhole
    # circumference. Use their actual placed 3D arc length for the upper
    # sleeve radius instead of estimating it from a 2D X-coordinate bound.
    cap_circumference_m = sum(
        sum((b.co - a.co).length for a, b in zip(edge[:-1], edge[1:]))
        for edge in (cap_front, cap_back)
    )
    upper_radius = cap_circumference_m / (2.0 * math.pi)

    # A flattened sleeve panel shows one half of the tube circumference across
    # its cuff width. The sewn tube therefore has circumference 2*width:
    # r = (2*width)/(2*pi) = width/pi.
    cuff_flat_width_mm = max(
        sum(
            math.hypot(
                float(b[xy_layer].x) - float(a[xy_layer].x),
                float(b[xy_layer].y) - float(a[xy_layer].y),
            )
            for a, b in zip(
                panel["edge_verts"][name][:-1],
                panel["edge_verts"][name][1:],
            )
        )
        for name in cuff_names
    )
    cuff_radius = cuff_flat_width_mm / 1000.0 / math.pi

    if upper_radius <= 0 or cuff_radius <= 0:
        raise ValueError(
            f"Sleeve {panel['name']} has invalid radii: "
            f"upper={upper_radius:.4f} m, cuff={cuff_radius:.4f} m."
        )
    panel["sleeve_placement"] = {
        "length_mm": sleeve_length * 1000.0,
        "upper_radius_mm": upper_radius * 1000.0,
        "cuff_radius_mm": cuff_radius * 1000.0,
        "cap_circumference_mm": cap_circumference_m * 1000.0,
        "cuff_flat_width_mm": cuff_flat_width_mm,
    }
    print(
        f"[SLEEVE] {panel['name']}: length={sleeve_length * 1000.0:.1f} mm, "
        f"upper radius={upper_radius * 1000.0:.1f} mm, "
        f"cuff radius={cuff_radius * 1000.0:.1f} mm"
    )

    # The profile's left/right names follow the image-view convention. The
    # HMR2 body uses anatomical left/right, so the original mapping is retained.
    body_side = "right" if panel["name"] == "left_sleeve" else "left"
    map_sleeve_vertices(
        bm=bm,
        panel=adapter,
        xy_layer=xy_layer,
        panel_layer=panel_layer,
        shoulder=joints[f"{body_side}_shoulder"],
        elbow=joints[f"{body_side}_elbow"],
        upper_radius=upper_radius,
        cuff_radius=cuff_radius,
        sleeve_length=sleeve_length,
    )


def _shape_sleeve_tube(
    bm, panel, xy_layer, panel_layer, joints, body,
) -> None:
    """Rebuild a sleeve as a smooth tube from its armhole ring to a cuff ring.

    Each vertex gets (u, t): u runs round the sleeve, t from cap to cuff. Both
    vary smoothly over the flat mesh, so neighbouring vertices cannot cross.
    """
    verts_of = panel["edge_verts"]
    by_x = lambda v: v[xy_layer].x
    cap = sorted(_deduplicate_vertices(
        [v for n in _role_edges(panel, "sleeve_cap") for v in verts_of[n]]), key=by_x)
    cuff = sorted(_deduplicate_vertices(
        [v for n in _role_edges(panel, "cuff") for v in verts_of[n]]), key=by_x)

    def fractions(path):
        total = [0.0]
        for a, b in zip(path, path[1:]):
            total.append(total[-1] + (b[xy_layer].xy - a[xy_layer].xy).length)
        return [x / total[-1] for x in total], total[-1]

    cap_u, _ = fractions(cap)
    cuff_u, cuff_mm = fractions(cuff)
    cap_co = [v.co.copy() for v in cap]

    side = "right" if panel["name"] == "left_sleeve" else "left"
    shoulder = joints[f"{side}_shoulder"]
    axis = (joints[f"{side}_elbow"] - shoulder).normalized()
    front = Vector((0.0, 0.0, 1.0))
    front = (front - axis * front.dot(axis)).normalized()
    up = Vector((0.0, 1.0, 0.0))
    up = (up - axis * up.dot(axis) - front * up.dot(front)).normalized()

    def ring(center, radius, u):
        angle = 2.0 * math.pi * u - math.pi / 2.0
        return center + (front * math.cos(angle) + up * math.sin(angle)) * radius

    radius = cuff_mm / 1000.0 / (2.0 * math.pi)
    flat_apex = min(cap, key=lambda v: abs(v[xy_layer].x))[xy_layer].xy
    top_length = (min(cuff, key=lambda v: abs(v[xy_layer].x - flat_apex.x))[xy_layer].xy
                  - flat_apex).length / 1000.0
    under_length = sum(
        (verts_of[n][-1][xy_layer].xy - verts_of[n][0][xy_layer].xy).length
        for n in _role_edges(panel, "underarm_seam")) / 2000.0
    apex_co = cap_co[min(range(len(cap)), key=lambda i: abs(cap_u[i] - 0.5))]
    armpit = (cap_co[0] + cap_co[-1]) / 2.0

    def misfit(d):
        center = shoulder + axis * d
        return (((ring(center, radius, 0.5) - apex_co).length - top_length) ** 2
                + ((ring(center, radius, 0.0) - armpit).length - under_length) ** 2)

    distance = min((i / 1000.0 for i in range(40, 301)), key=misfit)
    center = shoulder + axis * distance
    print(f"[SLEEVE] {panel['name']}: cuff at {distance * 1000.0:.0f} mm down the arm")

    known = {}
    for v, u in zip(cap, cap_u):
        known[v] = (u, 0.0)
    for v, u in zip(cuff, cuff_u):
        known[v] = (u, 1.0)
    vertices = [v for v in bm.verts if v[panel_layer] == panel["panel_id"]]
    for name in _role_edges(panel, "underarm_seam"):
        path = sorted(verts_of[name], key=lambda v: v[xy_layer].y)
        u = 0.0 if sum(map(by_x, path)) / len(path) < flat_apex.x else 1.0
        frac, _ = fractions(path)
        for v, t in zip(path, frac):
            known.setdefault(v, (u, t))

    index = {v: i for i, v in enumerate(vertices)}
    matrix, target = np.zeros((len(vertices),) * 2), np.zeros((len(vertices), 2))
    for v, i in index.items():
        if v in known:
            matrix[i, i] = 1.0
            target[i] = known[v]
            continue
        others = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in index]
        matrix[i, i] = len(others)
        for other in others:
            matrix[i, index[other]] -= 1.0

    def cap_point(u):
        i = max(1, min(len(cap) - 1, bisect_left(cap_u, u)))
        k = (u - cap_u[i - 1]) / max(cap_u[i] - cap_u[i - 1], 1e-9)
        return cap_co[i - 1].lerp(cap_co[i], max(0.0, min(1.0, k)))

    cap_set = set(cap)
    for v, (u, t) in zip(vertices, np.linalg.solve(matrix, target)):
        if v not in cap_set:
            v.co = cap_point(u).lerp(ring(center, radius, u), float(t))


def _align_sleeve_underarm_preserving_cap(
    panel: dict[str, Any],
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
) -> None:
    """Align sleeve underarm edges without moving armhole-attached vertices.

    The armhole and underarm paths meet at the sleeve's armpit junction. Those
    cap vertices are already placed on the bodice armhole and must remain fixed.
    Only free underarm-edge vertices are averaged; a free vertex paired with a
    cap vertex is snapped to the cap vertex's position.
    """
    aligned_b = orient_edge_pair(edge_a, edge_b)
    cap_vertex_ids = {
        vertex.index
        for edge_name, role in panel["edge_roles"].items()
        if role == "sleeve_cap"
        for vertex in panel["edge_verts"][edge_name]
    }

    for vertex_a, vertex_b in zip(edge_a, aligned_b):
        if vertex_a is vertex_b:
            continue
        a_is_cap = vertex_a.index in cap_vertex_ids
        b_is_cap = vertex_b.index in cap_vertex_ids

        if a_is_cap and not b_is_cap:
            vertex_b.co = vertex_a.co.copy()
        elif b_is_cap and not a_is_cap:
            vertex_a.co = vertex_b.co.copy()
        elif not a_is_cap and not b_is_cap:
            shared_position = (vertex_a.co + vertex_b.co) * 0.5
            vertex_a.co = shared_position
            vertex_b.co = shared_position
        # If both are armhole-attached cap vertices, keep both fixed. The final
        # seam-gap check reports any upstream bodice-junction disagreement.


def _face_component_sizes(bm: bmesh.types.BMesh) -> list[int]:
    """Return connected face-component sizes, traversing shared mesh edges."""
    unseen = set(bm.faces)
    sizes: list[int] = []
    while unseen:
        seed = unseen.pop()
        stack = [seed]
        count = 0
        while stack:
            face = stack.pop()
            count += 1
            for edge in face.edges:
                for neighbour in edge.link_faces:
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        stack.append(neighbour)
        sizes.append(count)
    return sorted(sizes, reverse=True)


def _weld_seam_vertex_pairs(
    bm: bmesh.types.BMesh,
    seam_vertex_pairs: list[tuple[bmesh.types.BMVert, bmesh.types.BMVert]],
    pinned_vertices: list[bmesh.types.BMVert],
    tolerance_m: float,
) -> tuple[int, list[bmesh.types.BMVert]]:
    """Weld only vertex pairs explicitly matched by the garment seams."""
    parent: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
    pinned = set(pinned_vertices)

    def find(vertex: bmesh.types.BMVert) -> bmesh.types.BMVert:
        parent.setdefault(vertex, vertex)
        root = vertex
        while parent[root] is not root:
            root = parent[root]
        while parent[vertex] is not vertex:
            next_vertex = parent[vertex]
            parent[vertex] = root
            vertex = next_vertex
        return root

    def union(a: bmesh.types.BMVert, b: bmesh.types.BMVert) -> None:
        root_a, root_b = find(a), find(b)
        if root_a is root_b:
            return
        if root_a in pinned and root_b not in pinned:
            parent[root_b] = root_a
        else:
            parent[root_a] = root_b

    for vertex_a, vertex_b in seam_vertex_pairs:
        if vertex_a is vertex_b:
            continue
        gap = (vertex_a.co - vertex_b.co).length
        if gap > tolerance_m:
            raise ValueError(
                "Cannot weld a sewing seam whose paired vertices are "
                f"{gap * 1000.0:.3f} mm apart (limit {tolerance_m * 1000.0:.3f} mm)."
            )
        union(vertex_a, vertex_b)

    groups: dict[bmesh.types.BMVert, list[bmesh.types.BMVert]] = {}
    for vertex in parent:
        groups.setdefault(find(vertex), []).append(vertex)

    targetmap: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
    welded_pins: list[bmesh.types.BMVert] = []
    for members in groups.values():
        pinned_member = next((vertex for vertex in members if vertex in pinned), None)
        target = pinned_member or members[0]
        average_position = sum(
            (vertex.co.copy() for vertex in members), Vector()
        ) / len(members)
        maximum_adjustment = max(
            (vertex.co - average_position).length for vertex in members
        )
        if maximum_adjustment > tolerance_m:
            raise ValueError(
                "A multi-seam junction has inconsistent positions; maximum "
                f"weld adjustment is {maximum_adjustment * 1000.0:.3f} mm."
            )
        target.co = average_position
        for vertex in members:
            if vertex is not target:
                targetmap[vertex] = target
        if pinned_member is not None:
            welded_pins.append(target)

    if targetmap:
        bmesh.ops.weld_verts(bm, targetmap=targetmap)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    return len(targetmap), welded_pins


def _remove_unattached_edges_and_vertices(
    bm: bmesh.types.BMesh,
) -> tuple[int, int]:
    """Remove wire edges and isolated vertices left outside the fabric faces.

    A loose edge has no linked faces, so it is not part of the garment surface.
    Removing it cannot join or separate fabric face components; the topology
    checks immediately after this cleanup still enforce the actual sewn shell.
    """
    loose_edges = [edge for edge in bm.edges if not edge.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")

    isolated_vertices = [
        vertex
        for vertex in bm.verts
        if not vertex.link_edges and not vertex.link_faces
    ]
    if isolated_vertices:
        bmesh.ops.delete(bm, geom=isolated_vertices, context="VERTS")

    return len(loose_edges), len(isolated_vertices)


def _bmesh_face_component_report(bm: bmesh.types.BMesh) -> dict[str, Any]:
    """Inspect connected fabric surfaces and the garment's open boundaries."""
    component_sizes = _face_component_sizes(bm)
    boundary_edges = [edge for edge in bm.edges if len(edge.link_faces) == 1]
    adjacency: dict[bmesh.types.BMVert, list[bmesh.types.BMEdge]] = {}
    degrees: dict[bmesh.types.BMVert, int] = {}
    for edge in boundary_edges:
        for vertex in edge.verts:
            adjacency.setdefault(vertex, []).append(edge)
            degrees[vertex] = degrees.get(vertex, 0) + 1

    remaining = set(boundary_edges)
    boundary_loop_count = 0
    while remaining:
        boundary_loop_count += 1
        stack = [remaining.pop()]
        while stack:
            edge = stack.pop()
            for vertex in edge.verts:
                for neighbour in adjacency.get(vertex, []):
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        stack.append(neighbour)

    return {
        "face_component_count": len(component_sizes),
        "largest_face_components": component_sizes[:8],
        "non_manifold_edge_count": sum(1 for edge in bm.edges if len(edge.link_faces) > 2),
        "boundary_edge_count": len(boundary_edges),
        "boundary_loop_count": boundary_loop_count,
        "invalid_boundary_vertex_count": sum(1 for degree in degrees.values() if degree != 2),
        "loose_edge_count": sum(1 for edge in bm.edges if len(edge.link_faces) == 0),
    }


def _mesh_face_component_report(mesh: bpy.types.Mesh) -> dict[str, Any]:
    """Inspect exported mesh topology using the same checks as the BMesh build."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        return _bmesh_face_component_report(bm)
    finally:
        bm.free()


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    mannequin_path = Path(args.mannequin).expanduser().resolve()
    metadata_path = Path(args.metadata).expanduser().resolve()
    pattern_path = Path(args.pattern).expanduser().resolve()
    segments_path = Path(args.segments).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    blend_path = (
        Path(args.blend_output).expanduser().resolve()
        if args.blend_output
        else output_path.with_suffix(".blend")
    )
    report_path = (
        Path(args.report_output).expanduser().resolve()
        if args.report_output
        else output_path.with_suffix(".assembly.json")
    )

    pattern = read_json(pattern_path)
    if not args.confirm_pattern_review:
        raise ValueError(
            "3D fitting is blocked until the 2D pattern has been visually reviewed. "
            "Re-run with --confirm-pattern-review only after inspecting the panel "
            "outlines and sewing paths."
        )
    metadata = read_json(metadata_path)
    segmentation = read_json(segments_path)
    if pattern.get("schema_version") != 1 or pattern.get("units") != "mm":
        raise ValueError("Image-guided assembly requires schema version 1 in millimetres.")
    if pattern.get("profile_name") != "short_sleeve_shirt":
        raise ValueError("This image-guided assembler currently supports short_sleeve_shirt.")
    scale_status = pattern.get("physical_scale", {}).get("status")
    if scale_status not in {"calibrated", "affine_estimated"}:
        raise ValueError(
            f"Pattern physical scale must be calibrated or affine_estimated, got {scale_status!r}."
        )

    pieces = {
        piece["name"]: piece
        for piece in pattern.get("pieces", [])
    }
    required_pieces = {
        "front_bodice", "back_bodice", "left_sleeve", "right_sleeve"
    }
    if set(pieces) != required_pieces:
        raise ValueError(
            f"Expected exactly the four configured shirt pieces {sorted(required_pieces)}; "
            f"received {sorted(pieces)}."
        )
    seams = pattern.get("seams", [])
    if len(seams) != 10:
        raise ValueError(f"Expected the short-sleeve-shirt profile's 10 seams, got {len(seams)}.")

    edge_counts, seam_checks = _build_edge_counts(
        pattern,
        args.seam_length_tolerance,
    )

    physical_vertices, height_cm, joints = transform_metadata_vertices(metadata)
    mannequin = import_obj(mannequin_path, "FITTED_Physical_Mannequin")
    mannequin.data.update()
    validate_mannequin_mesh(mannequin, physical_vertices)
    body_surface = BodySurface(
        mannequin=mannequin,
        physical_vertices=physical_vertices,
        joints=joints,
        segmentation=segmentation,
        clearance=args.surface_clearance,
    )

    bm = bmesh.new()
    xy_layer = bm.verts.layers.float_vector.new("fitted_pattern_xy")
    panel_layer = bm.verts.layers.int.new("fitted_panel_id")
    panels: dict[str, dict[str, Any]] = {}
    edge_projection_report: dict[str, dict[str, Any]] = {}

    for panel_id, piece_name in enumerate(
        ("front_bodice", "back_bodice", "left_sleeve", "right_sleeve")
    ):
        panel, diagnostics = _build_projected_panel(
            bm=bm,
            piece=pieces[piece_name],
            panel_id=panel_id,
            edge_counts=edge_counts,
            xy_layer=xy_layer,
            panel_layer=panel_layer,
            snap_tolerance_mm=args.edge_snap_tolerance_mm,
            # More cuts means a finer mesh: 2 cuts gives 12 mm spacing.
            spacing_mm=36.0 / (args.subdivision_cuts + 1),
        )
        panels[piece_name] = panel
        edge_projection_report[piece_name] = diagnostics

    rebuild_panel_edge_vertices(bm, panels, xy_layer, panel_layer)

    # Wrap front and back bodices onto opposite sides of the same physical body.
    shoulder_tips = _place_bodices(
        bm, panels, xy_layer, panel_layer, body_surface
    )

    rest_layer = bm.edges.layers.float.new("fitted_rest_length")
    for edge in bm.edges:
        a, b = edge.verts
        edge[rest_layer] = math.dist(a[xy_layer].xy, b[xy_layer].xy) / 1000.0

    pinned_vertices: list[bmesh.types.BMVert] = []
    for seam in seams:
        if seam["type"] != "shoulder":
            continue
        edge_a, edge_b = seam["edge_a"], seam["edge_b"]
        ref_a = _edge_vertices(panels, edge_a)
        ref_b = _edge_vertices(panels, edge_b)
        refs = (edge_a, edge_b)
        front_index = next(
            (index for index, ref in enumerate(refs) if ref["piece"] == "front_bodice"),
            None,
        )
        back_index = next(
            (index for index, ref in enumerate(refs) if ref["piece"] == "back_bodice"),
            None,
        )
        if front_index is None or back_index is None:
            raise ValueError(f"Shoulder seam {seam['name']} must join front and back bodices.")
        front_ref = edge_a if front_index == 0 else edge_b
        back_ref = edge_b if back_index == 1 else edge_a
        front_vertices = _edge_vertices(panels, front_ref)
        back_vertices = _edge_vertices(panels, back_ref)
        front_name = front_ref["name"]
        body_side = "right" if "_left_" in front_name else "left"
        _place_image_guided_shoulder_seam(
            front_vertices,
            back_vertices,
            neck_anchor=body_surface.neck_side_points[body_side],
            shoulder_anchor=shoulder_tips[body_side],
        )
        pinned_vertices.extend(front_vertices)
        pinned_vertices.extend(back_vertices)

    for seam in seams:
        if seam["type"] != "side":
            continue
        vertices_a = _edge_vertices(panels, seam["edge_a"])
        vertices_b = _edge_vertices(panels, seam["edge_b"])
        align_body_seams(vertices_a, vertices_b, "side")

    # Match each sleeve-cap arc directly to its front/back bodice armhole.
    for seam in seams:
        if seam["type"] != "armhole":
            continue
        ref_a, ref_b = seam["edge_a"], seam["edge_b"]
        if pieces[ref_a["piece"]]["kind"] == "bodice":
            body_ref, sleeve_ref = ref_a, ref_b
        else:
            body_ref, sleeve_ref = ref_b, ref_a
        if pieces[sleeve_ref["piece"]]["kind"] != "sleeve":
            raise ValueError(f"Armhole seam {seam['name']} does not join a bodice to a sleeve.")
        body_edge = _edge_vertices(panels, body_ref)
        sleeve_edge = _edge_vertices(panels, sleeve_ref)
        aligned_sleeve = orient_edge_pair(body_edge, sleeve_edge)
        if len(body_edge) != len(aligned_sleeve):
            raise ValueError(f"Armhole seam {seam['name']} has inconsistent sample counts.")
        for body_vertex, sleeve_vertex in zip(body_edge, aligned_sleeve):
            sleeve_vertex.co = body_vertex.co.copy()

    for sleeve_name in ("left_sleeve", "right_sleeve"):
        _map_image_guided_sleeve(
            bm=bm,
            panel=panels[sleeve_name],
            xy_layer=xy_layer,
            panel_layer=panel_layer,
            joints=joints,
        )

    for seam in seams:
        if seam["type"] != "sleeve_underarm":
            continue
        vertices_a = _edge_vertices(panels, seam["edge_a"])
        vertices_b = _edge_vertices(panels, seam["edge_b"])
        sleeve_name = seam["edge_a"]["piece"]
        if pieces[sleeve_name]["kind"] != "sleeve":
            raise ValueError(
                f"Underarm seam {seam['name']} does not belong to a sleeve panel."
            )
        _align_sleeve_underarm_preserving_cap(
            panels[sleeve_name],
            vertices_a,
            vertices_b,
        )
        _shape_sleeve_tube(
            bm, panels[sleeve_name], xy_layer, panel_layer, joints, body_surface
        )

    seam_gap_report = []
    seam_vertex_pairs: list[tuple[bmesh.types.BMVert, bmesh.types.BMVert]] = []
    seam_position_tolerance_m = 0.002
    for seam in seams:
        vertices_a = _edge_vertices(panels, seam["edge_a"])
        vertices_b = _edge_vertices(panels, seam["edge_b"])
        aligned_b = orient_edge_pair(vertices_a, vertices_b)
        gaps = [(a.co - b.co).length for a, b in zip(vertices_a, aligned_b)]
        mean_gap = sum(gaps) / len(gaps)
        max_gap = max(gaps)
        if max_gap > seam_position_tolerance_m:
            raise ValueError(
                f"Sewing seam {seam['name']} remains open after placement "
                f"(maximum gap {max_gap * 1000:.3f} mm; "
                f"weld limit {seam_position_tolerance_m * 1000:.3f} mm)."
            )
        seam_gap_report.append({
            "name": seam["name"],
            "mean_gap_mm": mean_gap * 1000.0,
            "max_gap_mm": max_gap * 1000.0,
        })
        seam_vertex_pairs.extend(zip(vertices_a, aligned_b))

    topology_before_sewing = _bmesh_face_component_report(bm)
    expected_panel_components = len(pieces)
    if topology_before_sewing["face_component_count"] != expected_panel_components:
        raise ValueError(
            "Expected one unstitched face component per source panel: "
            f"{topology_before_sewing['face_component_count']} components for "
            f"{expected_panel_components} panels."
        )
    if topology_before_sewing["non_manifold_edge_count"] != 0:
        raise ValueError(
            "Panel construction produced non-manifold edges before sewing: "
            f"{topology_before_sewing['non_manifold_edge_count']}."
        )

    if args.visual_preview_only:
        # For visual review, retain the four aligned panels as separate surface
        # islands. Their seam samples are coincident, but the unverified weld
        # is deliberately skipped so it cannot introduce cracks or T-junctions.
        welded_seam_vertex_count = 0
        loose_edges_removed = 0
        isolated_vertices_removed = 0
    else:
        welded_seam_vertex_count, pinned_vertices = _weld_seam_vertex_pairs(
            bm, seam_vertex_pairs, pinned_vertices, seam_position_tolerance_m
        )
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        loose_edges_removed, isolated_vertices_removed = (
            _remove_unattached_edges_and_vertices(bm)
        )
        _relax_to_pattern(bm, rest_layer, body_surface, RELAX_ITERATIONS)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    pin_indices = sorted({vertex.index for vertex in pinned_vertices})

    topology_after_sewing = _bmesh_face_component_report(bm)
    topology_after_sewing["loose_edges_removed_during_cleanup"] = loose_edges_removed
    topology_after_sewing["isolated_vertices_removed_during_cleanup"] = (
        isolated_vertices_removed
    )
    expected_after_sewing = expected_panel_components if args.visual_preview_only else 1
    if topology_after_sewing["face_component_count"] != expected_after_sewing:
        raise ValueError(
            "Unexpected number of garment surface components after seam processing: "
            f"found {topology_after_sewing['face_component_count']}, "
            f"expected {expected_after_sewing}."
        )
    if topology_after_sewing["non_manifold_edge_count"] != 0:
        raise ValueError(
            "Sewing produced non-manifold edges: "
            f"{topology_after_sewing['non_manifold_edge_count']}."
        )
    if topology_after_sewing["loose_edge_count"] != 0:
        raise ValueError(
            "Sewing produced loose edges outside the garment surface: "
            f"{topology_after_sewing['loose_edge_count']}."
        )
    if (
        not args.visual_preview_only
        and (
            topology_after_sewing["boundary_loop_count"] != 4
            or topology_after_sewing["invalid_boundary_vertex_count"] != 0
        )
    ):
        raise ValueError(
            "The sewn T-shirt must have four closed openings (neck, hem, and two "
            f"cuffs); topology report is {topology_after_sewing}."
        )

    garment_mesh = bpy.data.meshes.new("FITTED_ImageGuided_Garment_Mesh")
    bm.to_mesh(garment_mesh)
    bm.free()
    # The source mesh is triangulated for robust projection, but flat shading
    # makes those triangles dominate the viewport. Smooth polygon normals keep
    # the garment visually continuous without changing its geometry.
    for polygon in garment_mesh.polygons:
        polygon.use_smooth = True
    garment_mesh.update()

    topology_before_simulation = _mesh_face_component_report(garment_mesh)
    expected_mesh_components = (
        expected_panel_components if args.visual_preview_only else 1
    )
    if topology_before_simulation["face_component_count"] != expected_mesh_components:
        raise ValueError(
            "Unexpected garment surface component count before simulation: "
            f"found {topology_before_simulation['face_component_count']}, "
            f"expected {expected_mesh_components}."
        )
    if topology_before_simulation["non_manifold_edge_count"] != 0:
        raise ValueError(
            "Sewn garment contains non-manifold edges before simulation: "
            f"{topology_before_simulation['non_manifold_edge_count']}."
        )
    if (
        not args.visual_preview_only
        and (
            topology_before_simulation["boundary_loop_count"] != 4
            or topology_before_simulation["invalid_boundary_vertex_count"] != 0
            or topology_before_simulation["loose_edge_count"] != 0
        )
    ):
        raise ValueError(
            "Sewn garment must have four closed openings and no loose edges before "
            f"simulation: {topology_before_simulation}."
        )

    garment_mesh.update()
    garment = bpy.data.objects.new("FITTED_ImageGuided_Garment", garment_mesh)
    bpy.context.scene.collection.objects.link(garment)
    garment.data.materials.append(create_material())
    garment["pattern_profile"] = pattern["profile_name"]
    garment["units"] = "metres"
    garment["panel_count"] = len(pieces)
    garment["seam_count"] = len(seams)
    garment["sewing_spring_edges"] = 0
    garment["seam_vertex_pairs_welded"] = welded_seam_vertex_count
    garment["seams_coincident_before_simulation"] = True
    garment["body_height_cm"] = height_cm
    garment["seam_allowances_included"] = False
    garment["visual_preview_only"] = bool(args.visual_preview_only)
    garment["physical_scale_status"] = scale_status
    garment["edge_projection_tolerance_mm"] = args.edge_snap_tolerance_mm
    garment["pattern_geometry_review_required"] = bool(
        pattern.get("requires_visual_review", True)
    )
    garment["pattern_review_signoff"] = "operator_confirmed"

    anchors = garment.vertex_groups.new(name="Shoulder_Anchors")
    if pin_indices:
        anchors.add(pin_indices, 1.0, "REPLACE")

    mannequin.modifiers.new(name="FITTED_Body_Collision", type="COLLISION")
    mannequin.collision.thickness_outer = args.collision_distance / 2.0
    mannequin.collision.thickness_inner = 0.02
    mannequin.collision.damping = 0.5
    mannequin.display_type = "WIRE"
    mannequin.hide_render = True

    cloth_modifier = garment.modifiers.new(name="FITTED_Cloth", type="CLOTH")
    cloth = cloth_modifier.settings
    cloth.quality = 8
    cloth.mass = 0.3
    cloth.tension_stiffness = 25.0
    cloth.compression_stiffness = 25.0
    cloth.shear_stiffness = 12.0
    cloth.bending_stiffness = 5.0
    # The seam boundaries are already shared mesh edges, so no spring-based
    # sewing force is needed during cloth relaxation.
    cloth.use_sewing_springs = False
    cloth.vertex_group_mass = anchors.name
    cloth.pin_stiffness = 1.0

    collision = cloth_modifier.collision_settings
    collision.use_collision = True
    collision.distance_min = args.collision_distance
    collision.use_self_collision = False

    scene = bpy.context.scene
    scene.gravity = (0.0, -9.81 * args.gravity_scale, 0.0)
    scene.frame_start = 1
    scene.frame_end = args.frames
    cloth_modifier.point_cache.frame_start = 1
    cloth_modifier.point_cache.frame_end = args.frames

    if not args.no_simulate:
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
        bpy.ops.object.select_all(action="DESELECT")
        garment.select_set(True)
        bpy.context.view_layer.objects.active = garment
        bpy.ops.object.modifier_apply(modifier=cloth_modifier.name)

    topology_after_assembly = _mesh_face_component_report(garment.data)
    expected_final_components = (
        expected_panel_components if args.visual_preview_only else 1
    )
    if topology_after_assembly["face_component_count"] != expected_final_components:
        raise ValueError(
            "Unexpected final garment surface component count: "
            f"found {topology_after_assembly['face_component_count']}, "
            f"expected {expected_final_components}."
        )
    if topology_after_assembly["non_manifold_edge_count"] != 0:
        raise ValueError(
            "The final garment contains non-manifold edges: "
            f"{topology_after_assembly['non_manifold_edge_count']}."
        )
    if (
        not args.visual_preview_only
        and (
            topology_after_assembly["boundary_loop_count"] != 4
            or topology_after_assembly["invalid_boundary_vertex_count"] != 0
            or topology_after_assembly["loose_edge_count"] != 0
        )
    ):
        raise ValueError(
            "The final T-shirt must retain four closed openings and no loose edges: "
            f"{topology_after_assembly}."
        )
    garment["seam_topology_welded"] = (
        not args.visual_preview_only
        and topology_after_assembly["face_component_count"] == 1
        and topology_after_assembly["boundary_loop_count"] == 4
        and topology_after_assembly["invalid_boundary_vertex_count"] == 0
        and topology_after_assembly["loose_edge_count"] == 0
    )
    garment["seams_remain_separate_panel_boundaries"] = bool(args.visual_preview_only)
    garment["face_component_count"] = topology_after_assembly["face_component_count"]
    garment["boundary_loop_count"] = topology_after_assembly["boundary_loop_count"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    export_obj(
        garment,
        output_path,
        apply_modifiers=not args.no_simulate,
    )
    # Keep the mannequin as a wireframe fitting reference, but don't save it
    # selected: Blender's orange selection overlay obscures the garment.
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = None
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    report = {
        "schema_version": 1,
        "profile_name": pattern["profile_name"],
        "units": "metres",
        "physical_scale_status": scale_status,
        "pattern_visual_review_required": bool(pattern.get("requires_visual_review", True)),
        "pattern_review_signoff": "operator_confirmed",
        "body_height_cm": height_cm,
        "panel_count": len(pieces),
        "seam_count": len(seams),
        "sewing_spring_edges": 0,
        "seam_vertex_pairs_welded": welded_seam_vertex_count,
        "seams_remain_separate_panel_boundaries": bool(args.visual_preview_only),
        "seam_topology_welded": garment["seam_topology_welded"],
        "visual_preview_only": bool(args.visual_preview_only),
        "topology_validation_status": (
            "preview_only_open_boundaries_unverified"
            if args.visual_preview_only
            else "strict_validation_passed"
        ),
        "edge_snap_tolerance_mm": args.edge_snap_tolerance_mm,
        "edge_projection": edge_projection_report,
        "sleeve_geometry": {
            name: panel.get("sleeve_placement", {})
            for name, panel in panels.items()
            if panel.get("kind") == "sleeve"
        },
        "sewing_seam_lengths": seam_checks,
        "seam_gaps_before_simulation": seam_gap_report,
        "seam_topology_before_sewing": topology_before_sewing,
        "seam_topology_after_sewing": topology_after_sewing,
        "seam_topology_before_simulation": topology_before_simulation,
        "seam_topology_after_assembly": topology_after_assembly,
        "simulation": {
            "status": "not_run" if args.no_simulate else "completed",
            "frames": 0 if args.no_simulate else args.frames,
            "gravity_scale": args.gravity_scale,
            "sewing_springs_enabled": False,
        },
        "outputs": {
            "obj": str(output_path),
            "blend": str(blend_path),
        },
        "limitations": [
            "The HMR2 mannequin and garment images do not encode fabric-specific mechanical properties.",
            "Armhole and sleeve-cap edges marked inferred remain construction estimates.",
            "This draped preview is not a claim of sewing or manufacturing readiness.",
        ],
    }
    _write_json(report_path, report)

    print("FITTED IMAGE-GUIDED GARMENT ASSEMBLY")
    print(f"Mannequin height: {height_cm:.2f} cm")
    print(f"Panels: {len(pieces)}")
    print(f"Sewing seams: {len(seams)}")
    print(f"Welded seam vertices: {welded_seam_vertex_count}")
    if args.visual_preview_only:
        print("Visual preview: four coincident panels; topology weld intentionally skipped")
    else:
        print("All ten seams are welded into one continuous fabric surface")
    print(f"Connected face components: {topology_after_assembly['face_component_count']}")
    print(f"Open boundary loops: {topology_after_assembly['boundary_loop_count']}")
    print(f"Physical scale: {scale_status}")
    print(f"Simulation: {'skipped' if args.no_simulate else 'completed'}")
    if args.visual_preview_only:
        print(
            "WARNING: VISUAL PREVIEW ONLY — boundary topology did not pass "
            "strict garment validation."
        )
    print(f"OBJ: {output_path}")
    print(f"Blend: {blend_path}")
    print(f"Report: {report_path}")
    print("Initial seam gaps:")
    for item in seam_gap_report:
        print(
            f"  {item['name']}: mean={item['mean_gap_mm']:.3f} mm, "
            f"max={item['max_gap_mm']:.3f} mm"
        )


if __name__ == "__main__":
    main()
