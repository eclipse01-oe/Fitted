"""Assemble the image-guided four-panel pattern on an HMR2 mannequin in Blender.

The input is the image-guided pattern JSON produced by scripts/build_garment_pattern.py.
Panel outlines define the mesh perimeter; named sewing-edge paths are independently
projected onto those outlines and then connected using the profile's seam topology.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from math import hypot
import sys
import traceback
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.garment.pattern.panel_boundary_projection import (
    project_edges_to_outline,
    snap_edge_endpoints_to_outline,
)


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
_orient_unequal_edge_pair = _helpers._orient_unequal_edge_pair
equalize_sewing_boundary_samples = _helpers.equalize_sewing_boundary_samples
place_shoulder_seam = _helpers.place_shoulder_seam
align_body_seams = _helpers.align_body_seams
align_sleeve_underarm_seam = _helpers.align_sleeve_underarm_seam
map_sleeve_vertices = _helpers.map_sleeve_vertices
build_sleeve_cap_profile = _helpers.build_sleeve_cap_profile
build_arm_centerline_profile = _helpers.build_arm_centerline_profile
sample_arm_centerline = _helpers.sample_arm_centerline
interpolate_scalar = _helpers.interpolate_scalar
connect_sewing_spring = _helpers.connect_sewing_spring
rebuild_panel_edge_vertices = _helpers.rebuild_panel_edge_vertices
create_material = _helpers.create_material
export_obj = _helpers.export_obj
configure_garment_render = _helpers.configure_garment_render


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
    parser.add_argument("--surface-clearance", type=float, default=0.008)
    parser.add_argument("--edge-snap-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--seam-weld-tolerance-mm", type=float, default=5.0)
    parser.add_argument("--seam-length-tolerance", type=float, default=0.15)
    parser.add_argument("--subdivision-cuts", type=int, default=2)
    parser.add_argument("--no-simulate", action="store_true")
    parser.add_argument(
        "--exploratory-preview",
        action="store_true",
        help="Allow a static, non-validated preview from provisional inputs when normalized measurements and seam lengths are within tolerance.",
    )
    parser.add_argument("--render-output", help="Optional PNG render of the assembled garment.")
    parser.add_argument("--hide-mannequin", action="store_true")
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
    if args.seam_weld_tolerance_mm <= 0:
        parser.error("--seam-weld-tolerance-mm must be positive.")
    if not 0 <= args.seam_length_tolerance < 1:
        parser.error("--seam-length-tolerance must be in [0, 1).")
    if args.exploratory_preview and (not args.no_simulate or args.gravity_scale != 0):
        parser.error("--exploratory-preview requires --no-simulate and --gravity-scale 0.")
    if not 0 <= args.subdivision_cuts <= 3:
        parser.error("--subdivision-cuts must be between 0 and 3.")
    return args


def validate_exploratory_preview_pattern(
    pattern: dict[str, Any],
    *,
    seam_length_tolerance: float,
) -> None:
    """Allow only a static visual preview when provisional geometry is coherent."""
    measurement = pattern.get("measurement_validation", {})
    measurement_checks = measurement.get("checks", [])
    if not measurement_checks:
        raise ValueError("Exploratory preview requires measurement diagnostics.")
    normalized_failures = [
        item.get("name", "unknown")
        for item in measurement_checks
        if item.get("normalized_diagnostic_status") != "within_tolerance"
    ]
    if measurement.get("normalized_diagnostic_mismatch_count") != 0 or normalized_failures:
        raise ValueError(
            "Exploratory preview requires every normalized measurement to be within "
            "tolerance. Remaining failures: " + ", ".join(normalized_failures)
        )

    sewing = pattern.get("sewing_validation", {})
    seam_checks = sewing.get("checks", [])
    if not seam_checks:
        raise ValueError("Exploratory preview requires sewing-edge diagnostics.")
    seam_failures = [
        item.get("name", "unknown")
        for item in seam_checks
        if (
            item.get("diagnostic_status") != "within_tolerance"
            or float(item.get("relative_difference", 1.0)) > seam_length_tolerance
        )
    ]
    if sewing.get("diagnostic_mismatch_count") != 0 or seam_failures:
        raise ValueError(
            "Exploratory preview requires all seam-length diagnostics to be within "
            f"{seam_length_tolerance:.1%}. Remaining failures: "
            + ", ".join(seam_failures)
        )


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


def _build_projected_panel(
    bm: bmesh.types.BMesh,
    piece: dict[str, Any],
    panel_id: int,
    edge_counts: dict[tuple[str, str], int],
    xy_layer: Any,
    panel_layer: Any,
    snap_tolerance_mm: float,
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

    # A sleeve has one physical cuff boundary reconstructed from the
    # averaged front/back observations. Both named cuff references must
    # resolve to that same boundary for Blender's sleeve-placement logic.
    if piece.get("kind") == "sleeve":
        cuff_edges = [
            edge for edge in piece_edges
            if edge.get("role") == "cuff"
        ]
        front_cuff = next(
            (edge for edge in cuff_edges
             if edge["name"].endswith("_front_cuff")),
            None,
        )
        back_cuff = next(
            (edge for edge in cuff_edges
             if edge["name"].endswith("_back_cuff")),
            None,
        )

        if front_cuff is None or back_cuff is None:
            raise ValueError(
                f"Sleeve '{piece['name']}' requires front and back cuff edges."
            )

        front_count = edge_counts[(piece["name"], front_cuff["name"])]
        back_count = edge_counts[(piece["name"], back_cuff["name"])]
        shared_count = max(24, front_count, back_count)

        front_path = resample_polyline(
            front_cuff["points"], shared_count
        )
        back_path = resample_polyline(
            back_cuff["points"], shared_count
        )

        direct_cost = (
            math.hypot(
                front_path[0][0] - back_path[0][0],
                front_path[0][1] - back_path[0][1],
            )
            + math.hypot(
                front_path[-1][0] - back_path[-1][0],
                front_path[-1][1] - back_path[-1][1],
            )
        )
        reverse_back = list(reversed(back_path))
        reverse_cost = (
            math.hypot(
                front_path[0][0] - reverse_back[0][0],
                front_path[0][1] - reverse_back[0][1],
            )
            + math.hypot(
                front_path[-1][0] - reverse_back[-1][0],
                front_path[-1][1] - reverse_back[-1][1],
            )
        )

        back_aligned = (
            reverse_back if reverse_cost < direct_cost else back_path
        )

        averaged_cuff = [
            (
                (front[0] + back[0]) / 2.0,
                (front[1] + back[1]) / 2.0,
            )
            for front, back in zip(front_path, back_aligned)
        ]

        source_edges[front_cuff["name"]] = resample_polyline(
            averaged_cuff, front_count
        )
        source_edges[back_cuff["name"]] = resample_polyline(
            list(reversed(averaged_cuff))
            if reverse_cost < direct_cost
            else averaged_cuff,
            back_count,
        )

        # The front and back underarm observations describe opposite sides
        # of the same reconstructed sleeve seam. Use their shared averaged
        # path for panel-boundary projection, retaining both edge identities.
        front_underarm = next(
            (edge for edge in piece_edges
             if edge["role"] == "underarm_seam"
             and edge["name"].endswith("_front_underarm")),
            None,
        )
        back_underarm = next(
            (edge for edge in piece_edges
             if edge["role"] == "underarm_seam"
             and edge["name"].endswith("_back_underarm")),
            None,
        )

        if front_underarm is None or back_underarm is None:
            raise ValueError(
                f"Sleeve '{piece['name']}' requires front and back underarm edges."
            )

        front_count = edge_counts[(piece["name"], front_underarm["name"])]
        back_count = edge_counts[(piece["name"], back_underarm["name"])]
        shared_count = max(24, front_count, back_count)

        front_path = resample_polyline(
            front_underarm["points"], shared_count
        )
        back_path = resample_polyline(
            back_underarm["points"], shared_count
        )

        direct_cost = (
            hypot(front_path[0][0] - back_path[0][0],
                  front_path[0][1] - back_path[0][1])
            + hypot(front_path[-1][0] - back_path[-1][0],
                    front_path[-1][1] - back_path[-1][1])
        )

        reversed_back = list(reversed(back_path))

        reverse_cost = (
            hypot(front_path[0][0] - reversed_back[0][0],
                  front_path[0][1] - reversed_back[0][1])
            + hypot(front_path[-1][0] - reversed_back[-1][0],
                    front_path[-1][1] - reversed_back[-1][1])
        )

        back_aligned = (
            reversed_back if reverse_cost < direct_cost else back_path
        )

        averaged_underarm = [
            (
                (front[0] + back[0]) / 2.0,
                (front[1] + back[1]) / 2.0,
            )
            for front, back in zip(front_path, back_aligned)
        ]

        source_edges[front_underarm["name"]] = resample_polyline(
            averaged_underarm, front_count
        )

        source_edges[back_underarm["name"]] = resample_polyline(
            list(reversed(averaged_underarm))
            if reverse_cost < direct_cost
            else averaged_underarm,
            back_count,
        )
    # Every named sewing path is a boundary guide. Align only its two
    # construction-junction endpoints to the authoritative panel outline;
    # interior samples still pass through the strict 10 mm projection gate.
    boundary_edge_names = tuple(source_edges)
    endpoint_adjustments: dict[str, list[dict[str, Any]]] = {}
    if boundary_edge_names:
        adjusted_edges, endpoint_adjustments = snap_edge_endpoints_to_outline(
            piece["outline"],
            source_edges,
            edge_names=boundary_edge_names,
            max_endpoint_distance_mm=12.0,
        )
        source_edges.update(adjusted_edges)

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
    panel_verts = []
    for x_mm, y_mm in polygon:
        vertex = bm.verts.new(Vector((x_mm / 1000.0, y_mm / 1000.0, 0.0)))
        vertex[xy_layer] = Vector((x_mm, y_mm, 0.0))
        vertex[panel_layer] = panel_id
        panel_verts.append(vertex)

    try:
        bm.faces.new(panel_verts)
    except ValueError as exc:
        raise ValueError(
            f"Could not build the closed mesh for pattern piece '{piece['name']}': {exc}"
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
    diagnostics["endpoint_adjustments"] = endpoint_adjustments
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
    physical_vertices: list[Vector],
    segmentation: dict[str, list[int]],
) -> dict[str, Any]:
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
    shared_cap_vertices = {
        vertex.index for vertex in cap_front
    } & {
        vertex.index for vertex in cap_back
    }
    if len(shared_cap_vertices) > 2:
        raise ValueError(
            f"Sleeve {panel['name']} front/back cap guides collapse onto the same "
            f"panel boundary: {len(shared_cap_vertices)} shared vertices "
            f"({len(cap_front)} front, {len(cap_back)} back). Only the two "
            "construction junctions may be shared; the front and back cap arcs "
            "must remain separate boundary paths before 3D placement."
        )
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

    cap_x = [
        float(vertex[xy_layer].x)
        for vertex in (*cap_front, *cap_back)
    ]
    cuff_x = [float(vertex[xy_layer].x) for vertex in cuff_vertices]
    upper_radius = max(abs(value) for value in cap_x) / 1000.0 / math.pi
    cuff_radius = max(abs(value) for value in cuff_x) / 1000.0 / math.pi
    if upper_radius <= 0 or cuff_radius <= 0:
        raise ValueError(f"Sleeve {panel['name']} has invalid sleeve radii.")

    # The profile's left/right names follow the image-view convention. The
    # HMR2 body uses anatomical left/right, so the original mapping is retained.
    body_side = "right" if panel["name"] == "left_sleeve" else "left"
    arm_surface_vertices = [
        physical_vertices[index]
        for index in segmentation.get(f"{body_side}Arm", [])
        if 0 <= index < len(physical_vertices)
    ]
    return map_sleeve_vertices(
        bm=bm,
        panel=adapter,
        xy_layer=xy_layer,
        panel_layer=panel_layer,
        shoulder=joints[f"{body_side}_shoulder"],
        elbow=joints[f"{body_side}_elbow"],
        upper_radius=upper_radius,
        cuff_radius=cuff_radius,
        sleeve_length=sleeve_length,
        arm_surface_vertices=arm_surface_vertices,
    )


def _align_sleeve_underarm_preserving_cap(
    panel: dict[str, Any],
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
    *,
    xy_layer: Any,
) -> None:
    """Align sleeve underarm edges without moving armhole-attached vertices.

    The armhole and underarm paths meet at the sleeve's armpit junction. Those
    cap vertices are already placed on the bodice armhole and must remain fixed.
    Only free underarm-edge vertices are averaged; a free vertex paired with a
    cap vertex is snapped to the cap vertex's position.
    """
    aligned_b = orient_edge_pair(edge_a, edge_b)
    cap_vertices = [
        vertex
        for edge_name, role in panel["edge_roles"].items()
        if role == "sleeve_cap"
        for vertex in panel["edge_verts"][edge_name]
    ]
    cap_vertex_ids = {vertex.index for vertex in cap_vertices}
    cap_xy = [vertex[xy_layer].copy() for vertex in cap_vertices]

    def is_cap_vertex(vertex: bmesh.types.BMVert) -> bool:
        if vertex.index in cap_vertex_ids:
            return True
        xy = vertex[xy_layer]
        return min(
            ((xy - cap_point).length for cap_point in cap_xy),
            default=float("inf"),
        ) <= 0.1

    for vertex_a, vertex_b in zip(edge_a, aligned_b):
        if vertex_a is vertex_b:
            continue
        a_is_cap = is_cap_vertex(vertex_a)
        b_is_cap = is_cap_vertex(vertex_b)

        if a_is_cap and not b_is_cap:
            vertex_b.co = vertex_a.co.copy()
        elif b_is_cap and not a_is_cap:
            vertex_a.co = vertex_b.co.copy()
        elif a_is_cap and b_is_cap:
            xy_gap = (vertex_a[xy_layer] - vertex_b[xy_layer]).length
            if xy_gap <= 0.1:
                shared_position = (vertex_a.co + vertex_b.co) * 0.5
                vertex_a.co = shared_position
                vertex_b.co = shared_position
        else:
            shared_position = (vertex_a.co + vertex_b.co) * 0.5
            vertex_a.co = shared_position
            vertex_b.co = shared_position


def _build_sleeve_surface_from_armholes(
    *,
    bm: bmesh.types.BMesh,
    panel: dict[str, Any],
    piece: dict[str, Any],
    pattern: dict[str, Any],
    front_body_edge: list[bmesh.types.BMVert],
    back_body_edge: list[bmesh.types.BMVert],
    xy_layer: Any,
    panel_layer: Any,
    joints: dict[str, Vector],
    physical_vertices: list[Vector],
    segmentation: dict[str, list[int]],
    surface_clearance_m: float,
) -> dict[str, Any]:
    """Build a two-half sleeve tube whose cap boundaries follow both bodice armholes.

    The image-derived sleeve silhouette is useful for length and cuff dimensions,
    but it is not a valid 3D correspondence for both front and back armholes when
    the synthetic back duplicates the front cap path. Build the sleeve surface
    from two independent 3D cap curves instead. The halves share the outer-side
    meridian and retain separate, coincident underarm seam edges.
    """
    panel_name = panel["name"]
    body_side = "right" if panel_name == "left_sleeve" else "left"
    shoulder = joints[f"{body_side}_shoulder"]
    elbow = joints[f"{body_side}_elbow"]
    arm_surface_vertices = [
        physical_vertices[index]
        for index in segmentation.get(f"{body_side}Arm", [])
        if 0 <= index < len(physical_vertices)
    ]
    if len(arm_surface_vertices) < 8:
        raise ValueError(
            f"Sleeve {panel_name} requires segmented upper-arm vertices; "
            f"found {len(arm_surface_vertices)}."
        )

    front_boundary = list(front_body_edge)
    back_boundary = list(back_body_edge)
    if len(front_boundary) < 8 or len(back_boundary) < 8:
        raise ValueError(
            f"Sleeve {panel_name} requires at least eight samples per armhole; "
            f"got {len(front_boundary)} and {len(back_boundary)}."
        )
    if (front_boundary[-1].co - shoulder).length < (front_boundary[0].co - shoulder).length:
        front_boundary.reverse()
    # The independently triangulated front and back armholes can have
    # different vertex counts. orient_edge_pair() is intentionally strict for
    # one-to-one sewing, so determine direction from endpoints only here; the
    # curves are arc-length-resampled immediately below.
    direct_endpoint_gap = (
        (front_boundary[0].co - back_boundary[0].co).length
        + (front_boundary[-1].co - back_boundary[-1].co).length
    )
    reverse_endpoint_gap = (
        (front_boundary[0].co - back_boundary[-1].co).length
        + (front_boundary[-1].co - back_boundary[0].co).length
    )
    if reverse_endpoint_gap < direct_endpoint_gap:
        back_boundary.reverse()

    def resample_boundary(
        boundary: list[bmesh.types.BMVert],
        count: int,
    ) -> list[Vector]:
        points = [vertex.co.copy() for vertex in boundary]
        cumulative = [0.0]
        for first, second in zip(points, points[1:]):
            cumulative.append(cumulative[-1] + (second - first).length)
        total = cumulative[-1]
        if total <= 1e-8:
            raise ValueError(f"Sleeve {panel_name} has a zero-length armhole boundary.")
        sampled: list[Vector] = []
        segment = 0
        for sample_index in range(count):
            target = total * sample_index / (count - 1)
            while segment < len(cumulative) - 2 and cumulative[segment + 1] < target:
                segment += 1
            span = cumulative[segment + 1] - cumulative[segment]
            factor = 0.0 if span <= 1e-10 else (target - cumulative[segment]) / span
            sampled.append(points[segment].lerp(points[segment + 1], factor))
        return sampled

    # The front/back bodice boundaries are independently triangulated and
    # therefore need not contain identical vertex counts. Match their
    # normalized arc-length parameterization, not their raw vertex indices.
    sample_count = max(len(front_boundary), len(back_boundary))
    front_edge = resample_boundary(front_boundary, sample_count)
    back_edge = resample_boundary(back_boundary, sample_count)

    shoulder_gap_mm = (front_edge[0] - back_edge[0]).length * 1000.0
    underarm_gap_mm = (front_edge[-1] - back_edge[-1]).length * 1000.0
    if max(shoulder_gap_mm, underarm_gap_mm) > 12.0:
        raise ValueError(
            f"Sleeve {panel_name} front/back armhole junctions do not meet: "
            f"shoulder={shoulder_gap_mm:.2f} mm, underarm={underarm_gap_mm:.2f} mm."
        )
    shoulder_position = (front_edge[0] + back_edge[0]) * 0.5
    underarm_position = (front_edge[-1] + back_edge[-1]) * 0.5
    front_edge[0] = shoulder_position.copy()
    back_edge[0] = shoulder_position.copy()
    front_edge[-1] = underarm_position.copy()
    back_edge[-1] = underarm_position.copy()

    measurements = pattern.get("garment_input", {}).get("measurements_mm", {})
    sleeve_measurement = (
        measurements.get("finished_garment", {}).get("sleeve_length", {})
        if isinstance(measurements, dict) else {}
    )
    sleeve_length_mm = float(sleeve_measurement.get("value_mm", 0.0))
    if not math.isfinite(sleeve_length_mm) or sleeve_length_mm <= 0:
        raise ValueError(
            f"Sleeve {panel_name} requires a positive finished sleeve-length measurement."
        )

    cuff_edge = next(
        (
            edge for edge in piece.get("edges", [])
            if edge.get("role") == "cuff" and edge.get("name", "").endswith("_front_cuff")
        ),
        None,
    )
    if cuff_edge is None:
        raise ValueError(f"Sleeve {panel_name} has no front cuff measurement edge.")
    cuff_width_mm = polyline_length(cuff_edge["points"])
    if cuff_width_mm <= 1.0:
        raise ValueError(f"Sleeve {panel_name} has an invalid cuff width.")
    cuff_radius = cuff_width_mm / (2.0 * math.pi * 1000.0)

    arm_path = build_arm_centerline_profile(
        shoulder,
        elbow,
        arm_surface_vertices,
    )
    arm_path_length = sum(
        (arm_path[index + 1][1] - arm_path[index][1]).length
        for index in range(len(arm_path) - 1)
    )
    if arm_path_length <= 1e-6:
        raise ValueError(f"Sleeve {panel_name} has an invalid arm centreline.")
    sleeve_reach = min(1.0, sleeve_length_mm / 1000.0 / arm_path_length)

    # Estimate the upper-arm radius from the segmented mannequin surface,
    # rather than inferring it from two coincident 2D cap paths.
    upper_station = min(0.18, max(0.08, sleeve_reach * 0.18))
    upper_center, upper_tangent = sample_arm_centerline(arm_path, upper_station)
    axial_window = max(0.012, arm_path_length * 0.045)
    upper_radii = []
    for point in arm_surface_vertices:
        offset = point - upper_center
        axial = offset.dot(upper_tangent)
        if abs(axial) > axial_window:
            continue
        radial = offset - upper_tangent * axial
        if radial.length > 0.01:
            upper_radii.append(radial.length)
    if len(upper_radii) < 8:
        raise ValueError(
            f"Sleeve {panel_name} could not estimate an upper-arm radius "
            f"from the segmented mesh ({len(upper_radii)} samples)."
        )
    upper_radii.sort()
    upper_radius = upper_radii[len(upper_radii) // 2]
    upper_radius = max(upper_radius, cuff_radius * 1.05) + max(0.0, surface_clearance_m)

    centre0, tangent0 = sample_arm_centerline(arm_path, 0.0)

    def radial_directions(edge: list[bmesh.types.BMVert]) -> list[Vector]:
        raw = []
        for vertex in edge:
            offset = vertex - centre0
            offset -= tangent0 * offset.dot(tangent0)
            raw.append(offset)
        valid = [index for index, vector in enumerate(raw) if vector.length > 1e-6]
        if not valid:
            raise ValueError(f"Sleeve {panel_name} has no usable armhole radial directions.")
        for index, vector in enumerate(raw):
            if vector.length <= 1e-6:
                nearest = min(valid, key=lambda candidate: abs(candidate - index))
                raw[index] = raw[nearest].copy()
            raw[index].normalize()
        return raw

    front_edge_radials = radial_directions(front_edge)
    back_edge_radials = radial_directions(back_edge)

    def shared_direction(first: Vector, second: Vector) -> Vector:
        result = first + second
        if result.length <= 1e-6:
            result = first.copy()
        result.normalize()
        return result

    # Use the measured cap endpoints to establish the shared outer/underarm
    # meridians, then sweep the front and back surfaces along complementary
    # semicircles around the anatomical arm axis. The two image-derived cap
    # paths can be almost coincident in 3D (especially with a mirrored back
    # proxy); using their local radial directions directly collapses the sleeve.
    outer_direction = shared_direction(front_edge_radials[0], back_edge_radials[0])
    underarm_direction = shared_direction(front_edge_radials[-1], back_edge_radials[-1])
    arm_axis = tangent0.normalized()

    def rotate_around_axis(vector: Vector, axis: Vector, angle: float) -> Vector:
        cosine = math.cos(angle)
        sine = math.sin(angle)
        rotated = (
            vector * cosine
            + axis.cross(vector) * sine
            + axis * (axis.dot(vector) * (1.0 - cosine))
        )
        if rotated.length <= 1e-8:
            raise ValueError(f"Sleeve {panel_name} generated a zero radial direction.")
        rotated.normalize()
        return rotated

    front_reference = Vector((0.0, 0.0, 1.0))
    front_reference -= arm_axis * front_reference.dot(arm_axis)
    if front_reference.length <= 1e-6:
        front_reference = Vector((1.0, 0.0, 0.0))
        front_reference -= arm_axis * front_reference.dot(arm_axis)
    front_reference.normalize()

    positive_midpoint = rotate_around_axis(outer_direction, arm_axis, math.pi * 0.5)
    negative_midpoint = rotate_around_axis(outer_direction, arm_axis, -math.pi * 0.5)
    front_arc_angle = (
        math.pi
        if positive_midpoint.dot(front_reference) >= negative_midpoint.dot(front_reference)
        else -math.pi
    )
    back_arc_angle = -front_arc_angle
    front_radials = [
        rotate_around_axis(
            outer_direction,
            arm_axis,
            front_arc_angle * sample_index / (sample_count - 1),
        )
        for sample_index in range(sample_count)
    ]
    back_radials = [
        rotate_around_axis(
            outer_direction,
            arm_axis,
            back_arc_angle * sample_index / (sample_count - 1),
        )
        for sample_index in range(sample_count)
    ]
    underarm_endpoint_radial_mismatch_deg = math.degrees(
        math.acos(
            max(-1.0, min(1.0, underarm_direction.dot(-outer_direction)))
        )
    )

    underarm_names = [
        name for name, role in panel["edge_roles"].items()
        if role == "underarm_seam"
    ]
    station_count = max(
        12,
        max((len(panel["edge_verts"].get(name, [])) for name in underarm_names), default=24),
    )
    station_count = min(station_count, 48)

    # Remove the provisional silhouette face. The new sleeve is lofted from
    # the real 3D front/back armhole curves, with a shared outer meridian and
    # separate underarm seam edges.
    old_vertices = [
        vertex for vertex in bm.verts
        if vertex[panel_layer] == panel["panel_id"]
    ]
    if not old_vertices:
        raise ValueError(f"Sleeve {panel_name} has no provisional panel vertices to replace.")
    bmesh.ops.delete(bm, geom=old_vertices, context="VERTS")

    front_grid: list[list[bmesh.types.BMVert]] = [
        [None for _ in range(sample_count)] for _ in range(station_count)
    ]
    back_grid: list[list[bmesh.types.BMVert]] = [
        [None for _ in range(sample_count)] for _ in range(station_count)
    ]

    def create_vertex(
        position: Vector,
        station_index: int,
        sample_index: int,
    ) -> bmesh.types.BMVert:
        vertex = bm.verts.new(position)
        vertex[panel_layer] = panel["panel_id"]
        # This is a stable parameter-space coordinate for seam-role checks;
        # it is no longer used to project the lofted surface onto the 2D panel.
        vertex[xy_layer] = Vector((float(sample_index), float(station_index), 0.0))
        return vertex

    for station_index in range(station_count):
        station = station_index / (station_count - 1)
        arm_station = station * sleeve_reach
        centre, tangent = sample_arm_centerline(arm_path, arm_station)
        radius = upper_radius + (cuff_radius - upper_radius) * station

        for sample_index in range(sample_count):
            front_top = front_edge[sample_index].copy()
            back_top = back_edge[sample_index].copy()
            if sample_index == 0:
                front_top = shoulder_position.copy()
                back_top = shoulder_position.copy()
            elif sample_index == sample_count - 1:
                front_top = underarm_position.copy()
                back_top = underarm_position.copy()

            front_radial = front_radials[sample_index]
            back_radial = back_radials[sample_index]
            front_radial = front_radial - tangent * front_radial.dot(tangent)
            back_radial = back_radial - tangent * back_radial.dot(tangent)
            if front_radial.length <= 1e-6:
                front_radial = front_radials[sample_index].copy()
            if back_radial.length <= 1e-6:
                back_radial = back_radials[sample_index].copy()
            front_radial.normalize()
            back_radial.normalize()

            front_target = centre + front_radial * radius
            back_target = centre + back_radial * radius
            blend = station * station * (3.0 - 2.0 * station)
            front_position = (
                front_top.copy()
                if station_index == 0
                else front_top.lerp(front_target, blend)
            )
            back_position = (
                back_top.copy()
                if station_index == 0
                else back_top.lerp(back_target, blend)
            )

            if sample_index == 0:
                shared_position = (front_position + back_position) * 0.5
                shared_vertex = create_vertex(shared_position, station_index, sample_index)
                front_grid[station_index][sample_index] = shared_vertex
                back_grid[station_index][sample_index] = shared_vertex
            else:
                front_vertex = create_vertex(front_position, station_index, sample_index)
                back_vertex = create_vertex(back_position, station_index, sample_index)
                front_grid[station_index][sample_index] = front_vertex
                back_grid[station_index][sample_index] = back_vertex

    for station_index in range(station_count - 1):
        for sample_index in range(sample_count - 1):
            front_face = (
                front_grid[station_index][sample_index],
                front_grid[station_index + 1][sample_index],
                front_grid[station_index + 1][sample_index + 1],
                front_grid[station_index][sample_index + 1],
            )
            back_face = (
                back_grid[station_index][sample_index + 1],
                back_grid[station_index + 1][sample_index + 1],
                back_grid[station_index + 1][sample_index],
                back_grid[station_index][sample_index],
            )
            bm.faces.new(front_face)
            bm.faces.new(back_face)

    cap_names = [
        name for name, role in panel["edge_roles"].items()
        if role == "sleeve_cap"
    ]
    front_cap_name = next(
        (name for name in cap_names if panel["edge_source_views"].get(name) == "front"),
        None,
    )
    back_cap_name = next(
        (name for name in cap_names if panel["edge_source_views"].get(name) == "back"),
        None,
    )
    front_underarm_name = next(
        (name for name in underarm_names if "_front_" in name),
        None,
    )
    back_underarm_name = next(
        (name for name in underarm_names if "_back_" in name),
        None,
    )
    front_cuff_name = next(
        (
            name for name, role in panel["edge_roles"].items()
            if role == "cuff" and "_front_" in name
        ),
        None,
    )
    back_cuff_name = next(
        (
            name for name, role in panel["edge_roles"].items()
            if role == "cuff" and "_back_" in name
        ),
        None,
    )
    front_outline_name = next(
        (
            name for name, role in panel["edge_roles"].items()
            if role == "outer_sleeve_outline" and "_front_" in name
        ),
        None,
    )
    back_outline_name = next(
        (
            name for name, role in panel["edge_roles"].items()
            if role == "outer_sleeve_outline" and "_back_" in name
        ),
        None,
    )
    required_names = (
        front_cap_name, back_cap_name,
        front_underarm_name, back_underarm_name,
        front_cuff_name, back_cuff_name,
        front_outline_name, back_outline_name,
    )
    if any(name is None for name in required_names):
        raise ValueError(f"Sleeve {panel_name} has incomplete front/back edge roles.")

    front_underarm = [front_grid[index][-1] for index in range(station_count)]
    back_underarm = [back_grid[index][-1] for index in range(station_count)]
    front_outline = [front_grid[index][0] for index in range(station_count)]
    back_outline = [back_grid[index][0] for index in range(station_count)]
    panel["edge_verts"] = {
        front_cap_name: front_grid[0],
        back_cap_name: back_grid[0],
        front_underarm_name: front_underarm,
        back_underarm_name: back_underarm,
        front_cuff_name: front_grid[-1],
        back_cuff_name: back_grid[-1],
        front_outline_name: front_outline,
        back_outline_name: back_outline,
    }

    bm.verts.index_update()
    bm.normal_update()

    # Verify the two cap paths are now distinct except at their shared shoulder.
    shared_cap_ids = {
        vertex.index for vertex in panel["edge_verts"][front_cap_name]
    } & {
        vertex.index for vertex in panel["edge_verts"][back_cap_name]
    }
    if shared_cap_ids != {panel["edge_verts"][front_cap_name][0].index}:
        raise ValueError(
            f"Sleeve {panel_name} cap loft has unexpected shared vertices: "
            f"{len(shared_cap_ids)} (expected the single shoulder junction)."
        )

    underarm_seam_max_gap_mm = max(
        (front.co - back.co).length * 1000.0
        for front, back in zip(front_underarm, back_underarm)
    )
    if underarm_seam_max_gap_mm > 1e-4:
        raise ValueError(
            f"Sleeve {panel_name} underarm half-surfaces do not meet: "
            f"{underarm_seam_max_gap_mm:.4f} mm."
        )

    radial_separations = []
    for sample_index in range(1, sample_count - 1):
        dot = max(
            -1.0,
            min(1.0, front_radials[sample_index].dot(back_radials[sample_index])),
        )
        radial_separations.append(math.degrees(math.acos(dot)))
    radial_separations.sort()
    midpoint_index = sample_count // 2
    radial_separation_deg = radial_separations[len(radial_separations) // 2]
    return {
        "method": "front_back_armhole_loft",
        "front_cap_samples": sample_count,
        "back_cap_samples": sample_count,
        "longitudinal_stations": station_count,
        "sleeve_length_mm": sleeve_length_mm,
        "sleeve_reach_fraction": sleeve_reach,
        "upper_radius_mm": upper_radius * 1000.0,
        "cuff_radius_mm": cuff_radius * 1000.0,
        "front_back_radial_separation_deg": radial_separation_deg,
        "front_back_radial_separation_min_deg": radial_separations[0],
        "front_back_radial_separation_median_deg": radial_separation_deg,
        "front_back_radial_separation_max_deg": radial_separations[-1],
        "underarm_endpoint_radial_mismatch_deg": underarm_endpoint_radial_mismatch_deg,
        "radial_mapping": "complementary_semicircles_about_arm_axis",
        "surface_clearance_mm": surface_clearance_m * 1000.0,
        "shared_shoulder_endpoint_gap_before_alignment_mm": shoulder_gap_mm,
        "shared_underarm_endpoint_gap_before_alignment_mm": underarm_gap_mm,
        "underarm_seam_max_gap_mm": underarm_seam_max_gap_mm,
    }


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


def _mesh_face_component_report(mesh: bpy.types.Mesh) -> dict[str, Any]:
    """Inspect face connectivity, manifoldness and remaining garment openings."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        component_sizes = _face_component_sizes(bm)
        non_manifold_edges = sum(
            1 for edge in bm.edges if len(edge.link_faces) > 2
        )
        boundary_edges = [
            edge for edge in bm.edges if len(edge.link_faces) == 1
        ]
        boundary_adjacency: dict[Any, list[Any]] = {}
        for edge in boundary_edges:
            first, second = edge.verts
            boundary_adjacency.setdefault(first, []).append(second)
            boundary_adjacency.setdefault(second, []).append(first)

        unseen = set(boundary_adjacency)
        boundary_loop_count = 0
        boundary_chain_count = 0
        boundary_component_edge_counts = []
        while unseen:
            seed = unseen.pop()
            stack = [seed]
            component_vertices = {seed}
            while stack:
                current = stack.pop()
                for neighbour in boundary_adjacency.get(current, []):
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        component_vertices.add(neighbour)
                        stack.append(neighbour)
            component_edge_count = sum(
                len(boundary_adjacency[vertex])
                for vertex in component_vertices
            ) // 2
            boundary_component_edge_counts.append(component_edge_count)
            if all(
                len(boundary_adjacency[vertex]) == 2
                for vertex in component_vertices
            ):
                boundary_loop_count += 1
            else:
                boundary_chain_count += 1

        return {
            "face_component_count": len(component_sizes),
            "largest_face_components": component_sizes[:8],
            "non_manifold_edge_count": non_manifold_edges,
            "boundary_edge_count": len(boundary_edges),
            "boundary_loop_count": boundary_loop_count,
            "boundary_chain_count": boundary_chain_count,
            "largest_boundary_components": sorted(
                boundary_component_edge_counts,
                reverse=True,
            )[:12],
        }
    finally:
        bm.free()


def _weld_sewing_vertex_pairs(
    mesh: bpy.types.Mesh,
    vertex_pairs: list[tuple[int, int]],
    *,
    tolerance_m: float,
) -> dict[str, Any]:
    """Weld corresponding seam vertices after cloth relaxation.

    Sewing springs keep independently cut panels together during simulation.
    Once the solver has brought every pair within tolerance, those pairs are
    merged into shared mesh vertices so the exported garment is one connected
    surface rather than four overlapping islands.
    """
    if not vertex_pairs:
        raise ValueError("Cannot weld a garment without recorded sewing vertex pairs.")

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        vertex_count = len(bm.verts)
        parent = list(range(vertex_count))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first: int, second: int) -> None:
            root_a, root_b = find(first), find(second)
            if root_a != root_b:
                parent[max(root_a, root_b)] = min(root_a, root_b)

        max_gap_m = 0.0
        for first, second in vertex_pairs:
            if (
                first < 0 or second < 0
                or first >= vertex_count or second >= vertex_count
            ):
                raise ValueError(
                    "A recorded sewing pair references a vertex outside the "
                    "post-simulation garment mesh."
                )
            gap = (bm.verts[first].co - bm.verts[second].co).length
            max_gap_m = max(max_gap_m, gap)
            if gap > tolerance_m:
                raise ValueError(
                    "Cannot weld a seam whose simulated vertices have separated "
                    f"by {gap * 1000:.2f} mm; limit is {tolerance_m * 1000:.2f} mm."
                )
            union(first, second)

        groups: dict[int, list[int]] = {}
        for first, second in vertex_pairs:
            groups.setdefault(find(first), [])
            groups.setdefault(find(second), [])
        for index in range(vertex_count):
            root = find(index)
            if root in groups:
                groups[root].append(index)

        target_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
        for members in groups.values():
            if len(members) < 2:
                continue
            target_index = min(members)
            target = bm.verts[target_index]
            average = sum(
                (bm.verts[index].co for index in members),
                Vector((0.0, 0.0, 0.0)),
            ) / len(members)
            target.co = average
            for index in members:
                if index != target_index:
                    target_map[bm.verts[index]] = target

        if not target_map:
            raise ValueError("No distinct seam vertices were available to weld.")

        bmesh.ops.weld_verts(bm, targetmap=target_map)
        loose_vertices = [vertex for vertex in bm.verts if not vertex.link_faces]
        if loose_vertices:
            bmesh.ops.delete(bm, geom=loose_vertices, context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        merged_vertex_count = len(target_map)
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()

    topology = _mesh_face_component_report(mesh)
    if topology["face_component_count"] != 1:
        raise ValueError(
            "Welding did not produce one connected garment surface: "
            f"{topology['face_component_count']} face components remain."
        )
    if topology["non_manifold_edge_count"] != 0:
        raise ValueError(
            "Welding produced non-manifold garment edges: "
            f"{topology['non_manifold_edge_count']}."
        )

    return {
        "welded_pair_count": len(vertex_pairs),
        "merged_vertex_count": merged_vertex_count,
        "max_gap_before_weld_mm": max_gap_m * 1000.0,
        "tolerance_mm": tolerance_m * 1000.0,
        "topology": topology,
    }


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

    exploratory_preview = bool(args.exploratory_preview)
    if pattern.get("diagnostic_only") is True and not exploratory_preview:
        raise ValueError(
            "Diagnostic-only image-guided patterns cannot be assembled in validated 3D mode. "
            "Use --exploratory-preview only for a static, non-validated visual diagnostic."
        )
    if exploratory_preview:
        validate_exploratory_preview_pattern(
            pattern,
            seam_length_tolerance=args.seam_length_tolerance,
        )

    # A generated pattern carries its original input provenance. Never allow a
    # catalogue front image, synthetic back proxy, or unverified scale to be
    # promoted into a physical 3D garment merely by passing the review flag.
    garment_input = pattern.get("garment_input")
    if isinstance(garment_input, dict) and not exploratory_preview:
        input_images = garment_input.get("images", {})
        invalid_views = [
            view for view in ("front", "back")
            if input_images.get(view, {}).get("source_type") != "flat_lay"
        ]
        if invalid_views:
            details = ", ".join(
                f"{view}={input_images.get(view, {}).get('source_type', 'missing')}"
                for view in invalid_views
            )
            raise ValueError(
                "3D fitting requires real front and back flat-lay photographs of "
                "the same physical garment. Rejected input provenance: "
                f"{details}. A catalogue image or synthetic back proxy may be used "
                "for exploratory 2D work, but not as physical fitting evidence."
            )
        scale = pattern.get("physical_scale", {})
        if (
            scale.get("status") != "calibrated"
            or scale.get("independently_validated") is not True
        ):
            raise ValueError(
                "3D fitting requires independently validated physical scale. "
                "The current pattern scale is estimated or insufficiently checked."
            )
        measurement_validation = pattern.get("measurement_validation", {})
        if measurement_validation.get("status") != "passed":
            raise ValueError(
                "3D fitting requires all applicable finished-garment measurement "
                "checks to pass; inspect the 2D pattern and measurement diagnostics first."
            )
        sewing_validation = pattern.get("sewing_validation", {})
        if sewing_validation.get("length_compatibility_passed") is not True:
            raise ValueError(
                "3D fitting requires compatible sewing-edge lengths across all panels."
            )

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
        )
        panels[piece_name] = panel
        edge_projection_report[piece_name] = diagnostics

    bmesh.ops.triangulate(
        bm,
        faces=list(bm.faces),
        quad_method="BEAUTY",
        ngon_method="BEAUTY",
    )
    if args.subdivision_cuts:
        interior_edges = [edge for edge in bm.edges if not edge.is_boundary]
        if interior_edges:
            bmesh.ops.subdivide_edges(
                bm,
                edges=interior_edges,
                cuts=args.subdivision_cuts,
                use_grid_fill=True,
            )

    rebuild_panel_edge_vertices(bm, panels, xy_layer, panel_layer)

    # Map front and back bodices onto opposite sides of the same physical body.
    for vertex in bm.verts:
        panel_id = vertex[panel_layer]
        if panel_id not in (0, 1):
            continue
        panel_name = "front_bodice" if panel_id == 0 else "back_bodice"
        panel = panels[panel_name]
        xy = vertex[xy_layer]
        vertex.co = body_surface.surface_point(
            float(xy.x),
            float(xy.y),
            panel["polygon"],
            1 if panel_id == 0 else -1,
        )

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
        neck_anchor = body_surface.neck_side_points[body_side]
        shoulder_anchor = body_surface.shoulder_surface_points[body_side]
        shoulder_path = body_surface.shoulder_surface_path(
            neck_anchor,
            shoulder_anchor,
            samples=33,
        )
        # Follow the actual torso/shoulder surface instead of drawing a straight
        # 3D chord between the neck and shoulder anchors. The chord cut through
        # the mannequin and pulled the shoulder panels inward, creating folds
        # before cloth simulation even began.
        place_shoulder_seam(
            front_vertices,
            back_vertices,
            xy_layer=xy_layer,
            shoulder_path=shoulder_path,
        )
        pinned_vertices.extend(front_vertices)
        pinned_vertices.extend(back_vertices)

    for seam in seams:
        if seam["type"] != "side":
            continue
        vertices_a = _edge_vertices(panels, seam["edge_a"])
        vertices_b = _edge_vertices(panels, seam["edge_b"])
        vertices_a, vertices_b = align_body_seams(
            vertices_a,
            vertices_b,
            "side",
        )
        panels[seam["edge_a"]["piece"]]["edge_verts"][seam["edge_a"]["name"]] = vertices_a
        panels[seam["edge_b"]["piece"]]["edge_verts"][seam["edge_b"]["name"]] = vertices_b

    arm_mapping_report = {}
    for sleeve_name in ("left_sleeve", "right_sleeve"):
        front_seam = next(
            seam for seam in seams
            if seam["type"] == "armhole"
            and any(
                ref["piece"] == sleeve_name
                and pieces[ref["piece"]]["kind"] == "sleeve"
                for ref in (seam["edge_a"], seam["edge_b"])
            )
            and any(ref["piece"] == "front_bodice" for ref in (seam["edge_a"], seam["edge_b"]))
        )
        back_seam = next(
            seam for seam in seams
            if seam["type"] == "armhole"
            and any(ref["piece"] == sleeve_name for ref in (seam["edge_a"], seam["edge_b"]))
            and any(ref["piece"] == "back_bodice" for ref in (seam["edge_a"], seam["edge_b"]))
        )
        front_body_ref = next(
            ref for ref in (front_seam["edge_a"], front_seam["edge_b"])
            if ref["piece"] == "front_bodice"
        )
        back_body_ref = next(
            ref for ref in (back_seam["edge_a"], back_seam["edge_b"])
            if ref["piece"] == "back_bodice"
        )
        arm_mapping_report[sleeve_name] = _build_sleeve_surface_from_armholes(
            bm=bm,
            panel=panels[sleeve_name],
            piece=pieces[sleeve_name],
            pattern=pattern,
            front_body_edge=_edge_vertices(panels, front_body_ref),
            back_body_edge=_edge_vertices(panels, back_body_ref),
            xy_layer=xy_layer,
            panel_layer=panel_layer,
            joints=joints,
            physical_vertices=physical_vertices,
            segmentation=segmentation,
            surface_clearance_m=args.surface_clearance,
        )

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
        # Synthetic back and front armholes can have different boundary
        # tessellation counts. Subdivide the lower-density physical boundary
        # along its existing BMesh edges, then retain the new chains so every
        # later sewing stage sees the same topological samples.
        sleeve_edge = _orient_unequal_edge_pair(body_edge, sleeve_edge)
        body_edge, sleeve_edge = equalize_sewing_boundary_samples(
            body_edge,
            sleeve_edge,
        )
        panels[body_ref["piece"]]["edge_verts"][body_ref["name"]] = body_edge
        panels[sleeve_ref["piece"]]["edge_verts"][sleeve_ref["name"]] = sleeve_edge
        for body_vertex, sleeve_vertex in zip(body_edge, sleeve_edge):
            sleeve_vertex.co = body_vertex.co.copy()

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
            xy_layer=xy_layer,
        )

    aligned_seam_pairs: dict[str, tuple[list[bmesh.types.BMVert], list[bmesh.types.BMVert]]] = {}
    # Underarm junction handling can rebind shared boundary samples. Re-pin
    # the armhole edges after that operation so the final 3D seam state is
    # authoritative before the gap check and sewing-vertex pairing.
    for seam in seams:
        if seam["type"] != "armhole":
            continue
        ref_a, ref_b = seam["edge_a"], seam["edge_b"]
        if pieces[ref_a["piece"]]["kind"] == "bodice":
            body_ref, sleeve_ref = ref_a, ref_b
        else:
            body_ref, sleeve_ref = ref_b, ref_a
        body_edge = _edge_vertices(panels, body_ref)
        sleeve_edge = _edge_vertices(panels, sleeve_ref)
        aligned_sleeve = orient_edge_pair(body_edge, sleeve_edge)
        before_gap_mm = max(
            ((body_vertex.co - sleeve_vertex.co).length * 1000.0)
            for body_vertex, sleeve_vertex in zip(body_edge, aligned_sleeve)
        )
        for body_vertex, sleeve_vertex in zip(body_edge, aligned_sleeve):
            sleeve_vertex.co = body_vertex.co.copy()
        after_gap_mm = max(
            ((body_vertex.co - sleeve_vertex.co).length * 1000.0)
            for body_vertex, sleeve_vertex in zip(body_edge, aligned_sleeve)
        )
        aligned_seam_pairs[seam["name"]] = (body_edge, aligned_sleeve)
        print(
            f"FINAL ARMHOLE PIN {seam['name']}: "
            f"{before_gap_mm:.3f} mm -> {after_gap_mm:.3f} mm"
        )

    seam_gap_report = []
    seam_validation_passed = True
    sewing_edge_count = 0
    sewing_vertex_pairs: list[tuple[int, int]] = []
    for seam in seams:
        if seam["name"] in aligned_seam_pairs:
            vertices_a, aligned_b = aligned_seam_pairs[seam["name"]]
            stored_gap_mm = max(
                ((a.co - b.co).length * 1000.0)
                for a, b in zip(vertices_a, aligned_b)
            )
            print(
                f"USING STORED ARMHOLE PAIR {seam['name']}: "
                f"{stored_gap_mm:.3f} mm; samples={len(vertices_a)}"
            )
        else:
            ref_a, ref_b = seam["edge_a"], seam["edge_b"]
            vertices_a = _edge_vertices(panels, ref_a)
            vertices_b = _edge_vertices(panels, ref_b)
            vertices_b = _orient_unequal_edge_pair(vertices_a, vertices_b)
            vertices_a, aligned_b = equalize_sewing_boundary_samples(
                vertices_a,
                vertices_b,
            )
            # Persist the subdivided chains: later seam checks and topology
            # operations must use the same real BMesh boundary vertices.
            panels[ref_a["piece"]]["edge_verts"][ref_a["name"]] = vertices_a
            panels[ref_b["piece"]]["edge_verts"][ref_b["name"]] = aligned_b
            aligned_seam_pairs[seam["name"]] = (vertices_a, aligned_b)
            print(
                f"ALIGNED SEWING BOUNDARY {seam['name']}: "
                f"{len(vertices_a)} matched samples"
            )
        gaps = [
            (a.co - b.co).length
            for a, b in zip(vertices_a, aligned_b)
        ]
        mean_gap = sum(gaps) / len(gaps)
        max_gap_index = max(range(len(gaps)), key=gaps.__getitem__)
        max_gap = gaps[max_gap_index]
        max_gap_a = vertices_a[max_gap_index].co
        max_gap_b = aligned_b[max_gap_index].co
        print(f"FINAL SEAM CHECK {seam['name']}: {max_gap * 1000.0:.3f} mm")
        seam_gap_report.append({
            "name": seam["name"],
            "sample_count": len(gaps),
            "mean_gap_mm": mean_gap * 1000.0,
            "max_gap_mm": max_gap * 1000.0,
            "max_gap_sample_index": max_gap_index,
            "max_gap_point_a_m": [float(v) for v in max_gap_a],
            "max_gap_point_b_m": [float(v) for v in max_gap_b],
        })
        if max_gap > 0.002:
            seam_validation_passed = False
            if not exploratory_preview:
                raise ValueError(
                    f"Sewing seam {seam['name']} remains open after placement "
                    f"(maximum gap {max_gap * 1000:.2f} mm)."
                )
            print(
                f"EXPLORATORY PREVIEW ONLY: {seam['name']} remains open "
                f"({max_gap * 1000.0:.3f} mm); skipping cloth simulation and weld."
            )
        sewing_vertex_pairs.extend(
            (vertex_a.index, vertex_b.index)
            for vertex_a, vertex_b in zip(vertices_a, aligned_b)
            if vertex_a is not vertex_b
        )
        # Separate vertices are required while cloth sewing springs relax the
        # cut panels. They are welded into shared topology after simulation.
        sewing_edge_count += connect_sewing_spring(bm, vertices_a, aligned_b)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.verts.index_update()

    # Diagnose shared sleeve-cap vertices while the BMesh is still alive.
    # Use stable integer indices and copied coordinates only: BMVert wrappers
    # become invalid as soon as the BMesh is freed below.
    pin_indices = sorted({vertex.index for vertex in pinned_vertices})
    shared_armhole_vertex_targets: dict[int, list[dict[str, Any]]] = {}
    for seam_name, (body_vertices, sleeve_vertices) in aligned_seam_pairs.items():
        for body_vertex, sleeve_vertex in zip(body_vertices, sleeve_vertices):
            shared_armhole_vertex_targets.setdefault(sleeve_vertex.index, []).append({
                "seam": seam_name,
                "sleeve_vertex_index": int(sleeve_vertex.index),
                "body_vertex_index": int(body_vertex.index),
                "target_m": [float(value) for value in body_vertex.co],
            })
    shared_armhole_vertex_conflicts = []
    for targets in shared_armhole_vertex_targets.values():
        if len(targets) < 2:
            continue
        target_vectors = [Vector(item["target_m"]) for item in targets]
        max_target_spread_mm = max(
            (a - b).length * 1000.0
            for index, a in enumerate(target_vectors)
            for b in target_vectors[index + 1:]
        )
        shared_armhole_vertex_conflicts.append({
            "sleeve_vertex_index": targets[0]["sleeve_vertex_index"],
            "seam_targets": targets,
            "max_target_spread_mm": max_target_spread_mm,
        })
    print(
        "SHARED ARMHOLE VERTEX DIAGNOSTIC: "
        f"{len(shared_armhole_vertex_conflicts)} sleeve vertices have multiple seam targets"
    )

    garment_mesh = bpy.data.meshes.new("FITTED_ImageGuided_Garment_Mesh")
    bm.to_mesh(garment_mesh)
    bm.free()
    garment_mesh.update()

    topology_before_simulation = _mesh_face_component_report(garment_mesh)
    expected_panel_components = len(pieces)
    if topology_before_simulation["face_component_count"] != expected_panel_components:
        raise ValueError(
            "Expected one face component per fabric panel before simulation: "
            f"{topology_before_simulation['face_component_count']} components for "
            f"{expected_panel_components} panels."
        )
    if topology_before_simulation["non_manifold_edge_count"] != 0:
        raise ValueError(
            "Panel construction produced non-manifold edges before sewing: "
            f"{topology_before_simulation['non_manifold_edge_count']}."
        )

    garment_mesh.update()
    garment = bpy.data.objects.new("FITTED_ImageGuided_Garment", garment_mesh)
    bpy.context.scene.collection.objects.link(garment)
    garment.data.materials.append(create_material())
    garment["pattern_profile"] = pattern["profile_name"]
    garment["units"] = "metres"
    garment["panel_count"] = len(pieces)
    garment["seam_count"] = len(seams)
    garment["sewing_spring_edges"] = sewing_edge_count
    garment["seams_coincident_before_simulation"] = seam_validation_passed
    garment["body_height_cm"] = height_cm
    garment["seam_allowances_included"] = False
    garment["physical_scale_status"] = scale_status
    garment["edge_projection_tolerance_mm"] = args.edge_snap_tolerance_mm
    garment["pattern_geometry_review_required"] = bool(
        pattern.get("requires_visual_review", True)
    )
    garment["pattern_review_signoff"] = (
        "assistant_exploratory_visual_review"
        if exploratory_preview else "operator_confirmed"
    )
    garment["exploratory_preview_only"] = exploratory_preview
    garment["physical_fit_validated"] = not exploratory_preview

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
    cloth.use_sewing_springs = True
    cloth.sewing_force_max = args.sewing_force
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

    simulate_cloth = not args.no_simulate and seam_validation_passed
    if simulate_cloth:
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
        bpy.ops.object.select_all(action="DESELECT")
        garment.select_set(True)
        bpy.context.view_layer.objects.active = garment
        bpy.ops.object.modifier_apply(modifier=cloth_modifier.name)
    else:
        garment.modifiers.remove(cloth_modifier)

    if seam_validation_passed:
        seam_weld_report = _weld_sewing_vertex_pairs(
            garment.data,
            sewing_vertex_pairs,
            tolerance_m=args.seam_weld_tolerance_mm / 1000.0,
        )
    else:
        seam_weld_report = {
            "status": "skipped_unresolved_seam_gaps",
            "welded_pair_count": 0,
            "topology": topology_before_simulation,
        }
    topology_after_assembly = seam_weld_report["topology"]
    garment["seam_vertex_pairs_welded"] = seam_weld_report["welded_pair_count"]
    if topology_after_assembly["non_manifold_edge_count"] != 0:
        raise ValueError(
            "The garment build produced non-manifold edges: "
            f"{topology_after_assembly['non_manifold_edge_count']}."
        )
    garment["seam_topology_welded"] = seam_validation_passed
    garment["face_component_count"] = topology_after_assembly["face_component_count"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    export_obj(
        garment,
        output_path,
        apply_modifiers=not args.no_simulate,
    )
    render_path = (
        Path(args.render_output).expanduser().resolve()
        if args.render_output else None
    )
    if render_path is not None:
        configure_garment_render(
            bpy.context.scene,
            garment,
            mannequin,
            render_path,
            show_mannequin=not args.hide_mannequin,
        )
        bpy.ops.render.render(write_still=True)

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))


    report = {
        "schema_version": 1,
        "profile_name": pattern["profile_name"],
        "units": "metres",
        "physical_scale_status": scale_status,
        "assembly_mode": "exploratory_preview" if exploratory_preview else "validated_physical_assembly",
        "physical_fit_validated": not exploratory_preview,
        "source_evidence_status": pattern.get("input_manifest", {}).get("image_sources"),
        "pattern_visual_review_required": bool(pattern.get("requires_visual_review", True)),
        "pattern_review_signoff": (
            "assistant_exploratory_visual_review"
            if exploratory_preview else "operator_confirmed"
        ),
        "exploratory_preview_only": exploratory_preview,
        "body_height_cm": height_cm,
        "panel_count": len(pieces),
        "seam_count": len(seams),
        "seam_validation_passed": seam_validation_passed,
        "seam_gap_tolerance_mm": 2.0,
        "sewing_spring_edges": sewing_edge_count,
        "seam_vertex_pairs_welded": seam_weld_report["welded_pair_count"],
        "seams_remain_separate_panel_boundaries": not seam_validation_passed,
        "seam_weld": {
            key: value
            for key, value in seam_weld_report.items()
            if key != "topology"
        },
        "edge_snap_tolerance_mm": args.edge_snap_tolerance_mm,
        "edge_projection": edge_projection_report,
        "arm_mapping": arm_mapping_report,
        "sewing_seam_lengths": seam_checks,
        "seam_gaps_before_simulation": seam_gap_report,
        "shared_armhole_vertex_conflicts": shared_armhole_vertex_conflicts,
        "seam_topology_before_simulation": topology_before_simulation,
        "seam_topology_after_assembly": topology_after_assembly,
        "simulation": {
            "status": (
                "skipped_unresolved_seam_gaps"
                if not seam_validation_passed
                else "not_run" if args.no_simulate else "completed"
            ),
            "frames": args.frames if simulate_cloth else 0,
            "gravity_scale": args.gravity_scale,
        },
        "outputs": {
            "obj": str(output_path),
            "blend": str(blend_path),
            "render": str(render_path) if render_path is not None else None,
        },
        "limitations": [
            *(
                [
                    "Exploratory preview only: catalogue front imagery and a synthetic back proxy are not independent physical garment evidence.",
                    "Mannequin placement is a visual diagnostic, not a validated fit or manufacturing-ready result.",
                    "No cloth simulation was run in exploratory-preview mode.",
                ]
                if exploratory_preview else []
            ),
            *(
                ["Diagnostic preview only: one or more sewing seams remain open; panels were not welded."]
                if not seam_validation_passed else []
            ),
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
    print(f"Sewing spring edges: {sewing_edge_count}")
    print(
        "Welded seam vertex pairs:",
        seam_weld_report["welded_pair_count"],
    )
    max_gap_before_weld_mm = seam_weld_report.get("max_gap_before_weld_mm")
    if max_gap_before_weld_mm is None:
        max_gap_before_weld_mm = max(
            (item["max_gap_mm"] for item in seam_gap_report),
            default=0.0,
        )
    print(
        "Maximum seam gap before welding:",
        f"{max_gap_before_weld_mm:.3f} mm",
    )
    print(f"Connected face components: {topology_after_assembly['face_component_count']}")
    print(f"Physical scale: {scale_status}")
    print(f"Simulation: {'skipped' if args.no_simulate else 'completed'}")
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
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
