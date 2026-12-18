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
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector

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
place_shoulder_seam = _helpers.place_shoulder_seam
align_body_seams = _helpers.align_body_seams
align_sleeve_underarm_seam = _helpers.align_sleeve_underarm_seam
map_sleeve_vertices = _helpers.map_sleeve_vertices
build_sleeve_cap_profile = _helpers.build_sleeve_cap_profile
interpolate_scalar = _helpers.interpolate_scalar
connect_sewing_spring = _helpers.connect_sewing_spring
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
    parser.add_argument("--gravity-scale", type=float, default=0.2)
    parser.add_argument("--sewing-force", type=float, default=30.0)
    parser.add_argument("--collision-distance", type=float, default=0.006)
    parser.add_argument("--surface-clearance", type=float, default=0.008)
    parser.add_argument("--edge-snap-tolerance-mm", type=float, default=10.0)
    parser.add_argument("--seam-length-tolerance", type=float, default=0.15)
    parser.add_argument("--subdivision-cuts", type=int, default=2)
    parser.add_argument("--no-simulate", action="store_true")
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


def _build_projected_panel(
    bm: bmesh.types.BMesh,
    piece: dict[str, Any],
    panel_id: int,
    edge_counts: dict[tuple[str, str], int],
    xy_layer: Any,
    panel_layer: Any,
    snap_tolerance_mm: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    source_edges = {
        edge["name"]: resample_polyline(
            edge["points"],
            edge_counts[(piece["name"], edge["name"])],
        )
        for edge in piece.get("edges", [])
    }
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


def _measure_sewing_pair_gaps(
    mesh: bpy.types.Mesh,
    seam_vertex_pairs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Measure seam separation after cloth relaxation and before welding."""
    vertices = mesh.vertices
    result = []
    for seam in seam_vertex_pairs:
        gaps = []
        for index_a, index_b in seam["pairs"]:
            if index_a >= len(vertices) or index_b >= len(vertices):
                raise ValueError(
                    f"Sewing seam {seam['name']} references a missing mesh vertex."
                )
            gaps.append((vertices[index_a].co - vertices[index_b].co).length)
        result.append({
            "name": seam["name"],
            "mean_gap_mm": (
                sum(gaps) / len(gaps) * 1000.0 if gaps else 0.0
            ),
            "max_gap_mm": (max(gaps) * 1000.0 if gaps else 0.0),
        })
    return result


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


def _weld_sewing_vertex_pairs(
    mesh: bpy.types.Mesh,
    seam_vertex_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Weld all corresponding seam vertices into one continuous surface.

    Blender sewing springs constrain panel boundaries during cloth simulation,
    but do not merge the panel topology. The exported garment needs actual
    shared vertices along every sewn edge. A union-find first combines
    multi-seam junctions (for example shoulder + armhole) into one vertex group;
    each group is then merged to its average post-simulation position.
    """
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        original_vertices = list(bm.verts)
        parent = list(range(len(original_vertices)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(index_a: int, index_b: int) -> None:
            root_a = find(index_a)
            root_b = find(index_b)
            if root_a != root_b:
                parent[root_b] = root_a

        for seam in seam_vertex_pairs:
            for index_a, index_b in seam["pairs"]:
                if not (0 <= index_a < len(parent) and 0 <= index_b < len(parent)):
                    raise ValueError(
                        f"Sewing seam {seam['name']} references an invalid vertex index."
                    )
                union(index_a, index_b)

        groups: dict[int, list[int]] = {}
        for index in range(len(parent)):
            groups.setdefault(find(index), []).append(index)

        welded_groups = 0
        welded_vertices = 0
        for indices in groups.values():
            if len(indices) < 2:
                continue
            vertices = [
                original_vertices[index]
                for index in indices
                if original_vertices[index].is_valid
            ]
            if len(vertices) < 2:
                continue
            merge_position = sum(
                (vertex.co for vertex in vertices),
                Vector((0.0, 0.0, 0.0)),
            ) / len(vertices)
            bmesh.ops.pointmerge(
                bm,
                verts=vertices,
                merge_co=merge_position,
            )
            welded_groups += 1
            welded_vertices += len(vertices) - 1

        # The temporary sewing-spring edges are constraints, not final surface
        # edges. Once their endpoint vertices are welded, discard any remaining
        # wire-only edges so the OBJ contains the actual panel surface topology.
        loose_edges = [edge for edge in bm.edges if not edge.link_faces]
        if loose_edges:
            bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")

        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        component_sizes = _face_component_sizes(bm)
        bm.to_mesh(mesh)
        mesh.update()

        return {
            "face_component_count": len(component_sizes),
            "largest_face_components": component_sizes[:8],
            "welded_junction_groups": welded_groups,
            "welded_vertices": welded_vertices,
            "loose_sewing_edges_removed": len(loose_edges),
        }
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
        _place_image_guided_shoulder_seam(
            front_vertices,
            back_vertices,
            neck_anchor=body_surface.neck_side_points[body_side],
            shoulder_anchor=body_surface.shoulder_surface_points[body_side],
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

    sewing_edge_count = 0
    seam_gap_report = []
    seam_vertex_refs: list[dict[str, Any]] = []
    for seam in seams:
        vertices_a = _edge_vertices(panels, seam["edge_a"])
        vertices_b = _edge_vertices(panels, seam["edge_b"])
        aligned_b = orient_edge_pair(vertices_a, vertices_b)
        gaps = [
            (a.co - b.co).length
            for a, b in zip(vertices_a, aligned_b)
        ]
        mean_gap = sum(gaps) / len(gaps)
        max_gap = max(gaps)
        if max_gap > 0.002:
            raise ValueError(
                f"Sewing seam {seam['name']} remains open after placement "
                f"(maximum gap {max_gap * 1000:.2f} mm)."
            )
        seam_gap_report.append({
            "name": seam["name"],
            "mean_gap_mm": mean_gap * 1000.0,
            "max_gap_mm": max_gap * 1000.0,
        })
        seam_vertex_refs.append({
            "name": seam["name"],
            "vertices_a": list(vertices_a),
            "vertices_b": list(aligned_b),
        })
        sewing_edge_count += connect_sewing_spring(bm, vertices_a, aligned_b)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.verts.index_update()
    pin_indices = sorted({vertex.index for vertex in pinned_vertices})
    seam_vertex_pairs = [
        {
            "name": seam["name"],
            "pairs": [
                (vertex_a.index, vertex_b.index)
                for vertex_a, vertex_b in zip(
                    seam["vertices_a"],
                    seam["vertices_b"],
                )
            ],
        }
        for seam in seam_vertex_refs
    ]

    garment_mesh = bpy.data.meshes.new("FITTED_ImageGuided_Garment_Mesh")
    bm.to_mesh(garment_mesh)
    bm.free()
    garment_mesh.update()
    garment = bpy.data.objects.new("FITTED_ImageGuided_Garment", garment_mesh)
    bpy.context.scene.collection.objects.link(garment)
    garment.data.materials.append(create_material())
    garment["pattern_profile"] = pattern["profile_name"]
    garment["units"] = "metres"
    garment["panel_count"] = len(pieces)
    garment["seam_count"] = len(seams)
    garment["sewing_spring_edges"] = sewing_edge_count
    garment["body_height_cm"] = height_cm
    garment["seam_allowances_included"] = False
    garment["physical_scale_status"] = scale_status
    garment["edge_projection_tolerance_mm"] = args.edge_snap_tolerance_mm
    garment["pattern_geometry_review_required"] = bool(
        pattern.get("requires_visual_review", True)
    )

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

    if not args.no_simulate:
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
        bpy.ops.object.select_all(action="DESELECT")
        garment.select_set(True)
        bpy.context.view_layer.objects.active = garment
        bpy.ops.object.modifier_apply(modifier=cloth_modifier.name)

    post_simulation_seam_gaps = _measure_sewing_pair_gaps(
        garment.data,
        seam_vertex_pairs,
    )
    excessive_post_simulation_gaps = [
        seam for seam in post_simulation_seam_gaps
        if seam["max_gap_mm"] > 8.0
    ]
    if excessive_post_simulation_gaps:
        worst = max(
            excessive_post_simulation_gaps,
            key=lambda item: item["max_gap_mm"],
        )
        raise ValueError(
            f"Cloth simulation left seam {worst['name']} open by "
            f"{worst['max_gap_mm']:.2f} mm (limit 8.00 mm)."
        )

    topology_report = _weld_sewing_vertex_pairs(
        garment.data,
        seam_vertex_pairs,
    )
    garment["seam_topology_welded"] = True
    garment["face_component_count"] = topology_report["face_component_count"]
    if topology_report["face_component_count"] != 1:
        raise ValueError(
            "Welding the ten sewing relationships did not produce one connected "
            f"garment surface: {topology_report['face_component_count']} face components "
            f"(largest: {topology_report['largest_face_components']})."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    export_obj(
        garment,
        output_path,
        apply_modifiers=not args.no_simulate,
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    report = {
        "schema_version": 1,
        "profile_name": pattern["profile_name"],
        "units": "metres",
        "physical_scale_status": scale_status,
        "pattern_visual_review_required": bool(pattern.get("requires_visual_review", True)),
        "body_height_cm": height_cm,
        "panel_count": len(pieces),
        "seam_count": len(seams),
        "sewing_spring_edges": sewing_edge_count,
        "edge_snap_tolerance_mm": args.edge_snap_tolerance_mm,
        "edge_projection": edge_projection_report,
        "sewing_seam_lengths": seam_checks,
        "seam_gaps_before_simulation": seam_gap_report,
        "seam_gaps_after_simulation_before_weld": post_simulation_seam_gaps,
        "seam_topology": topology_report,
        "simulation": {
            "status": "not_run" if args.no_simulate else "completed",
            "frames": 0 if args.no_simulate else args.frames,
            "gravity_scale": args.gravity_scale,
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
    print(f"Sewing spring edges: {sewing_edge_count}")
    print(f"Physical scale: {scale_status}")
    print(f"Simulation: {'skipped' if args.no_simulate else 'completed'}")
    print(f"OBJ: {output_path}")
    print(f"Blend: {blend_path}")
    print(f"Report: {report_path}")
    print(
        "Connected face components after sewing:",
        topology_report["face_component_count"],
    )
    print("Maximum seam gaps after simulation, before weld:")
    for item in post_simulation_seam_gaps:
        print(
            f"  {item['name']}: mean={item['mean_gap_mm']:.3f} mm, "
            f"max={item['max_gap_mm']:.3f} mm"
        )


if __name__ == "__main__":
    main()
