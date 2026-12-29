"""Assemble and drape the measurement-driven men's XL T-shirt in Blender.

This is the physical 2D-pattern -> 3D cloth handoff. It builds four panel
surfaces (front/back bodices and two sleeves), places them around the physical
HMR2 mannequin, joins their stitch lines with Blender cloth sewing springs,
and exports the relaxed garment.

Run from the backend directory with Blender's Python:
    blender --background --python app/blender/assemble_mens_xl_shirt.py -- \
      --mannequin image/blender/<uuid>.obj \
      --metadata metadata/<uuid>.json \
      --pattern image/test/measurement_pattern/mens_xl_pattern_geometry.json \
      --output image/garments/fitted/mens_xl_shirt.obj

The generated garment uses stitch-line boundaries. Seam allowances are
intentionally excluded from the simulated surface.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


BODICE_SURFACE_SEGMENTS = (
    "spine",
    "spine1",
    "spine2",
    "hips",
    "neck",
    "leftShoulder",
    "rightShoulder",
)

JOINT_INDICES = {
    "right_shoulder": 2,
    "right_elbow": 3,
    "left_shoulder": 5,
    "left_elbow": 6,
    "neck": 1,
}


def parse_args() -> argparse.Namespace:
    argv = (
        sys.argv[sys.argv.index("--") + 1:]
        if "--" in sys.argv
        else []
    )
    parser = argparse.ArgumentParser(
        description="Assemble and drape the measurement-driven XL T-shirt."
    )
    parser.add_argument("--mannequin", required=True, help="Physical mannequin OBJ in metres.")
    parser.add_argument("--metadata", required=True, help="Original HMR2 metadata JSON for this mannequin.")
    parser.add_argument("--pattern", required=True, help="Measurement-driven pattern geometry JSON in mm.")
    parser.add_argument("--segments", default="models/hmr2/data/smpl_vert_seg.json")
    parser.add_argument("--output", required=True, help="Final garment OBJ output path.")
    parser.add_argument("--blend-output", help="Optional final Blender scene path.")
    parser.add_argument("--frames", type=int, default=24, help="Cloth relaxation frames.")
    parser.add_argument("--gravity-scale", type=float, default=0.0, help="Gravity strength during relaxation; defaults to zero to preserve the placed pattern dimensions.")
    parser.add_argument("--sewing-force", type=float, default=30.0, help="Blender sewing spring force.")
    parser.add_argument("--collision-distance", type=float, default=0.006, help="Cloth/body clearance in metres.")
    parser.add_argument("--surface-clearance", type=float, default=0.008, help="Initial fabric offset from the body in metres.")
    parser.add_argument("--subdivision-cuts", type=int, default=3, help="BMesh subdivision cuts after triangulation (3 gives the cloth solver finer interior geometry).")
    parser.add_argument("--no-simulate", action="store_true", help="Build and save the sewn scene without running cloth physics.")
    parser.add_argument("--render", help="Optional PNG render of the assembled garment.")
    parser.add_argument("--render-mannequin", action="store_true", help="Include the mannequin in the render for visual fit inspection.")
    parser.add_argument("--report", help="Optional JSON assembly report with seam-gap measurements.")

    args = parser.parse_args(argv)

    if args.frames < 1:
        parser.error("--frames must be at least 1.")
    if args.gravity_scale < 0:
        parser.error("--gravity-scale cannot be negative.")
    if args.sewing_force <= 0:
        parser.error("--sewing-force must be greater than zero.")
    if args.collision_distance <= 0 or args.surface_clearance < 0:
        parser.error("Collision distance must be positive and surface clearance non-negative.")
    if args.subdivision_cuts < 0 or args.subdivision_cuts > 3:
        parser.error("--subdivision-cuts must be between 0 and 3.")
    return args


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def pattern_measurement_mm(
    pattern: dict[str, Any],
    measurement_name: str,
    *,
    default_mm: float,
) -> float:
    """Read a finished-garment measurement and normalize it to millimetres."""
    measurements = pattern.get("measurements")
    if not isinstance(measurements, dict):
        return default_mm
    finished = measurements.get("finished_garment")
    if not isinstance(finished, dict) or measurement_name not in finished:
        return default_mm

    unit = measurements.get("unit", "cm")
    conversion = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}
    if unit not in conversion:
        raise ValueError(
            f"Unsupported measurement unit '{unit}' in pattern document."
        )
    value = float(finished[measurement_name])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Finished-garment measurement '{measurement_name}' must be positive and finite."
        )
    return value * conversion[unit]


def vector_distance(a: Vector, b: Vector) -> float:
    return (a - b).length


def named_edge_distortion(
    panel: dict[str, Any],
    edge_name: str,
    xy_layer: Any,
) -> dict[str, Any]:
    """Measure a named stitch edge against its original 2D pattern length."""
    vertices = panel["edge_verts"].get(edge_name, [])
    ratios = []
    worst = None
    for a, b in zip(vertices, vertices[1:]):
        xy_a = a[xy_layer]
        xy_b = b[xy_layer]
        pattern_length = math.hypot(
            float(xy_b.x - xy_a.x),
            float(xy_b.y - xy_a.y),
        )
        if pattern_length <= 1e-8:
            continue
        world_length = (b.co - a.co).length * 1000.0
        ratio = world_length / pattern_length
        ratios.append(ratio)
        if worst is None or ratio > worst["ratio"]:
            worst = {
                "ratio": ratio,
                "pattern_a_mm": [float(xy_a.x), float(xy_a.y)],
                "pattern_b_mm": [float(xy_b.x), float(xy_b.y)],
                "pattern_length_mm": pattern_length,
                "world_length_mm": world_length,
            }
    ratios.sort()
    return {
        "segment_count": len(ratios),
        "min_ratio": ratios[0] if ratios else None,
        "median_ratio": ratios[len(ratios) // 2] if ratios else None,
        "max_ratio": ratios[-1] if ratios else None,
        "worst_stretch_segment": worst,
    }


def snapshot_named_edge_distortion(
    panels: dict[str, dict[str, Any]],
    xy_layer: Any,
) -> dict[str, Any]:
    return {
        panel_name: {
            edge_name: named_edge_distortion(panel, edge_name, xy_layer)
            for edge_name in panel["edge_verts"]
        }
        for panel_name, panel in panels.items()
    }


def resample_polyline(points: list[list[float]], count: int) -> list[tuple[float, float]]:
    if len(points) < 2:
        raise ValueError("A pattern edge requires at least two points.")
    if count < 2:
        raise ValueError("Polyline resampling requires at least two output points.")

    source = [(float(point[0]), float(point[1])) for point in points]
    lengths = [0.0]
    for a, b in zip(source[:-1], source[1:]):
        lengths.append(lengths[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    total = lengths[-1]
    if total <= 1e-8:
        raise ValueError("Cannot resample a zero-length pattern edge.")

    sampled: list[tuple[float, float]] = []
    segment = 0
    for sample_index in range(count):
        target = total * sample_index / (count - 1)
        while segment < len(lengths) - 2 and lengths[segment + 1] < target:
            segment += 1
        start_length = lengths[segment]
        end_length = lengths[segment + 1]
        segment_length = end_length - start_length
        factor = 0.0 if segment_length <= 1e-10 else (target - start_length) / segment_length
        a = source[segment]
        b = source[segment + 1]
        sampled.append((
            a[0] + (b[0] - a[0]) * factor,
            a[1] + (b[1] - a[1]) * factor,
        ))
    return sampled


def polyline_length(points: list[list[float]]) -> float:
    return sum(
        math.hypot(
            float(b[0]) - float(a[0]),
            float(b[1]) - float(a[1]),
        )
        for a, b in zip(points[:-1], points[1:])
    )


def edge_lookup(document: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for piece in document["pieces"]:
        for edge in piece.get("edges", []):
            if edge.get("name") != "cut_line":
                result[(piece["name"], edge["name"])] = edge
    return result


def build_edge_counts(document: dict[str, Any]) -> dict[tuple[str, str], int]:
    lookup = edge_lookup(document)
    counts: dict[tuple[str, str], int] = {}

    for seam in document.get("seams", []):
        key_a = (seam["edge_a"]["piece"], seam["edge_a"]["name"])
        key_b = (seam["edge_b"]["piece"], seam["edge_b"]["name"])
        edge_a = lookup[key_a]
        edge_b = lookup[key_b]
        length = max(
            polyline_length(edge_a["points"]),
            polyline_length(edge_b["points"]),
        )
        count = max(
            16,
            len(edge_a["points"]),
            len(edge_b["points"]),
            int(math.ceil(length / 18.0)) + 1,
        )
        counts[key_a] = count
        counts[key_b] = count

    # The pattern defines one sleeve and one side's armhole seams. Mirror the
    # same sampling density onto the opposite side.
    for bodice in ("front_bodice", "back_bodice"):
        left_count = counts.get((bodice, "left_armhole"))
        if left_count is not None:
            counts[(bodice, "right_armhole")] = left_count

    for piece in document["pieces"]:
        for edge in piece.get("edges", []):
            name = edge.get("name")
            if name == "cut_line":
                continue
            key = (piece["name"], name)
            if key not in counts:
                length = polyline_length(edge["points"])
                counts[key] = max(
                    12,
                    len(edge["points"]),
                    int(math.ceil(length / 22.0)) + 1,
                )
    return counts


def build_panel(
    bm: bmesh.types.BMesh,
    piece: dict[str, Any],
    panel_name: str,
    panel_id: int,
    edge_counts: dict[tuple[str, str], int],
    xy_layer: Any,
    panel_layer: Any,
    mirror_x: bool = False,
) -> dict[str, Any]:
    ordered_edges = [
        edge for edge in piece.get("edges", [])
        if edge.get("name") != "cut_line"
    ]
    if len(ordered_edges) < 3:
        raise ValueError(f"Pattern piece '{piece['name']}' has insufficient stitch edges.")

    polygon: list[tuple[float, float]] = []
    edge_xy: dict[str, list[tuple[float, float]]] = {}
    previous_edge_end: tuple[float, float] | None = None

    for edge in ordered_edges:
        key = (piece["name"], edge["name"])
        count = edge_counts[key]
        points = resample_polyline(edge["points"], count)
        if mirror_x:
            points = [(-x, y) for x, y in points]

        if previous_edge_end is not None:
            gap = math.hypot(
                previous_edge_end[0] - points[0][0],
                previous_edge_end[1] - points[0][1],
            )
            if gap > 1.5:
                raise ValueError(
                    f"Stitch edges do not join continuously in '{piece['name']}' "
                    f"before '{edge['name']}' (gap={gap:.3f} mm)."
                )

        polygon.extend(points[:-1])
        edge_xy[edge["name"]] = points
        previous_edge_end = points[-1]

    if len(polygon) < 3:
        raise ValueError(f"Pattern piece '{piece['name']}' has fewer than three boundary vertices.")

    first = polygon[0]
    final_point = previous_edge_end
    if final_point is None or math.hypot(
        first[0] - final_point[0],
        first[1] - final_point[1],
    ) > 1.5:
        raise ValueError(f"Stitch boundary for '{piece['name']}' is not closed.")

    panel_verts = []
    for x_mm, y_mm in polygon:
        vert = bm.verts.new(Vector((x_mm / 1000.0, y_mm / 1000.0, 0.0)))
        vert[xy_layer] = Vector((x_mm, y_mm, 0.0))
        vert[panel_layer] = panel_id
        panel_verts.append(vert)

    bm.faces.new(panel_verts)

    return {
        "name": panel_name,
        "source_piece": piece["name"],
        "panel_id": panel_id,
        "polygon": polygon,
        "edge_xy": edge_xy,
        "edge_verts": {},
        "mirror_x": mirror_x,
    }


def rebuild_panel_edge_vertices(
    bm: bmesh.types.BMesh,
    panels: dict[str, dict[str, Any]],
    xy_layer: Any,
    panel_layer: Any,
) -> None:
    """Rebind complete named boundary chains after BMesh topology operations.

    A sampled stitch path can contain fewer points than the actual subdivided
    panel boundary. Pairing only those samples leaves the intermediate
    boundary edges open even when every sampled seam vertex is coincident.
    Expand each sampled path through the panel's boundary-edge graph so every
    boundary vertex is included in the sewing correspondence.
    """
    bm.verts.index_update()

    for panel in panels.values():
        panel_id = panel["panel_id"]
        panel_vertices = [
            vertex for vertex in bm.verts
            if vertex[panel_layer] == panel_id
        ]
        boundary_adjacency: dict[Any, list[Any]] = {
            vertex: [] for vertex in panel_vertices
        }
        for edge in bm.edges:
            if len(edge.link_faces) != 1:
                continue
            first, second = edge.verts
            if (
                first[panel_layer] == panel_id
                and second[panel_layer] == panel_id
            ):
                boundary_adjacency[first].append(second)
                boundary_adjacency[second].append(first)

        def shortest_boundary_path(start: Any, end: Any) -> list[Any]:
            if start == end:
                return [start]
            queue = [start]
            parent = {start: None}
            cursor = 0
            while cursor < len(queue):
                current = queue[cursor]
                cursor += 1
                for neighbour in boundary_adjacency.get(current, []):
                    if neighbour in parent:
                        continue
                    parent[neighbour] = current
                    if neighbour == end:
                        path = [end]
                        node = end
                        while parent[node] is not None:
                            node = parent[node]
                            path.append(node)
                        path.reverse()
                        return path
                    queue.append(neighbour)
            raise RuntimeError(
                f"Named edge endpoints are not connected by panel boundary edges: "
                f"{panel['name']} ({start.index} -> {end.index})."
            )

        rebound_edges = {}
        for edge_name, points in panel["edge_xy"].items():
            sampled_vertices = []
            for x_mm, y_mm in points:
                target_x = float(x_mm)
                target_y = float(y_mm)
                vertex = min(
                    panel_vertices,
                    key=lambda candidate: (
                        (float(candidate[xy_layer].x) - target_x) ** 2
                        + (float(candidate[xy_layer].y) - target_y) ** 2
                    ),
                )
                xy = vertex[xy_layer]
                nearest_distance = math.hypot(
                    float(xy.x) - target_x,
                    float(xy.y) - target_y,
                )
                if nearest_distance > 0.05:
                    raise RuntimeError(
                        f"Could not rebind stitch vertex '{panel['name']}.{edge_name}' "
                        f"at pattern coordinate ({target_x:.3f}, {target_y:.3f}) mm; "
                        f"nearest panel vertex is {nearest_distance:.4f} mm away."
                    )
                if not sampled_vertices or vertex != sampled_vertices[-1]:
                    sampled_vertices.append(vertex)

            if len(sampled_vertices) < 2:
                raise RuntimeError(
                    f"Named boundary edge '{panel['name']}.{edge_name}' "
                    "collapsed to fewer than two vertices."
                )

            expanded_vertices = [sampled_vertices[0]]
            for start_vertex, end_vertex in zip(
                sampled_vertices[:-1],
                sampled_vertices[1:],
            ):
                path_vertices = shortest_boundary_path(start_vertex, end_vertex)
                if len(path_vertices) > 2:
                    path_length_mm = sum(
                        math.hypot(
                            float(second[xy_layer].x - first[xy_layer].x),
                            float(second[xy_layer].y - first[xy_layer].y),
                        )
                        for first, second in zip(path_vertices[:-1], path_vertices[1:])
                    )
                    straight_distance_mm = math.hypot(
                        float(end_vertex[xy_layer].x - start_vertex[xy_layer].x),
                        float(end_vertex[xy_layer].y - start_vertex[xy_layer].y),
                    )
                    if (
                        straight_distance_mm > 1e-6
                        and path_length_mm / straight_distance_mm > 4.0
                    ):
                        raise RuntimeError(
                            f"Boundary expansion for '{panel['name']}.{edge_name}' "
                            "followed an implausibly long path between adjacent "
                            f"stitch samples ({path_length_mm:.3f} mm vs "
                            f"{straight_distance_mm:.3f} mm chord)."
                        )
                expanded_vertices.extend(path_vertices[1:])

            rebound_edges[edge_name] = expanded_vertices
            if len(expanded_vertices) > len(sampled_vertices):
                print(
                    f"Expanded boundary chain {panel['name']}.{edge_name}: "
                    f"{len(sampled_vertices)} sampled -> "
                    f"{len(expanded_vertices)} complete vertices"
                )

        panel["edge_verts"] = rebound_edges


def horizontal_bounds(
    polygon: list[tuple[float, float]],
    y: float,
) -> tuple[float, float]:
    """Return the full horizontal span of a panel at pattern height y.

    The bodice can be concave around the neckline and armholes, but its
    vertices still map across one continuous front/back body surface. Use the
    global span of all intersections rather than mapping each disconnected
    2D interval independently. Explicitly include horizontal boundary edges
    (especially the hem), which a standard half-open ray crossing omits.
    """
    epsilon = 1e-5
    intersections = []
    horizontal_intervals = []

    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if abs(a[1] - b[1]) <= epsilon:
            if abs(y - a[1]) <= epsilon:
                horizontal_intervals.append(
                    (min(a[0], b[0]), max(a[0], b[0]))
                )
            continue

        if (a[1] <= y < b[1]) or (b[1] <= y < a[1]):
            factor = (y - a[1]) / (b[1] - a[1])
            intersections.append(a[0] + (b[0] - a[0]) * factor)

    if horizontal_intervals:
        return (
            min(interval[0] for interval in horizontal_intervals),
            max(interval[1] for interval in horizontal_intervals),
        )

    if len(intersections) >= 2:
        return min(intersections), max(intersections)

    on_row = [
        point[0] for point in polygon
        if abs(point[1] - y) <= epsilon
    ]
    if len(on_row) >= 2:
        return min(on_row), max(on_row)

    nearest = sorted(polygon, key=lambda point: abs(point[1] - y))[:4]
    xs = [point[0] for point in nearest]
    return min(xs), max(xs)

def interpolate_scalar(points: list[tuple[float, float]], x: float) -> float:
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    positions = [point[0] for point in points]
    index = bisect_right(positions, x) - 1
    x0, y0 = points[index]
    x1, y1 = points[index + 1]
    factor = (x - x0) / max(x1 - x0, 1e-9)
    return y0 + (y1 - y0) * factor


def interpolate_vector(points: list[tuple[float, Vector]], x: float) -> Vector:
    if x <= points[0][0]:
        return points[0][1].copy()
    if x >= points[-1][0]:
        return points[-1][1].copy()
    positions = [point[0] for point in points]
    index = bisect_right(positions, x) - 1
    x0, v0 = points[index]
    x1, v1 = points[index + 1]
    factor = (x - x0) / max(x1 - x0, 1e-9)
    return v0.lerp(v1, factor)


def import_obj(path: Path, name: str) -> bpy.types.Object:
    if not path.is_file():
        raise FileNotFoundError(f"Mannequin OBJ not found: {path}")

    bpy.ops.object.select_all(action="DESELECT")
    if bpy.app.version >= (4, 0, 0):
        bpy.ops.wm.obj_import(
            filepath=str(path),
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
    else:
        try:
            bpy.ops.import_scene.obj(filepath=str(path))
        except AttributeError:
            bpy.ops.preferences.addon_enable(module="io_scene_obj")
            bpy.ops.import_scene.obj(filepath=str(path))

    imported = [
        obj for obj in bpy.context.selected_objects
        if obj.type == "MESH"
    ]
    if not imported:
        raise RuntimeError(f"Blender imported no mesh from '{path}'.")

    bpy.context.view_layer.objects.active = imported[0]
    if len(imported) > 1:
        bpy.ops.object.join()

    obj = bpy.context.view_layer.objects.active
    obj.name = name
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def validate_mannequin_mesh(
    mannequin: bpy.types.Object,
    expected_vertices: list[Vector],
    *,
    tolerance: float = 0.001,
) -> None:
    """Reject stale camera-space or mismatched mannequin OBJ files."""
    bpy.context.view_layer.update()
    actual_vertices = [
        mannequin.matrix_world @ vertex.co
        for vertex in mannequin.data.vertices
    ]
    if len(actual_vertices) != len(expected_vertices):
        raise ValueError(
            "The mannequin OBJ vertex count does not match the supplied metadata "
            f"({len(actual_vertices)} versus {len(expected_vertices)}). "
            "Regenerate it with app.mannequin.export_physical_mesh."
        )

    actual_min = [
        min(vertex[axis] for vertex in actual_vertices)
        for axis in range(3)
    ]
    actual_max = [
        max(vertex[axis] for vertex in actual_vertices)
        for axis in range(3)
    ]
    expected_min = [
        min(vertex[axis] for vertex in expected_vertices)
        for axis in range(3)
    ]
    expected_max = [
        max(vertex[axis] for vertex in expected_vertices)
        for axis in range(3)
    ]

    errors = [
        abs(actual_min[axis] - expected_min[axis])
        for axis in range(3)
    ] + [
        abs(actual_max[axis] - expected_max[axis])
        for axis in range(3)
    ]
    if max(errors) > tolerance:
        raise ValueError(
            "The mannequin OBJ does not match the physical geometry in the "
            "metadata. It may still contain HMR2 camera translation or belong "
            "to another UUID. Regenerate it with:\n"
            "  python -m app.mannequin.export_physical_mesh --uuid <metadata-uuid>"
        )


def transform_metadata_vertices(metadata: dict[str, Any]) -> tuple[list[Vector], float, dict[str, Vector]]:
    raw_vertices = metadata.get("pred_vertices")
    if not isinstance(raw_vertices, list) or not raw_vertices:
        raise ValueError("Metadata does not contain pred_vertices.")
    if len(raw_vertices) == 1 and isinstance(raw_vertices[0], list):
        raw_vertices = raw_vertices[0]

    raw_y = [float(vertex[1]) for vertex in raw_vertices]
    model_height = max(raw_y) - min(raw_y)
    if model_height <= 0:
        raise ValueError("Metadata contains an invalid HMR2 model height.")

    height_cm = float(metadata["height"])
    if not math.isfinite(height_cm) or height_cm <= 0:
        raise ValueError("Metadata height must be positive and finite.")
    scale = (height_cm / 100.0) / model_height

    physical_vertices = [
        Vector((
            float(vertex[0]) * scale,
            -float(vertex[1]) * scale,
            -float(vertex[2]) * scale,
        ))
        for vertex in raw_vertices
    ]

    raw_joints = metadata.get("keypoints_3d")
    if not isinstance(raw_joints, list) or len(raw_joints) <= max(JOINT_INDICES.values()):
        raise ValueError("Metadata keypoints_3d does not contain the required HMR2 joints.")

    joints = {
        name: Vector((
            float(raw_joints[index][0]) * scale,
            -float(raw_joints[index][1]) * scale,
            -float(raw_joints[index][2]) * scale,
        ))
        for name, index in JOINT_INDICES.items()
    }
    return physical_vertices, height_cm, joints


def scale_mannequin_to_pattern_height(
    mannequin: bpy.types.Object,
    physical_vertices: list[Vector],
    joints: dict[str, Vector],
    source_height_cm: float,
    target_height_cm: float,
) -> tuple[list[Vector], dict[str, Vector], float, bool]:
    """Uniformly scale a validation mannequin to the pattern's stated body height."""
    if not math.isfinite(target_height_cm) or target_height_cm <= 0:
        raise ValueError("Pattern body height must be positive and finite.")
    factor = target_height_cm / source_height_cm
    if not 0.85 <= factor <= 1.15:
        raise ValueError(
            "Pattern and HMR2 mannequin heights differ by more than the safe "
            f"uniform-scaling range (scale factor {factor:.3f})."
        )
    if abs(factor - 1.0) <= 1e-6:
        return physical_vertices, joints, factor, False

    minimum_y = min(vertex.y for vertex in physical_vertices)
    center_x = (
        min(vertex.x for vertex in physical_vertices)
        + max(vertex.x for vertex in physical_vertices)
    ) / 2.0
    center_z = (
        min(vertex.z for vertex in physical_vertices)
        + max(vertex.z for vertex in physical_vertices)
    ) / 2.0
    base = Vector((center_x, minimum_y, center_z))

    scaled_vertices = [base + (vertex - base) * factor for vertex in physical_vertices]
    scaled_joints = {
        name: base + (joint - base) * factor
        for name, joint in joints.items()
    }
    for vertex in mannequin.data.vertices:
        vertex.co = base + (vertex.co - base) * factor
    mannequin.data.update()

    print(
        "Scaled HMR2 mannequin to pattern body height:",
        f"source={source_height_cm:.1f} cm",
        f"target={target_height_cm:.1f} cm",
        f"uniform_scale={factor:.4f}",
    )
    return scaled_vertices, scaled_joints, factor, True


class BodySurface:
    def __init__(
        self,
        mannequin: bpy.types.Object,
        physical_vertices: list[Vector],
        joints: dict[str, Vector],
        segmentation: dict[str, list[int]],
        clearance: float,
        shoulder_slope_mm: float = 30.0,
    ) -> None:
        self.mannequin = mannequin
        self.joints = joints
        self.clearance = clearance
        if not math.isfinite(shoulder_slope_mm) or shoulder_slope_mm <= 0:
            raise ValueError("Shoulder slope must be a positive finite measurement.")
        self.shoulder_slope_mm = shoulder_slope_mm
        self.center_x = (
            joints["left_shoulder"].x + joints["right_shoulder"].x
        ) / 2.0
        # Joint centres are useful for finding anatomical anchors, but the
        # garment surface must use the projected surface-anchor heights.
        self.shoulder_y = (
            joints["left_shoulder"].y + joints["right_shoulder"].y
        ) / 2.0
        self.neck_y = joints["neck"].y

        indices = set()
        for region in BODICE_SURFACE_SEGMENTS:
            indices.update(segmentation.get(region, []))
        if not indices:
            raise ValueError(
                "The SMPL segmentation file has no torso regions required for garment placement."
            )
        if max(indices) >= len(physical_vertices):
            raise ValueError(
                "SMPL segmentation vertex indices do not match the HMR2 metadata mesh."
            )

        self.profile_vertices = [
            physical_vertices[index]
            for index in indices
        ]
        if not self.profile_vertices:
            raise ValueError("No mannequin torso vertices were found.")

        self.profile = self._build_profile()
        self.cache: dict[tuple[float, float, int], Vector] = {}

        depsgraph = bpy.context.evaluated_depsgraph_get()
        self.bvh = BVHTree.FromObject(mannequin, depsgraph)
        if self.bvh is None:
            raise RuntimeError("Could not build a BVH tree from the mannequin OBJ.")

        # The nearest fallback must not snap a missed bodice point onto
        # an arm. Keep a torso/hip-only BVH for nearest lookups; the full
        # mannequin BVH remains the primary ray source and anchor source.
        body_surface_indices = set(indices)
        body_surface_faces = [
            tuple(polygon.vertices)
            for polygon in mannequin.data.polygons
            if all(index in body_surface_indices for index in polygon.vertices)
        ]
        if len(body_surface_faces) < 1000:
            raise RuntimeError(
                "The torso segmentation produced too few faces for nearest-surface fallback "
                f"({len(body_surface_faces)})."
            )
        self.body_surface_bvh = BVHTree.FromPolygons(
            physical_vertices,
            body_surface_faces,
            all_triangles=all(len(face) == 3 for face in body_surface_faces),
        )
        if self.body_surface_bvh is None:
            raise RuntimeError("Could not build a torso-only nearest-surface BVH.")
        self.body_surface_face_count = len(body_surface_faces)

        self.surface_nearest_queries = 0
        self.surface_nearest_misses = 0
        self.surface_ray_queries = 0
        self.surface_ray_misses = 0
        self.surface_profile_extrapolations = 0

        neck_indices = segmentation.get("neck", [])
        neck_vertices = [
            physical_vertices[index]
            for index in neck_indices
            if index < len(physical_vertices)
            and abs(physical_vertices[index].y - self.neck_y) <= 0.035
        ]
        if len(neck_vertices) < 4:
            raise ValueError(
                "Not enough neck segmentation vertices near the HMR2 neck joint "
                "to place the shoulder seams."
            )

        neck_x = [vertex.x for vertex in neck_vertices]
        neck_z = [vertex.z for vertex in neck_vertices]
        self.neck_radius_x = max(
            0.035,
            sorted(abs(value - self.center_x) for value in neck_x)[
                min(len(neck_x) - 1, int(0.9 * (len(neck_x) - 1)))
            ],
        )
        self.neck_center_z = (min(neck_z) + max(neck_z)) / 2.0
        self.neck_radius_z = max(0.035, (max(neck_z) - min(neck_z)) / 2.0)

        self.neck_side_points = {}
        for side in ("left", "right"):
            extreme_x = (
                min(vertex.x for vertex in neck_vertices)
                if side == "right"
                else max(vertex.x for vertex in neck_vertices)
            )
            side_vertices = [
                vertex for vertex in neck_vertices
                if abs(vertex.x - extreme_x) <= 0.012
            ]
            anchor = sum(side_vertices, Vector()) / len(side_vertices)
            self.neck_side_points[side] = self._surface_anchor(anchor)

        self.shoulder_surface_points = {
            side: self._surface_anchor(joints[f"{side}_shoulder"])
            for side in ("left", "right")
        }

        # Use the same surface coordinate frame for every panel vertex and
        # the manually placed neckline/shoulder seam endpoints. Joint centres
        # sit inside the body and can be several centimetres away from the
        # actual surface anchors.
        self.neck_y = (
            self.neck_side_points["left"].y
            + self.neck_side_points["right"].y
        ) / 2.0
        self.shoulder_y = (
            self.shoulder_surface_points["left"].y
            + self.shoulder_surface_points["right"].y
        ) / 2.0

        self.front_origin_z = max(vertex.z for vertex in physical_vertices) + 2.0
        self.back_origin_z = min(vertex.z for vertex in physical_vertices) - 2.0

    def _surface_anchor(self, point: Vector) -> Vector:
        nearest = self.bvh.find_nearest(point)
        if nearest is None or nearest[0] is None:
            raise RuntimeError("Could not find the mannequin surface near an anatomical anchor.")
        location, normal, _face_index, _distance = nearest
        return location + normal * self.clearance

    def shoulder_surface_path(
        self,
        start: Vector,
        end: Vector,
        samples: int = 25,
    ) -> list[tuple[float, Vector]]:
        """Trace the complete shoulder seam on the mannequin surface.

        The front/back shoulder endpoints are averaged before this call.
        That midpoint can lie inside the mannequin, so projecting only the
        intermediate samples leaves an artificial chord at both ends. Project
        every sample, including the endpoints, onto the same body surface.
        """
        if samples < 3:
            raise ValueError("A shoulder surface path requires at least three samples.")

        path = []
        for index in range(samples):
            t = index / (samples - 1)
            query = start.lerp(end, t)
            # Restrict the shoulder trace to the torso/shoulder segmentation.
            # The full mannequin BVH also contains the upper arms; near the
            # shoulder joint its nearest hit can jump onto an arm surface and
            # pull the seam away from the bodice shoulder curve.
            nearest = self.body_surface_bvh.find_nearest(query)
            if nearest is None or nearest[0] is None:
                raise RuntimeError(
                    f"Could not project shoulder path sample {index}/{samples - 1} "
                    "onto the torso/shoulder surface."
                )
            location, normal, _face_index, distance = nearest
            if normal.length <= 1e-8:
                raise RuntimeError("Shoulder path projection returned a zero normal.")
            if distance > 0.08:
                raise RuntimeError(
                    "Shoulder path sample is too far from the mannequin surface: "
                    f"{distance * 1000.0:.1f} mm at sample {index}/{samples - 1}."
                )
            path.append((
                t,
                location + normal.normalized() * self.clearance,
            ))
        return path

    def _build_profile(self) -> list[tuple[float, float, float, float]]:
        min_y = min(vertex.y for vertex in self.profile_vertices)
        max_y = max(vertex.y for vertex in self.profile_vertices)
        samples = []
        sample_count = 100

        for sample_index in range(sample_count):
            y = min_y + (max_y - min_y) * sample_index / (sample_count - 1)
            row = [
                vertex for vertex in self.profile_vertices
                if abs(vertex.y - y) <= 0.035
            ]
            if len(row) < 4:
                row = sorted(
                    self.profile_vertices,
                    key=lambda vertex: abs(vertex.y - y),
                )[:24]

            x_radius_values = sorted(
                abs(vertex.x - self.center_x)
                for vertex in row
            )
            quantile_index = min(
                len(x_radius_values) - 1,
                int((len(x_radius_values) - 1) * 0.92),
            )
            radius_x = max(0.035, min(0.30, x_radius_values[quantile_index]))
            z_front = max(vertex.z for vertex in row)
            z_back = min(vertex.z for vertex in row)
            samples.append((y, radius_x, z_front, z_back))

        # The source mannequin is a triangulated body mesh. A row-wise
        # percentile profile can jump when the selected vertex set changes
        # between adjacent heights. Smooth only the sampled cross-section
        # values (not their heights) with a short weighted window so those
        # mesh-density changes do not become visible ridges on the garment.
        weights = (1.0, 2.0, 3.0, 2.0, 1.0)
        weight_total = sum(weights)
        smoothed = []
        for index, sample in enumerate(samples):
            values = []
            for column in (1, 2, 3):
                value = sum(
                    samples[min(max(index + offset, 0), len(samples) - 1)][column]
                    * weight
                    for offset, weight in zip(range(-2, 3), weights)
                ) / weight_total
                values.append(value)
            smoothed.append((sample[0], *values))
        return smoothed

    def profile_at(self, y: float) -> tuple[float, float, float]:
        if y <= self.profile[0][0]:
            return self.profile[0][1], self.profile[0][2], self.profile[0][3]
        if y >= self.profile[-1][0]:
            return self.profile[-1][1], self.profile[-1][2], self.profile[-1][3]

        for a, b in zip(self.profile[:-1], self.profile[1:]):
            if a[0] <= y <= b[0]:
                factor = (y - a[0]) / max(b[0] - a[0], 1e-9)
                return tuple(
                    a[index] + (b[index] - a[index]) * factor
                    for index in (1, 2, 3)
                )
        return self.profile[-1][1], self.profile[-1][2], self.profile[-1][3]

    def pattern_y_to_world(self, y_mm: float) -> float:
        # Map the garment's measured neckline-to-shoulder drop onto the
        # mannequin's neck/shoulder anchors. Preserve millimetres below it.
        shoulder_slope = self.shoulder_slope_mm
        if y_mm <= shoulder_slope:
            factor = max(0.0, y_mm / shoulder_slope)
            return self.neck_y + (self.shoulder_y - self.neck_y) * factor
        return self.shoulder_y - (y_mm - shoulder_slope) / 1000.0

    def surface_point(
        self,
        x_mm: float,
        y_mm: float,
        polygon: list[tuple[float, float]],
        front_sign: int,
    ) -> Vector:
        key = (round(x_mm, 2), round(y_mm, 2), front_sign)
        cached = self.cache.get(key)
        if cached is not None:
            return cached.copy()

        world_y = self.pattern_y_to_world(y_mm)
        x_min, x_max = horizontal_bounds(polygon, y_mm)
        half_width_mm = max((x_max - x_min) / 2.0, 1.0)
        center_pattern_x = (x_min + x_max) / 2.0
        across = max(
            -0.995,
            min(0.995, (x_mm - center_pattern_x) / half_width_mm),
        )

        body_radius_x, z_front, z_back = self.profile_at(world_y)
        body_radius_z = max((z_front - z_back) / 2.0, 0.035)
        z_center = (z_front + z_back) / 2.0
        theta = across * math.pi / 2.0
        world_x = self.center_x + body_radius_x * math.sin(theta)

        # Project every point with the same nearest-surface method. The
        # expected outward direction follows the local elliptical cross-section,
        # smoothly transitioning from front/back at the centre to the side.
        expected_normal = Vector((
            math.sin(theta) / max(body_radius_x, 0.035),
            0.0,
            front_sign * math.cos(theta) / body_radius_z,
        ))
        if expected_normal.length > 1e-8:
            expected_normal.normalize()
        else:
            expected_normal = Vector((0.0, 0.0, float(front_sign)))

        # Keep one continuous analytic cross-section mapping for every bodice
        # point. The mannequin raycast is retained for diagnostics, but mixing
        # mesh hits with analytic fallbacks creates discontinuities where rays
        # alternate between hit and miss (268 misses in the prior validation).
        # This preserves seam continuity while the mesh-surface mapping is
        # developed as a separately validated projection method.
        ray_origin = Vector((self.center_x, world_y, z_center))
        ray_hit = self.body_surface_bvh.ray_cast(
            ray_origin,
            expected_normal,
            2.0,
        )
        if ray_hit[0] is not None:
            self.surface_ray_queries += 1
        else:
            self.surface_ray_misses += 1

        body_point = Vector((
            world_x,
            world_y,
            z_center + front_sign * body_radius_z * math.cos(theta),
        ))
        body_normal = expected_normal.copy()
        if world_y < self.profile[0][0] or world_y > self.profile[-1][0]:
            self.surface_profile_extrapolations += 1

        # The flat shoulder/neck band is landmark-driven, not a full torso
        # circumference. Blend into circumference-based ease below the
        # shoulder line instead of applying a large scale at the neckline.
        ellipse_perimeter = math.pi * (
            3.0 * (body_radius_x + body_radius_z)
            - math.sqrt(
                (3.0 * body_radius_x + body_radius_z)
                * (body_radius_x + 3.0 * body_radius_z)
            )
        )
        body_half_perimeter = max(ellipse_perimeter / 2.0, 0.05)
        target_front_arc = (2.0 * half_width_mm) / 1000.0
        raw_scale = target_front_arc / body_half_perimeter
        transition_start = self.shoulder_slope_mm
        transition_end = transition_start + 100.0
        transition = max(
            0.0,
            min(1.0, (y_mm - transition_start) / (transition_end - transition_start)),
        )
        transition = transition * transition * (3.0 - 2.0 * transition)
        top_band_scale = min(raw_scale, 1.8)
        cross_section_scale = 1.0 + (top_band_scale - 1.0) * transition
        if y_mm > transition_end:
            cross_section_scale = raw_scale

        point = Vector((
            self.center_x + (body_point.x - self.center_x) * cross_section_scale,
            world_y,
            z_center + (body_point.z - z_center) * cross_section_scale,
        ))

        # Transform the body normal through the cross-section scaling, then
        # offset the garment outward along that normal rather than fixed Z.
        normal = Vector((
            body_normal.x / cross_section_scale,
            body_normal.y,
            body_normal.z / cross_section_scale,
        ))
        if normal.length > 1e-8:
            normal.normalize()
        else:
            normal = expected_normal
        point += normal * self.clearance

        self.cache[key] = point.copy()
        return point

    def neckline_point(
        self,
        x_mm: float,
        y_mm: float,
        half_width_mm: float,
        front_sign: int,
    ) -> Vector:
        """Map neckline samples with a directional neck-surface intersection.

        A nearest-point query can jump from the neck onto a nearby shoulder
        surface when consecutive neckline samples are close to the lateral
        neck boundary. Casting from the neck cross-section centre keeps the
        samples on the intended front/back/lateral neck surface.
        """
        across = max(-0.995, min(0.995, x_mm / max(half_width_mm, 1.0)))
        # Use the same vertical pattern-to-body transform as the bodice.
        # A separate linear offset from neck_y made the neckline drift away
        # from the torso projection near the shoulder-slope transition.
        world_y = self.pattern_y_to_world(y_mm)
        theta = across * math.pi / 2.0
        expected_normal = Vector((
            math.sin(theta) / self.neck_radius_x,
            0.0,
            front_sign * math.cos(theta) / self.neck_radius_z,
        ))
        if expected_normal.length > 1e-8:
            expected_normal.normalize()
        else:
            expected_normal = Vector((0.0, 0.0, float(front_sign)))

        expected_surface = Vector((
            self.center_x + self.neck_radius_x * math.sin(theta),
            world_y,
            self.neck_center_z + front_sign * self.neck_radius_z * math.cos(theta),
        ))
        # Keep the entire neckline on one continuous analytic neck surface.
        # Ray hits against the full mannequin can switch from the neck to an
        # adjacent shoulder/back face between neighbouring samples, creating
        # large local jumps even when the 2D neckline is smooth.
        return expected_surface + expected_normal * self.clearance


def orient_edge_pair(
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
) -> list[bmesh.types.BMVert]:
    if len(edge_a) != len(edge_b):
        raise ValueError(
            f"Cannot sew edges with different sample counts: {len(edge_a)} and {len(edge_b)}."
        )

    direct = vector_distance(edge_a[0].co, edge_b[0].co) + vector_distance(edge_a[-1].co, edge_b[-1].co)
    reverse = vector_distance(edge_a[0].co, edge_b[-1].co) + vector_distance(edge_a[-1].co, edge_b[0].co)
    return list(reversed(edge_b)) if reverse < direct else edge_b


def edge_pair_gap_diagnostics(
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
) -> dict[str, Any]:
    aligned_b = orient_edge_pair(edge_a, edge_b)
    gaps = [
        vector_distance(a.co, b.co) * 1000.0
        for a, b in zip(edge_a, aligned_b)
    ]
    return {
        "sample_count": len(gaps),
        "mean_gap_mm": sum(gaps) / len(gaps) if gaps else 0.0,
        "max_gap_mm": max(gaps, default=0.0),
        "sample_gaps_mm": [round(gap, 3) for gap in gaps],
    }


def edge_vertex_movement_diagnostics(
    edge: list[bmesh.types.BMVert],
    before_positions: list[Vector],
    xy_layer: Any,
) -> dict[str, Any]:
    samples = []
    for index, (vertex, before) in enumerate(zip(edge, before_positions)):
        displacement_mm = vector_distance(vertex.co, before) * 1000.0
        xy = vertex[xy_layer]
        samples.append({
            "index": index,
            "pattern_xy_mm": [
                round(float(xy.x), 3),
                round(float(xy.y), 3),
            ],
            "displacement_mm": round(displacement_mm, 3),
            "before_world_mm": [
                round(float(component) * 1000.0, 3)
                for component in before
            ],
            "after_world_mm": [
                round(float(component) * 1000.0, 3)
                for component in vertex.co
            ],
        })
    displacements = [sample["displacement_mm"] for sample in samples]
    worst = max(samples, key=lambda sample: sample["displacement_mm"], default=None)
    return {
        "sample_count": len(samples),
        "mean_displacement_mm": (
            sum(displacements) / len(displacements)
            if displacements else 0.0
        ),
        "max_displacement_mm": max(displacements, default=0.0),
        "endpoint_displacements_mm": (
            [samples[0]["displacement_mm"], samples[-1]["displacement_mm"]]
            if samples else []
        ),
        "worst_vertex": worst,
        "samples": samples,
    }


def interpolate_polyline_by_arc_length(
    points: list[tuple[float, Vector]],
    factor: float,
) -> Vector:
    """Sample a 3D polyline by travelled distance, not its source parameter."""
    if len(points) < 2:
        raise ValueError("Arc-length interpolation requires at least two points.")
    vectors = [point for _parameter, point in points]
    segment_lengths = [
        vector_distance(start, end)
        for start, end in zip(vectors, vectors[1:])
    ]
    total_length = sum(segment_lengths)
    if total_length <= 1e-9:
        raise ValueError("Cannot interpolate a zero-length shoulder path.")

    target = max(0.0, min(1.0, factor)) * total_length
    travelled = 0.0
    for index, segment_length in enumerate(segment_lengths):
        if target <= travelled + segment_length or index == len(segment_lengths) - 1:
            local_factor = (
                (target - travelled) / segment_length
                if segment_length > 1e-9 else 0.0
            )
            return vectors[index].lerp(vectors[index + 1], local_factor)
        travelled += segment_length
    return vectors[-1].copy()


def place_shoulder_seam(
    front_edge: list[bmesh.types.BMVert],
    back_edge: list[bmesh.types.BMVert],
    *,
    xy_layer: Any,
    shoulder_path: list[tuple[float, Vector]],
) -> dict[str, Any]:
    """Map shoulder-edge samples onto the body path by matching arc length.

    The BVH-projected path is not uniformly parameterized in 3D. Mapping
    samples by pattern X therefore bunches points in some regions and stretches
    them in others. Match cumulative 2D edge length to cumulative 3D path
    length so every panel sample follows the same physical path proportionally.
    """
    if len(shoulder_path) < 3:
        raise ValueError("Shoulder seam placement requires a sampled surface path.")

    path_vectors = [point for _parameter, point in shoulder_path]
    path_length_mm = sum(
        vector_distance(start, end) * 1000.0
        for start, end in zip(path_vectors, path_vectors[1:])
    )
    if path_length_mm <= 1e-6:
        raise ValueError("Shoulder seam placement received a zero-length path.")

    edge_metrics: dict[str, Any] = {}
    for edge_name, edge in (("front", front_edge), ("back", back_edge)):
        if len(edge) < 2:
            raise ValueError(f"The {edge_name} shoulder edge has fewer than two samples.")

        # Parameterize from the neck junction towards the armhole junction.
        neck_index = min(
            range(len(edge)),
            key=lambda index: abs(float(edge[index][xy_layer].x)),
        )
        if neck_index == 0:
            ordered_edge = list(edge)
        elif neck_index == len(edge) - 1:
            ordered_edge = list(reversed(edge))
        else:
            raise ValueError(
                f"The {edge_name} shoulder neckline junction is not at an edge endpoint."
            )

        pattern_segment_lengths = [
            math.hypot(
                float(second[xy_layer].x - first[xy_layer].x),
                float(second[xy_layer].y - first[xy_layer].y),
            )
            for first, second in zip(ordered_edge, ordered_edge[1:])
        ]
        pattern_length_mm = sum(pattern_segment_lengths)
        if pattern_length_mm <= 1e-6:
            raise ValueError(f"The {edge_name} shoulder edge has zero pattern length.")

        travelled_pattern_mm = 0.0
        for index, vertex in enumerate(ordered_edge):
            factor = travelled_pattern_mm / pattern_length_mm
            vertex.co = interpolate_polyline_by_arc_length(
                shoulder_path,
                factor,
            )
            if index < len(pattern_segment_lengths):
                travelled_pattern_mm += pattern_segment_lengths[index]

        edge_metrics[edge_name] = {
            "pattern_edge_length_mm": pattern_length_mm,
            "projected_path_length_mm": path_length_mm,
            "projected_to_pattern_length_ratio": path_length_mm / pattern_length_mm,
            "sample_count": len(ordered_edge),
        }

    return {
        "path_length_mm": path_length_mm,
        "edges": edge_metrics,
    }


def _orient_unequal_edge_pair(
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
) -> list[bmesh.types.BMVert]:
    """Orient two boundary chains without assuming equal vertex counts."""
    if len(edge_a) < 2 or len(edge_b) < 2:
        raise ValueError("A sewn boundary requires at least two vertices.")
    direct = vector_distance(edge_a[0].co, edge_b[0].co) + vector_distance(edge_a[-1].co, edge_b[-1].co)
    reverse = vector_distance(edge_a[0].co, edge_b[-1].co) + vector_distance(edge_a[-1].co, edge_b[0].co)
    return list(reversed(edge_b)) if reverse < direct else list(edge_b)


def _boundary_chain_normalized_positions(
    chain: list[bmesh.types.BMVert],
) -> list[float]:
    if len(chain) < 2:
        raise ValueError("A sewing boundary requires at least two vertices.")
    cumulative = [0.0]
    for first, second in zip(chain, chain[1:]):
        cumulative.append(cumulative[-1] + (second.co - first.co).length)
    total = cumulative[-1]
    if total <= 1e-9:
        raise ValueError("Cannot subdivide a zero-length sewing boundary.")
    return [distance / total for distance in cumulative]


def _insert_boundary_sample_at_fraction(
    chain: list[bmesh.types.BMVert],
    fraction: float,
) -> None:
    """Insert a BMesh boundary vertex at a normalized arc-length position."""
    cumulative = [0.0]
    for first, second in zip(chain, chain[1:]):
        cumulative.append(cumulative[-1] + (second.co - first.co).length)
    total = cumulative[-1]
    if total <= 1e-9:
        raise ValueError("Cannot subdivide a zero-length sewing boundary.")
    target = max(0.0, min(1.0, fraction)) * total
    # BMesh edge splitting introduces tiny floating-point drift into
    # cumulative arc lengths. Treat sub-micrometre normalized differences as
    # the same sewing parameter; this is far below the geometric seam-gap
    # tolerance and prevents duplicate vertices at effectively identical
    # positions.
    normalized_tolerance = 1e-7

    for index, travelled in enumerate(cumulative):
        if abs((travelled / total) - fraction) <= normalized_tolerance:
            return

    segment_index = next(
        (
            index for index in range(len(chain) - 1)
            if cumulative[index] < target < cumulative[index + 1]
        ),
        None,
    )
    if segment_index is None:
        raise RuntimeError(
            f"Could not locate normalized sewing sample at fraction {fraction:.9f}."
        )

    start = chain[segment_index]
    end = chain[segment_index + 1]
    edge = next(
        (candidate for candidate in start.link_edges if end in candidate.verts),
        None,
    )
    if edge is None:
        raise RuntimeError(
            "Cannot subdivide a sewing boundary: consecutive vertices are not connected."
        )
    segment_length = cumulative[segment_index + 1] - cumulative[segment_index]
    local_fraction = (target - cumulative[segment_index]) / segment_length
    _new_edge, new_vertex = bmesh.utils.edge_split(edge, start, local_fraction)
    chain.insert(segment_index + 1, new_vertex)


def equalize_sewing_boundary_samples(
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
) -> tuple[list[bmesh.types.BMVert], list[bmesh.types.BMVert]]:
    """Subdivide two boundaries at the union of their normalized arc positions.

    Matching vertex counts are not enough: independently bisecting each
    longest edge can pair unrelated locations along two curves. Instead,
    preserve every existing sample on both boundaries and insert vertices
    wherever either boundary has a normalized arc-length sample the other
    lacks. This produces a shared parameterization without moving either
    original curve; the subsequent geometric gap check remains authoritative.
    """
    chain_a = list(edge_a)
    chain_b = list(edge_b)
    fractions = sorted(
        _boundary_chain_normalized_positions(chain_a)
        + _boundary_chain_normalized_positions(chain_b)
    )
    unique_fractions = []
    normalized_tolerance = 1e-7
    for fraction in fractions:
        # Collapse only numerically equivalent arc-length positions. At a
        # typical shirt seam this tolerance represents substantially less
        # than one micrometre of boundary length.
        if (
            not unique_fractions
            or fraction - unique_fractions[-1] > normalized_tolerance
        ):
            unique_fractions.append(fraction)

    for chain in (chain_a, chain_b):
        for fraction in unique_fractions[1:-1]:
            _insert_boundary_sample_at_fraction(chain, fraction)

    if len(chain_a) != len(chain_b):
        positions_a = _boundary_chain_normalized_positions(chain_a)
        positions_b = _boundary_chain_normalized_positions(chain_b)

        def nearest_position_gaps(source, target):
            return sorted(
                min(abs(value - candidate) for candidate in target)
                for value in source
            )

        gaps_a = nearest_position_gaps(positions_a, positions_b)
        gaps_b = nearest_position_gaps(positions_b, positions_a)
        unmatched_a = [
            (index, round(value, 14), round(gaps_a[index], 14))
            for index, value in enumerate(positions_a)
            if gaps_a[index] > 1e-12
        ]
        unmatched_b = [
            (index, round(value, 14), round(gaps_b[index], 14))
            for index, value in enumerate(positions_b)
            if gaps_b[index] > 1e-12
        ]
        raise RuntimeError(
            "Normalized sewing-boundary subdivision did not produce matching "
            f"sample counts ({len(chain_a)} and {len(chain_b)}); "
            f"original_counts=({len(edge_a)}, {len(edge_b)}); "
            f"unmatched_a(index, fraction, nearest_gap)={unmatched_a[:8]}; "
            f"unmatched_b(index, fraction, nearest_gap)={unmatched_b[:8]}."
        )
    return chain_a, chain_b


def align_body_seams(
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
    seam_kind: str,
) -> tuple[list[bmesh.types.BMVert], list[bmesh.types.BMVert]]:
    # Orient first, then add actual boundary vertices to the lower-density
    # chain. The resulting correspondence is topological, not a loose
    # nearest-neighbour pairing.
    edge_b_aligned = _orient_unequal_edge_pair(edge_a, edge_b)
    edge_a_aligned, edge_b_aligned = equalize_sewing_boundary_samples(
        edge_a,
        edge_b_aligned,
    )

    for a, b in zip(edge_a_aligned, edge_b_aligned):
        # Both panels already carry the garment clearance offset. Averaging
        # coincident seam samples is sufficient; a second fixed 6 mm shift
        # distorts the mapped panels and creates a ridge along the seam.
        point = (a.co + b.co) * 0.5
        a.co = point
        b.co = point
    return edge_a_aligned, edge_b_aligned


def assign_sleeve_cap(
    sleeve_edge: list[bmesh.types.BMVert],
    bodice_edge: list[bmesh.types.BMVert],
    reverse_bodice: bool,
) -> None:
    source = list(reversed(bodice_edge)) if reverse_bodice else bodice_edge
    if len(sleeve_edge) != len(source):
        raise ValueError(
            f"Sleeve cap and bodice armhole sample counts differ: "
            f"{len(sleeve_edge)} and {len(source)}."
        )
    for sleeve_vertex, bodice_vertex in zip(sleeve_edge, source):
        sleeve_vertex.co = bodice_vertex.co.copy()


def build_sleeve_cap_profile(
    panel: dict[str, Any],
    xy_layer: Any,
) -> tuple[list[tuple[float, float]], list[tuple[float, Vector]]]:
    cap_vertices = []
    seen = set()
    for edge_name in ("front_sleeve_cap", "back_sleeve_cap"):
        for vertex in panel["edge_verts"][edge_name]:
            if vertex.index in seen:
                continue
            seen.add(vertex.index)
            xy = vertex[xy_layer]
            cap_vertices.append((float(xy.x), float(xy.y), vertex.co.copy()))

    cap_vertices.sort(key=lambda point: point[0])
    unique = []
    for point in cap_vertices:
        if unique and abs(point[0] - unique[-1][0]) < 1e-5:
            # The shared front/back notch is one BMesh vertex. This guard
            # also removes any duplicate x coordinate from the sampled cap.
            if abs(point[1] - unique[-1][1]) < 1e-3:
                continue
        unique.append(point)

    if len(unique) < 3:
        raise ValueError(f"Could not construct the sleeve cap profile for {panel['name']}.")

    x_min = unique[0][0]
    x_max = unique[-1][0]
    cap_y = []
    cap_3d = []
    for x, y, position in unique:
        u = (x - x_min) / max(x_max - x_min, 1e-9)
        cap_y.append((u, y))
        cap_3d.append((u, position))
    return cap_y, cap_3d


def build_arm_centerline_profile(
    shoulder: Vector,
    elbow: Vector,
    arm_surface_vertices: list[Vector] | None,
    station_count: int = 9,
) -> list[tuple[float, Vector]]:
    """Estimate a curved upper-arm centreline from the segmented mannequin mesh.

    Joint landmarks define the path endpoints and longitudinal direction. Mesh
    cross-sections refine the interior path, allowing the sleeve to follow the
    actual upper-arm contour instead of assuming a perfectly straight cylinder.
    """
    axis = elbow - shoulder
    length = axis.length
    if length < 1e-6:
        raise ValueError("Cannot build an arm path from coincident shoulder/elbow landmarks.")
    axis.normalize()

    profile: list[tuple[float, Vector]] = [(0.0, shoulder.copy())]
    if arm_surface_vertices:
        half_slice = max(0.012, length * 0.045)
        for station in range(1, station_count - 1):
            t = station / (station_count - 1)
            target = shoulder.lerp(elbow, t)
            axial_offsets = [
                (point - target).dot(axis)
                for point in arm_surface_vertices
            ]
            selected = [
                point for point, offset in zip(arm_surface_vertices, axial_offsets)
                if abs(offset) <= half_slice
            ]
            if len(selected) < 8:
                nearest = sorted(
                    zip(arm_surface_vertices, axial_offsets),
                    key=lambda item: abs(item[1]),
                )[:max(8, min(24, len(arm_surface_vertices)))]
                selected = [point for point, _offset in nearest]

            if selected:
                radial_offsets = [
                    point - target - axis * (point - target).dot(axis)
                    for point in selected
                ]
                # Coordinate-wise median is robust to uneven mesh sampling and
                # isolated vertices from the shoulder/elbow transition.
                components = [
                    sorted(offset[i] for offset in radial_offsets)
                    for i in range(3)
                ]
                median_offset = Vector(tuple(
                    values[len(values) // 2] for values in components
                ))
                target += median_offset
            profile.append((t, target))

    profile.append((1.0, elbow.copy()))
    return profile


def sample_arm_centerline(
    profile: list[tuple[float, Vector]],
    t: float,
) -> tuple[Vector, Vector]:
    """Return the centre and tangent of an arm path at normalized distance t."""
    t = max(0.0, min(1.0, t))
    index = min(
        len(profile) - 2,
        int(t * (len(profile) - 1)),
    )
    local_t = t * (len(profile) - 1) - index
    start_t, start = profile[index]
    end_t, end = profile[index + 1]
    span = max(end_t - start_t, 1e-8)
    factor = max(0.0, min(1.0, (t - start_t) / span))
    center = start.lerp(end, factor)
    before = profile[max(0, index - 1)][1]
    after = profile[min(len(profile) - 1, index + 2)][1]
    tangent = after - before
    if tangent.length < 1e-8:
        tangent = end - start
    tangent.normalize()
    return center, tangent


def map_sleeve_vertices(
    bm: bmesh.types.BMesh,
    panel: dict[str, Any],
    xy_layer: Any,
    panel_layer: Any,
    shoulder: Vector,
    elbow: Vector,
    upper_radius: float,
    cuff_radius: float,
    sleeve_length: float,
    arm_surface_vertices: list[Vector] | None = None,
) -> dict[str, Any]:
    cap_y_profile, cap_3d_profile = build_sleeve_cap_profile(panel, xy_layer)
    cap_min_x = min(point[0] for point in panel["polygon"])
    cap_max_x = max(point[0] for point in panel["polygon"])
    cuff_points = [
        vertex[xy_layer].y
        for vertex in panel["edge_verts"]["sleeve_hem"]
    ]
    cuff_y = sum(cuff_points) / len(cuff_points)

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
        raise ValueError(f"Invalid segmented arm path for {panel['name']}.")
    sleeve_reach = min(1.0, sleeve_length / arm_path_length)
    straight_arm_length = (elbow - shoulder).length
    arm_axis = (elbow - shoulder).normalized()
    centreline_deviations = [
        ((centre - shoulder) - arm_axis * (centre - shoulder).dot(arm_axis)).length
        for _t, centre in arm_path
    ]
    arm_mapping_diagnostics = {
        "profile_source": "segmented_upper_arm" if arm_surface_vertices else "joint_landmark_fallback",
        "segmented_upper_arm_vertex_count": len(arm_surface_vertices or []),
        "profile_station_count": len(arm_path),
        "straight_shoulder_elbow_length_mm": straight_arm_length * 1000.0,
        "profile_path_length_mm": arm_path_length * 1000.0,
        "curvature_ratio": arm_path_length / max(straight_arm_length, 1e-9),
        "max_centerline_deviation_from_joint_axis_mm": max(centreline_deviations, default=0.0) * 1000.0,
        "measured_sleeve_length_mm": sleeve_length * 1000.0,
        "sleeve_reach_fraction": sleeve_reach,
    }

    cap_vertex_indices = {
        vertex.index
        for edge_name in ("front_sleeve_cap", "back_sleeve_cap")
        for vertex in panel["edge_verts"][edge_name]
    }

    for vertex in bm.verts:
        if vertex[panel_layer] != panel["panel_id"] or vertex.index in cap_vertex_indices:
            continue

        xy = vertex[xy_layer]
        x_mm = float(xy.x)
        y_mm = float(xy.y)
        x_min, x_max = horizontal_bounds(panel["polygon"], y_mm)
        local_width = max(x_max - x_min, 1e-4)
        u_local = max(0.0, min(1.0, (x_mm - x_min) / local_width))
        u_global = max(
            0.0,
            min(1.0, (x_mm - cap_min_x) / max(cap_max_x - cap_min_x, 1e-6)),
        )

        cap_y = interpolate_scalar(cap_y_profile, u_global)
        cap_position = interpolate_vector(cap_3d_profile, u_global)

        t = max(0.0, min(1.0, (y_mm - cap_y) / max(cuff_y - cap_y, 1e-6)))
        # The centreline follows the segmented upper-arm surface. Its local
        # tangent also rotates the sleeve cross-section along a curved arm.
        center, axis = sample_arm_centerline(arm_path, t * sleeve_reach)
        front = Vector((0.0, 0.0, 1.0))
        front -= axis * front.dot(axis)
        if front.length < 1e-6:
            front = Vector((1.0, 0.0, 0.0)) - axis * axis.x
        front.normalize()
        up = Vector((0.0, 1.0, 0.0))
        up -= axis * up.dot(axis)
        up -= front * up.dot(front)
        if up.length < 1e-6:
            up = axis.cross(front)
        up.normalize()

        # The pattern centreline (u=0.5) is the top of the sleeve;
        # both underarm edges (u=0 and u=1) meet beneath the arm.
        angle = 2.0 * math.pi * u_local - math.pi / 2.0
        radial = front * math.cos(angle) + up * math.sin(angle)
        radius = upper_radius + (cuff_radius - upper_radius) * t
        cuff_position = center + radial * radius

        vertex.co = cap_position.lerp(cuff_position, t)

    return arm_mapping_diagnostics


def align_sleeve_underarm_seam(
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
) -> None:
    """Bring the two cut edges of a sleeve together along their sewing line."""
    aligned_b = orient_edge_pair(edge_a, edge_b)
    for a, b in zip(edge_a, aligned_b):
        shared_position = (a.co + b.co) * 0.5
        a.co = shared_position
        b.co = shared_position


def connect_sewing_spring(
    bm: bmesh.types.BMesh,
    edge_a: list[bmesh.types.BMVert],
    edge_b: list[bmesh.types.BMVert],
) -> int:
    aligned_b = orient_edge_pair(edge_a, edge_b)
    created = 0
    for a, b in zip(edge_a, aligned_b):
        if a is b:
            # A shared vertex is already stitched topologically.
            continue
        try:
            # Sewing springs are constraints between distinct panel vertices.
            # Their positions may be coincident at initialization; that is the
            # desired starting state, not a reason to omit the constraint.
            bm.edges.new((a, b))
            created += 1
        except ValueError:
            # An existing loose edge already provides this sewing link.
            pass
    return created


def create_material() -> bpy.types.Material:
    material = bpy.data.materials.new("FITTED_XL_TShirt_Fabric")
    material.diffuse_color = (0.35, 0.38, 0.42, 1.0)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.35, 0.38, 0.42, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.82
    return material


def export_obj(
    obj: bpy.types.Object,
    path: Path,
    *,
    apply_modifiers: bool = True,
) -> None:
    """Write an OBJ without Blender's automatic axis conversion.

    FITTED's geometry is already stored in its canonical Y-up coordinate
    system. Blender's OBJ exporter assumes a Z-up scene and rotates that
    geometry during export even when an up-axis override is supplied in some
    contexts. Writing the evaluated mesh directly preserves FITTED's exact
    metre/Y-up coordinates for downstream measurement and fitting tools.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    evaluated_obj = obj.evaluated_get(depsgraph) if apply_modifiers else None
    mesh = (
        evaluated_obj.to_mesh(
            preserve_all_data_layers=True,
            depsgraph=depsgraph,
        )
        if evaluated_obj is not None
        else obj.data
    )
    matrix_world = (
        evaluated_obj.matrix_world
        if evaluated_obj is not None
        else obj.matrix_world
    )

    try:
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write("# FITTED OBJ - metres, Y-up, world-space coordinates\n")
            output.write(f"o {obj.name}\n")

            for vertex in mesh.vertices:
                point = matrix_world @ vertex.co
                output.write(
                    f"v {point.x:.9f} {point.y:.9f} {point.z:.9f}\n"
                )

            for polygon in mesh.polygons:
                indices = " ".join(str(index + 1) for index in polygon.vertices)
                output.write(f"f {indices}\n")
    finally:
        if evaluated_obj is not None:
            evaluated_obj.to_mesh_clear()

def configure_garment_render(
    scene: bpy.types.Scene,
    garment: bpy.types.Object,
    mannequin: bpy.types.Object,
    output_path: Path,
    *,
    show_mannequin: bool = False,
) -> bpy.types.Object:
    """Create a modifier-free render proxy for the initial sewn garment mesh."""
    # The actual garment object remains editable with its Cloth modifier.
    # Rendering a separate mesh-only proxy avoids asking Blender to evaluate
    # an uncached cloth simulation when --no-simulate is active.
    # Blender's startup scene contains a default Cube, Camera and Light. The
    # Cube can sit between this camera and the garment and completely occlude
    # the preview, so retain only the imported mannequin and garment.
    removed_startup_objects = []
    for scene_object in list(scene.objects):
        if scene_object not in (mannequin, garment):
            removed_startup_objects.append(scene_object.name)
            bpy.data.objects.remove(scene_object, do_unlink=True)
    print("Removed startup scene objects:", removed_startup_objects)

    mannequin.hide_render = not show_mannequin
    mannequin.display_type = "SOLID" if show_mannequin else "WIRE"
    garment.hide_render = True

    cloth_modifier = garment.modifiers.get("FITTED_Cloth")
    if cloth_modifier is not None:
        cloth_modifier.show_viewport = True
        cloth_modifier.show_render = False

    render_mesh = garment.data.copy()
    render_mesh.name = f"{garment.name}_RenderMesh"
    render_mesh.materials.clear()

    fabric_material = bpy.data.materials.new("FITTED_Garment_Render_Material")
    fabric_material.diffuse_color = (0.035, 0.16, 0.34, 1.0)
    fabric_material.use_backface_culling = False
    fabric_material.use_nodes = True
    nodes = fabric_material.node_tree.nodes
    links = fabric_material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.inputs["Base Color"].default_value = (0.12, 0.34, 0.56, 1.0)
    principled.inputs["Roughness"].default_value = 0.82
    principled.inputs["Metallic"].default_value = 0.0
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])

    if show_mannequin:
        mannequin_material = bpy.data.materials.new("FITTED_Mannequin_Render_Material")
        mannequin_material.diffuse_color = (0.26, 0.29, 0.34, 1.0)
        mannequin_material.use_nodes = True
        mannequin_nodes = mannequin_material.node_tree.nodes
        mannequin_links = mannequin_material.node_tree.links
        mannequin_nodes.clear()
        mannequin_output = mannequin_nodes.new("ShaderNodeOutputMaterial")
        mannequin_shader = mannequin_nodes.new("ShaderNodeBsdfPrincipled")
        mannequin_shader.inputs["Base Color"].default_value = (0.66, 0.68, 0.72, 1.0)
        mannequin_shader.inputs["Roughness"].default_value = 0.92
        mannequin_links.new(mannequin_shader.outputs["BSDF"], mannequin_output.inputs["Surface"])
        mannequin.data.materials.clear()
        mannequin.data.materials.append(mannequin_material)
        for polygon in mannequin.data.polygons:
            polygon.material_index = 0
    render_mesh.materials.append(fabric_material)

    for polygon in render_mesh.polygons:
        polygon.material_index = 0
        polygon.use_smooth = True

    render_proxy = bpy.data.objects.new(
        "FITTED_Garment_Render_Proxy",
        render_mesh,
    )
    scene.collection.objects.link(render_proxy)
    render_proxy.matrix_world = garment.matrix_world.copy()
    render_proxy.hide_render = False
    render_proxy.hide_viewport = False
    render_proxy.hide_set(False)
    render_proxy.display_type = "SOLID"

    bpy.context.view_layer.update()
    if not render_proxy.visible_get(view_layer=bpy.context.view_layer):
        raise RuntimeError("The garment render proxy is not visible in the active view layer.")

    points = [
        render_proxy.matrix_world @ vertex.co
        for vertex in render_mesh.vertices
    ]
    if not points:
        raise RuntimeError("Cannot render the garment: its mesh contains no vertices.")

    # Frame tightly around the garment even when the mannequin is visible;
    # otherwise the full-body mesh makes the shirt too small to inspect.
    framing_points = list(points)

    minimum = Vector((
        min(point.x for point in framing_points),
        min(point.y for point in framing_points),
        min(point.z for point in framing_points),
    ))
    maximum = Vector((
        max(point.x for point in framing_points),
        max(point.y for point in framing_points),
        max(point.z for point in framing_points),
    ))
    center = (minimum + maximum) * 0.5
    span = max(
        maximum.x - minimum.x,
        maximum.y - minimum.y,
        maximum.z - minimum.z,
        0.5,
    )

    camera_data = bpy.data.cameras.new("FITTED_Garment_Render_Camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = span * 1.30
    camera = bpy.data.objects.new("FITTED_Garment_Render_Camera", camera_data)
    scene.collection.objects.link(camera)
    # FITTED uses Y-up and +Z-front. An unrotated Blender camera looks along
    # local -Z with +Y screen-up, giving a straight-on front projection.
    camera.location = Vector((center.x, center.y, maximum.z + span * 3.0))
    camera.rotation_euler = (0.0, 0.0, 0.0)
    camera_data.clip_start = 0.001
    camera_data.clip_end = span * 10.0
    scene.camera = camera

    bpy.context.view_layer.update()
    camera_inverse = camera.matrix_world.inverted()
    camera_points = [camera_inverse @ point for point in framing_points]
    normalized_x = [
        0.5 + point.x / camera_data.ortho_scale
        for point in camera_points
    ]
    normalized_y = [
        0.5 + point.y / camera_data.ortho_scale
        for point in camera_points
    ]
    camera_depths = [-point.z for point in camera_points]
    frame_bounds = (
        min(normalized_x),
        min(normalized_y),
        max(normalized_x),
        max(normalized_y),
    )
    print(
        "Garment camera-space bounds:",
        f"x={frame_bounds[0]:.3f}..{frame_bounds[2]:.3f}",
        f"y={frame_bounds[1]:.3f}..{frame_bounds[3]:.3f}",
        f"depth={min(camera_depths):.3f}..{max(camera_depths):.3f} m",
    )
    if (
        min(camera_depths) <= camera_data.clip_start
        or max(camera_depths) >= camera_data.clip_end
        or frame_bounds[0] < -0.05
        or frame_bounds[1] < -0.05
        or frame_bounds[2] > 1.05
        or frame_bounds[3] > 1.05
    ):
        raise RuntimeError(
            "The garment mesh is outside the render camera frustum; "
            "refusing to save a misleading preview."
        )

    light_data = bpy.data.lights.new("FITTED_Garment_Render_Light", type="AREA")
    light_data.energy = 220.0
    light_data.shape = "DISK"
    light_data.size = span * 1.8
    light = bpy.data.objects.new("FITTED_Garment_Render_Light", light_data)
    scene.collection.objects.link(light)
    light.location = Vector((
        center.x - span * 0.35,
        center.y + span * 0.45,
        maximum.z + span * 1.8,
    ))
    light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()

    if scene.world is None:
        scene.world = bpy.data.worlds.new("FITTED_Garment_Render_World")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.025, 0.035, 0.05, 1.0)
        background.inputs["Strength"].default_value = 0.35

    # EEVEE renders the explicit emission material and camera directly in
    # background mode. The previous Workbench path produced uniform grey PNGs
    # despite a visible proxy and valid camera-space bounds.
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.render.use_compositing = False
    if hasattr(scene, "eevee"):
        scene.eevee.use_gtao = True
        scene.eevee.gtao_distance = 0.12
        scene.eevee.gtao_factor = 1.25
    scene.render.use_sequencer = False
    scene.render.resolution_x = 1400
    scene.render.resolution_y = 1400
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(output_path)

    bpy.context.view_layer.update()
    print(
        "Garment render proxy:",
        f"vertices={len(render_mesh.vertices)}",
        f"faces={len(render_mesh.polygons)}",
        f"visible={render_proxy.visible_get(view_layer=bpy.context.view_layer)}",
        f"hide_render={render_proxy.hide_render}",
        f"scene_objects={len(scene.objects)}",
        f"engine={scene.render.engine}",
    )
    return render_proxy




def count_bmesh_components(bm: bmesh.types.BMesh) -> int:
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    unseen = set(range(len(bm.verts)))
    components = 0
    while unseen:
        start = unseen.pop()
        stack = [start]
        while stack:
            index = stack.pop()
            vertex = bm.verts[index]
            for edge in vertex.link_edges:
                other_index = edge.other_vert(vertex).index
                if other_index in unseen:
                    unseen.remove(other_index)
                    stack.append(other_index)
        components += 1
    return components


def bmesh_face_component_stats(bm: bmesh.types.BMesh) -> list[dict[str, object]]:
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    panel_layer = bm.verts.layers.int.get("fitted_panel_id")
    unseen = set(range(len(bm.faces)))
    components = []
    while unseen:
        start = unseen.pop()
        stack = [start]
        component_faces = [bm.faces[start]]
        while stack:
            face = bm.faces[stack.pop()]
            for edge in face.edges:
                for linked_face in edge.link_faces:
                    other_index = linked_face.index
                    if other_index in unseen:
                        unseen.remove(other_index)
                        stack.append(other_index)
                        component_faces.append(linked_face)

        component_vertices = {
            vertex
            for face in component_faces
            for vertex in face.verts
        }
        panel_counts: dict[str, int] = {}
        if panel_layer is not None:
            for vertex in component_vertices:
                panel_id = str(vertex[panel_layer])
                panel_counts[panel_id] = panel_counts.get(panel_id, 0) + 1
        coordinates = [vertex.co for vertex in component_vertices]
        minimum = [
            min(point[axis] for point in coordinates)
            for axis in range(3)
        ]
        maximum = [
            max(point[axis] for point in coordinates)
            for axis in range(3)
        ]
        components.append({
            "vertices": len(component_vertices),
            "faces": len(component_faces),
            "panel_vertex_counts": panel_counts,
            "bounds_min_m": minimum,
            "bounds_max_m": maximum,
            "surface_area_m2": sum(face.calc_area() for face in component_faces),
        })
    components.sort(key=lambda item: int(item["faces"]), reverse=True)
    return components


def prepare_simulation_copy(
    garment: bpy.types.Object,
    pin_indices: set[int],
    weld_distance: float = 1e-5,
) -> tuple[bpy.types.Object, set[int], dict[str, int | float]]:
    """Create a connected, cleaned cloth mesh without altering panel diagnostics."""
    pin_positions = [
        garment.data.vertices[index].co.copy()
        for index in sorted(pin_indices)
        if 0 <= index < len(garment.data.vertices)
    ]
    simulation_garment = garment.copy()
    simulation_garment.data = garment.data.copy()
    simulation_garment.name = f"{garment.name}_Simulation"
    simulation_garment.data.name = f"{garment.data.name}_Simulation"
    bpy.context.scene.collection.objects.link(simulation_garment)
    simulation_garment.hide_render = False
    simulation_garment.hide_set(False)

    original_mesh = simulation_garment.data
    materials = list(original_mesh.materials)
    bm = bmesh.new()
    bm.from_mesh(original_mesh)

    before = {
        "vertices": len(bm.verts),
        "faces": len(bm.faces),
        "components": count_bmesh_components(bm),
        "zero_length_edges": sum(edge.calc_length() <= 1e-8 for edge in bm.edges),
        "degenerate_faces": sum(face.calc_area() <= 1e-12 for face in bm.faces),
    }

    loose_edges = [edge for edge in bm.edges if not edge.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
    loose_vertices = [vertex for vertex in bm.verts if not vertex.link_edges]
    if loose_vertices:
        bmesh.ops.delete(bm, geom=loose_vertices, context="VERTS")

    vertices_before_weld = len(bm.verts)
    bmesh.ops.remove_doubles(
        bm,
        verts=list(bm.verts),
        dist=weld_distance,
    )
    welded_vertices = max(0, vertices_before_weld - len(bm.verts))
    bmesh.ops.dissolve_degenerate(
        bm,
        edges=list(bm.edges),
        dist=1e-6,
    )

    loose_edges = [edge for edge in bm.edges if not edge.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
    loose_vertices = [vertex for vertex in bm.verts if not vertex.link_edges]
    if loose_vertices:
        bmesh.ops.delete(bm, geom=loose_vertices, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()

    face_component_stats = bmesh_face_component_stats(bm)
    after = {
        "vertices": len(bm.verts),
        "faces": len(bm.faces),
        "components": count_bmesh_components(bm),
        "face_components": len(face_component_stats),
        "face_component_stats": face_component_stats,
        "zero_length_edges": sum(edge.calc_length() <= 1e-8 for edge in bm.edges),
        "degenerate_faces": sum(face.calc_area() <= 1e-12 for face in bm.faces),
        "loose_edges": sum(not edge.link_faces for edge in bm.edges),
        "nonmanifold_edges": sum(len(edge.link_faces) > 2 for edge in bm.edges),
        "welded_vertices": welded_vertices,
    }
    if (
        after["components"] != 1
        or after["face_components"] != 1
        or after["zero_length_edges"] > 0
        or after["degenerate_faces"] > 0
        or after["loose_edges"] > 0
        or after["nonmanifold_edges"] > 0
    ):
        bm.free()
        raise RuntimeError(
            "The cleaned simulation garment is not one valid connected shell: "
            + json.dumps(after, sort_keys=True)
        )

    simulation_mesh = bpy.data.meshes.new(f"{simulation_garment.name}_Mesh")
    bm.to_mesh(simulation_mesh)
    bm.free()
    for material in materials:
        simulation_mesh.materials.append(material)
    simulation_garment.data = simulation_mesh
    if original_mesh.users == 0:
        bpy.data.meshes.remove(original_mesh)
    simulation_garment.data.update()

    for group in list(simulation_garment.vertex_groups):
        simulation_garment.vertex_groups.remove(group)

    remapped_pin_indices: set[int] = set()
    simulation_vertices = simulation_garment.data.vertices
    for position in pin_positions:
        best_index = min(
            range(len(simulation_vertices)),
            key=lambda index: (simulation_vertices[index].co - position).length_squared,
        )
        best_distance = (simulation_vertices[best_index].co - position).length
        if best_distance > weld_distance * 1.5:
            raise RuntimeError(
                "Could not remap a shoulder pin after seam welding; "
                f"nearest simulation vertex is {best_distance * 1000.0:.2f} mm away."
            )
        remapped_pin_indices.add(best_index)

    after["pin_vertices"] = len(remapped_pin_indices)
    if not remapped_pin_indices:
        raise RuntimeError("The cleaned simulation mesh has no remapped shoulder pins.")

    topology = {"before": before, "after": after}
    print("Prepared connected cloth simulation mesh:", json.dumps(topology, sort_keys=True))
    return simulation_garment, remapped_pin_indices, topology


def add_cloth_modifier(
    garment: bpy.types.Object,
    pin_indices: set[int],
    args: argparse.Namespace,
    use_sewing_springs: bool,
) -> bpy.types.Modifier:
    anchor_group = garment.vertex_groups.new(name="Shoulder_Anchors")
    if pin_indices:
        anchor_group.add(sorted(pin_indices), 1.0, "REPLACE")

    cloth_modifier = garment.modifiers.new(name="FITTED_Cloth", type="CLOTH")
    cloth = cloth_modifier.settings
    cloth.quality = 8
    cloth.mass = 0.3
    cloth.tension_stiffness = 25.0
    cloth.compression_stiffness = 25.0
    cloth.shear_stiffness = 12.0
    cloth.bending_stiffness = 5.0
    cloth.use_sewing_springs = use_sewing_springs
    cloth.sewing_force_max = args.sewing_force
    cloth.vertex_group_mass = anchor_group.name
    cloth.pin_stiffness = 1.0

    collision = cloth_modifier.collision_settings
    collision.use_collision = True
    collision.distance_min = args.collision_distance
    collision.use_self_collision = False
    return cloth_modifier

def main() -> None:
    args = parse_args()

    # Match FITTED's established 2D Blender importer: start from an empty
    # scene so the default 2 m startup cube cannot occlude the garment render.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    print("Initialized an empty Blender scene for garment assembly.")

    mannequin_path = Path(args.mannequin)
    metadata_path = Path(args.metadata)
    pattern_path = Path(args.pattern)
    segments_path = Path(args.segments)
    # Blender's save_as_mainfile operator requires an absolute path.
    # Resolve both destinations here so the script works with relative CLI
    # paths as well as when invoked from another working directory.
    output_path = Path(args.output).expanduser().resolve()
    blend_output = (
        Path(args.blend_output).expanduser().resolve()
        if args.blend_output
        else output_path.with_suffix(".blend")
    )

    metadata = read_json(metadata_path)
    pattern = read_json(pattern_path)
    segmentation = read_json(segments_path)

    shoulder_slope_mm = pattern_measurement_mm(
        pattern,
        "shoulder_slope",
        default_mm=30.0,
    )
    sleeve_length_m = pattern_measurement_mm(
        pattern,
        "sleeve_length",
        default_mm=240.0,
    ) / 1000.0

    if pattern.get("units") != "mm":
        raise ValueError("The garment assembler currently requires a millimetre pattern document.")
    profile_name = pattern.get("profile_name")
    if not isinstance(profile_name, str) or not profile_name.strip():
        raise ValueError("The pattern document requires a non-empty profile_name.")
    if pattern.get("physical_scale", {}).get("status") != "pattern_unit_conversion":
        raise ValueError(
            "The measurement-driven assembler requires a pattern-unit-converted "
            "millimetre document, not uncalibrated image pixels."
        )

    pieces = {piece["name"]: piece for piece in pattern.get("pieces", [])}
    required_pieces = {"front_bodice", "back_bodice", "sleeve"}
    if not required_pieces.issubset(pieces):
        raise ValueError(f"Pattern document must contain {sorted(required_pieces)}.")

    physical_vertices, height_cm, joints = transform_metadata_vertices(metadata)
    source_mannequin_height_cm = height_cm
    body_measurements = pattern.get("measurements", {}).get("body", {})
    body_height_value = body_measurements.get("height")
    if body_height_value is not None:
        measurement_unit = pattern.get("measurements", {}).get("unit", "cm")
        height_to_cm = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54}
        if measurement_unit not in height_to_cm:
            raise ValueError(f"Unsupported body-height unit '{measurement_unit}'.")
        target_body_height_cm = float(body_height_value) * height_to_cm[measurement_unit]
    else:
        target_body_height_cm = height_cm

    mannequin = import_obj(mannequin_path, "FITTED_Physical_Mannequin")
    mannequin.data.update()
    physical_vertices, joints, mannequin_height_scale_factor, mannequin_scaled = (
        scale_mannequin_to_pattern_height(
            mannequin,
            physical_vertices,
            joints,
            source_mannequin_height_cm,
            target_body_height_cm,
        )
    )
    height_cm = target_body_height_cm
    validate_mannequin_mesh(mannequin, physical_vertices)

    body_surface = BodySurface(
        mannequin=mannequin,
        physical_vertices=physical_vertices,
        joints=joints,
        segmentation=segmentation,
        clearance=args.surface_clearance,
        shoulder_slope_mm=shoulder_slope_mm,
    )

    edge_counts = build_edge_counts(pattern)
    bm = bmesh.new()
    xy_layer = bm.verts.layers.float_vector.new("fitted_pattern_xy")
    panel_layer = bm.verts.layers.int.new("fitted_panel_id")

    panels = {}
    panels["front_bodice"] = build_panel(
        bm, pieces["front_bodice"], "front_bodice", 0,
        edge_counts, xy_layer, panel_layer,
    )
    panels["back_bodice"] = build_panel(
        bm, pieces["back_bodice"], "back_bodice", 1,
        edge_counts, xy_layer, panel_layer,
    )
    panels["left_sleeve"] = build_panel(
        bm, pieces["sleeve"], "left_sleeve", 2,
        edge_counts, xy_layer, panel_layer,
    )
    panels["right_sleeve"] = build_panel(
        bm, pieces["sleeve"], "right_sleeve", 3,
        edge_counts, xy_layer, panel_layer, mirror_x=True,
    )

    bmesh.ops.triangulate(
        bm,
        faces=list(bm.faces),
        quad_method="BEAUTY",
        ngon_method="BEAUTY",
    )
    if args.subdivision_cuts:
        # Keep stitch-line boundary vertices intact. The sewing springs are
        # attached to those vertices later; subdivide only internal edges to
        # add cloth resolution without leaving unmatched boundary vertices.
        interior_edges = [
            edge for edge in bm.edges
            if not edge.is_boundary
        ]
        if interior_edges:
            bmesh.ops.subdivide_edges(
                bm,
                edges=interior_edges,
                cuts=args.subdivision_cuts,
                use_grid_fill=True,
            )

    rebuild_panel_edge_vertices(
        bm,
        panels,
        xy_layer,
        panel_layer,
    )

    # Place the two bodice panels on opposite mannequin surfaces.
    for vertex in bm.verts:
        panel_id = vertex[panel_layer]
        if panel_id not in (0, 1):
            continue
        panel = panels["front_bodice"] if panel_id == 0 else panels["back_bodice"]
        xy = vertex[xy_layer]
        vertex.co = body_surface.surface_point(
            float(xy.x),
            float(xy.y),
            panel["polygon"],
            1 if panel_id == 0 else -1,
        )

    # Capture the direct torso projection before neckline, shoulder, or side-seam
    # edits. This identifies whether distortion already exists in surface_point().
    mapping_stage_diagnostics = {
        "after_torso_projection": snapshot_named_edge_distortion(panels, xy_layer)
    }

    # Map the front and back neckline edges along the neck surface. The
    # general bodice projection uses torso cross-sections and is not suitable
    # for the concave neckline rows that also contain shoulder-lobe vertices.
    for panel_name, front_sign in (("front_bodice", 1), ("back_bodice", -1)):
        neckline_vertices = panels[panel_name]["edge_verts"]["neckline"]
        neckline_x = [abs(float(vertex[xy_layer].x)) for vertex in neckline_vertices]
        half_neck_width_mm = max(neckline_x, default=100.0)
        for vertex in neckline_vertices:
            xy = vertex[xy_layer]
            x_mm = float(xy.x)
            y_mm = float(xy.y)
            if abs(abs(x_mm) - half_neck_width_mm) <= 1e-4:
                # The neckline endpoints are shared with the shoulder edges.
                # Keep those junction vertices on the same torso projection
                # used by the adjacent shoulder segment; mapping them only to
                # the analytic neck surface creates a large 3D jump at this
                # shared boundary.
                panel = panels[panel_name]
                vertex.co = body_surface.surface_point(
                    x_mm,
                    y_mm,
                    panel["polygon"],
                    front_sign,
                )
            else:
                vertex.co = body_surface.neckline_point(
                    x_mm,
                    y_mm,
                    half_neck_width_mm,
                    front_sign,
                )

    # The shoulder and side seams are one physical line on the mannequin.
    # Align their two pattern edges before creating the sewing springs.
    pinned_vertices = []
    shoulder_seam_mapping_diagnostics = []
    # Pattern-side names describe the flat front-view layout. With the
    # mannequin facing +Z, negative pattern X is the wearer's anatomical
    # right (negative HMR2 X), and positive pattern X is anatomical left.
    for body_side, edge_name in (("right", "left_shoulder"), ("left", "right_shoulder")):
        front_shoulder = panels["front_bodice"]["edge_verts"][edge_name]
        back_shoulder = panels["back_bodice"]["edge_verts"][edge_name]
        # Controlled shoulder ablation: preserve the front/back edges after
        # torso projection instead of replacing them with a newly projected
        # surface path. The measured pre-alignment gap is already below the
        # assembly's 2 mm seam tolerance; path placement previously moved
        # interior vertices by more than 60 mm despite that small initial gap.
        front_before = [vertex.co.copy() for vertex in front_shoulder]
        back_before = [vertex.co.copy() for vertex in back_shoulder]
        pair_gap_before = edge_pair_gap_diagnostics(
            front_shoulder,
            back_shoulder,
        )
        pair_gap_after = edge_pair_gap_diagnostics(
            front_shoulder,
            back_shoulder,
        )
        shoulder_seam_mapping_diagnostics.append({
            "body_side": body_side,
            "edge_name": edge_name,
            "projection_mode": "preserve_torso_projected_edges",
            "pair_gap_before": pair_gap_before,
            "pair_gap_after": pair_gap_after,
            "front_edge_movement": edge_vertex_movement_diagnostics(
                front_shoulder,
                front_before,
                xy_layer,
            ),
            "back_edge_movement": edge_vertex_movement_diagnostics(
                back_shoulder,
                back_before,
                xy_layer,
            ),
        })
        pinned_vertices.extend(front_shoulder)
        pinned_vertices.extend(back_shoulder)

    for edge_name in ("left_side_seam", "right_side_seam"):
        align_body_seams(
            panels["front_bodice"]["edge_verts"][edge_name],
            panels["back_bodice"]["edge_verts"][edge_name],
            "side",
        )

    # Record the effect of neckline/shoulder/side-seam placement separately
    # from the initial torso projection.
    mapping_stage_diagnostics["after_bodice_seam_placement"] = (
        snapshot_named_edge_distortion(panels, xy_layer)
    )

    # Sleeve caps are placed directly on their corresponding bodice armholes.
    assign_sleeve_cap(
        panels["left_sleeve"]["edge_verts"]["front_sleeve_cap"],
        panels["front_bodice"]["edge_verts"]["left_armhole"],        reverse_bodice=False,
    )
    assign_sleeve_cap(
        panels["left_sleeve"]["edge_verts"]["back_sleeve_cap"],
        panels["back_bodice"]["edge_verts"]["left_armhole"],
        reverse_bodice=True,
    )
    assign_sleeve_cap(
        panels["right_sleeve"]["edge_verts"]["front_sleeve_cap"],
        panels["front_bodice"]["edge_verts"]["right_armhole"],
        reverse_bodice=True,
    )
    assign_sleeve_cap(
        panels["right_sleeve"]["edge_verts"]["back_sleeve_cap"],
        panels["back_bodice"]["edge_verts"]["right_armhole"],
        reverse_bodice=False,
    )

    cap_x_values = [
        abs(float(vertex[xy_layer].x))
        for panel_name in ("left_sleeve", "right_sleeve")
        for edge_name in ("front_sleeve_cap", "back_sleeve_cap")
        for vertex in panels[panel_name]["edge_verts"][edge_name]
    ]
    sleeve_upper_radius = max(cap_x_values) / 1000.0 / math.pi
    cuff_x_values = [
        abs(float(vertex[xy_layer].x))
        for vertex in panels["left_sleeve"]["edge_verts"]["sleeve_hem"]
    ]
    sleeve_cuff_radius = max(cuff_x_values) / 1000.0 / math.pi

    for panel_name, body_side in (("left_sleeve", "right"), ("right_sleeve", "left")):
        map_sleeve_vertices(
            bm=bm,
            panel=panels[panel_name],
            xy_layer=xy_layer,
            panel_layer=panel_layer,
            shoulder=joints[f"{body_side}_shoulder"],
            elbow=joints[f"{body_side}_elbow"],
            upper_radius=sleeve_upper_radius,
            cuff_radius=sleeve_cuff_radius,
            sleeve_length=sleeve_length_m,
            arm_surface_vertices=[
                physical_vertices[index]
                for index in segmentation.get(f"{body_side}Arm", [])
            ],
        )

    sewing_pairs = [
        ("front_bodice", "left_shoulder", "back_bodice", "left_shoulder"),
        ("front_bodice", "right_shoulder", "back_bodice", "right_shoulder"),
        ("front_bodice", "left_side_seam", "back_bodice", "left_side_seam"),
        ("front_bodice", "right_side_seam", "back_bodice", "right_side_seam"),
        ("front_bodice", "left_armhole", "left_sleeve", "front_sleeve_cap"),
        ("back_bodice", "left_armhole", "left_sleeve", "back_sleeve_cap"),
        ("front_bodice", "right_armhole", "right_sleeve", "front_sleeve_cap"),
        ("back_bodice", "right_armhole", "right_sleeve", "back_sleeve_cap"),
        ("left_sleeve", "left_underarm_seam", "left_sleeve", "right_underarm_seam"),
        ("right_sleeve", "left_underarm_seam", "right_sleeve", "right_underarm_seam"),
    ]

    # The two longitudinal sleeve edges are cut-open representations of
    # one sewn underarm seam. Bring them onto one shared line before adding
    # Blender's sewing springs, just as the bodice seams are positioned.
    for sleeve_name in ("left_sleeve", "right_sleeve"):
        align_sleeve_underarm_seam(
            panels[sleeve_name]["edge_verts"]["left_underarm_seam"],
            panels[sleeve_name]["edge_verts"]["right_underarm_seam"],
        )

    mapping_stage_diagnostics["after_sleeve_cap_and_underarm_alignment"] = (
        snapshot_named_edge_distortion(panels, xy_layer)
    )

    sewing_edge_count = 0
    seam_gap_report = []
    for panel_a, edge_a, panel_b, edge_b in sewing_pairs:
        vertices_a = panels[panel_a]["edge_verts"][edge_a]
        vertices_b = panels[panel_b]["edge_verts"][edge_b]
        aligned_b = orient_edge_pair(vertices_a, vertices_b)
        distances = [
            vector_distance(a.co, b.co)
            for a, b in zip(vertices_a, aligned_b)
        ]
        mean_gap = sum(distances) / len(distances)
        max_gap = max(distances)
        seam_gap_report.append((f"{panel_a}.{edge_a} <-> {panel_b}.{edge_b}", mean_gap, max_gap))
        sewing_edge_count += connect_sewing_spring(bm, vertices_a, vertices_b)

    # The right sleeve is mirrored in pattern space, so recalculate
    # face winding after all panel transforms before cloth simulation.
    bmesh.ops.recalc_face_normals(
        bm,
        faces=list(bm.faces),
    )
    bm.normal_update()
    bm.verts.index_update()
    pin_indices = sorted({vertex.index for vertex in pinned_vertices})

    profile_slug = "".join(
        character if character.isalnum() else "_"
        for character in profile_name
    ).strip("_")
    garment_mesh = bpy.data.meshes.new(f"FITTED_{profile_slug}_Mesh")
    bm.to_mesh(garment_mesh)
    bm.free()
    garment_mesh.update()

    garment = bpy.data.objects.new(f"FITTED_{profile_slug}", garment_mesh)
    bpy.context.scene.collection.objects.link(garment)
    garment.data.materials.append(create_material())
    garment["pattern_profile"] = profile_name
    garment["measurement_shoulder_slope_mm"] = shoulder_slope_mm
    garment["measurement_sleeve_length_mm"] = sleeve_length_m * 1000.0
    garment["units"] = "metres"
    garment["sewing_spring_edges"] = sewing_edge_count
    garment["body_height_cm"] = height_cm
    garment["seam_allowances_included"] = False
    garment["physical_scale_status"] = pattern["physical_scale"]["status"]

    collision_modifier = mannequin.modifiers.new(
        name="FITTED_Body_Collision",
        type="COLLISION",
    )
    mannequin.collision.thickness_outer = args.collision_distance / 2.0
    mannequin.collision.thickness_inner = 0.02
    mannequin.collision.damping = 0.5
    mannequin.display_type = "WIRE"
    mannequin.hide_render = True

    simulation_mesh_topology = None
    simulation_pin_indices = set(pin_indices)
    if args.no_simulate:
        export_garment = garment
        cloth_modifier = add_cloth_modifier(
            export_garment,
            simulation_pin_indices,
            args,
            sewing_edge_count > 0,
        )
    else:
        export_garment, simulation_pin_indices, simulation_mesh_topology = (
            prepare_simulation_copy(garment, pin_indices)
        )
        garment.hide_render = True
        garment.hide_set(True)
        cloth_modifier = add_cloth_modifier(
            export_garment,
            simulation_pin_indices,
            args,
            use_sewing_springs=False,
        )

    scene = bpy.context.scene
    scene.gravity = (0.0, -9.81 * args.gravity_scale, 0.0)
    scene.frame_start = 1
    scene.frame_end = args.frames
    cloth_modifier.point_cache.frame_start = 1
    cloth_modifier.point_cache.frame_end = args.frames

    simulation_metrics = {}
    if not args.no_simulate:
        initial_positions = [
            vertex.co.copy()
            for vertex in export_garment.data.vertices
        ]
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
        bpy.ops.object.select_all(action="DESELECT")
        export_garment.select_set(True)
        bpy.context.view_layer.objects.active = export_garment
        bpy.ops.object.modifier_apply(modifier=cloth_modifier.name)

        displacements = [
            (vertex.co - initial_positions[index]).length
            for index, vertex in enumerate(export_garment.data.vertices)
            if index < len(initial_positions)
        ]
        pinned_displacements = [
            displacements[index]
            for index in simulation_pin_indices
            if index < len(displacements)
        ]
        simulation_metrics = {
            "max_displacement_mm": max(displacements, default=0.0) * 1000.0,
            "p95_displacement_mm": (
                sorted(displacements)[int(0.95 * (len(displacements) - 1))] * 1000.0
                if displacements else 0.0
            ),
            "pinned_max_displacement_mm": max(pinned_displacements, default=0.0) * 1000.0,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    blend_output.parent.mkdir(parents=True, exist_ok=True)
    if seam_gap_report and max(item[2] for item in seam_gap_report) > 0.002:
        raise RuntimeError(
            "Initial sewn assembly exceeds the 2 mm seam-gap tolerance: "
            + "; ".join(
                f"{name} max={max_gap * 1000.0:.2f} mm"
                for name, _mean_gap, max_gap in seam_gap_report
                if max_gap > 0.002
            )
        )

    render_proxy = None
    if args.render:
        render_proxy = configure_garment_render(
            bpy.context.scene,
            export_garment,
            mannequin,
            Path(args.render).expanduser().resolve(),
            show_mannequin=args.render_mannequin,
        )

    # In validation mode, export the initial sewn pattern surfaces without
    # evaluating the unbaked cloth modifier. The saved .blend retains the
    # modifier so the simulation can be started interactively.
    export_obj(
        export_garment,
        output_path,
        apply_modifiers=not args.no_simulate,
    )
    pattern_body_height_cm = pattern_measurement_mm(
        {
            **pattern,
            "measurements": {
                **pattern.get("measurements", {}),
                "unit": pattern.get("measurements", {}).get("unit", "cm"),
                "finished_garment": {
                    "body_height": (
                        pattern.get("measurements", {}).get("body", {}).get("height")
                        or height_cm
                    )
                },
            },
        },
        "body_height",
        default_mm=height_cm * 10.0,
    ) / 10.0
    body_height_difference_cm = pattern_body_height_cm - height_cm
    if abs(body_height_difference_cm) > 3.0:
        print(
            "WARNING: Pattern body height and HMR2 mannequin height differ by "
            f"{body_height_difference_cm:+.1f} cm; this is a prototype placement, "
            "not a validated size-specific fit."
        )

    if args.report:
        report_path = Path(args.report).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "schema_version": 1,
            "profile_name": profile_name,
            "measurement_basis": pattern.get("measurement_basis", "not_declared"),
            "mannequin_height_cm": height_cm,
            "source_mannequin_height_cm": source_mannequin_height_cm,
            "mannequin_height_scale_factor": mannequin_height_scale_factor,
            "mannequin_scaled_to_pattern_height": mannequin_scaled,
            "pattern_body_height_cm": pattern_body_height_cm,
            "body_height_difference_cm": body_height_difference_cm,
            "body_height_match_within_3cm": abs(body_height_difference_cm) <= 3.0,
            "fit_status": (
                "height_matched_prototype"
                if abs(body_height_difference_cm) <= 3.0
                else "height_mismatch_prototype_only"
            ),
            "pattern_units": pattern["units"],
            "physical_scale_status": pattern["physical_scale"]["status"],
            "shoulder_slope_mm": shoulder_slope_mm,
            "neck_surface_y_m": body_surface.neck_y,
            "shoulder_surface_y_m": body_surface.shoulder_y,
            "neck_surface_radii_m": {
                "x": body_surface.neck_radius_x,
                "z": body_surface.neck_radius_z,
            },
            "body_surface_profile": [
                {
                    "y_m": y,
                    "radius_x_m": radius_x,
                    "z_front_m": z_front,
                    "z_back_m": z_back,
                }
                for y, radius_x, z_front, z_back in body_surface.profile
            ],
            "bodice_surface_bvh_faces": body_surface.body_surface_face_count,
            "surface_nearest_queries": body_surface.surface_nearest_queries,
            "surface_nearest_misses": body_surface.surface_nearest_misses,
            "surface_ray_queries": body_surface.surface_ray_queries,
            "surface_ray_misses": body_surface.surface_ray_misses,
            "surface_profile_extrapolations": body_surface.surface_profile_extrapolations,
            "mapping_stage_edge_distortion": mapping_stage_diagnostics,
            "shoulder_seam_mapping_diagnostics": shoulder_seam_mapping_diagnostics,
            "sleeve_length_mm": sleeve_length_m * 1000.0,
            "sewing_spring_edges": sewing_edge_count,
            "sewing_springs_enabled": (
                sewing_edge_count > 0 if args.no_simulate else False
            ),
            "vertices": len(garment.data.vertices),
            "faces": len(garment.data.polygons),
            "export_vertices": len(export_garment.data.vertices),
            "export_faces": len(export_garment.data.polygons),
            "simulation_mesh_topology": simulation_mesh_topology,
            "simulation_metrics": simulation_metrics,
            "seam_gap_tolerance_mm": 2.0,
            "seams": [
                {
                    "name": name,
                    "mean_gap_mm": mean_gap * 1000.0,
                    "max_gap_mm": max_gap * 1000.0,
                }
                for name, mean_gap, max_gap in seam_gap_report
            ],
            "simulation_applied": not args.no_simulate,
            "outputs": {
                "obj": str(output_path),
                "blend": str(blend_output),
                "render": str(Path(args.render).expanduser().resolve()) if args.render else None,
            },
        }
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print("FITTED MEASUREMENT-DRIVEN GARMENT ASSEMBLY")
    print(f"Profile: {profile_name}")
    print(f"Mannequin height: {height_cm:.2f} cm")
    print(f"Garment vertices: {len(export_garment.data.vertices)}")
    print(f"Garment faces: {len(export_garment.data.polygons)}")
    print(f"Sewing spring edges: {sewing_edge_count}")
    print(f"OBJ: {output_path}")
    print(f"Blend: {blend_output}")
    print("Initial seam gaps:")
    for name, mean_gap, max_gap in seam_gap_report:
        print(f"  {name}: mean={mean_gap * 1000:.1f} mm, max={max_gap * 1000:.1f} mm")
    if args.no_simulate:
        print("Simulation skipped; the saved blend retains the cloth and sewing-spring setup.")
    if args.render:
        bpy.ops.render.render(write_still=True)
        print(f"Render: {Path(args.render).expanduser().resolve()}")
    if render_proxy is not None:
        proxy_mesh = render_proxy.data
        bpy.data.objects.remove(render_proxy, do_unlink=True)
        if proxy_mesh.users == 0:
            bpy.data.meshes.remove(proxy_mesh)
    export_garment.hide_render = False
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_output))
    if args.report:
        print(f"Report: {Path(args.report).expanduser().resolve()}")



if __name__ == "__main__":
    main()