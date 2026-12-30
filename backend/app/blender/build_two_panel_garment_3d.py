"""Build a standalone 3D T-shirt from the isolated two-panel pattern.

Panel boundary coordinates are now sourced from named GarmentIQ detections.

This stage deliberately has no mannequin, body collision, or fit claim. It maps
the front/back cut-on-sleeve panels to a continuous 3D garment shell, stitches
their corresponding boundaries, renders studio views, and exports OBJ/BLEND.
Run with Blender 4.0.2:
  blender --background --python app/blender/build_two_panel_garment_3d.py -- \
    --pattern image/test/garment_reconstruction/two-panel-3d/two-panel-pattern.json \
    --output-dir image/test/garment_reconstruction/two-panel-3d
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.geometry import tessellate_polygon


PERIMETER_EDGE_ORDER = {
    "front_panel": (
        "left_shoulder_neck",
        "neckline",
        "right_neck_shoulder",
        "right_shoulder_sleeve_top",
        "right_cuff_opening",
        "right_sleeve_underarm",
        "right_side_seam",
        "hem",
        "left_side_seam",
        "left_sleeve_underarm",
        "left_cuff_opening",
        "left_shoulder_sleeve_top",
    ),
    "back_panel": (
        "left_shoulder_neck",
        "left_shoulder_sleeve_top",
        "left_cuff_opening",
        "left_sleeve_underarm",
        "left_side_seam",
        "hem",
        "right_side_seam",
        "right_sleeve_underarm",
        "right_cuff_opening",
        "right_shoulder_sleeve_top",
        "right_neck_shoulder",
        "neckline",
    ),
}


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-spacing-cm", type=float, default=0.8)
    args = parser.parse_args(argv)
    if args.sample_spacing_cm <= 0:
        parser.error("--sample-spacing-cm must be positive")
    return args


def distance(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def edge_points(edge, count):
    start = tuple(map(float, edge["start"]))
    end = tuple(map(float, edge["end"]))
    controls = [tuple(map(float, p)) for p in edge.get("control_points", [])]
    kind = edge.get("curve_type", "line")
    raw = []
    steps = max(32, count * 3)
    for i in range(steps + 1):
        t = i / steps
        q = 1.0 - t
        if kind == "quadratic_bezier":
            c = controls[0]
            p = (q*q*start[0] + 2*q*t*c[0] + t*t*end[0],
                 q*q*start[1] + 2*q*t*c[1] + t*t*end[1])
        elif kind == "cubic_bezier":
            c1, c2 = controls
            p = (q**3*start[0] + 3*q*q*t*c1[0] + 3*q*t*t*c2[0] + t**3*end[0],
                 q**3*start[1] + 3*q*q*t*c1[1] + 3*q*t*t*c2[1] + t**3*end[1])
        elif kind == "polyline":
            chain = [start, *controls, end]
            lengths = [0.0]
            for a, b in zip(chain, chain[1:]):
                lengths.append(lengths[-1] + distance(a, b))
            target = lengths[-1] * t
            segment = next((j for j in range(len(lengths)-1) if lengths[j+1] >= target), len(lengths)-2)
            span = lengths[segment+1] - lengths[segment]
            f = 0.0 if span == 0 else (target - lengths[segment]) / span
            a, b = chain[segment], chain[segment+1]
            p = (a[0] + (b[0]-a[0])*f, a[1] + (b[1]-a[1])*f)
        else:
            p = (start[0] + (end[0]-start[0])*t, start[1] + (end[1]-start[1])*t)
        raw.append(p)
    cumulative = [0.0]
    for a, b in zip(raw, raw[1:]):
        cumulative.append(cumulative[-1] + distance(a, b))
    result = []
    segment = 0
    for i in range(count):
        target = cumulative[-1] * i / (count - 1)
        while segment < len(cumulative)-2 and cumulative[segment+1] < target:
            segment += 1
        span = cumulative[segment+1] - cumulative[segment]
        f = 0.0 if span < 1e-12 else (target-cumulative[segment])/span
        a, b = raw[segment], raw[segment+1]
        result.append((a[0]+(b[0]-a[0])*f, a[1]+(b[1]-a[1])*f))
    return result


def edge_length(edge):
    points = edge_points(edge, 80)
    return sum(distance(a, b) for a, b in zip(points, points[1:]))


def make_mapper(profile, pattern_document):
    """Map 2D panels to smooth torso and sleeve cross-sections.

    Region boundaries come from the GarmentIQ-derived sewing contours. The
    front/back surfaces meet at declared seams and curve away from one another
    through the interior; no height-band switching or landmark-IDW field is used.
    """
    finished = profile["finished_garment_measurements"]
    frame = pattern_document.get("mannequin_frame")
    contract = pattern_document.get("coordinate_contract", {})
    if not isinstance(frame, dict) or frame.get("coordinate_frame") != "mannequin_world":
        raise ValueError("Pattern is missing its authoritative mannequin_world frame.")
    world_units_per_mm = float(frame["units"]["world_units_per_mm"])
    if not math.isfinite(world_units_per_mm) or world_units_per_mm <= 0:
        raise ValueError("Pattern contains an invalid mannequin world scale.")
    scale = world_units_per_mm * 10.0
    declared_scale = float(contract.get("world_units_per_cm", -1.0))
    if abs(declared_scale - scale) > 1e-10:
        raise ValueError("Pattern coordinate contract disagrees with mannequin frame scale.")
    front_length = float(finished["front_body_length"])
    back_length = float(finished["back_body_length"])
    body_height = max(front_length, back_length) * scale
    body_depth = max(
        0.055,
        float(finished["chest_circumference"]) / (2 * math.pi) * scale * 0.72,
    )
    upper_radius = float(finished["upper_sleeve_circumference"]) / (2 * math.pi) * scale
    cuff_radius = float(finished["sleeve_opening_circumference"]) / (2 * math.pi) * scale

    def point_xy(point):
        if isinstance(point, dict):
            return (float(point["x"]), float(point["y"]))
        return (float(point[0]), float(point[1]))

    def path_from_edge(edge):
        return (
            [point_xy(edge["start"])]
            + [point_xy(point) for point in edge.get("control_points", [])]
            + [point_xy(edge["end"])]
        )

    def mean_x(path):
        return sum(point[0] for point in path) / max(1, len(path))

    def point_distance(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def orient_path(path, start_point):
        if point_distance(path[-1], start_point) < point_distance(path[0], start_point):
            return list(reversed(path))
        return list(path)

    def distance_to_polyline(point, path):
        best = float("inf")
        for a, b in zip(path, path[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length_sq = dx * dx + dy * dy
            if length_sq <= 1e-12:
                candidate = a
            else:
                t = max(
                    0.0,
                    min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length_sq),
                )
                candidate = (a[0] + t * dx, a[1] + t * dy)
            best = min(best, point_distance(point, candidate))
        return best

    def polyline_fraction(point, path):
        lengths = [
            point_distance(a, b) for a, b in zip(path, path[1:])
        ]
        total = sum(lengths)
        if total <= 1e-9:
            return 0.0
        best_distance = float("inf")
        best_along = 0.0
        along = 0.0
        for (a, b), segment_length in zip(zip(path, path[1:]), lengths):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length_sq = dx * dx + dy * dy
            if length_sq <= 1e-12:
                t = 0.0
                candidate = a
            else:
                t = max(
                    0.0,
                    min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length_sq),
                )
                candidate = (a[0] + t * dx, a[1] + t * dy)
            distance = point_distance(point, candidate)
            if distance < best_distance:
                best_distance = distance
                best_along = along + t * segment_length
            along += segment_length
        return max(0.0, min(1.0, best_along / total))

    def point_in_polygon(point, polygon):
        x, y = point
        inside = False
        j = len(polygon) - 1
        for i in range(len(polygon)):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            crosses = (yi > y) != (yj > y)
            if crosses:
                intersection_x = (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
                if x < intersection_x:
                    inside = not inside
            j = i
        return inside

    geometry_by_face = {}
    landmark_counts = {}
    for piece in pattern_document["pieces"]:
        face = "front" if piece["name"] == "front_panel" else "back"
        edge_paths = [(edge, path_from_edge(edge)) for edge in piece["edges"]]
        top_paths = {}
        cuff_paths = {}
        underarm_paths = {}
        side_seam_paths = {}

        for edge, path in edge_paths:
            name = edge["name"]
            if "shoulder_sleeve_top" in name:
                top_paths[-1 if mean_x(path) < 0 else 1] = path
            elif "cuff_opening" in name:
                cuff_paths[-1 if mean_x(path) < 0 else 1] = path
            elif "sleeve_underarm" in name:
                underarm_paths[-1 if mean_x(path) < 0 else 1] = path
            elif "side_seam" in name:
                side_seam_paths[-1 if mean_x(path) < 0 else 1] = path

        sleeve_regions = []
        for side in (-1, 1):
            top = top_paths.get(side)
            cuff = cuff_paths.get(side)
            underarm = underarm_paths.get(side)
            if not top or not cuff or not underarm:
                continue

            # The shoulder is the sleeve-top endpoint nearest the garment
            # centreline; the cuff is the outer endpoint.
            if abs(top[0][0]) > abs(top[-1][0]):
                top = list(reversed(top))
            else:
                top = list(top)

            cuff = orient_path(cuff, top[-1])
            underarm = orient_path(underarm, cuff[-1])
            polygon = top + cuff[1:] + underarm[1:] + [top[0]]
            if len(polygon) >= 4:
                sleeve_regions.append({
                    "side": side,
                    "polygon": polygon,
                    "upper": top,
                    "underarm": underarm,
                })

        left_side = side_seam_paths.get(-1)
        right_side = side_seam_paths.get(1)
        if not left_side or not right_side:
            raise ValueError(f"{face} panel is missing landmark-derived side seam contours.")
        geometry_by_face[face] = {
            "sleeves": sleeve_regions,
            "left_side": left_side,
            "right_side": right_side,
        }
        landmark_counts[face] = len(piece.get("detected_landmarks", {}))

    def map_point(point, face, on_seam=False):
        x, y = float(point[0]), float(point[1])
        if on_seam:
            depth = 0.0
        else:
            geometry = geometry_by_face[face]
            sleeve = next(
                (region for region in geometry["sleeves"] if point_in_polygon((x, y), region["polygon"])),
                None,
            )
            if sleeve is not None:
                d_upper = distance_to_polyline((x, y), sleeve["upper"])
                d_under = distance_to_polyline((x, y), sleeve["underarm"])
                across = d_upper / max(d_upper + d_under, 1e-9)
                along = polyline_fraction((x, y), sleeve["upper"])
                radius = upper_radius + (cuff_radius - upper_radius) * along
                depth = radius * math.sin(math.pi * max(0.0, min(1.0, across)))
            else:
                d_left = distance_to_polyline((x, y), geometry["left_side"])
                d_right = distance_to_polyline((x, y), geometry["right_side"])
                across_torso = d_left / max(d_left + d_right, 1e-9)
                depth = body_depth * math.sin(
                    math.pi * max(0.0, min(1.0, across_torso))
                )

        sign = -1.0 if face == "front" else 1.0
        return (x * scale, sign * depth, body_height - y * scale)

    def inverse_map_point(world_point, face):
        """Invert the exact physical transform used by map_point."""
        world_x, world_depth, world_z = (float(value) for value in world_point)
        sign = -1.0 if face == "front" else 1.0
        return (
            world_x / scale,
            (body_height - world_z) / scale,
            sign * world_depth,
        )

    return map_point, inverse_map_point, {
        "body_height_world": body_height,
        "world_units_per_mm": world_units_per_mm,
        "world_units_per_cm": scale,
        "coordinate_frame": "mannequin_world",
        "physical_scale_source": "finished_garment_measurements_and_mannequin_height",
        "bidirectional_transform": {
            "forward": "pattern_centimetres_to_mannequin_world",
            "inverse": "mannequin_world_to_pattern_centimetres",
            "world_units_per_cm": scale,
            "cm_per_world_unit": 1.0 / scale,
            "world_origin": [0.0, 0.0, body_height],
            "pattern_x_axis": "world_positive_x",
            "pattern_y_axis": "world_negative_z",
        },
        "body_depth_world": body_depth,
        "physical_part_constraints": frame.get("parts", []),
        "upper_sleeve_radius_world": upper_radius,
        "cuff_radius_m": cuff_radius,
        "mapping": "landmark-bounded torso and sleeve cross-section depth fields",
        "landmark_anchor_counts": landmark_counts,
        "sleeve_region_counts": {
            face: len(geometry["sleeves"]) for face, geometry in geometry_by_face.items()
        },
        "height_based_region_switching": False,
    }


def force_render_visibility(obj):
    obj.hide_render = False
    obj.hide_viewport = False
    try:
        obj.hide_set(False)
    except Exception:
        pass
    if hasattr(obj, "display_type"):
        obj.display_type = "SOLID"
    for attribute in (
        "visible_camera",
        "visible_diffuse",
        "visible_glossy",
        "visible_transmission",
        "visible_volume_scatter",
        "visible_shadow",
    ):
        if hasattr(obj, attribute):
            setattr(obj, attribute, True)


def split_internal_edges(xy, xyz, faces, map_point, face, boundary_count=None):
    """Refine internal diagonals with panel-local midpoints, preserving boundary edges."""
    if boundary_count is None:
        boundary_count = len(xy)
    perimeter_edges = {
        tuple(sorted((index, (index + 1) % boundary_count)))
        for index in range(boundary_count)
    }
    internal_edges = set()
    for tri in faces:
        for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge = tuple(sorted((u, v)))
            if edge not in perimeter_edges:
                internal_edges.add(edge)

    midpoint_by_edge = {}
    for a, b in sorted(internal_edges):
        midpoint = (
            (float(xy[a][0]) + float(xy[b][0])) * 0.5,
            (float(xy[a][1]) + float(xy[b][1])) * 0.5,
        )
        midpoint_index = len(xy)
        xy.append(midpoint)
        xyz.append(map_point(midpoint, face, on_seam=False))
        midpoint_by_edge[(a, b)] = midpoint_index

    refined_faces = []
    for a, b, c in faces:
        mab = midpoint_by_edge.get(tuple(sorted((a, b))))
        mbc = midpoint_by_edge.get(tuple(sorted((b, c))))
        mca = midpoint_by_edge.get(tuple(sorted((c, a))))
        present = sum(value is not None for value in (mab, mbc, mca))

        if present == 0:
            refined_faces.append((a, b, c))
        elif present == 1:
            if mab is not None:
                refined_faces.extend(((a, mab, c), (mab, b, c)))
            elif mbc is not None:
                refined_faces.extend(((b, mbc, a), (mbc, c, a)))
            else:
                refined_faces.extend(((c, mca, b), (mca, a, b)))
        elif present == 2:
            if mab is not None and mbc is not None:
                refined_faces.extend(((a, mab, c), (mab, b, mbc), (mab, mbc, c)))
            elif mbc is not None and mca is not None:
                refined_faces.extend(((b, mbc, a), (mbc, c, mca), (mbc, mca, a)))
            else:
                refined_faces.extend(((c, mca, b), (mca, a, mab), (mca, mab, b)))
        else:
            refined_faces.extend((
                (a, mab, mca),
                (mab, b, mbc),
                (mca, mbc, c),
                (mab, mbc, mca),
            ))

    return refined_faces, len(internal_edges)


def main():
    args = arguments()
    pattern_path = Path(args.pattern).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    for existing_object in list(scene.objects):
        bpy.data.objects.remove(existing_object, do_unlink=True)
    render_collection = bpy.data.collections.new("FITTED_Render_Collection")
    scene.collection.children.link(render_collection)
    render_collection.hide_render = False
    render_collection.hide_viewport = False
    bpy.context.view_layer.update()

    document = json.loads(pattern_path.read_text(encoding="utf-8"))
    if document.get("piece_count") != 2 or len(document.get("pieces", [])) != 2:
        raise ValueError("Expected exactly two pattern panels.")
    profile = document.get("measurement_profile")
    if isinstance(profile, dict):
        profile_source = "embedded_normalized_pattern_measurements"
    else:
        profile_path = Path(__file__).resolve().parents[1] / "garment/garment_config/measurement_profiles/mens_xl_regular_fit_tshirt.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        profile_source = str(profile_path)
    map_point, inverse_map_point, mapping_info = make_mapper(profile, document)
    reverse_projection_errors = []
    reverse_projection_samples = 0
    for piece in document["pieces"]:
        face = "front" if piece["name"] == "front_panel" else "back"
        for edge in piece["edges"]:
            for point in edge_points(edge, 13):
                world_point = map_point(point, face, on_seam=False)
                restored = inverse_map_point(world_point, face)
                error_cm = math.hypot(
                    float(point[0]) - restored[0],
                    float(point[1]) - restored[1],
                )
                reverse_projection_errors.append(error_cm)
                reverse_projection_samples += 1
    maximum_round_trip_error_cm = max(reverse_projection_errors, default=0.0)
    if maximum_round_trip_error_cm > 1e-6:
        raise ValueError(
            "Forward/reverse physical coordinate transform failed: "
            f"maximum round-trip error {maximum_round_trip_error_cm:.9g} cm."
        )
    seam_validation = document.get("landmark_sewing_edge_validation", {})
    if seam_validation.get("status") != "pass":
        failed = [
            item for item in seam_validation.get("checks", [])
            if item.get("status") != "pass"
        ]
        raise ValueError(
            "GarmentIQ landmark-derived sewing edges are not compatible within 2%: "
            + json.dumps(failed, sort_keys=True)
        )

    # Determine common sampling counts for every sewn pair before meshing.
    piece_by_name = {p["name"]: p for p in document["pieces"]}
    edge_by_key = {(p["name"], e["name"]): e for p in document["pieces"] for e in p["edges"]}
    sample_counts = {}
    seam_edge_keys = set()
    for seam in document["seams"]:
        seam_edge_keys.add((seam["edge_a"]["piece"], seam["edge_a"]["name"]))
        seam_edge_keys.add((seam["edge_b"]["piece"], seam["edge_b"]["name"]))
        ka = (seam["edge_a"]["piece"], seam["edge_a"]["name"])
        kb = (seam["edge_b"]["piece"], seam["edge_b"]["name"])
        count = max(3, int(math.ceil(max(edge_length(edge_by_key[ka]), edge_length(edge_by_key[kb])) / args.sample_spacing_cm))+1)
        sample_counts[ka] = sample_counts[kb] = count

    panel_data = {}
    for piece in document["pieces"]:
        name = piece["name"]
        face = "front" if name == "front_panel" else "back"
        expected_order = PERIMETER_EDGE_ORDER.get(name)
        edge_map = {edge["name"]: edge for edge in piece["edges"]}
        if expected_order is None or set(edge_map) != set(expected_order):
            raise ValueError(
                f"Panel {name} does not match the declared perimeter edge schema: "
                f"expected={expected_order}, found={sorted(edge_map)}"
            )
        ordered_edges = [edge_map[edge_name] for edge_name in expected_order]
        boundary_xy = []
        edge_indices = {}
        for edge in ordered_edges:
            key = (name, edge["name"])
            count = sample_counts.get(key, max(3, int(math.ceil(edge_length(edge)/args.sample_spacing_cm))+1))
            samples = edge_points(edge, count)
            indices = []
            for p in samples[:-1]:
                indices.append(len(boundary_xy))
                boundary_xy.append(p)
            edge_indices[edge["name"]] = indices + [len(boundary_xy)]
        # Rebuild edge index chains against the perimeter coordinate lookup.
        lookup = {(round(p[0], 7), round(p[1], 7)): i for i, p in enumerate(boundary_xy)}
        edge_indices = {}
        for edge in ordered_edges:
            key = (name, edge["name"])
            count = sample_counts.get(key, max(3, int(math.ceil(edge_length(edge)/args.sample_spacing_cm))+1))
            samples = edge_points(edge, count)
            # Include both seam endpoints. The final endpoint is already
            # present as the next perimeter edge's first vertex.
            edge_indices[edge["name"]] = [
                lookup[(round(p[0], 7), round(p[1], 7))]
                for p in samples
            ]
        polygon = [Vector((p[0], p[1], 0.0)) for p in boundary_xy]
        triangles = tessellate_polygon([polygon])
        if not triangles:
            raise ValueError(f"Could not triangulate {name}.")
        # Blender 4.0.2 tessellate_polygon returns tuples of integer
        # indices into the supplied polygon, not Vector coordinates.
        faces = []
        for tri in triangles:
            ids = tuple(int(index) for index in tri)
            if len(ids) != 3 or any(index < 0 or index >= len(boundary_xy) for index in ids):
                raise ValueError(f"Invalid triangulation indices for {name}: {ids}")
            if len(set(ids)) == 3:
                faces.append(ids)
        if not faces:
            raise ValueError(f"Triangulation produced no valid faces for {name}.")
        panel_xyz = [
            map_point(
                p,
                face,
                on_seam=any(
                    (name, edge_name) in seam_edge_keys and idx in edge_indices[edge_name]
                    for edge_name in edge_indices
                ),
            )
            for idx, p in enumerate(boundary_xy)
        ]
        original_boundary_count = len(boundary_xy)
        faces, first_refinement_splits = split_internal_edges(
            boundary_xy, panel_xyz, faces, map_point, face,
            boundary_count=original_boundary_count,
        )
        faces, second_refinement_splits = split_internal_edges(
            boundary_xy, panel_xyz, faces, map_point, face,
            boundary_count=original_boundary_count,
        )
        interior_edge_splits = first_refinement_splits + second_refinement_splits
        panel_data[name] = {
            "name": name,
            "xy": boundary_xy, "xyz": panel_xyz,
            "faces": faces, "edge_indices": edge_indices, "face": face,
            "interior_edge_splits": interior_edge_splits,
        }

    # First measure every independently reconstructed seam. Never average or
    # weld a materially incompatible pair: that would conceal a bad mapping.
    seam_pairs = []
    seam_reports = []
    seam_tolerance_mm = 25.0
    for seam in document["seams"]:
        a_ref, b_ref = seam["edge_a"], seam["edge_b"]
        a = panel_data[a_ref["piece"]]
        b = panel_data[b_ref["piece"]]
        ia = a["edge_indices"][a_ref["name"]]
        ib = b["edge_indices"][b_ref["name"]]
        if seam.get("reverse_b", False):
            ib = list(reversed(ib))
        if len(ia) != len(ib):
            raise ValueError(f"Unequal sampled seam chains for {seam['name']}: {len(ia)} vs {len(ib)}")
        gaps = [
            (Vector(a["xyz"][va]) - Vector(b["xyz"][vb])).length
            for va, vb in zip(ia, ib)
        ]
        max_gap = max(gaps, default=0.0)
        seam_pairs.append((seam["name"], a, b, ia, ib))
        seam_reports.append({
            "name": seam["name"],
            "sample_count": len(ia),
            "max_original_mapping_gap_mm": max_gap * 1000.0,
            "max_post_weld_gap_mm": None,
            "status": "pass" if max_gap * 1000.0 <= seam_tolerance_mm else "fail",
        })
    failed_seams = [item for item in seam_reports if item["status"] != "pass"]
    if failed_seams:
        failure_report = {
            "status": "seam_mapping_failed",
            "seam_mapping_tolerance_mm": seam_tolerance_mm,
            "seam_checks": seam_reports,
            "landmark_sewing_edge_validation": seam_validation,
            "mapping": mapping_info,
            "vertices_welded": False,
        }
        (out / "landmark-seam-validation-failure.json").write_text(
            json.dumps(failure_report, indent=2), encoding="utf-8"
        )
        raise ValueError(
            f"Landmark-mapped 3D seam gap exceeds {seam_tolerance_mm:.1f} mm; "
            "no vertices were welded. Diagnostics: " + json.dumps(failed_seams, sort_keys=True)
        )
    for _name, a, b, ia, ib in seam_pairs:
        for va, vb in zip(ia, ib):
            shared = (Vector(a["xyz"][va]) + Vector(b["xyz"][vb])) * 0.5
            a["xyz"][va] = tuple(shared)
            b["xyz"][vb] = tuple(shared)
    for item in seam_reports:
        item["max_post_weld_gap_mm"] = 0.0

    # Keep panel vertices distinct except where the sewing schema explicitly
    # pairs them. Coordinate-based global deduplication would also merge open
    # neckline/cuff vertices and unrelated interior points.
    vertices, faces = [], []
    panel_offsets = {}
    panel_vertex_counts = {}
    for name, panel in panel_data.items():
        panel_offsets[name] = len(vertices)
        panel_vertex_counts[name] = len(panel["xyz"])
        vertices.extend(tuple(float(value) for value in xyz) for xyz in panel["xyz"])
        offset = panel_offsets[name]
        faces.extend(tuple(offset + index for index in tri) for tri in panel["faces"])

    parent = list(range(len(vertices)))

    def find_root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union_vertices(left, right):
        left_root = find_root(left)
        right_root = find_root(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for _seam_name, panel_a, panel_b, indices_a, indices_b in seam_pairs:
        offset_a = panel_offsets[panel_a["name"]]
        offset_b = panel_offsets[panel_b["name"]]
        for index_a, index_b in zip(indices_a, indices_b):
            union_vertices(offset_a + index_a, offset_b + index_b)

    compact_indices = {}
    compact_vertices = []
    for index, xyz in enumerate(vertices):
        root_index = find_root(index)
        if root_index not in compact_indices:
            compact_indices[root_index] = len(compact_vertices)
            compact_vertices.append(vertices[root_index])

    welded_faces = []
    seen_faces = set()
    for tri in faces:
        mapped = tuple(compact_indices[find_root(index)] for index in tri)
        if len(set(mapped)) != 3:
            raise ValueError(f"Explicit seam welding collapsed a face: {tri} -> {mapped}")
        face_key = tuple(sorted(mapped))
        if face_key in seen_faces:
            raise ValueError(f"Explicit seam welding created a duplicate face: {mapped}")
        seen_faces.add(face_key)
        welded_faces.append(mapped)

    vertices, faces = compact_vertices, welded_faces
    if not vertices or not faces:
        raise ValueError("Generated garment mesh is empty.")
    mesh = bpy.data.meshes.new("FITTED_TwoPanel_Garment_Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.validate(verbose=True)
    mesh.update()
    # Recalculate a consistent outward orientation across the stitched shell.
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    garment = bpy.data.objects.new("FITTED_TwoPanel_Garment", mesh)
    render_collection.objects.link(garment)
    force_render_visibility(garment)
    bpy.context.view_layer.update()

    material = bpy.data.materials.new("FITTED_Matte_Cotton")
    material.diffuse_color = (0.12, 0.32, 0.52, 1.0)
    material.use_backface_culling = False
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.12, 0.32, 0.52, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.82
    garment.data.materials.append(material)
    for polygon in garment.data.polygons:
        polygon.use_smooth = True
    # The analytic surface is explicitly refined above. Avoid a second
    # subdivision pass that distorts the sewing boundaries.
    solidify = garment.modifiers.new("Fabric_Thickness", "SOLIDIFY")
    solidify.thickness = 0.0012
    solidify.offset = 0.0
    solidify.use_rim = True

    # Standalone studio: no mannequin or body proxy is created or imported.
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if bpy.app.version >= (4, 2, 0) else "BLENDER_EEVEE"
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.world.color = (0.055, 0.055, 0.055)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = -0.5
    scene.camera = bpy.data.objects.new("FITTED_Studio_Camera", bpy.data.cameras.new("FITTED_Studio_Camera"))
    render_collection.objects.link(scene.camera)
    bpy.context.view_layer.update()
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 1.35
    target = Vector((0.0, 0.0, mapping_info["body_height_world"] * 0.52))

    def aim_object(obj, location, look_at):
        obj.location = location
        direction = (look_at - obj.location).normalized()
        world_up = Vector((0.0, 0.0, 1.0))
        if abs(direction.dot(world_up)) > 0.999:
            world_up = Vector((0.0, 1.0, 0.0))
        right = direction.cross(world_up).normalized()
        up = right.cross(direction).normalized()
        rotation = Matrix((right, up, -direction)).transposed()
        obj.rotation_euler = rotation.to_euler()

    aim_object(scene.camera, (1.55, -2.5, 1.25), target)

    def area_light(name, location, energy, size):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.shape, data.size = energy, "DISK", size
        obj = bpy.data.objects.new(name, data)
        render_collection.objects.link(obj)
        aim_object(obj, location, target)
        bpy.context.view_layer.update()
    area_light("Key_Light", (1.5, -2.0, 2.2), 160, 1.8)
    area_light("Fill_Light", (-1.8, -1.0, 1.2), 80, 1.5)
    area_light("Rim_Light", (0.0, 1.8, 1.8), 160, 1.4)

    # Ground plane is only a studio shadow catcher, not a body/mannequin.
    ground_vertices = (
        (-100.0, -100.0, -0.015),
        (100.0, -100.0, -0.015),
        (100.0, 100.0, -0.015),
        (-100.0, 100.0, -0.015),
    )
    ground_mesh = bpy.data.meshes.new("FITTED_Studio_Ground_Mesh")
    ground_mesh.from_pydata(ground_vertices, [], [(0, 1, 2, 3)])
    ground_mesh.update()
    ground = bpy.data.objects.new("FITTED_Studio_Ground", ground_mesh)
    render_collection.objects.link(ground)
    force_render_visibility(ground)
    ground_mat = bpy.data.materials.new("Studio_Ground_Material")
    ground_mat.diffuse_color = (0.035,0.04,0.05,1)
    ground.data.materials.append(ground_mat)
    ground.hide_select = True

    # Diagnostic marker verifies the camera frustum independently of garment topology.
    debug_mat = bpy.data.materials.new("FITTED_Debug_Camera_Marker")
    debug_mat.diffuse_color = (1.0, 0.02, 0.02, 1.0)
    debug_mat.use_nodes = True
    debug_bsdf = debug_mat.node_tree.nodes.get("Principled BSDF")
    if debug_bsdf:
        debug_bsdf.inputs["Base Color"].default_value = (1.0, 0.02, 0.02, 1.0)
        debug_bsdf.inputs["Roughness"].default_value = 0.6
    marker_center = (0.42, -0.35, mapping_info["body_height_world"] * 0.52)
    marker_size = 0.12
    marker_vertices = [
        (marker_center[0] + dx * marker_size * 0.5,
         marker_center[1] + dy * marker_size * 0.5,
         marker_center[2] + dz * marker_size * 0.5)
        for dx, dy, dz in (
            (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
            (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
        )
    ]
    marker_faces = (
        (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    )
    marker_mesh = bpy.data.meshes.new("FITTED_Debug_Camera_Marker_Mesh")
    marker_mesh.from_pydata(marker_vertices, [], marker_faces)
    marker_mesh.update()
    debug_cube = bpy.data.objects.new("FITTED_Debug_Camera_Marker", marker_mesh)
    render_collection.objects.link(debug_cube)
    force_render_visibility(debug_cube)
    bpy.context.view_layer.update()
    debug_cube.data.materials.append(debug_mat)
    debug_cube.hide_render = False
    debug_cube.hide_viewport = False
    aim_object(scene.camera, (0.0, -3.2, 1.15), target)
    scene.camera.data.ortho_scale = 1.35
    scene.render.filepath = str(out / "camera-debug.png")
    from bpy_extras.object_utils import world_to_camera_view
    debug_projection = world_to_camera_view(
        scene, scene.camera, debug_cube.matrix_world.translation
    )
    print(
        "FITTED_CAMERA_DEBUG",
        {
            "projection": [float(debug_projection.x), float(debug_projection.y), float(debug_projection.z)],
            "camera_location": [float(value) for value in scene.camera.location],
            "camera_rotation": [float(value) for value in scene.camera.rotation_euler],
            "cube_hide_render": bool(debug_cube.hide_render),
        },
    )
    print(
        "FITTED_CAMERA_OBJECT_DEBUG",
        {
            "cube_name": debug_cube.name,
            "cube_vertices": len(debug_cube.data.vertices),
            "cube_polygons": len(debug_cube.data.polygons),
            "cube_collections": [collection.name for collection in debug_cube.users_collection],
            "cube_hide_render": bool(debug_cube.hide_render),
            "cube_hide_get": bool(debug_cube.hide_get()),
            "cube_visible_camera": bool(getattr(debug_cube, "visible_camera", True)),
            "garment_hide_render": bool(garment.hide_render),
            "garment_hide_get": bool(garment.hide_get()),
            "garment_visible_camera": bool(getattr(garment, "visible_camera", True)),
            "camera_in_view_layer": scene.camera.name in bpy.context.view_layer.objects,
            "garment_in_view_layer": garment.name in bpy.context.view_layer.objects,
            "cube_in_view_layer": debug_cube.name in bpy.context.view_layer.objects,
        },
    )
    bpy.ops.render.render(write_still=True)
    eevee_engine = scene.render.engine
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.render.filepath = str(out / "camera-debug-workbench.png")
    bpy.ops.render.render(write_still=True)
    scene.render.engine = eevee_engine
    bpy.data.objects.remove(debug_cube, do_unlink=True)
    bpy.data.meshes.remove(marker_mesh, do_unlink=True)
    bpy.data.materials.remove(debug_mat, do_unlink=True)

    render_paths = {}
    for view, location in {
        "three_quarter": (1.55,-2.5,1.25),
        "front": (0.0,-3.2,1.15),
        "back": (0.0,3.2,1.15),
    }.items():
        aim_object(scene.camera, location, target)
        scene.camera.data.ortho_scale = 1.35
        path = out / f"two-panel-garment-{view}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        render_paths[view] = str(path)

    obj_path = out / "two-panel-garment.obj"
    blend_path = out / "two-panel-garment.blend"
    bpy.ops.object.select_all(action="DESELECT")
    garment.select_set(True)
    bpy.context.view_layer.objects.active = garment
    bpy.ops.wm.obj_export(filepath=str(obj_path), export_selected_objects=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Topology counts distinguish expected open garment boundaries from defects.
    edge_use = {}
    for poly in mesh.polygons:
        for key in poly.edge_keys:
            k = tuple(sorted(key))
            edge_use[k] = edge_use.get(k, 0)+1
    boundary_edges = sum(1 for count in edge_use.values() if count == 1)
    overused_edges = sum(1 for count in edge_use.values() if count > 2)
    overused_edge_details = [
        {
            "vertex_indices": list(edge),
            "face_count": count,
            "vertex_positions_m": [
                [float(value) for value in mesh.vertices[index].co]
                for index in edge
            ],
        }
        for edge, count in edge_use.items() if count > 2
    ]
    edge_faces = {}
    for face_index, poly in enumerate(mesh.polygons):
        for key in poly.edge_keys:
            edge_faces.setdefault(tuple(sorted(key)), []).append(face_index)
    face_adjacency = [set() for _ in mesh.polygons]
    for linked_faces in edge_faces.values():
        for face_index in linked_faces:
            face_adjacency[face_index].update(
                other for other in linked_faces if other != face_index
            )
    unseen = set(range(len(mesh.polygons)))
    component_count = 0
    while unseen:
        component_count += 1
        stack = [unseen.pop()]
        while stack:
            current = stack.pop()
            neighbours = face_adjacency[current] & unseen
            unseen.difference_update(neighbours)
            stack.extend(neighbours)
    frame_parts = {item["part"]: item for item in document["mannequin_frame"]["parts"]}
    target_chest_m = frame_parts["front_bodice"]["dimensions_mannequin"]["chest_width"]
    target_body_front_m = frame_parts["front_bodice"]["dimensions_mannequin"]["body_length"]
    target_body_back_m = frame_parts["back_bodice"]["dimensions_mannequin"]["body_length"]
    target_shoulder_m = 2.0 * frame_parts["front_bodice"]["dimensions_mannequin"]["shoulder_half_width"]
    target_sleeve_m = frame_parts["left_sleeve"]["dimensions_mannequin"]["shoulder_to_cuff_chord"]

    def measured_world_point(piece, face, landmark_name):
        record = piece["detected_landmarks"][landmark_name]
        return map_point(record["pattern_point_cm"], face, on_seam=True)

    def planar_distance(a, b):
        return math.hypot(a[0] - b[0], a[2] - b[2])

    physical_geometry_validation = {"status": "pass", "panels": {}}
    for piece in document["pieces"]:
        face = "front" if piece["name"] == "front_panel" else "back"
        hps_left = piece["detected_landmarks"]["collar_l"]["pattern_point_cm"]
        hps_right = piece["detected_landmarks"]["collar_r"]["pattern_point_cm"]
        hps_cm = (
            (hps_left[0] + hps_right[0]) / 2.0,
            (hps_left[1] + hps_right[1]) / 2.0,
        )
        hps_world = map_point(hps_cm, face, on_seam=True)
        hem_world = measured_world_point(piece, face, "hem_center")
        chest_left_world = measured_world_point(piece, face, "armpit_l")
        chest_right_world = measured_world_point(piece, face, "armpit_r")
        shoulder_left_world = measured_world_point(piece, face, "shoulder_l")
        shoulder_right_world = measured_world_point(piece, face, "shoulder_r")

        def cuff_center_world(side):
            cuff_a = measured_world_point(piece, face, f"cuff_{side}")
            cuff_b = measured_world_point(piece, face, f"cuff_{side}_inner")
            return (
                (cuff_a[0] + cuff_b[0]) / 2.0,
                (cuff_a[1] + cuff_b[1]) / 2.0,
                (cuff_a[2] + cuff_b[2]) / 2.0,
            )

        actual = {
            "chest_width_m": planar_distance(chest_left_world, chest_right_world),
            "body_length_m": planar_distance(hps_world, hem_world),
            "shoulder_width_m": planar_distance(shoulder_left_world, shoulder_right_world),
            "left_sleeve_chord_m": planar_distance(shoulder_left_world, cuff_center_world("l")),
            "right_sleeve_chord_m": planar_distance(shoulder_right_world, cuff_center_world("r")),
        }
        targets = {
            "chest_width_m": target_chest_m,
            "body_length_m": target_body_front_m if face == "front" else target_body_back_m,
            "shoulder_width_m": target_shoulder_m,
            "left_sleeve_chord_m": target_sleeve_m,
            "right_sleeve_chord_m": target_sleeve_m,
        }
        residuals = {
            name: (actual[name] - targets[name]) / targets[name]
            for name in actual
        }
        core_pass = (
            abs(residuals["chest_width_m"]) <= 0.01
            and abs(residuals["body_length_m"]) <= 0.01
        )
        local_pass = all(
            abs(residuals[name]) <= 0.01
            for name in (
                "shoulder_width_m",
                "left_sleeve_chord_m",
                "right_sleeve_chord_m",
            )
        )
        if not core_pass or not local_pass:
            physical_geometry_validation["status"] = "fail"
        physical_geometry_validation["panels"][piece["name"]] = {
            "actual_world_dimensions": actual,
            "target_world_dimensions": targets,
            "relative_residuals": residuals,
            "core_normalization_status": "pass" if core_pass else "fail",
            "local_constraints_status": "pass" if local_pass else "fail",
        }

    report = {
        "status": "generated",
        "physical_geometry_validation": physical_geometry_validation,
        "construction": document["construction"],
        "panel_count": 2,
        "joined_seam_count": len(seam_reports),
        "seam_checks": seam_reports,
        "mesh": {
            "vertex_count": len(mesh.vertices), "face_count": len(mesh.polygons),
            "boundary_edge_count": boundary_edges, "overused_edge_count": overused_edges,
            "overused_edge_details": overused_edge_details,
            "connected_face_components": component_count,
            "interior_edge_splits": sum(item["interior_edge_splits"] for item in panel_data.values()),
        },
        "mapping": mapping_info,
        "perimeter_edge_order": {name: list(order) for name, order in PERIMETER_EDGE_ORDER.items()},
        "measurement_profile_source": profile_source,
        "seam_mapping_tolerance_mm": seam_tolerance_mm,
        "landmark_sewing_edge_validation": seam_validation,
        "landmark_mapping": document.get("landmark_mapping"),
        "landmark_sewing_edge_validation": document.get("landmark_sewing_edge_validation"),
        "mannequin_used": False,
        "cloth_simulation": "not_run",
        "physical_drape_validated": False,
        "limitations": [
            "Standalone parametric 3D shell generated from the two-panel measurement pattern.",
            "No mannequin, body collision, or cloth simulation is used in this stage.",
            "This is a geometric reconstruction preview, not a validated physical drape or manufacturing pattern.",
        ],
        "outputs": {"obj": str(obj_path), "blend": str(blend_path), "renders": render_paths, "camera_debug": str(out / "camera-debug.png"), "camera_debug_workbench": str(out / "camera-debug-workbench.png")},
        "reverse_projection": {
            "status": "rendered_and_coordinate_round_trip_verified",
            "coordinate_frame": "mannequin_world",
            "views": render_paths,
            "coordinate_round_trip": {
                "status": "pass",
                "sample_count": reverse_projection_samples,
                "maximum_error_cm": maximum_round_trip_error_cm,
                "forward_transform": "pattern_centimetres_to_mannequin_world",
                "inverse_transform": "mannequin_world_to_pattern_centimetres",
            },
            "comparison_to_input_silhouettes": "not_yet_quantified",
        },
    }
    report_path = out / "two-panel-garment-3d-report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if overused_edges:
        raise RuntimeError(f"Mesh has {overused_edges} edges shared by more than two faces.")
    if component_count != 1:
        raise RuntimeError(f"Expected one connected garment shell, found {component_count} face components.")
    if boundary_edges < 20:
        raise RuntimeError(f"Expected open garment boundaries, found only {boundary_edges} boundary edges.")


if __name__ == "__main__":
    main()
