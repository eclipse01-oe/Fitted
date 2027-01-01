"""Build and drape a measurement-driven four-panel T-shirt in Blender.

The four cloth pieces are front body, back body, left sleeve and right sleeve.
All pattern dimensions are authored in millimetres; Blender scene coordinates are metres.
Sewing springs are represented by loose mesh edges connecting ordered seam vertices.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

BACKEND = Path(__file__).resolve().parents[1]


def args_after_dash():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--mannequin", type=Path, required=True)
    p.add_argument("--mannequin-metadata", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--frames", type=int, default=70)
    return p.parse_args(argv)


def value_cm(items, name, fallback=None):
    item = next((x for x in items if x.get("name") == name), None)
    if item is None:
        if fallback is None:
            raise ValueError(f"Missing measurement {name!r}")
        return float(fallback)
    unit = str(item.get("unit", "cm")).lower()
    factor = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54}.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported unit {unit!r} for {name}")
    return float(item["value"]) * factor


def cubic(p0, p1, p2, p3, count=24):
    out = []
    for i in range(count + 1):
        t = i / count
        u = 1.0 - t
        q = (u**3) * Vector(p0) + (3*u*u*t) * Vector(p1) + (3*u*t*t) * Vector(p2) + (t**3) * Vector(p3)
        out.append((float(q.x), float(q.y)))
    return out


def polyline_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def resample(points, count):
    if count < 2:
        raise ValueError("A seam needs at least two samples")
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 1e-8:
        raise ValueError("Degenerate seam path")
    cumulative = [0.0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    result = []
    for i in range(count):
        d = total * i / (count - 1)
        j = min(len(lengths) - 1, max(0, next((k for k in range(len(lengths)) if cumulative[k+1] >= d), len(lengths)-1)))
        span = lengths[j]
        t = 0.0 if span <= 1e-12 else (d - cumulative[j]) / span
        result.append(tuple((1-t)*points[j][axis] + t*points[j+1][axis] for axis in range(2)))
    return result


def make_body_pattern(chest_flat_mm, shoulder_mm, body_length_mm, armhole_depth_mm, waist_flat_mm, hem_flat_mm, neck_width_mm, neck_depth_mm, side_samples=24):
    shoulder = shoulder_mm / 2.0
    chest = chest_flat_mm / 2.0
    waist = waist_flat_mm / 2.0
    hem = hem_flat_mm / 2.0
    neck = neck_width_mm / 2.0
    underarm_y = -armhole_depth_mm
    hem_y = -body_length_mm
    shoulder_y = -20.0
    # The front/back armhole paths are generated once and reused, so their
    # seam discretisation and rest lengths are identical.
    right_arm = cubic((shoulder, shoulder_y), (shoulder+18, shoulder_y-55),
                      (chest+12, underarm_y+65), (chest, underarm_y), side_samples)
    left_arm = [(-x, y) for x, y in right_arm]
    right_side = cubic((chest, underarm_y), (chest+4, -390),
                       (waist, hem_y+160), (hem, hem_y), side_samples)
    left_side = [(-x, y) for x, y in right_side]
    neckline = cubic((-neck, shoulder_y), (-neck*0.7, shoulder_y-neck_depth_mm*0.75),
                     (neck*0.7, shoulder_y-neck_depth_mm*0.75), (neck, shoulder_y), 24)
    # Ordered counter-clockwise outline with named, ordered seam paths.
    segments = [
        ("left_shoulder", [(-shoulder, shoulder_y), (-neck, shoulder_y)]),
        ("neckline", neckline),
        ("right_shoulder", [(neck, shoulder_y), (shoulder, shoulder_y)]),
        ("right_armhole", right_arm),
        ("right_side", right_side),
        ("hem", [(hem, hem_y), (0.0, hem_y), (-hem, hem_y)]),
        ("left_side", list(reversed(left_side))),
        ("left_armhole", list(reversed(left_arm))),
    ]
    return segments, {
        "left_shoulder": [(-neck, shoulder_y), (-shoulder, shoulder_y)],
        "right_shoulder": [(neck, shoulder_y), (shoulder, shoulder_y)],
        "left_armhole": left_arm,
        "right_armhole": right_arm,
        "left_side": left_side,
        "right_side": right_side,
    }


def make_sleeve_pattern(upper_flat_mm, cuff_flat_mm, sleeve_length_mm, target_half_length, cap_samples=24):
    upper = upper_flat_mm / 2.0
    cuff = cuff_flat_mm / 2.0
    # The sleeve-cap height is a pattern estimate because it is not supplied
    # as a measured input. Its curve is length-matched to the armhole seam.
    cap_h = 150.0
    def cap_half(h):
        return cubic((0.0, -upper), (h*0.15, -upper),
                     (h*0.85, -upper*0.45), (h, 0.0), cap_samples)
    for _ in range(32):
        path = cap_half(cap_h)
        length = polyline_length(path)
        if abs(length-target_half_length) < 0.25:
            break
        cap_h *= target_half_length / max(length, 1e-6)
    front = cap_half(cap_h)
    back = [(x, -y) for x, y in reversed(front)]
    cap = front + back[1:]
    cuff_x = cap_h + sleeve_length_mm
    cuff_line = [(cuff_x, cuff), (cuff_x, 0.0), (cuff_x, -cuff)]
    outline = [
        ("sleeve_cap_front", front),
        ("sleeve_cap_back", back),
        ("sleeve_underarm_back", [cap[-1], cuff_line[0]]),
        ("sleeve_cuff", cuff_line),
        ("sleeve_underarm_front", [cuff_line[-1], cap[0]]),
    ]
    seam_paths = {
        "sleeve_cap_front": list(reversed(front)),
        "sleeve_cap_back": back,
        "sleeve_underarm_front": [cap[0], cuff_line[-1]],
        "sleeve_underarm_back": [cap[-1], cuff_line[0]],
    }
    return outline, seam_paths, cap_h


def build_panel(name, segments, transform, rings=5):
    boundary = []
    named = {}
    for seg_name, points in segments:
        pts = list(points)
        if len(pts) < 2:
            continue
        if boundary and math.dist(boundary[-1], pts[0]) < 1e-7:
            pts = pts[1:]
        start = len(boundary)
        had_shared_start = bool(boundary) and math.dist(boundary[-1], pts[0]) < 1e-7
        if had_shared_start:
            pts = pts[1:]
            named[seg_name] = [start - 1] + list(range(start, start + len(pts)))
        else:
            named[seg_name] = list(range(start, start + len(pts)))
        boundary.extend(pts)
    if len(boundary) > 1 and math.dist(boundary[0], boundary[-1]) < 1e-7:
        removed = len(boundary) - 1
        boundary.pop()
        for key in list(named):
            named[key] = [0 if index == removed else index for index in named[key]]
    if len(boundary) < 8:
        raise ValueError(f"{name} outline is too small")
    # A radial quad/triangle fill keeps a connected, subdivided cloth surface
    # while preserving the original boundary vertex indices for sewing.
    cx = sum(p[0] for p in boundary) / len(boundary)
    cy = sum(p[1] for p in boundary) / len(boundary)
    local = list(boundary)
    for ring in range(1, rings):
        alpha = 1.0 - ring / rings
        local.extend([(cx + alpha*(x-cx), cy + alpha*(y-cy)) for x, y in boundary])
    center_index = len(local)
    local.append((cx, cy))
    faces = []
    n = len(boundary)
    for i in range(n):
        j = (i+1) % n
        faces.append((i, j, n+j, n+i))
    for ring in range(1, rings-1):
        a0, b0 = ring*n, (ring+1)*n
        for i in range(n):
            j = (i+1) % n
            faces.append((a0+i, a0+j, b0+j, b0+i))
    last = (rings-1)*n
    for i in range(n):
        j = (i+1) % n
        faces.append((last+i, last+j, center_index))
    world = [transform(x, y) for x, y in local]
    return {"name": name, "vertices": world, "faces": faces,
            "boundary": boundary, "named": named, "boundary_count": n}


def get_surface_z(vertices, y, front=True, x_center=0.0):
    candidates = [v for v in vertices if abs(v[1]-y) < 0.035 and abs(v[0]-x_center) < 0.31]
    if len(candidates) < 4:
        candidates = sorted(vertices, key=lambda v: abs(v[1]-y)+max(0,abs(v[0]-x_center)-0.31))[:80]
    zs = [v[2] for v in candidates]
    return (max(zs) if front else min(zs))


def join_panels(panels, seam_defs):
    vertices, faces, loose_edges, seam_records, panel_reports = [], [], [], [], []
    panel_ranges = {}
    for panel in panels:
        offset = len(vertices)
        panel_ranges[panel["name"]] = (offset, panel["boundary_count"])
        vertices.extend(panel["vertices"])
        faces.extend([tuple(offset+i for i in f) for f in panel["faces"]])
        panel_reports.append({
            "name": panel["name"], "boundary_vertices": panel["boundary_count"],
            "vertices": len(panel["vertices"]), "faces": len(panel["faces"]),
        })
    for seam in seam_defs:
        a_name, a_key, b_name, b_key = seam[:4]
        reverse_b = seam[4] if len(seam) > 4 else False
        pa = next(p for p in panels if p["name"] == a_name)
        pb = next(p for p in panels if p["name"] == b_name)
        a_indices = pa["named"][a_key]
        b_indices = pb["named"][b_key]
        a_pts = [pa["boundary"][i] for i in a_indices]
        b_pts = [pb["boundary"][i] for i in b_indices]
        count = max(len(a_pts), len(b_pts))
        a_sample = resample(a_pts, count)
        b_sample = resample(b_pts, count)
        length_a, length_b = polyline_length(a_pts), polyline_length(b_pts)
        rel = abs(length_a-length_b)/max(length_a,length_b,1e-9)
        a_offset = panel_ranges[a_name][0]
        b_offset = panel_ranges[b_name][0]
        # Pair opposite traversal directions, as on physical sewing patterns.
        pair_indices = []
        for i in range(count):
            ai = round(i*(len(a_indices)-1)/(count-1))
            sample_i = (count-1-i) if reverse_b else i
            bi = round(sample_i*(len(b_indices)-1)/(count-1))
            va, vb = a_offset+a_indices[ai], b_offset+b_indices[bi]
            loose_edges.append((va, vb))
            pair_indices.append([va, vb])
        seam_records.append({
            "name": f"{a_name}.{a_key} <-> {b_name}.{b_key}",
            "length_a_mm": length_a, "length_b_mm": length_b,
            "relative_length_difference": rel, "vertex_pairs": pair_indices,
            "status": "compatible" if rel <= 0.05 else "length_mismatch",
        })
    return vertices, faces, loose_edges, seam_records, panel_reports


def main():
    args = args_after_dash()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.input.read_text())
    profile = json.loads(args.profile.read_text())
    finished = manifest.get("measurements", {}).get("finished_garment", [])
    baseline = profile["finished_garment_measurements"]
    get = lambda name, fallback=None: value_cm(finished, name, baseline.get(name, fallback))*10.0
    chest = get("flat_chest_width")
    shoulder = get("shoulder_width")
    length = get("body_length")
    sleeve_length = get("sleeve_length")
    upper_sleeve = float(baseline["upper_sleeve_flat_width"])*10.0
    cuff_width = float(baseline["sleeve_opening_flat_width"])*10.0
    waist = float(baseline["waist_flat_width"])*10.0
    hem = float(baseline["hem_flat_width"])*10.0
    armhole_depth = float(baseline["armhole_depth"])*10.0
    neck_width = float(baseline["neck_opening_width"])*10.0
    front_neck_depth = float(baseline["front_neck_depth"])*10.0
    back_neck_depth = float(baseline["back_neck_depth"])*10.0

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.wm.obj_import(filepath=str(args.mannequin.resolve()))
    mannequin = next((o for o in bpy.context.scene.objects if o.type == "MESH"), None)
    if mannequin is None:
        raise RuntimeError("Mannequin OBJ did not import as a mesh")
    mannequin.name = "FITTED_Mannequin_Collision"
    mannequin.data.name = "FITTED_Mannequin_Collision_Mesh"
    bpy.context.view_layer.update()
    mannequin_vertices = [tuple((mannequin.matrix_world @ v.co)) for v in mannequin.data.vertices]
    min_y = min(v[1] for v in mannequin_vertices)
    max_y = max(v[1] for v in mannequin_vertices)
    center_x = (min(v[0] for v in mannequin_vertices)+max(v[0] for v in mannequin_vertices))/2
    center_z = (min(v[2] for v in mannequin_vertices)+max(v[2] for v in mannequin_vertices))/2
    shoulder_y = max_y - 0.115
    metadata = json.loads(args.mannequin_metadata.read_text())
    raw_joints = metadata["keypoints_3d"]
    raw_y = [float(point[1]) for point in raw_joints]
    joint_scale = (max_y-min_y) / (max(raw_y)-min(raw_y))
    def physical_joint(index):
        raw = raw_joints[index]
        return Vector((float(raw[0])*joint_scale, -float(raw[1])*joint_scale, -float(raw[2])*joint_scale))
    mannequin.modifiers.new("FITTED cloth collision", "COLLISION")
    if hasattr(mannequin, "collision"):
        mannequin.collision.thickness_outer = 0.006
        mannequin.collision.thickness_inner = 0.002

    segments, body_seams = make_body_pattern(
        chest, shoulder, length, armhole_depth, waist, hem, neck_width, front_neck_depth
    )
    back_segments, back_seams = make_body_pattern(
        chest, shoulder, length, armhole_depth, waist, hem, neck_width, back_neck_depth
    )
    body_right_len = polyline_length(body_seams["right_armhole"])
    sleeve_outline, sleeve_seams, cap_height = make_sleeve_pattern(
        upper_sleeve, cuff_width, sleeve_length, body_right_len
    )
    # Use the mannequin's actual front/back surface only to place the initial
    # flat panels outside the body. Cloth collision determines the final depth.
    front_z_by_y = lambda y: get_surface_z(mannequin_vertices, shoulder_y+y/1000.0, True, center_x)
    back_z_by_y = lambda y: get_surface_z(mannequin_vertices, shoulder_y+y/1000.0, False, center_x)
    front = build_panel("front_body", segments, lambda x,y: ((center_x+x/1000), shoulder_y+y/1000, front_z_by_y(y)+0.018))
    back = build_panel("back_body", back_segments, lambda x,y: ((center_x+x/1000), shoulder_y+y/1000, back_z_by_y(y)-0.018))
    sleeves = []
    for side, sign in (("left", -1.0), ("right", 1.0)):
        # The sleeve pattern is laid flat beside the armhole. The simulation
        # will pull its cap to the front/back armhole and close its underarm.
        shoulder_x = center_x + sign*(shoulder/2000.0)
        # Image-left corresponds to the mannequin's right arm in the front view.
        shoulder_index, elbow_index = (2, 3) if side == "left" else (5, 6)
        joint_shoulder = physical_joint(shoulder_index)
        joint_elbow = physical_joint(elbow_index)
        arm_axis = (joint_elbow-joint_shoulder).normalized()
        world_up = Vector((0.0, 1.0, 0.0))
        width_axis = (world_up-arm_axis*arm_axis.dot(world_up)).normalized()
        front_direction = Vector((0.0, 0.0, 1.0))
        normal = arm_axis.cross(width_axis).normalized()
        if normal.dot(front_direction) < 0:
            width_axis.negate()
            normal.negate()
        shoulder_anchor = Vector((
            shoulder_x,
            shoulder_y-0.020,
            0.5*(get_surface_z(mannequin_vertices, shoulder_y-0.020, True, shoulder_x)
                 + get_surface_z(mannequin_vertices, shoulder_y-0.020, False, shoulder_x)),
        ))
        sleeve_origin = shoulder_anchor-arm_axis*(cap_height/1000.0)+normal*0.025
        def sleeve_transform(x,y,sleeve_origin=sleeve_origin,arm_axis=arm_axis,
                             width_axis=width_axis,normal=normal):
            point = sleeve_origin+arm_axis*(x/1000.0)+width_axis*(y/1000.0)
            return tuple(point)
        sleeve = build_panel(f"{side}_sleeve", sleeve_outline, sleeve_transform)
        sleeve["arm_mapping"] = {
            "mannequin_shoulder_joint": list(joint_shoulder),
            "mannequin_elbow_joint": list(joint_elbow),
            "arm_axis": list(arm_axis),
            "width_axis": list(width_axis),
            "normal": list(normal),
            "garment_shoulder_anchor": list(shoulder_anchor),
            "cuff_center_target": list(shoulder_anchor+arm_axis*(sleeve_length/1000.0)),
            "shoulder_to_cuff_target_mm": sleeve_length,
        }
        sleeves.append(sleeve)

    panels = [front, back] + sleeves
    seams = [
        ("front_body","left_shoulder","back_body","left_shoulder",False),
        ("front_body","right_shoulder","back_body","right_shoulder",False),
        ("front_body","left_side","back_body","left_side",False),
        ("front_body","right_side","back_body","right_side",False),
        ("front_body","left_armhole","left_sleeve","sleeve_cap_front",False),
        ("back_body","left_armhole","left_sleeve","sleeve_cap_back",True),
        ("front_body","right_armhole","right_sleeve","sleeve_cap_front",True),
        ("back_body","right_armhole","right_sleeve","sleeve_cap_back",False),
        ("left_sleeve","sleeve_underarm_front","left_sleeve","sleeve_underarm_back",True),
        ("right_sleeve","sleeve_underarm_front","right_sleeve","sleeve_underarm_back",True),
    ]
    vertices, faces, loose_edges, seam_reports, panel_reports = join_panels(panels, seams)
    mesh = bpy.data.meshes.new("FITTED_four_panel_cloth_mesh")
    mesh.from_pydata(vertices, loose_edges, faces)
    mesh.update(calc_edges=True)
    garment = bpy.data.objects.new("FITTED_Four_Panel_Garment", mesh)
    bpy.context.collection.objects.link(garment)
    # Keep the original rest mesh and seam graph for reproducibility.
    bpy.ops.object.select_all(action="DESELECT")
    garment.select_set(True)
    bpy.context.view_layer.objects.active = garment
    bpy.ops.wm.obj_export(filepath=str((args.output_dir/"four-panel-pattern-rest.obj").resolve()), export_selected_objects=True)

    cloth = garment.modifiers.new("FITTED cloth sewing simulation", "CLOTH")
    settings = cloth.settings
    settings.quality = 10
    settings.mass = 0.22
    settings.tension_stiffness = 18.0
    settings.compression_stiffness = 18.0
    settings.shear_stiffness = 8.0
    settings.bending_stiffness = 0.7
    settings.air_damping = 2.0
    settings.use_sewing_springs = True
    settings.sewing_force_max = 80.0
    collision = cloth.collision_settings
    collision.use_collision = True
    collision.collision_quality = 5
    collision.distance_min = 0.006
    collision.use_self_collision = True
    collision.self_distance_min = 0.004
    collision.self_friction = 5.0
    collision.friction = 5.0
    scene = bpy.context.scene
    scene.gravity = (0.0, -9.81, 0.0)
    scene.frame_start = 1
    scene.frame_end = max(args.frames, 2)
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = -0.5
    scene.world.color = (0.025, 0.025, 0.025)
    mat = bpy.data.materials.new("FITTED_garment_neutral")
    mat.diffuse_color = (0.38, 0.42, 0.46, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.38,0.42,0.46,1)
        bsdf.inputs["Roughness"].default_value = 0.82
    garment.data.materials.append(mat)
    mannequin_mat = bpy.data.materials.new("FITTED_mannequin_wire")
    mannequin_mat.diffuse_color = (0.10,0.15,0.20,1)
    mannequin.data.materials.clear()
    mannequin.data.materials.append(mannequin_mat)
    wire = mannequin.modifiers.new("Mannequin wire reference", "WIREFRAME")
    wire.thickness = 0.0012
    wire.use_replace = True

    # Evaluate sequentially so the cloth solver advances from the flat patterns.
    for frame in range(1, scene.frame_end+1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
    scene.frame_set(scene.frame_end)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = garment.evaluated_get(depsgraph)
    final_mesh = evaluated.to_mesh()
    final_vertices = [tuple(garment.matrix_world @ v.co) for v in final_mesh.vertices]
    final_faces = [tuple(p.vertices) for p in final_mesh.polygons]
    final_edges = [tuple(e.vertices) for e in final_mesh.edges]
    evaluated.to_mesh_clear()
    # Export the evaluated drape as a standalone mesh.
    export_mesh = bpy.data.meshes.new("FITTED_draped_garment_mesh")
    export_mesh.from_pydata(final_vertices, [], final_faces)
    export_mesh.update(calc_edges=True)
    export_obj = bpy.data.objects.new("FITTED_Draped_Garment_Output", export_mesh)
    bpy.context.collection.objects.link(export_obj)
    bpy.ops.object.select_all(action="DESELECT")
    export_obj.select_set(True)
    bpy.context.view_layer.objects.active = export_obj
    bpy.ops.wm.obj_export(filepath=str((args.output_dir/"four-panel-draped-garment.obj").resolve()), export_selected_objects=True)
    bpy.data.objects.remove(export_obj, do_unlink=True)
    bpy.data.meshes.remove(export_mesh)

    # Seam gaps are measured from the simulated positions of original vertices.
    gaps = []
    for seam in seam_reports:
        distances = [math.dist(final_vertices[a], final_vertices[b]) for a,b in seam["vertex_pairs"]]
        gaps.append({"name":seam["name"],"max_gap_mm":max(distances,default=0)*1000,
                     "mean_gap_mm":(sum(distances)/len(distances)*1000) if distances else 0})
    # Structural strain excludes loose sewing springs and is measured against
    # the original rest mesh. Original vertices are retained by the modifier.
    rest = [tuple(v) for v in vertices]
    face_edges = set()
    for face in faces:
        for i in range(len(face)):
            a,b=face[i],face[(i+1)%len(face)]
            face_edges.add((min(a,b),max(a,b)))
    strain = []
    for a,b in face_edges:
        before=math.dist(rest[a],rest[b]); after=math.dist(final_vertices[a],final_vertices[b])
        if before>1e-8:
            strain.append(after/before)
    max_strain=max(strain,default=1.0)
    min_strain=min(strain,default=1.0)
    over=sum(x>1.5 for x in strain)/max(len(strain),1)
    under=sum(x<0.5 for x in strain)/max(len(strain),1)
    seam_gap=max((x["max_gap_mm"] for x in gaps),default=0.0)
    length_mismatches=[x for x in seam_reports if x["relative_length_difference"]>0.05]
    mannequin_bvh = BVHTree.FromPolygons(
        [Vector(v) for v in mannequin_vertices],
        [tuple(poly.vertices) for poly in mannequin.data.polygons],
        all_triangles=False,
    )
    penetration_depths = []
    for point in final_vertices:
        nearest = mannequin_bvh.find_nearest(Vector(point))
        if nearest is None:
            continue
        location, normal_at_surface, _face_index, _distance = nearest
        signed = (Vector(point)-location).dot(normal_at_surface)
        penetration_depths.append(signed*1000.0)
    worst_penetration = min(penetration_depths, default=0.0)
    penetration_vertices = sum(value < -2.0 for value in penetration_depths)
    report = {
        "status": "passed" if not length_mismatches and seam_gap <= 12.0 and max_strain <= 1.5 and min_strain >= 0.5 and worst_penetration >= -2.0 else "failed",
        "method": "four_panel_blender_cloth_sewing",
        "panels": panel_reports,
        "sleeve_arm_mapping": {p["name"]:p["arm_mapping"] for p in sleeves},
        "measurements_mm": {
            "chest_flat_width": chest, "shoulder_width": shoulder,
            "body_length": length, "sleeve_length": sleeve_length,
            "upper_sleeve_flat_width": upper_sleeve, "sleeve_cuff_flat_width": cuff_width,
            "armhole_depth_profile_estimate": armhole_depth,
            "body_chest_circumference": next((float(x["value"])*(10.0 if x.get("unit")=="cm" else 1.0) for x in manifest.get("measurements",{}).get("body",[]) if x.get("name")=="chest_circumference"), None),
            "finished_chest_circumference": next((float(x["value"])*(10.0 if x.get("unit")=="cm" else 1.0) for x in finished if x.get("name")=="chest_circumference"), chest*2),
        },
        "pattern_assumptions": {
            "sleeve_cap_height_mm": cap_height,
            "sleeve_cap_height_source": "derived_to_match_profile_armhole_seam_length",
            "sleeve_width_source": "measurement_profile_baseline",
            "synthetic_back": manifest.get("images",{}).get("back",{}).get("source_type") == "synthetic_estimated",
        },
        "seams": seam_reports,
        "seam_gaps": gaps,
        "edge_strain": {
            "edge_count":len(strain),"max_ratio":max_strain,"min_ratio":min_strain,
            "fraction_over_1_5":over,"fraction_under_0_5":under,
        },
        "body_penetration": {
            "vertices_tested":len(penetration_depths),
            "worst_signed_distance_mm":worst_penetration,
            "vertices_penetrating_more_than_2mm":penetration_vertices,
        },
        "simulation": {"frames":scene.frame_end,"gravity_m_s2":[0,-9.81,0],
                       "sewing_springs":True,"body_collision":True,"self_collision":True},
        "mannequin": {"height_m":max_y-min_y,"center_x_m":center_x,"center_z_m":center_z,
                      "initial_panel_clearance_m":0.018},
        "notes": [
            "No thin-plate spline or post-placement depth assignment is used.",
            "Mannequin surface is used only to place the initial front/back panels outside the body; cloth collision determines the draped depth.",
            "Sleeve cap height is estimated because the supplied garment measurements do not include it.",
            "The current synthetic back is mirrored from the front and is not an independent photographic observation.",
        ],
    }
    (args.output_dir/"four-panel-cloth-report.json").write_text(json.dumps(report,indent=2)+"\n")
    # Hide original collision wire from viewport only; render remains a wire reference.
    def aim(obj, target):
        obj.rotation_euler=(Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()
    bpy.context.view_layer.update()
    all_coords=[Vector(v) for v in final_vertices]+[Vector(v) for v in mannequin_vertices]
    low=Vector(tuple(min(v[i] for v in all_coords) for i in range(3)))
    high=Vector(tuple(max(v[i] for v in all_coords) for i in range(3)))
    center=(low+high)*0.5
    extent=max((high-low).x,(high-low).y,(high-low).z,1.0)
    for loc,energy,size in [
        (center+Vector((extent,-extent,extent)),500,extent),
        (center+Vector((-extent,-extent,-extent)),350,extent),
        (center+Vector((0,extent,extent)),350,extent),
    ]:
        bpy.ops.object.light_add(type="AREA",location=loc)
        light=bpy.context.object
        light.data.energy=energy
        light.data.shape="DISK"
        light.data.size=size
        aim(light,center)
    directions={
        "front":Vector((0,0,1)),
        "back":Vector((0,0,-1)),
        "side":Vector((1,0,0)),
        "three-quarter":Vector((0.65,0,0.76)).normalized(),
    }
    for name,direction in directions.items():
        bpy.ops.object.camera_add(location=center+direction*extent*2.5)
        camera=bpy.context.object
        camera.name=f"FITTED_{name}_camera"
        aim(camera,center)
        camera.data.type="ORTHO"
        camera.data.ortho_scale=extent*1.2
        camera.data.clip_end=extent*10
        scene.camera=camera
        scene.render.filepath=str((args.output_dir/f"four-panel-draped-{name}.png").resolve())
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str((args.output_dir/"four-panel-draped.blend").resolve()))
    print(json.dumps(report,indent=2))
    if report["status"] != "passed":
        raise SystemExit("Four-panel cloth validation failed; see four-panel-cloth-report.json")


if __name__ == "__main__":
    main()
