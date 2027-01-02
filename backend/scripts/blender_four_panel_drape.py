# Anatomical camera and gravity alignment validated in workflow iteration 22.
# Schema mapping targets distinguish front/back anatomical sleeve surfaces.
"""Blender-side four-panel sewing-spring cloth simulation and validation.

The garment starts as four independently triangulated 2D pattern pieces in mm.
The panels are rigidly placed in mannequin world space; loose edges encode
explicit vertex-pair sewing springs. Blender cloth simulation resolves the
wrap and drape against the mannequin collision surface.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


def _quantile(values, q):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("Cannot calculate a quantile from an empty collection.")
    position = max(0.0, min(1.0, float(q))) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def read_obj_vertices(path):
    values = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            point = [float(x) for x in line.split()[1:4]]
            if len(point) != 3 or not all(math.isfinite(x) for x in point):
                raise RuntimeError(f"Invalid mannequin OBJ vertex: {path}")
            values.append(Vector(point))
    if not values:
        raise RuntimeError(f"Mannequin OBJ contains no vertices: {path}")
    return values


def physical_joints(metadata_path, mannequin_vertices):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    joints = [Vector(point) for point in metadata["keypoints_3d"]]
    source_vertices = metadata["pred_vertices"]
    if source_vertices and isinstance(source_vertices[0][0], (list, tuple)):
        source_vertices = source_vertices[0]
    source_y = [float(point[1]) for point in source_vertices]
    model_height = max(source_y) - min(source_y)
    physical_y = [point.y for point in mannequin_vertices]
    physical_height = max(physical_y) - min(physical_y)
    factor = physical_height / max(model_height, 1e-8)
    # Match the exported physical mesh transform: 180 degrees around X,
    # followed by the same uniform height scale, with the origin preserved.
    return [Vector((joint.x * factor, -joint.y * factor, -joint.z * factor))
            for joint in joints]


def normalize_mannequin_to_obj_frame(mannequin, source_vertices):
    """Make the imported mannequin's Blender world coordinates identical to its OBJ coordinates.

    Blender's OBJ importer may apply axis-conversion/object transforms. FITTED's
    panel registration and HMR2 joints are computed from the physical OBJ frame,
    so retaining an importer-created object transform would put the collision
    mesh in a different frame from the garment. Rebuild the mesh vertex
    coordinates from the exact OBJ vertex sequence and make the object transform
    identity. The imported faces/topology are retained.
    """
    source = [Vector(point) for point in source_vertices]
    if len(mannequin.data.vertices) != len(source):
        raise RuntimeError(
            "Mannequin frame normalization failed: imported vertex count "
            f"{len(mannequin.data.vertices)} != OBJ vertex count {len(source)}."
        )
    for vertex, point in zip(mannequin.data.vertices, source):
        vertex.co = point
    mannequin.data.update()
    mannequin.location = (0.0, 0.0, 0.0)
    mannequin.rotation_euler = (0.0, 0.0, 0.0)
    mannequin.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # Audit the actual world-space mesh, not merely its object properties.
    world_points = [mannequin.matrix_world @ vertex.co for vertex in mannequin.data.vertices]
    errors = [(world - expected).length for world, expected in zip(world_points, source)]
    max_error = max(errors, default=0.0)
    if max_error > 1e-7:
        raise RuntimeError(
            f"Mannequin world-frame audit failed: maximum OBJ/world mismatch "
            f"{max_error:.9g}m."
        )
    return {
        "status": "passed",
        "coordinate_system": "physical_mannequin_obj_world",
        "object_location": list(mannequin.location),
        "object_rotation_euler": list(mannequin.rotation_euler),
        "object_scale": list(mannequin.scale),
        "source_obj_vertex_count": len(source),
        "world_vertex_count": len(world_points),
        "max_obj_to_world_vertex_error_m": max_error,
        "method": "rebuild_imported_mesh_coordinates_from_source_obj_and_identity_object_transform",
    }


def make_material(name, colour, roughness=0.75):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*colour, 1.0)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return material


def add_mesh_object(name, vertices, faces, edges=()):
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(vertices, edges, faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def orient_panels(pattern, mannequin_vertices, joints, positioned_panels=None):
    # Build an anatomical torso frame. The mannequin can be bent or rotated;
    # world-Y alignment would place a vertical shirt on a tilted torso.
    joint_right = Vector(joints[2])
    joint_left = Vector(joints[5])
    centre = (joint_right + joint_left) * 0.5
    pelvis_centre = Vector(joints[39])
    torso_axis = centre - pelvis_centre
    if torso_axis.length < 1e-8:
        raise RuntimeError("Mannequin shoulder-to-pelvis torso axis is degenerate.")
    torso_axis.normalize()

    shoulder_axis = joint_left - joint_right
    shoulder_axis -= torso_axis * shoulder_axis.dot(torso_axis)
    if shoulder_axis.length < 1e-8:
        raise RuntimeError("Mannequin shoulder axis is degenerate after torso-frame projection.")
    shoulder_axis.normalize()
    depth_axis = shoulder_axis.cross(torso_axis)
    if depth_axis.length < 1e-8:
        raise RuntimeError("Mannequin torso depth axis is degenerate.")
    depth_axis.normalize()
    if depth_axis.dot(Vector((0.0, 0.0, 1.0))) < 0.0:
        depth_axis.negate()

    # Build a regional torso cross-section profile from the actual mannequin
    # surface. Each height gets its own lateral and front/back depth radii.
    # The flat pattern X coordinate is treated as distance along the front or
    # back half-surface (not a world-space horizontal offset).
    profile_levels = [i * 0.04 for i in range(19)]
    surface_profiles = []
    # The full mannequin cross-section includes the upper arms. A broad
    # lateral window therefore mistakes arm vertices for torso surface,
    # inflating the depth profile around the armhole/chest. Bound this sample
    # corridor from the actual shoulder span so regional depth is measured
    # from the torso rather than the outstretched arms.
    shoulder_span = (joint_left - joint_right).length
    torso_lateral_limit = max(0.22, min(0.26, shoulder_span * 0.68))
    vertex_samples = []
    for point in mannequin_vertices:
        relative = point - centre
        down = -relative.dot(torso_axis)
        lateral = relative.dot(shoulder_axis)
        depth = relative.dot(depth_axis)
        if -0.04 <= down <= 0.80 and abs(lateral) <= torso_lateral_limit:
            vertex_samples.append((down, lateral, depth))
    if len(vertex_samples) < 100:
        raise RuntimeError("Insufficient mannequin torso vertices for regional surface registration.")

    for level in profile_levels:
        band = [sample for sample in vertex_samples if abs(sample[0] - level) <= 0.035]
        # Select front and back samples independently. At the shoulder and
        # lower torso, a narrow horizontal band may contain many vertices on
        # one side and very few on the other. Replacing the whole band in that
        # case loses the sparse side entirely, so expand only that side's
        # sampling window while keeping the requested anatomical level.
        front_band = [sample for sample in band if sample[2] > 0.0]
        back_band = [sample for sample in band if sample[2] < 0.0]
        if len(front_band) < 12:
            front_candidates = [sample for sample in vertex_samples if sample[2] > 0.0]
            front_band = sorted(
                front_candidates, key=lambda sample: abs(sample[0] - level)
            )[:80]
        if len(back_band) < 12:
            back_candidates = [sample for sample in vertex_samples if sample[2] < 0.0]
            back_band = sorted(
                back_candidates, key=lambda sample: abs(sample[0] - level)
            )[:80]
        if len(front_band) < 12 or len(back_band) < 12:
            raise RuntimeError(
                f"Mannequin cross-section at {level:.3f}m lacks enough "
                "front/back surface samples after side-specific expansion."
            )
        lateral_radius = _quantile(
            [abs(sample[1]) for sample in front_band + back_band], 0.90
        )
        front_surface = _quantile([sample[2] for sample in front_band], 0.90)
        back_surface = _quantile([sample[2] for sample in back_band], 0.10)
        depth_centre = (front_surface + back_surface) * 0.5
        depth_radius = (front_surface - back_surface) * 0.5
        if lateral_radius <= 0.02 or depth_radius <= 0.02:
            raise RuntimeError(f"Degenerate mannequin torso cross-section at {level:.3f}m.")
        surface_profiles.append((level, lateral_radius, depth_centre, depth_radius))

    def regional_profile(y_mm):
        down = max(profile_levels[0], min(profile_levels[-1], float(y_mm) * 0.001))
        upper = next((i for i, item in enumerate(surface_profiles) if item[0] >= down), len(surface_profiles)-1)
        lower = max(0, upper - 1)
        a, b = surface_profiles[lower], surface_profiles[upper]
        t = 0.0 if b[0] == a[0] else (down - a[0]) / (b[0] - a[0])
        return tuple(a[i] * (1.0-t) + b[i] * t for i in (1, 2, 3))

    def ellipse_half_arc(a, b, samples=401):
        angles = [-math.pi * 0.5 + math.pi * i / (samples - 1) for i in range(samples)]
        points = [(a * math.sin(theta), b * math.cos(theta)) for theta in angles]
        cumulative = [0.0]
        for first, second in zip(points, points[1:]):
            cumulative.append(cumulative[-1] + math.dist(first, second))
        return angles, cumulative

    front_depth = surface_profiles[0][2] + surface_profiles[0][3]
    back_depth = surface_profiles[0][2] - surface_profiles[0][3]

    def body_point(x_mm, y_mm, side, panel_measurements):
        down = float(y_mm) * 0.001
        lateral_radius, depth_centre, depth_radius = regional_profile(down)
        width_values = [
            (0.0, float(panel_measurements["shoulder_width"]) * 0.001),
            (float(panel_measurements["armhole_drop"]) * 0.001,
             float(panel_measurements["chest_flat_width"]) * 0.001),
            (float(panel_measurements["body_length"]) * 0.68,
             float(panel_measurements["waist_flat_width"]) * 0.001),
            (float(panel_measurements["body_length"]),
             float(panel_measurements["hem_flat_width"]) * 0.001),
        ]
        width_values.sort(key=lambda item: item[0])
        target_arc = max(0.04, float(np.interp(
            max(0.0, down), [item[0] for item in width_values],
            [item[1] for item in width_values]
        )))
        angles, arc = ellipse_half_arc(lateral_radius, depth_radius)
        required = max(arc[-1], 1e-8)
        # Scale the anatomical cross-section outward only as much as needed
        # for this measured panel width. This preserves the panel's flat
        # circumferential dimension while retaining the mannequin's regional
        # front/back depth proportions.
        scale = target_arc / required
        target_distance = max(0.0, min(required * scale, (float(x_mm) * 0.001 + target_arc * 0.5)))
        source_distance = target_distance / scale
        theta = float(np.interp(source_distance, arc, angles))
        if side == "back":
            theta = -theta
            depth_sign = -1.0
        else:
            depth_sign = 1.0
        lateral = lateral_radius * scale * math.sin(theta)
        # Front and back bodice shoulder edges are one sewn boundary on the
        # mannequin shoulder, not two points on opposite chest surfaces.
        # Collapse the front/back depth split at the shoulder line, then blend
        # it into the measured torso cross-section over the upper 80 mm.
        shoulder_transition = max(0.0, min(1.0, down / 0.08))
        depth = depth_centre + depth_sign * (
            depth_radius * scale * math.cos(theta) * shoulder_transition
            + 0.006 * shoulder_transition
        )
        return (
            centre
            + shoulder_axis * lateral
            - torso_axis * down
            + depth_axis * depth
        )

    panel_by_name = {p["name"]: p for p in pattern["panels"]}
    all_vertices = []
    all_faces = []
    panel_offsets = {}
    panel_world = {}

    for name in ("front_bodice", "back_bodice"):
        panel = panel_by_name[name]
        offset = len(all_vertices)
        panel_offsets[name] = offset
        side = "front" if name == "front_bodice" else "back"
        measurements = panel["measurements_mm"]
        world = [body_point(x, y, side, measurements) for x, y in panel["vertices_mm"]]
        panel_world[name] = world
        all_vertices.extend([tuple(p) for p in world])
        all_faces.extend([[offset + int(i) for i in face] for face in panel["faces"]])

    for name, joint_name, elbow_name, image_side in (
        ("left_sleeve", 2, 3, "left"),
        ("right_sleeve", 5, 6, "right"),
    ):
        panel = panel_by_name[name]
        offset = len(all_vertices)
        panel_offsets[name] = offset
        shoulder_joint = Vector(joints[joint_name])
        elbow_joint = Vector(joints[elbow_name])
        arm_axis = elbow_joint - shoulder_joint
        if arm_axis.length < 1e-8:
            raise RuntimeError(f"{name} mannequin arm axis is degenerate.")
        arm_axis.normalize()
        across = arm_axis.cross(depth_axis)
        if across.length < 1e-8:
            across = shoulder_axis.copy()
        across.normalize()
        # Keep the measured garment shoulder span; the mannequin arm defines
        # sleeve orientation, while the pattern retains its measured length.
        shoulder_sign = -1.0 if image_side == "left" else 1.0
        garment_shoulder = (
            centre
            + shoulder_axis * (shoulder_sign * 0.5 * (
                float(panel_by_name["front_bodice"]["measurements_mm"]["shoulder_width"]) * 0.001
            ))
            + depth_axis * front_depth
        )
        arm_vertices = [
            point for point in mannequin_vertices
            if (point - shoulder_joint).cross(arm_axis).length < 0.11
            and (point - shoulder_joint).length < 0.42
        ]
        arm_front_depths = [
            (point - shoulder_joint).dot(depth_axis)
            for point in arm_vertices
            if (point - shoulder_joint).dot(depth_axis) > 0.0
        ]
        sleeve_depth = (_quantile(arm_front_depths, 0.9) + 0.02) if arm_front_depths else front_depth
        base_depth = (garment_shoulder - shoulder_joint).dot(depth_axis)
        world = []
        for x_mm, y_mm in panel["vertices_mm"]:
            point = (
                garment_shoulder
                + across * (float(x_mm) * 0.001)
                + arm_axis * (float(y_mm) * 0.001)
                + depth_axis * (sleeve_depth - base_depth)
            )
            world.append(point)
        panel_world[name] = world
        all_vertices.extend([tuple(p) for p in world])
        all_faces.extend([[offset + int(i) for i in face] for face in panel["faces"]])

    spring_edges = []
    global_pairs = []
    for seam in pattern["seams"]:
        for first, second in seam["pairs"]:
            a = int(first)
            b = int(second)
            # Convert pattern-global indices into final combined vertex indices.
            def locate(index):
                for panel_name, panel in panel_by_name.items():
                    start = panel_offsets[panel_name]
                    end = start + len(panel["vertices_mm"])
                    if start <= index < end:
                        return start + (index - start)
                raise RuntimeError(f"Seam index {index} is outside the four pattern panels.")
            a, b = locate(a), locate(b)
            if a == b:
                raise RuntimeError(f"Degenerate seam pair in {seam['name']}.")
            spring_edges.append((a, b))
            global_pairs.append({"name": seam["name"], "a": a, "b": b})

    # Import and normalize the mannequin before creating the cloth object so
    # shoulder seam anchors can be placed on its actual shoulder surface.
    bpy.ops.wm.obj_import(filepath=str(MANNEQUIN_PATH))
    candidates = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not candidates:
        raise RuntimeError("Mannequin OBJ did not import as a mesh.")
    mannequin = candidates[-1]
    mannequin.name = "FITTED_mannequin_collision"
    mannequin_frame_audit = normalize_mannequin_to_obj_frame(
        mannequin, mannequin_vertices
    )
    bm = bmesh.new()
    bm.from_mesh(mannequin.data)
    if bm.faces:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mannequin.data)
    bm.free()
    mannequin.data.materials.append(make_material("FITTED_mannequin_material", (0.24, 0.27, 0.30)))
    mannequin.modifiers.new("FITTED_body_collision", "COLLISION")
    if getattr(mannequin, "collision", None) is not None:
        mannequin.collision.thickness_outer = 0.008
        mannequin.collision.thickness_inner = 0.003

    depsgraph = bpy.context.evaluated_depsgraph_get()
    mannequin_bvh = BVHTree.FromObject(mannequin, depsgraph)
    pin_indices = set()
    blend_displacements = {}
    for pair in global_pairs:
        if pair["name"] not in ("left_shoulder", "right_shoulder"):
            continue
        a, b = pair["a"], pair["b"]
        original_a = Vector(all_vertices[a])
        original_b = Vector(all_vertices[b])
        midpoint = (original_a + original_b) * 0.5
        probes = (
            midpoint + torso_axis * 0.025,
            midpoint + torso_axis * 0.045,
            midpoint,
        )
        candidates = []
        for probe in probes:
            nearest = mannequin_bvh.find_nearest(probe)
            if nearest is None:
                continue
            location, normal, _face_index, distance = nearest
            score = float(distance) + max(0.0, 0.25 - float(normal.dot(torso_axis))) * 0.05
            candidates.append((score, location, normal))
        if not candidates:
            raise RuntimeError("Could not locate a mannequin shoulder surface anchor.")
        _score, location, normal = min(candidates, key=lambda item: item[0])
        target = location + normal * 0.006
        all_vertices[a] = tuple(target)
        all_vertices[b] = tuple(target)
        pin_indices.update((a, b))

        # Blend the anchor displacement into the first three interior rows so
        # the shoulder edge does not create a sharp, stretched hinge.
        for index, original in ((a, original_a), (b, original_b)):
            panel_name = None
            for candidate_name in ("front_bodice", "back_bodice"):
                start = panel_offsets[candidate_name]
                end = start + len(panel_by_name[candidate_name]["vertices_mm"])
                if start <= index < end:
                    panel_name = candidate_name
                    break
            if panel_name is None:
                continue
            panel = panel_by_name[panel_name]
            start = panel_offsets[panel_name]
            nu = int(panel["nu"])
            local_index = index - start
            row, column = divmod(local_index, nu)
            displacement = target - original
            for depth, weight in ((1, 0.50), (2, 0.25), (3, 0.10)):
                neighbour = start + (row + depth) * nu + column
                if neighbour < start + len(panel["vertices_mm"]):
                    if neighbour not in blend_displacements:
                        blend_displacements[neighbour] = [Vector((0.0, 0.0, 0.0)), 0]
                    blend_displacements[neighbour][0] += displacement * weight
                    blend_displacements[neighbour][1] += 1

    for index, (displacement_sum, count) in blend_displacements.items():
        all_vertices[index] = tuple(Vector(all_vertices[index]) + displacement_sum / max(count, 1))

    # Schema correspondence is authoritative for panel X/Y. Regional depth is
    # retained from the anatomical surface stage; legacy panel placement cannot
    # silently replace the schema-positioned coordinates.
    if positioned_panels is not None:
        registered = {item["panel"]: item for item in positioned_panels.get("panels", [])}
        if set(registered) != set(panel_by_name):
            raise RuntimeError("Schema-positioned artifact must contain exactly the four pattern panels.")
        for panel_name, panel in panel_by_name.items():
            entry = registered[panel_name]
            if entry.get("status") != "positioned":
                raise RuntimeError(f"Schema mapping did not position {panel_name}.")
            coords = np.asarray(entry.get("vertices_m"), dtype=np.float64)
            if coords.shape != (len(panel["vertices_mm"]), 3) or not np.isfinite(coords).all():
                raise RuntimeError(f"Invalid schema-positioned coordinates for {panel_name}.")
            offset = panel_offsets[panel_name]
            # Resolve depth against the actual mannequin surface at each
            # registered lateral/vertical location. The panel determines which
            # side of the body is sampled; sleeves naturally sample the arm
            # surface because their schema anchors position them over the arms.
            surface_sign = -1.0 if panel_name == "back_bodice" else 1.0
            for local_index, point in enumerate(coords):
                probe = Vector((float(point[0]), float(point[1]), 0.0)) + depth_axis * (surface_sign * 2.0)
                nearest = mannequin_bvh.find_nearest(probe)
                if nearest is None:
                    raise RuntimeError(f"Could not resolve anatomical depth for {panel_name} vertex {local_index}.")
                location, normal, _face_index, _distance = nearest
                outward = normal.normalized()
                target = location + outward * 0.006
                # This model's physical frame is lateral X, vertical Y, depth Z.
                # Refuse a rotated frame rather than corrupt the registered XY.
                if abs(depth_axis.z) < 0.85:
                    raise RuntimeError("Schema XY placement requires the mannequin depth axis to align with physical Z.")
                all_vertices[offset + local_index] = (
                    float(point[0]), float(point[1]), float(target.z)
                )

    # Explicit loose edges are Blender cloth sewing springs; they are not
    # face edges and therefore do not add artificial surface slabs.
    garment = add_mesh_object("FITTED_four_panel_garment", all_vertices, all_faces, spring_edges)
    bpy.context.view_layer.update()
    garment_world = [garment.matrix_world @ vertex.co for vertex in garment.data.vertices]
    garment_source = [Vector(point) for point in all_vertices]
    garment_frame_error = max(
        ((actual - expected).length for actual, expected in zip(garment_world, garment_source)),
        default=0.0,
    )
    if len(garment_world) != len(garment_source) or garment_frame_error > 1e-7:
        raise RuntimeError(
            "Garment world-frame audit failed: Blender garment vertices do not "
            f"match the registered physical-frame coordinates (max error {garment_frame_error:.9g}m)."
        )
    garment_frame_audit = {
        "status": "passed",
        "coordinate_system": "physical_mannequin_obj_world",
        "vertex_count": len(garment_world),
        "object_location": list(garment.location),
        "object_rotation_euler": list(garment.rotation_euler),
        "object_scale": list(garment.scale),
        "max_registered_to_world_vertex_error_m": garment_frame_error,
        "world_bounds_min_m": [min(point[i] for point in garment_world) for i in range(3)],
        "world_bounds_max_m": [max(point[i] for point in garment_world) for i in range(3)],
        "method": "identity_transform_and_registered_vertex_world_coordinate_comparison",
    }
    garment.data.materials.append(make_material("FITTED_knit_fabric", (0.34, 0.37, 0.40)))
    placement_frame = {
        "shoulder_axis": list(shoulder_axis),
        "torso_axis": list(torso_axis),
        "depth_axis": list(depth_axis),
        "front_depth_m": front_depth,
        "back_depth_m": back_depth,
        "regional_cross_sections": [
            {"down_from_shoulder_m": float(level), "lateral_radius_m": float(a),
             "depth_center_m": float(dc), "depth_radius_m": float(dr)}
            for level, a, dc, dr in surface_profiles
        ],
        "panel_surface_mapping": "schema_anchor_xy_with_per_vertex_mannequin_bvh_depth_projection",
        "surface_clearance_m": 0.006,
        "torso_lateral_sample_limit_m": float(torso_lateral_limit),
        "torso_axis_source": "shoulder_center_to_pelvis_joint",
    }
    return garment, mannequin, global_pairs, panel_offsets, panel_world, sorted(pin_indices), placement_frame, mannequin_frame_audit, garment_frame_audit


def add_cloth_simulation(garment, pin_indices):
    cloth = garment.modifiers.new("FITTED_cloth_sewing_simulation", "CLOTH")
    settings = cloth.settings
    settings.quality = 6
    settings.mass = 0.22
    settings.tension_stiffness = 22.0
    settings.compression_stiffness = 22.0
    settings.shear_stiffness = 8.0
    settings.bending_stiffness = 0.6
    settings.tension_damping = 10.0
    if hasattr(settings, "compression_damping"):
        settings.compression_damping = 10.0
    settings.shear_damping = 8.0
    settings.use_sewing_springs = True
    settings.sewing_force_max = 25.0
    pin_group = garment.vertex_groups.new(name="FITTED_shoulder_support")
    if pin_indices:
        pin_group.add(list(pin_indices), 1.0, "REPLACE")
    settings.vertex_group_mass = pin_group.name
    settings.pin_stiffness = 50.0
    collision = cloth.collision_settings
    collision.use_collision = True
    collision.distance_min = 0.006
    collision.collision_quality = 4
    collision.use_self_collision = True
    collision.self_distance_min = 0.004
    if hasattr(collision, "self_friction"):
        collision.self_friction = 8.0
    return cloth


def evaluated_vertices(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    coords = [tuple(v.co) for v in mesh.vertices]
    faces = [list(poly.vertices) for poly in mesh.polygons]
    evaluated.to_mesh_clear()
    return coords, faces


def validate_drape(garment, mannequin, pairs, base_vertices, base_faces):
    final_vertices, final_faces = evaluated_vertices(garment)
    seam_gaps = []
    for pair in pairs:
        gap = math.dist(final_vertices[pair["a"]], final_vertices[pair["b"]])
        seam_gaps.append((pair["name"], gap))

    face_edges = set()
    for face in base_faces:
        for i in range(len(face)):
            a, b = int(face[i]), int(face[(i + 1) % len(face)])
            face_edges.add(tuple(sorted((a, b))))
    spring_set = {tuple(sorted((p["a"], p["b"]))) for p in pairs}
    strains = []
    for a, b in face_edges:
        if (a, b) in spring_set:
            continue
        rest = math.dist(base_vertices[a], base_vertices[b])
        current = math.dist(final_vertices[a], final_vertices[b])
        if rest > 1e-7:
            strains.append(current / rest)
    max_strain = max(strains) if strains else 1.0
    min_strain = min(strains) if strains else 1.0
    p95_strain = _quantile(strains, 0.95) if strains else 1.0

    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(mannequin, depsgraph, epsilon=0.0)
    penetrations = []
    for index, point in enumerate(final_vertices):
        nearest = tree.find_nearest(Vector(point))
        if nearest is None:
            continue
        location, normal, _face_index, distance = nearest
        signed = (Vector(point) - location).dot(normal)
        if signed < -0.002:
            penetrations.append({"vertex": index, "depth_m": float(-signed)})

    report = {
        "seam_pair_count": len(pairs),
        "seam_gap_max_m": max((x[1] for x in seam_gaps), default=0.0),
        "seam_gap_mean_m": (sum(x[1] for x in seam_gaps) / len(seam_gaps)) if seam_gaps else 0.0,
        "seam_gaps_by_name": {
            name: max(gap for seam_name, gap in seam_gaps if seam_name == name)
            for name in sorted({name for name, _ in seam_gaps})
        },
        "edge_strain_max": float(max_strain),
        "edge_strain_min": float(min_strain),
        "edge_strain_p95": p95_strain,
        "penetrating_vertex_count": len(penetrations),
        "max_penetration_m": max((p["depth_m"] for p in penetrations), default=0.0),
        "garment_vertices": int(len(final_vertices)),
        "garment_faces": int(len(final_faces)),
        "criteria": {
            "seam_gap_max_m": 0.005,
            "edge_strain_max": 1.5,
            "edge_strain_min": 0.5,
            "penetration_tolerance_m": 0.002,
        },
        "status": "passed" if (
            max((x[1] for x in seam_gaps), default=0.0) <= 0.005
            and max_strain <= 1.5
            and min_strain >= 0.5
            and not penetrations
        ) else "failed",
    }
    return report, final_vertices, final_faces



def weld_sewn_panels(vertices, faces, pairs, max_gap_m=0.005):
    """Weld paired sewing-boundary vertices after the cloth solver closes seams."""
    parent = list(range(len(vertices)))

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    welded_pairs = 0
    skipped_pairs = 0
    for pair in pairs:
        a, b = int(pair["a"]), int(pair["b"])
        if math.dist(vertices[a], vertices[b]) <= max_gap_m:
            union(a, b)
            welded_pairs += 1
        else:
            skipped_pairs += 1

    groups = {}
    for index in range(len(vertices)):
        groups.setdefault(find(index), []).append(index)
    roots = sorted(groups, key=lambda root: min(groups[root]))
    remap = {}
    welded_vertices = []
    for new_index, root in enumerate(roots):
        members = groups[root]
        average = tuple(
            sum(float(vertices[index][axis]) for index in members) / len(members)
            for axis in range(3)
        )
        welded_vertices.append(average)
        for index in members:
            remap[index] = new_index

    welded_faces = []
    for face in faces:
        mapped = []
        for index in face:
            value = remap[int(index)]
            if not mapped or mapped[-1] != value:
                mapped.append(value)
        if len(mapped) > 1 and mapped[0] == mapped[-1]:
            mapped.pop()
        if len(set(mapped)) >= 3:
            welded_faces.append(mapped)

    # Count connected surface components and edge manifoldness after welding.
    face_parent = list(range(len(welded_vertices)))

    def face_find(value):
        while face_parent[value] != value:
            face_parent[value] = face_parent[face_parent[value]]
            value = face_parent[value]
        return value

    def face_union(a, b):
        ra, rb = face_find(a), face_find(b)
        if ra != rb:
            face_parent[rb] = ra

    edge_counts = {}
    used_vertices = set()
    for face in welded_faces:
        for index in face:
            used_vertices.add(index)
        for offset in range(len(face)):
            a = face[offset]
            b = face[(offset + 1) % len(face)]
            face_union(a, b)
            edge = tuple(sorted((a, b)))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    connected_components = len({face_find(index) for index in used_vertices})
    nonmanifold_edges = sum(count > 2 for count in edge_counts.values())
    boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
    boundary_adjacency = {}
    for a, b in boundary_edges:
        boundary_adjacency.setdefault(a, set()).add(b)
        boundary_adjacency.setdefault(b, set()).add(a)
    degree_issues = sum(len(neighbours) != 2 for neighbours in boundary_adjacency.values())
    boundary_components = 0
    visited = set()
    for start in boundary_adjacency:
        if start in visited:
            continue
        boundary_components += 1
        stack = [start]
        visited.add(start)
        while stack:
            current = stack.pop()
            for neighbour in boundary_adjacency[current]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    stack.append(neighbour)

    topology = {
        "weld_tolerance_m": max_gap_m,
        "seam_pairs_welded": welded_pairs,
        "seam_pairs_skipped": skipped_pairs,
        "vertex_count": len(welded_vertices),
        "face_count": len(welded_faces),
        "connected_component_count": connected_components,
        "boundary_loop_count": boundary_components,
        "boundary_edge_count": len(boundary_edges),
        "boundary_degree_issue_count": degree_issues,
        "nonmanifold_edge_count": nonmanifold_edges,
        "status": "passed" if (
            skipped_pairs == 0
            and connected_components == 1
            and boundary_components == 4
            and degree_issues == 0
            and nonmanifold_edges == 0
        ) else "failed",
    }
    return welded_vertices, welded_faces, topology


def render_views(garment, mannequin, output_dir, placement_frame):
    scene = bpy.context.scene
    objects = [garment, mannequin]
    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    low = Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners)))
    high = Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners)))
    centre = (low + high) * 0.5
    span = high - low
    extent = max(span.x, span.y, span.z, 0.8)

    scene.render.engine = "BLENDER_EEVEE_NEXT" if hasattr(scene, "eevee_next") else "BLENDER_EEVEE"
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = -0.5
    scene.world.color = (0.08, 0.08, 0.08)

    torso_up = Vector(placement_frame["torso_axis"]).normalized()
    front_axis = Vector(placement_frame["depth_axis"]).normalized()
    shoulder_axis = Vector(placement_frame["shoulder_axis"]).normalized()

    def aim(obj, target, up_axis):
        direction = (Vector(target) - obj.location).normalized()
        local_z = -direction
        local_x = up_axis.cross(local_z)
        if local_x.length < 1e-8:
            local_x = shoulder_axis.copy()
        local_x.normalize()
        local_y = local_z.cross(local_x).normalized()
        rotation = Matrix((local_x, local_y, local_z)).transposed()
        obj.rotation_euler = rotation.to_quaternion().to_euler()

    for direction, energy, size in (
        ((front_axis + torso_up * 0.25).normalized(), 450, extent),
        ((-front_axis + torso_up * 0.25).normalized(), 300, extent),
        ((shoulder_axis + torso_up * 0.25).normalized(), 350, extent),
    ):
        bpy.ops.object.light_add(type="AREA", location=centre + direction * extent)
        light = bpy.context.object
        light.data.energy = energy
        light.data.shape = "DISK"
        light.data.size = size
        aim(light, centre, torso_up)

    directions = {
        "front": front_axis,
        "back": -front_axis,
        "side": shoulder_axis,
        "three-quarter": (front_axis * 0.76 + shoulder_axis * 0.65).normalized(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, direction in directions.items():
        bpy.ops.object.camera_add(location=centre + direction * extent * 2.5)
        camera = bpy.context.object
        camera.name = "FITTED_camera_" + name.replace("-", "_")
        aim(camera, centre, torso_up)
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = extent * 1.15
        camera.data.clip_start = 0.001
        camera.data.clip_end = extent * 10
        scene.camera = camera
        scene.render.filepath = str((output_dir / f"four-panel-drape-{name}.png").resolve())
        bpy.ops.render.render(write_still=True)


def write_obj(path, vertices, faces):
    with Path(path).open("w", encoding="utf-8") as stream:
        stream.write("# FITTED four-panel cloth-simulated garment\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for face in faces:
            stream.write("f " + " ".join(str(int(i) + 1) for i in face) + "\n")


def main():
    global MANNEQUIN_PATH
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) not in (4, 5):
        raise RuntimeError("Expected pattern.json, mannequin.obj, metadata.json, output directory and optional schema-positioned-panels.json.")
    pattern_path, mannequin_path, metadata_path, output_dir = (
        Path(value).resolve() for value in argv[:4]
    )
    positioned_path = Path(argv[4]).resolve() if len(argv) == 5 else None
    positioned_panels = None
    if positioned_path is not None:
        positioned_panels = json.loads(positioned_path.read_text(encoding="utf-8"))
        if positioned_panels.get("status") != "positioned":
            raise RuntimeError("Blender refuses incomplete schema-positioned panel data.")
    MANNEQUIN_PATH = mannequin_path
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = json.loads(pattern_path.read_text(encoding="utf-8"))
    if pattern.get("panel_count") != 4 or len(pattern.get("panels", [])) != 4:
        raise RuntimeError("Four-panel drape requires exactly front, back and two sleeve patterns.")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    mannequin_vertices = read_obj_vertices(mannequin_path)
    joints = physical_joints(metadata_path, mannequin_vertices)
    (
        garment, mannequin, pairs, offsets, panel_world, pin_indices,
        placement_frame, mannequin_frame_audit, garment_frame_audit,
    ) = orient_panels(
        pattern, mannequin_vertices, joints, positioned_panels=positioned_panels
    )
    base_vertices = [tuple(v.co) for v in garment.data.vertices]
    base_faces = [list(poly.vertices) for poly in garment.data.polygons]
    # Blender's sewing springs are loose mesh edges connecting corresponding
    # vertices; no artificial face strips are added between separate panels.
    cloth = add_cloth_simulation(garment, pin_indices)

    scene = bpy.context.scene
    torso_up = Vector(placement_frame["torso_axis"]).normalized()
    scene.gravity = tuple(-torso_up * 9.81)
    scene.frame_start = 1
    scene.frame_end = 60
    scene.render.fps = 24
    scene.frame_set(1)
    for frame in range(2, scene.frame_end + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()

    report, final_vertices, final_faces = validate_drape(
        garment, mannequin, pairs, base_vertices, base_faces
    )
    welded_vertices, welded_faces, topology = weld_sewn_panels(
        final_vertices, final_faces, pairs, max_gap_m=0.005
    )
    report["welded_topology"] = topology
    report["status"] = "passed" if report["status"] == "passed" and topology["status"] == "passed" else "failed"
    report.update({
        "method": "schema_anchor_pair_panel_positioning_with_regional_anatomical_depth_and_cloth_drape",
        "panels": [p["name"] for p in pattern["panels"]],
        "schema_positioning_consumed": positioned_panels is not None,
        "schema_positioning_method": positioned_panels.get("position_method") if positioned_panels else None,
        "schema_panel_anchor_diagnostics": positioned_panels.get("panel_diagnostics") if positioned_panels else None,
        "sewing_springs": len(pairs),
        "cloth_settings": {
            "quality": cloth.settings.quality,
            "mass": cloth.settings.mass,
            "tension_stiffness": cloth.settings.tension_stiffness,
            "compression_stiffness": cloth.settings.compression_stiffness,
            "shear_stiffness": cloth.settings.shear_stiffness,
            "bending_stiffness": cloth.settings.bending_stiffness,
            "sewing_force_max": cloth.settings.sewing_force_max,
            "body_collision": True,
            "self_collision": True,
        },
        "pattern_measurements_mm": pattern["derived_measurements_mm"],
        "measurement_sources": pattern["measurement_sources"],
        "warnings": pattern["warnings"],
        "mannequin_fitted": False,
        "draped_on_mannequin": True,
        "shoulder_support_pin_count": len(pin_indices),
        "anatomical_placement_frame": placement_frame,
        "mannequin_coordinate_frame_audit": mannequin_frame_audit,
        "garment_coordinate_frame_audit": garment_frame_audit,
        "coordinate_frame_contract": {
            "coordinate_system": "physical_mannequin_obj_world",
            "mannequin_world_vertices": "identical_to_source_obj_vertices",
            "garment_world_vertices": "identical_to_registered_physical_frame_vertices",
            "mannequin_object_transform": "identity",
            "garment_object_transform": "identity",
            "status": "passed" if (
                mannequin_frame_audit.get("status") == "passed"
                and garment_frame_audit.get("status") == "passed"
            ) else "failed",
        },
        "depth_method": "per_vertex_front_back_mannequin_bvh_surface_projection_with_6mm_visual_clearance",
    })
    write_obj(output_dir / "four-panel-draped-garment.obj", welded_vertices, welded_faces)
    (output_dir / "four-panel-drape-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    render_views(garment, mannequin, output_dir, placement_frame)
    bpy.ops.wm.save_as_mainfile(filepath=str((output_dir / "four-panel-drape.blend").resolve()))
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise RuntimeError("Four-panel cloth validation failed; inspect report and rendered views.")


if __name__ == "__main__":
    main()
