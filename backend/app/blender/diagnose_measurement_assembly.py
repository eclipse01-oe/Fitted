"""Inspect the mapped FITTED measurement garment without changing its geometry.

Run after assemble_mens_xl_shirt.py has saved the initial, non-simulated .blend.
The script uses the persistent fitted_panel_id and fitted_pattern_xy vertex
attributes to split panels, measure boundary distortion, and render each panel.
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


PANEL_NAMES = {
    0: "front_bodice",
    1: "back_bodice",
    2: "left_sleeve",
    3: "right_sleeve",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", required=True)
    parser.add_argument("--output-dir", required=True)
    args, _ = parser.parse_known_args(
        sys.argv[sys.argv.index("--") + 1:]
        if "--" in sys.argv else []
    )
    return args


def attr_values(mesh, name):
    attribute = mesh.attributes.get(name)
    if attribute is None:
        raise RuntimeError(
            f"Required mesh attribute '{name}' is missing. "
            f"Available attributes: {[item.name for item in mesh.attributes]}"
        )
    if attribute.domain != "POINT":
        raise RuntimeError(f"Attribute '{name}' must use POINT domain.")
    if attribute.data_type == "INT":
        return [item.value for item in attribute.data]
    if attribute.data_type == "FLOAT_VECTOR":
        return [tuple(item.vector) for item in attribute.data]
    raise RuntimeError(
        f"Unexpected type for '{name}': {attribute.data_type}"
    )


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))

    garment = next(
        (obj for obj in bpy.data.objects
         if obj.type == "MESH" and obj.name.startswith("FITTED_")),
        None,
    )
    if garment is None:
        raise RuntimeError("Could not find the assembled FITTED garment mesh.")

    panel_ids = attr_values(garment.data, "fitted_panel_id")
    pattern_xy = attr_values(garment.data, "fitted_pattern_xy")
    if len(panel_ids) != len(garment.data.vertices):
        raise RuntimeError("Panel ID count does not match garment vertices.")
    if len(pattern_xy) != len(garment.data.vertices):
        raise RuntimeError("Pattern coordinate count does not match garment vertices.")

    scene = bpy.context.scene
    original_render_path = scene.render.filepath
    original_resolution_percentage = scene.render.resolution_percentage
    garment.hide_render = True

    report = {
        "source_blend": str(Path(args.blend)),
        "garment_object": garment.name,
        "total_vertices": len(garment.data.vertices),
        "total_faces": len(garment.data.polygons),
        "panels": [],
    }

    for panel_id, panel_name in PANEL_NAMES.items():
        source_indices = {
            index for index, value in enumerate(panel_ids)
            if value == panel_id
        }
        faces = [
            polygon for polygon in garment.data.polygons
            if all(index in source_indices for index in polygon.vertices)
        ]
        if not source_indices or not faces:
            raise RuntimeError(
                f"Panel {panel_name} (id={panel_id}) has no vertices or faces."
            )

        ordered_indices = sorted(source_indices)
        local_index = {source: local for local, source in enumerate(ordered_indices)}
        vertices = [
            tuple(garment.data.vertices[index].co)
            for index in ordered_indices
        ]
        polygons = [
            [local_index[index] for index in polygon.vertices]
            for polygon in faces
        ]

        mesh = bpy.data.meshes.new(f"DIAG_{panel_name}_Mesh")
        mesh.from_pydata(vertices, [], polygons)
        mesh.update()
        panel_obj = bpy.data.objects.new(f"DIAG_{panel_name}", mesh)
        scene.collection.objects.link(panel_obj)
        panel_obj.matrix_world = garment.matrix_world.copy()
        for material in garment.data.materials:
            mesh.materials.append(material)

        world_points = [
            garment.matrix_world @ Vector(point)
            for point in vertices
        ]
        mins = [min(point[axis] for point in world_points) for axis in range(3)]
        maxs = [max(point[axis] for point in world_points) for axis in range(3)]

        # Compare each mapped panel's boundary edge length with its original
        # 2D pattern-space length. This isolates distortion introduced by
        # placement from the panel's original 2D pattern dimensions.
        bm = bmesh.new()
        bm.from_mesh(mesh)
        boundary_ratios = []
        zero_pattern_edges = 0
        zero_world_edges = 0
        collapsed_boundary_edges = []
        extreme_boundary_edges = []
        for edge in bm.edges:
            if not edge.is_boundary:
                continue
            source_a = ordered_indices[edge.verts[0].index]
            source_b = ordered_indices[edge.verts[1].index]
            xy_a = Vector(pattern_xy[source_a][:2])
            xy_b = Vector(pattern_xy[source_b][:2])
            pattern_length_mm = (xy_b - xy_a).length
            world_a = garment.matrix_world @ edge.verts[0].co
            world_b = garment.matrix_world @ edge.verts[1].co
            world_length_m = (world_a - world_b).length
            if pattern_length_mm <= 1e-8:
                zero_pattern_edges += 1
                continue
            if world_length_m <= 1e-9:
                zero_world_edges += 1
                collapsed_boundary_edges.append({
                    "pattern_a_mm": list(xy_a),
                    "pattern_b_mm": list(xy_b),
                    "pattern_length_mm": pattern_length_mm,
                    "world_a_m": list(world_a),
                    "world_b_m": list(world_b),
                })
                continue

            # Pattern coordinates are millimetres; Blender scene
            # coordinates are metres. Normalize before comparing lengths.
            ratio = (world_length_m * 1000.0) / pattern_length_mm
            boundary_ratios.append(ratio)
            if ratio < 0.5 or ratio > 2.0:
                extreme_boundary_edges.append({
                    "ratio_world_mm_to_pattern_mm": ratio,
                    "pattern_a_mm": list(xy_a),
                    "pattern_b_mm": list(xy_b),
                    "pattern_length_mm": pattern_length_mm,
                    "world_length_mm": world_length_m * 1000.0,
                    "world_a_m": list(world_a),
                    "world_b_m": list(world_b),
                })
        bm.free()

        boundary_ratios.sort()
        def percentile(values, fraction):
            if not values:
                return None
            return values[min(len(values) - 1, int((len(values) - 1) * fraction))]

        panel_report = {
            "name": panel_name,
            "panel_id": panel_id,
            "vertices": len(source_indices),
            "faces": len(faces),
            "world_bounds_m": {
                "min": mins,
                "max": maxs,
                "size": [maxs[i] - mins[i] for i in range(3)],
            },
            "boundary_edge_length_ratio_world_mm_to_pattern_mm": {
                "count": len(boundary_ratios),
                "min": min(boundary_ratios) if boundary_ratios else None,
                "p10": percentile(boundary_ratios, 0.10),
                "median": percentile(boundary_ratios, 0.50),
                "p90": percentile(boundary_ratios, 0.90),
                "max": max(boundary_ratios) if boundary_ratios else None,
                "zero_pattern_length_edges": zero_pattern_edges,
                "zero_world_length_edges": zero_world_edges,
                "collapsed_boundary_edges": collapsed_boundary_edges,
                "extreme_boundary_edges": extreme_boundary_edges,
            },
            "render": str(output_dir / f"{panel_name}.png"),
        }
        report["panels"].append(panel_report)

        # Render one isolated panel using the original assembly camera.
        for obj in bpy.data.objects:
            if obj.type == "MESH" and obj != panel_obj:
                obj.hide_render = True
        panel_obj.hide_render = False
        scene.render.filepath = panel_report["render"]
        bpy.ops.render.render(write_still=True)
        panel_obj.hide_render = True

    scene.render.filepath = original_render_path
    scene.render.resolution_percentage = original_resolution_percentage
    report_path = output_dir / "measurement_assembly_diagnostics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"FITTED_PANEL_DIAGNOSTICS={report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
