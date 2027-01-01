"""Render an OBJ mesh to a PNG using Blender in background mode."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("obj", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texture", type=Path)
    parser.add_argument("--mannequin", type=Path)
    args = parser.parse_args(argv)
    if not args.obj.is_file():
        raise FileNotFoundError(args.obj)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.wm.obj_import(filepath=str(args.obj))

    garment_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not garment_objects:
        raise RuntimeError(f"No mesh objects imported from {args.obj}")

    for obj in garment_objects:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        if bm.faces:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    mannequin_objects = []
    if args.mannequin:
        if not args.mannequin.is_file():
            raise FileNotFoundError(args.mannequin)
        bpy.ops.wm.obj_import(filepath=str(args.mannequin))
        mannequin_objects = [
            obj for obj in bpy.context.scene.objects
            if obj.type == "MESH" and obj not in garment_objects
        ]
        if not mannequin_objects:
            raise RuntimeError(f"No mannequin mesh imported from {args.mannequin}")
        for obj in mannequin_objects:
            wire = obj.modifiers.new("FITTED mannequin surface reference", "WIREFRAME")
            wire.thickness = 0.0018
            wire.use_replace = True

    bpy.context.view_layer.update()
    all_mesh_objects = garment_objects + mannequin_objects
    corners = [obj.matrix_world @ Vector(corner) for obj in all_mesh_objects for corner in obj.bound_box]
    minimum = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    maximum = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = (minimum + maximum) * 0.5
    span = maximum - minimum
    extent = max(span.x, span.y, span.z, 1.0)

    material = bpy.data.materials.new("FITTED_preview_material")
    material.diffuse_color = (0.65, 0.65, 0.65, 1.0)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.65, 0.65, 0.65, 1.0)
        if args.texture and args.texture.is_file():
            image = bpy.data.images.load(str(args.texture.resolve()), check_existing=True)
            texture = material.node_tree.nodes.new("ShaderNodeTexImage")
            texture.image = image
            material.node_tree.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
            if "Alpha" in bsdf.inputs:
                material.node_tree.links.new(texture.outputs["Alpha"], bsdf.inputs["Alpha"])
        bsdf.inputs["Roughness"].default_value = 0.58
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (0.025, 0.06, 0.11, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 0.35
    for obj in garment_objects:
        obj.data.materials.clear()
        obj.data.materials.append(material)

    mannequin_material = bpy.data.materials.new("FITTED_mannequin_wire_reference")
    mannequin_material.diffuse_color = (0.12, 0.16, 0.20, 1.0)
    mannequin_material.use_nodes = True
    mannequin_bsdf = mannequin_material.node_tree.nodes.get("Principled BSDF")
    if mannequin_bsdf:
        mannequin_bsdf.inputs["Base Color"].default_value = (0.12, 0.16, 0.20, 1.0)
        mannequin_bsdf.inputs["Roughness"].default_value = 0.9
    for obj in mannequin_objects:
        obj.data.materials.clear()
        obj.data.materials.append(mannequin_material)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if hasattr(scene, "eevee_next") else "BLENDER_EEVEE"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 32
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.world.use_nodes = True
    world_background = scene.world.node_tree.nodes.get("Background")
    if world_background:
        world_background.inputs["Color"].default_value = (0.16, 0.16, 0.16, 1.0)
        world_background.inputs["Strength"].default_value = 0.8
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 1.0
    scene.view_settings.gamma = 1.0

    def aim(obj, point, up_axis="Y"):
        obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", up_axis).to_euler()

    # FITTED mannequin world is X-right, Y-up, Z-depth. The OBJ importer keeps
    # these coordinates, so front/back views look along +/-Z.
    view_directions = {
        "front": Vector((0.0, 0.0, 1.0)),
        "back": Vector((0.0, 0.0, -1.0)),
        "side": Vector((1.0, 0.0, 0.0)),
        "three-quarter": Vector((0.65, 0.0, 0.76)).normalized(),
    }

    for location, energy, size in [
        (center + Vector((extent, -extent, extent)), 4200, extent * 1.2),
        (center + Vector((-extent, -extent, -extent * 0.3)), 2600, extent),
        (center + Vector((0, extent, extent * 0.8)), 3200, extent),
    ]:
        bpy.ops.object.light_add(type="AREA", location=location)
        light = bpy.context.object
        light.data.energy = energy
        light.data.shape = "DISK"
        light.data.size = size
        aim(light, center)

    scene.render.filepath = str(args.output.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for view_name, direction in view_directions.items():
        bpy.ops.object.camera_add(location=center + direction * extent * 2.5)
        camera = bpy.context.object
        camera.name = f"FITTED_{view_name.replace('-', '_')}_camera"
        # Blender cameras look along local -Z and use local +Y as up.
        # Passing local Z as the up axis can roll opposite-side views 180 degrees.
        aim(camera, center, up_axis="Y")
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = extent * 1.1
        camera.data.clip_start = max(extent * 0.001, 0.001)
        camera.data.clip_end = extent * 10.0
        scene.camera = camera
        output_path = args.output if view_name == "front" else args.output.with_name(
            f"{args.output.stem}-{view_name}{args.output.suffix}"
        )
        scene.render.filepath = str(output_path.resolve())
        bpy.ops.render.render(write_still=True)

    blend_path = args.output.with_suffix(".blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))
    print(f"Rendered {len(view_directions)} views for {args.obj}; saved Blender scene -> {blend_path}")


if __name__ == "__main__":
    main()
