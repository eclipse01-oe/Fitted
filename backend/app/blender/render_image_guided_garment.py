"""Render front, side and rear views of the image-guided garment on its mannequin."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", required=True)
    parser.add_argument("--output-dir", required=True)
    args, _ = parser.parse_known_args(
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    )
    return args


def world_bounds(objects):
    points = [
        obj.matrix_world @ Vector(corner)
        for obj in objects
        for corner in obj.bound_box
    ]
    if not points:
        raise RuntimeError("No visible mesh bounds available for diagnostic render.")
    minimum = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    maximum = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    return minimum, maximum


def aim_camera(camera, target):
    """Aim the camera with an explicit Y-up basis for every view direction."""
    direction = (target - camera.location).normalized()
    world_up = Vector((0.0, 1.0, 0.0))
    right = direction.cross(world_up)
    if right.length < 1e-8:
        world_up = Vector((0.0, 0.0, 1.0))
        right = direction.cross(world_up)
    right.normalize()
    camera_up = right.cross(direction).normalized()
    rotation = Matrix((right, camera_up, -direction)).transposed()
    camera.rotation_euler = rotation.to_euler()


def set_preview_material(obj, name, color, roughness=0.82):
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader:
        shader.inputs["Base Color"].default_value = (*color, 1.0)
        shader.inputs["Roughness"].default_value = roughness
    obj.data.materials.clear()
    obj.data.materials.append(material)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))

    garment = bpy.data.objects.get("FITTED_ImageGuided_Garment")
    mannequin = bpy.data.objects.get("FITTED_Physical_Mannequin")
    if garment is None or mannequin is None:
        raise RuntimeError(
            "Expected FITTED_ImageGuided_Garment and FITTED_Physical_Mannequin "
            "objects in the saved Blender scene."
        )

    garment.hide_render = False
    mannequin.hide_render = False
    garment.hide_set(False)
    mannequin.hide_set(False)
    mannequin.display_type = "TEXTURED"

    # Explicit preview materials prevent the garment/mannequin from blending
    # into the world or inheriting unusable materials from the source scene.
    set_preview_material(mannequin, "FITTED_Diagnostic_Mannequin", (0.24, 0.31, 0.39))
    set_preview_material(garment, "FITTED_Diagnostic_Garment", (0.78, 0.20, 0.075))

    render_objects = [garment, mannequin]
    minimum, maximum = world_bounds(render_objects)
    target = (minimum + maximum) * 0.5
    dimensions = maximum - minimum
    max_dimension = max(dimensions.x, dimensions.y, dimensions.z)
    if max_dimension <= 0:
        raise RuntimeError("Invalid garment/mannequin bounds.")

    scene = bpy.context.scene
    # Saved assembly scenes may contain a default Cube or stale preview objects.
    # Hide everything except the mannequin and garment before adding render rig.
    for obj in scene.objects:
        if obj not in (garment, mannequin):
            obj.hide_render = True

    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.render.image_settings.color_mode = "RGBA"

    # Set both legacy and node-based world backgrounds. world.color alone is
    # ignored when the World shader nodes are enabled.
    world = scene.world or bpy.data.worlds.new("FITTED_Diagnostic_World")
    scene.world = world
    world.color = (0.025, 0.025, 0.025)
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (0.025, 0.025, 0.025, 1.0)
        background.inputs["Strength"].default_value = 0.8

    camera_data = bpy.data.cameras.new("FITTED_Diagnostic_Camera")
    camera = bpy.data.objects.new("FITTED_Diagnostic_Camera", camera_data)
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(max_dimension * 1.28, 1.25)
    scene.camera = camera

    light_data = bpy.data.lights.new("FITTED_Diagnostic_Key", type="AREA")
    light = bpy.data.objects.new("FITTED_Diagnostic_Key", light_data)
    scene.collection.objects.link(light)
    light.location = target + Vector((2.5, 2.8, 3.5))
    light.data.energy = 1600
    light.data.shape = "DISK"
    light.data.size = max_dimension * 1.2
    aim_camera(light, target)

    # FITTED uses Y-up coordinates; +Z is the front of the mannequin.
    views = {
        "front": Vector((0.0, 0.0, 1.0)),
        "side": Vector((1.0, 0.0, 0.0)),
        "rear": Vector((0.0, 0.0, -1.0)),
    }
    for name, direction in views.items():
        camera.location = target + direction * max_dimension * 2.8
        aim_camera(camera, target)
        scene.render.filepath = str(output_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        output = Path(scene.render.filepath)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"Blender did not produce {output}")
        image = bpy.data.images.load(str(output), check_existing=False)
        pixels = list(image.pixels)
        image_size = len(pixels)
        if not image_size or max(pixels) - min(pixels) < 0.05:
            raise RuntimeError(f"Diagnostic render is visually uniform: {output}")
        bpy.data.images.remove(image)

    print(f"FITTED_IMAGE_GUIDED_RENDERS={output_dir}")


if __name__ == "__main__":
    main()
