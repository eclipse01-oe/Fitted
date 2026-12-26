"""Render front, side and rear views of the image-guided garment on its mannequin."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector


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
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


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
    mannequin.display_type = "TEXTURED"
    render_objects = [garment, mannequin]
    minimum, maximum = world_bounds(render_objects)
    target = (minimum + maximum) * 0.5
    dimensions = maximum - minimum
    max_dimension = max(dimensions.x, dimensions.y, dimensions.z)
    if max_dimension <= 0:
        raise RuntimeError("Invalid garment/mannequin bounds.")

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.render.image_settings.color_mode = "RGBA"
    scene.world.color = (0.055, 0.055, 0.055)

    camera_data = bpy.data.cameras.new("FITTED_Diagnostic_Camera")
    camera = bpy.data.objects.new("FITTED_Diagnostic_Camera", camera_data)
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(max_dimension * 1.28, 1.9)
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

    print(f"FITTED_IMAGE_GUIDED_RENDERS={output_dir}")


if __name__ == "__main__":
    main()
