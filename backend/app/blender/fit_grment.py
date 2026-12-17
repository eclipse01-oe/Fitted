"""
Relax an already fitted 3D garment against its physical mannequin using
Blender cloth physics.

The mannequin and garment must use metres and FITTED's body coordinate
convention: Y is vertical, the head is at maximum Y, and gravity points
toward negative Y.

Must be run inside Blender's Python interpreter, not the regular backend
interpreter.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy


def parse_args() -> argparse.Namespace:
    argv = (
        sys.argv[sys.argv.index("--") + 1:]
        if "--" in sys.argv
        else []
    )

    parser = argparse.ArgumentParser(
        description=(
            "Drape an already fitted garment onto its mannequin "
            "using Blender cloth physics."
        )
    )
    parser.add_argument(
        "--mannequin",
        required=True,
        help="Path to the physical mannequin OBJ (metres).",
    )
    parser.add_argument(
        "--garment",
        required=True,
        help="Path to the already placed 3D garment OBJ (metres).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Where to write the final draped garment OBJ.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=8,
        help=(
            "Simulation frames to run before baking the result into "
            "static geometry. This is a gentle relaxation pass."
        ),
    )
    parser.add_argument(
        "--collision-distance",
        type=float,
        default=0.006,
        help="Minimum garment-to-body collision distance in metres.",
    )
    parser.add_argument(
        "--gravity",
        type=float,
        default=0.05,
        help=(
            "Fraction of normal Earth gravity used for the relaxation "
            "pass. Gravity follows positive Y in FITTED's coordinate system."
        ),
    )
    collision_group = parser.add_mutually_exclusive_group()
    collision_group.add_argument(
        "--self-collision",
        dest="self_collision",
        action="store_true",
        help="Enable cloth self-collision.",
    )
    collision_group.add_argument(
        "--no-self-collision",
        dest="self_collision",
        action="store_false",
        help="Disable cloth self-collision (the default).",
    )
    parser.set_defaults(self_collision=False)
    parser.add_argument(
        "--pin-percentile",
        type=float,
        default=0.12,
        help=(
            "Fraction (0-1) of garment vertices at the shoulder/collar "
            "end to pin. Set to 0 to disable pinning."
        ),
    )
    parser.add_argument(
        "--pin-axis",
        choices=["X", "Y", "Z"],
        default="Y",
        help="Vertical axis used to identify the shoulder/collar end.",
    )
    parser.add_argument(
        "--pin-direction",
        choices=["min", "max"],
        default="max",
        help="Which end of the vertical axis contains the shoulders/head.",
    )

    args = parser.parse_args(argv)

    if args.frames < 1:
        parser.error("--frames must be at least 1.")
    if args.collision_distance <= 0:
        parser.error("--collision-distance must be greater than zero.")
    if args.gravity < 0:
        parser.error("--gravity cannot be negative.")
    if not 0 <= args.pin_percentile <= 1:
        parser.error("--pin-percentile must be between 0 and 1.")

    return args


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_obj(path: str, name: str) -> "bpy.types.Object":
    obj_path = Path(path)
    if not obj_path.is_file():
        raise FileNotFoundError(f"OBJ not found: {obj_path}")

    bpy.ops.object.select_all(action="DESELECT")

    if bpy.app.version >= (4, 0, 0):
        bpy.ops.wm.obj_import(
            filepath=str(obj_path),
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
    else:
        try:
            bpy.ops.import_scene.obj(filepath=str(obj_path))
        except AttributeError:
            bpy.ops.preferences.addon_enable(module="io_scene_obj")
            bpy.ops.import_scene.obj(filepath=str(obj_path))

    imported = list(bpy.context.selected_objects)
    if not imported:
        raise RuntimeError(f"Blender imported nothing from: {obj_path}")

    obj = imported[0]
    obj.name = name
    return obj


def activate_only(obj: "bpy.types.Object") -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def setup_collision(mannequin: "bpy.types.Object") -> None:
    activate_only(mannequin)
    bpy.ops.object.modifier_add(type="COLLISION")

    mannequin.collision.thickness_outer = 0.001
    mannequin.collision.thickness_inner = 0.02
    mannequin.collision.damping = 0.5


def create_pin_group(
    garment: "bpy.types.Object",
    axis: str,
    direction: str,
    percentile: float,
) -> str | None:
    """Pin the shoulder/collar end so the relaxed cloth stays anchored."""
    if percentile == 0.0:
        return None

    axis_index = {"X": 0, "Y": 1, "Z": 2}[axis]
    mesh = garment.data
    values = sorted(vertex.co[axis_index] for vertex in mesh.vertices)

    if not values:
        return None

    cutoff_index = max(1, int(len(values) * percentile))
    threshold = (
        values[cutoff_index - 1]
        if direction == "min"
        else values[-cutoff_index]
    )

    group = garment.vertex_groups.new(name="Pin")
    for vertex in mesh.vertices:
        value = vertex.co[axis_index]
        is_pinned = (
            value <= threshold
            if direction == "min"
            else value >= threshold
        )
        if is_pinned:
            group.add([vertex.index], 1.0, "REPLACE")

    return group.name


def setup_cloth(
    garment: "bpy.types.Object",
    collision_distance: float,
    self_collision: bool,
    pin_group_name: str | None,
) -> None:
    activate_only(garment)
    bpy.ops.object.modifier_add(type="CLOTH")

    cloth = garment.modifiers["Cloth"]
    settings = cloth.settings
    collision = cloth.collision_settings

    # The garment is already positioned by the preceding fit stage.
    # Cloth physics is only a gentle relaxation/collision pass.
    settings.quality = 6
    settings.mass = 0.3
    settings.tension_stiffness = 25
    settings.compression_stiffness = 25
    settings.shear_stiffness = 12
    settings.bending_stiffness = 8
    settings.use_pressure = False

    if pin_group_name:
        settings.vertex_group_mass = pin_group_name
        settings.pin_stiffness = 1.0

    collision.use_collision = True
    collision.distance_min = collision_distance
    collision.use_self_collision = self_collision
    collision.self_distance_min = collision_distance / 2.0


def bake_and_apply(
    garment: "bpy.types.Object",
    frames: int,
    gravity_scale: float,
) -> None:
    scene = bpy.context.scene
    # FITTED's mannequin is Y-up with the head at maximum Y and feet at
    # minimum Y. Negative Y therefore points from shoulders toward feet.
    scene.gravity = (0.0, -9.81 * gravity_scale, 0.0)
    scene.frame_start = 1
    scene.frame_end = frames

    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)

    activate_only(garment)
    bpy.ops.object.modifier_apply(modifier="Cloth")


def export_obj(
    garment: "bpy.types.Object",
    output_path: str,
) -> None:
    """Write the Y-up garment geometry without exporter axis conversion."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated_obj = garment.evaluated_get(depsgraph)
    mesh = evaluated_obj.to_mesh(
        preserve_all_data_layers=True,
        depsgraph=depsgraph,
    )

    try:
        with destination.open("w", encoding="utf-8", newline="\\n") as output:
            output.write("# FITTED OBJ - metres, Y-up, world-space coordinates\\n")
            output.write(f"o {garment.name}\\n")

            for vertex in mesh.vertices:
                point = evaluated_obj.matrix_world @ vertex.co
                output.write(
                    f"v {point.x:.9f} {point.y:.9f} {point.z:.9f}\\n"
                )

            for polygon in mesh.polygons:
                indices = " ".join(str(index + 1) for index in polygon.vertices)
                output.write(f"f {indices}\\n")
    finally:
        evaluated_obj.to_mesh_clear()

def clean_mesh(
    obj: "bpy.types.Object",
    merge_distance: float = 1e-5,
) -> None:
    """
    Remove duplicate/near-duplicate seam vertices and degenerate faces
    before cloth springs are created.
    """
    if obj.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    activate_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")

    if bpy.app.version >= (4, 0, 0):
        bpy.ops.mesh.merge_by_distance(distance=merge_distance)
    else:
        bpy.ops.mesh.remove_doubles(threshold=merge_distance)

    bpy.ops.mesh.dissolve_degenerate()
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def main() -> None:
    args = parse_args()
    reset_scene()

    mannequin = import_obj(args.mannequin, "mannequin")
    garment = import_obj(args.garment, "garment")

    clean_mesh(garment)
    setup_collision(mannequin)

    pin_group_name = create_pin_group(
        garment,
        axis=args.pin_axis,
        direction=args.pin_direction,
        percentile=args.pin_percentile,
    )

    setup_cloth(
        garment,
        collision_distance=args.collision_distance,
        self_collision=args.self_collision,
        pin_group_name=pin_group_name,
    )

    bake_and_apply(
        garment,
        frames=args.frames,
        gravity_scale=args.gravity,
    )

    export_obj(garment, args.output)

    print(f"Draped garment exported to: {args.output}")
    if pin_group_name:
        print(
            f"Pinned {args.pin_percentile:.0%} of vertices "
            f"(axis={args.pin_axis}, direction={args.pin_direction})"
        )


if __name__ == "__main__":
    main()
