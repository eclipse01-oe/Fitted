"""
Drape a TPS-fitted garment onto its mannequin using Blender's cloth
physics, to resolve interpenetration and flat/"shield" distortion
that a static vertex-snap can't reliably fix (no real collision
mesh, no true surface normals).

Must be run inside Blender's own Python interpreter -- `bpy` is not
importable from the regular app/ FastAPI process.

Usage (headless, no display -- required inside a container):

    blender --background --python app/blender/fit_grment.py -- \
        --mannequin image/blender/{uuid}.obj \
        --garment image/garments/fitted/shirt_fitted_3d.obj \
        --output image/garments/fitted/shirt_draped_3d.obj

Everything after `--` is this script's own argv; Blender consumes
everything before it.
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
            "Drape a fitted garment onto a mannequin using "
            "Blender's cloth physics."
        )
    )
    parser.add_argument(
        "--mannequin",
        required=True,
        help="Path to the mannequin OBJ (collision body).",
    )
    parser.add_argument(
        "--garment",
        required=True,
        help=(
            "Path to the TPS-fitted garment OBJ "
            "(output of GarmentPipeline.fit())."
        ),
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
            "Simulation frames to run before baking the result "
            "into static geometry. This is a relaxation pass, not "
            "a drop simulation -- the garment is already correctly "
            "positioned by the fitted geometry, so this should only "
            "need to settle briefly. Increase only if it still visibly "
            "penetrates the body at the last frame."
        ),
    )
    parser.add_argument(
        "--collision-distance",
        type=float,
        default=0.006,
        help=(
            "Minimum distance (m) the solver keeps between "
            "garment and body -- acts like fabric thickness / "
            "ease. Matches the surface_clearance used earlier in "
            "the Python fitting pipeline."
        ),
    )
    parser.add_argument(
        "--gravity",
        type=float,
        default=0.05,
        help=(
            "Scale on scene gravity (1.0 = normal Earth gravity). "
            "Kept very low by default: this is a settle/relax pass "
            "on an already-correctly-placed garment, not a drop "
            "simulation. Raising this will make the garment sag "
            "and can distort the fitted shape."
        ),
    )
    collision_group = parser.add_mutually_exclusive_group()

    collision_group.add_argument(
        "--self-collision",
        dest="self_collision",
        action="store_true",
        help=(
            "Enable cloth self-collision. It is disabled by default because "
            "the front/back panels are sewn along narrow boundary seams and "
            "self-collision can introduce small surface ripples during the "
            "gentle relaxation pass."
        ),
    )

    collision_group.add_argument(
        "--no-self-collision",
        dest="self_collision",
        action="store_false",
        help="Keep the default of disabling cloth self-collision.",
    )

    parser.set_defaults(
        self_collision=False
    )
    parser.add_argument(
        "--pin-percentile",
        type=float,
        default=0.12,
        help=(
            "Fraction (0-1) of the garment's vertices, taken from "
            "the shoulder/collar end, to pin in place -- like a "
            "real shirt hanging from the shoulders instead of "
            "free-falling cloth. Set to 0 to disable pinning "
            "entirely."
        ),
    )
    parser.add_argument(
        "--pin-axis",
        choices=["X", "Y", "Z"],
        default="Y",
        help=(
            "Which axis is 'vertical' (height) for this mannequin. "
            "Y by default -- matches GarmentPipeline's "
            "to_mannequin_space() convention."
        ),
    )
    parser.add_argument(
        "--pin-direction",
        choices=["min", "max"],
        default="min",
        help=(
            "Which end of --pin-axis is the shoulder/collar "
            "(head) end. Defaults to 'min': under "
            "to_mannequin_space(), Y is negated, so the head/"
            "shoulders sit at the *minimum* Y and the feet at the "
            "maximum. Set to 'max' if your mannequin uses the "
            "opposite convention."
        ),
    )

    return parser.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_obj(path: str, name: str) -> "bpy.types.Object":
    if not Path(path).is_file():
        raise FileNotFoundError(f"OBJ not found: {path}")

    bpy.ops.wm.obj_import(filepath=str(path))

    imported = bpy.context.selected_objects

    if not imported:
        raise RuntimeError(f"Blender imported nothing from: {path}")

    obj = imported[0]
    obj.name = name

    return obj


def setup_collision(mannequin: "bpy.types.Object") -> None:
    bpy.context.view_layer.objects.active = mannequin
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
    """
    Pin the shoulder/collar end of the garment mesh so it hangs in
    place like a real worn shirt, instead of free-falling cloth
    with nothing anchoring it. Without this, the solver has no
    reason to keep the garment's overall silhouette recognizable --
    gravity and collision alone just pull the whole mesh toward
    whatever shape happens to settle.
    """

    if percentile <= 0.0:
        return None

    axis_index = {"X": 0, "Y": 1, "Z": 2}[axis]

    mesh = garment.data
    values = sorted(
        vertex.co[axis_index] for vertex in mesh.vertices
    )

    if not values:
        return None

    cutoff_index = max(
        1, int(len(values) * percentile)
    )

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
    bpy.context.view_layer.objects.active = garment
    bpy.ops.object.modifier_add(type="CLOTH")

    cloth = garment.modifiers["Cloth"]
    settings = cloth.settings
    collision = cloth.collision_settings

    # Fairly stiff on purpose: every landmark was already placed
    # correctly by the TPS fit. The solver's job here is to resolve
    # interpenetration and relax the flat "shield" chording between
    # landmarks -- not to re-derive the garment's shape, sag it, or
    # let it stretch into something unrelated to the fit.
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
    scene.gravity = (0.0, 0.0, -9.81 * gravity_scale)
    scene.frame_start = 1
    scene.frame_end = frames

    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)

    bpy.context.view_layer.objects.active = garment
    bpy.ops.object.modifier_apply(modifier="Cloth")


def export_obj(garment: "bpy.types.Object", output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.object.select_all(action="DESELECT")
    garment.select_set(True)
    bpy.context.view_layer.objects.active = garment

    bpy.ops.wm.obj_export(
        filepath=str(output_path),
        export_selected_objects=True,
    )


def clean_mesh(
    obj: "bpy.types.Object",
    merge_distance: float = 1e-5,
) -> None:
    """
    Procedurally generated meshes -- TPS-warped panels stitched
    together with hand-built bridge faces at the seams -- commonly
    end up with duplicate/near-duplicate vertices and degenerate
    (near-zero-area) faces right at the seam boundaries, where the
    front and back panel edges don't line up to floating-point
    precision. Left in place, these cause the cloth solver's spring
    forces to blow up -- this is exactly what produces the "giant
    spike" explosion instead of a settled drape. Must run before
    the Cloth modifier is added.
    """

    bpy.context.view_layer.objects.active = obj

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")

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
        print(f"Pinned {args.pin_percentile:.0%} of vertices (axis={args.pin_axis}, direction={args.pin_direction})")


if __name__ == "__main__":
    main()