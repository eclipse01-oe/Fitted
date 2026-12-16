"""Build a Blender scene from FITTED's reconstructed 2D pattern panels.

Run with Blender's Python, not the regular backend interpreter:
    blender --background --python app/blender/import_pattern_geometry.py -- \
        --pattern image/test/pattern_geometry/pattern_geometry.json \
        --output image/test/pattern_geometry/pattern_layout.blend

A pixel-unit JSON creates a display-only preview (1 px = 1 mm). Supply both
--front-mm-per-pixel and --back-mm-per-pixel only when you have measured
physical references for the two image views. A calibrated JSON already stores
millimetres and does not need scale overrides.

This creates flat pattern meshes for inspection. It does not place or sew the
panels onto the mannequin; that requires a validated 3D garment-to-body
placement stage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Import FITTED 2D pattern geometry into a Blender scene."
    )
    parser.add_argument("--pattern", required=True, help="Pattern geometry JSON.")
    parser.add_argument("--output", required=True, help="Output .blend file.")
    parser.add_argument(
        "--mannequin",
        help="Optional mannequin OBJ to include as an unfitted reference.",
    )
    parser.add_argument(
        "--front-mm-per-pixel",
        type=float,
        help="Measured front-view scale. Required together with back scale.",
    )
    parser.add_argument(
        "--back-mm-per-pixel",
        type=float,
        help="Measured back-view scale. Required together with front scale.",
    )
    parser.add_argument(
        "--preview-mm-per-pixel",
        type=float,
        default=1.0,
        help="Display-only scale for uncalibrated pixel geometry (default: 1 mm/px).",
    )
    parser.add_argument(
        "--piece-gap-mm",
        type=float,
        default=80.0,
        help="Gap between the flat pieces in the Blender layout.",
    )
    parser.add_argument(
        "--render",
        help="Optional path for a top-down PNG preview rendered by Blender.",
    )
    return parser.parse_args(argv)


def load_document(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Pattern JSON not found: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported FITTED pattern geometry schema version.")
    if not isinstance(document.get("pieces"), list) or not document["pieces"]:
        raise ValueError("Pattern JSON contains no pieces.")
    if document.get("units") not in {"px", "mm"}:
        raise ValueError("Pattern JSON units must be 'px' or 'mm'.")
    return document


def scale_for_piece(
    piece: dict[str, Any],
    document: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[float, str]:
    units = document["units"]
    if units == "mm":
        if args.front_mm_per_pixel is not None or args.back_mm_per_pixel is not None:
            raise ValueError(
                "Scale overrides cannot be applied to JSON already calibrated in mm."
            )
        return 0.001, "calibrated_mm"

    provided = (
        args.front_mm_per_pixel is not None,
        args.back_mm_per_pixel is not None,
    )
    if any(provided) and not all(provided):
        raise ValueError(
            "Provide both --front-mm-per-pixel and --back-mm-per-pixel, or neither."
        )

    source_view = piece.get("scale_source_view")
    if all(provided):
        scale = (
            args.front_mm_per_pixel
            if source_view == "front"
            else args.back_mm_per_pixel
        )
        if scale is None or scale <= 0:
            raise ValueError("Manual mm-per-pixel values must be positive.")
        return scale * 0.001, "manual_scale_unverified"

    if args.preview_mm_per_pixel <= 0:
        raise ValueError("--preview-mm-per-pixel must be positive.")
    return args.preview_mm_per_pixel * 0.001, "pixel_preview_only"


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_render_engine(scene: bpy.types.Scene) -> str:
    """Choose the best real-time engine available in this Blender version."""
    available = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
        if engine in available:
            scene.render.engine = engine
            return engine
    raise RuntimeError(
        "No supported render engine found. Available engines: "
        + ", ".join(sorted(available))
    )


def import_obj_compat(path: Path) -> list[bpy.types.Object]:
    """Import OBJ files using the operator available in Blender 3.x or 4.x."""
    if not path.is_file():
        raise FileNotFoundError(f"OBJ not found: {path}")

    bpy.ops.object.select_all(action="DESELECT")
    if bpy.app.version >= (4, 0, 0):
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        try:
            bpy.ops.import_scene.obj(filepath=str(path))
        except AttributeError as exc:
            try:
                bpy.ops.preferences.addon_enable(module="io_scene_obj")
                bpy.ops.import_scene.obj(filepath=str(path))
            except Exception as enable_error:
                raise RuntimeError(
                    "This Blender version requires the legacy OBJ importer. "
                    "Enable the bundled 'io_scene_obj' add-on, then rerun."
                ) from enable_error

    imported = list(bpy.context.selected_objects)
    if not imported:
        raise RuntimeError(f"Blender imported no objects from '{path}'.")
    return imported


def make_collection(name: str) -> bpy.types.Collection:
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    return collection


def move_to_collection(
    obj: bpy.types.Object,
    collection: bpy.types.Collection,
) -> None:
    for old_collection in tuple(obj.users_collection):
        old_collection.objects.unlink(obj)
    collection.objects.link(obj)


def create_material(
    name: str,
    color: tuple[float, float, float, float],
) -> bpy.types.Material:
    material = bpy.data.materials.new(name=name)
    material.diffuse_color = color
    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    shader = nodes.get("Principled BSDF")
    if shader is None:
        shader = nodes.new("ShaderNodeBsdfPrincipled")

    output = nodes.get("Material Output")
    if output is None:
        output = nodes.new("ShaderNodeOutputMaterial")

    surface = output.inputs.get("Surface")
    if surface is not None:
        for link in tuple(links):
            if link.to_socket == surface:
                links.remove(link)
        links.new(shader.outputs["BSDF"], surface)

    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = 0.78
    return material


def configure_world(scene: bpy.types.Scene) -> None:
    """Create an explicit world shader so background rendering is deterministic."""
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("FITTED_Render_World")
        scene.world = world

    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    background = nodes.get("Background")
    if background is None:
        background = nodes.new("ShaderNodeBackground")
    output = nodes.get("World Output")
    if output is None:
        output = nodes.new("ShaderNodeOutputWorld")

    surface = output.inputs.get("Surface")
    if surface is not None:
        for link in tuple(links):
            if link.to_socket == surface:
                links.remove(link)
        links.new(background.outputs["Background"], surface)

    background.inputs["Color"].default_value = (0.075, 0.085, 0.10, 1.0)
    background.inputs["Strength"].default_value = 0.8


def create_panel_mesh(
    piece: dict[str, Any],
    *,
    x_offset: float,
    metres_per_unit: float,
    collection: bpy.types.Collection,
    material: bpy.types.Material,
) -> tuple[bpy.types.Object, float, float]:
    outline = piece.get("outline")
    if not isinstance(outline, list) or len(outline) < 3:
        raise ValueError(f"Pattern piece '{piece.get('name')}' has no valid outline.")

    points = [(float(point[0]), float(point[1])) for point in outline]
    min_x = min(point[0] for point in points)
    max_x = max(point[0] for point in points)
    min_y = min(point[1] for point in points)
    max_y = max(point[1] for point in points)

    vertices = [
        (
            x_offset + (x - min_x) * metres_per_unit,
            (max_y - y) * metres_per_unit,
            0.0,
        )
        for x, y in points
    ]

    mesh = bpy.data.meshes.new(f"{piece['name']}_mesh")
    mesh.from_pydata(vertices, [], [list(range(len(vertices)))])
    mesh.update()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    if not bm.faces:
        bm.free()
        raise ValueError(f"Could not create a polygon for '{piece['name']}'.")
    bmesh.ops.triangulate(
        bm,
        faces=list(bm.faces),
        quad_method="BEAUTY",
        ngon_method="BEAUTY",
    )
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(piece["name"], mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    obj["pattern_piece"] = piece["name"]
    obj["piece_kind"] = piece.get("kind", "unknown")
    obj["source_views"] = ", ".join(piece.get("source_views", []))
    obj["coordinate_space"] = piece.get("coordinate_space", "unknown")
    obj["inferred_edges"] = ", ".join(piece.get("inferred_edges", []))
    obj["triangulated"] = True

    return obj, (max_x - min_x) * metres_per_unit, (max_y - min_y) * metres_per_unit


def create_edge_guides(
    piece: dict[str, Any],
    *,
    x_offset: float,
    metres_per_unit: float,
    collection: bpy.types.Collection,
    seam_material: bpy.types.Material,
    inferred_material: bpy.types.Material,
    boundary_material: bpy.types.Material,
    seam_map: dict[str, str],
) -> None:
    outline = piece["outline"]
    min_x = min(float(point[0]) for point in outline)
    max_y = max(float(point[1]) for point in outline)

    for edge in piece.get("edges", []):
        points = edge.get("points", [])
        if len(points) < 2:
            continue

        edge_name = edge["name"]
        seam_name = seam_map.get(f"{piece['name']}::{edge_name}")
        inferred = bool(edge.get("inferred", False))

        curve = bpy.data.curves.new(
            f"{piece['name']}__{edge_name}_curve",
            type="CURVE",
        )
        curve.dimensions = "3D"
        curve.resolution_u = 1
        curve.bevel_depth = 0.0007
        curve.bevel_resolution = 1
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)

        for index, point in enumerate(points):
            x = x_offset + (float(point[0]) - min_x) * metres_per_unit
            y = (max_y - float(point[1])) * metres_per_unit
            spline.points[index].co = (x, y, 0.0015, 1.0)

        guide = bpy.data.objects.new(
            f"{piece['name']}__{edge_name}",
            curve,
        )
        collection.objects.link(guide)
        guide.data.materials.append(
            seam_material if seam_name
            else inferred_material if inferred
            else boundary_material
        )
        guide.hide_select = True
        guide["edge_name"] = edge_name
        guide["edge_role"] = edge.get("role", "unknown")
        guide["inferred"] = inferred
        guide["sewing_seam"] = seam_name or ""


def import_mannequin_reference(
    path: Path,
    *,
    x_offset: float,
    collection: bpy.types.Collection,
) -> None:
    imported = import_obj_compat(path)

    bpy.context.view_layer.update()
    world_x = [
        (obj.matrix_world @ Vector(corner)).x
        for obj in imported
        for corner in obj.bound_box
    ]
    world_z = [
        (obj.matrix_world @ Vector(corner)).z
        for obj in imported
        for corner in obj.bound_box
    ]
    min_x = min(world_x)
    center_z = (min(world_z) + max(world_z)) / 2.0
    shift_x = x_offset - min_x
    shift_z = -center_z

    for obj in imported:
        move_to_collection(obj, collection)
        obj.location.x += shift_x
        obj.location.z += shift_z
        obj.display_type = "WIRE"
        obj.hide_render = True
        obj.name = f"REFERENCE_{obj.name}"
        obj["reference_only"] = True


def configure_top_down_camera(
    scene: bpy.types.Scene,
    objects: list[bpy.types.Object],
) -> None:
    """Frame the flat pattern layout and optional mannequin reference."""
    world_points = [
        obj.matrix_world @ Vector(corner)
        for obj in objects
        for corner in obj.bound_box
    ]
    if not world_points:
        raise RuntimeError("Cannot frame an empty Blender layout.")

    min_x = min(point.x for point in world_points)
    max_x = max(point.x for point in world_points)
    min_y = min(point.y for point in world_points)
    max_y = max(point.y for point in world_points)
    min_z = min(point.z for point in world_points)
    max_z = max(point.z for point in world_points)

    width = max(max_x - min_x, 0.1)
    height = max(max_y - min_y, 0.1)
    depth = max(max_z - min_z, 0.1)
    span = max(width, height, depth)

    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    center_z = (min_z + max_z) / 2.0

    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    aspect_ratio = scene.render.resolution_x / scene.render.resolution_y

    camera_data = bpy.data.cameras.new("FITTED_Layout_Camera")
    camera_data.type = "ORTHO"
    # Blender's orthographic scale is the horizontal frame width. Account
    # for the render aspect ratio so tall layouts are not cropped.
    camera_data.ortho_scale = max(width * 1.12, height * aspect_ratio * 1.12, 0.1)
    camera_data.clip_start = 0.001
    camera_data.clip_end = max(100.0, span * 10.0)
    camera = bpy.data.objects.new("FITTED_Layout_Camera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (center_x, center_y, max_z + span * 2.5)
    camera_target = Vector((center_x, center_y, center_z))
    camera.rotation_euler = (
        camera_target - Vector(camera.location)
    ).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    light_data = bpy.data.lights.new("FITTED_Layout_Area_Light", type="AREA")
    light_data.energy = 1800.0
    light_data.shape = "DISK"
    light_data.size = span * 1.2
    light = bpy.data.objects.new("FITTED_Layout_Area_Light", light_data)
    scene.collection.objects.link(light)
    light.location = (center_x, center_y, max_z + span * 1.4)
    light_target = Vector((center_x, center_y, center_z))
    light.rotation_euler = (
        light_target - Vector(light.location)
    ).to_track_quat("-Z", "Y").to_euler()

    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False


def main() -> None:
    args = parse_args()
    pattern_path = Path(args.pattern).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    document = load_document(pattern_path)

    if args.piece_gap_mm <= 0:
        raise ValueError("--piece-gap-mm must be positive.")

    reset_scene()
    scene = bpy.context.scene
    render_engine = configure_render_engine(scene)
    print(f"Using Blender render engine: {render_engine}")
    configure_world(scene)
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "METERS"

    pieces_collection = make_collection("FITTED_PATTERN_PIECES")
    edges_collection = make_collection("PATTERN_EDGE_GUIDES")
    mannequin_collection = make_collection("REFERENCE_MANNEQUIN")

    palette = (
        (0.35, 0.62, 0.82, 1.0),
        (0.52, 0.72, 0.54, 1.0),
        (0.86, 0.63, 0.36, 1.0),
        (0.67, 0.55, 0.78, 1.0),
    )
    materials = [
        create_material(f"Pattern_{index + 1}", color)
        for index, color in enumerate(palette)
    ]
    seam_material = create_material("Sewing_Edge_Guides", (0.9, 0.18, 0.12, 1.0))
    inferred_material = create_material("Inferred_Edge_Guides", (0.95, 0.55, 0.08, 1.0))
    boundary_material = create_material("Pattern_Boundary_Guides", (0.08, 0.08, 0.08, 1.0))

    seam_map: dict[str, str] = {}
    for seam in document.get("seams", []):
        for edge_reference in (seam["edge_a"], seam["edge_b"]):
            key = f"{edge_reference['piece']}::{edge_reference['name']}"
            if key in seam_map:
                raise ValueError(f"Pattern edge '{key}' is assigned to multiple seams.")
            seam_map[key] = seam["name"]

    cursor_x = 0.0
    layout_height = 0.0
    mesh_objects = []
    for index, piece in enumerate(document["pieces"]):
        metres_per_unit, scale_status = scale_for_piece(piece, document, args)
        obj, width, height = create_panel_mesh(
            piece,
            x_offset=cursor_x,
            metres_per_unit=metres_per_unit,
            collection=pieces_collection,
            material=materials[index % len(materials)],
        )
        obj["scale_status"] = scale_status
        obj["document_units"] = document["units"]
        mesh_objects.append(obj)

        # Guides use the same piece-local scale and placement as the panel.
        create_edge_guides(
            piece,
            x_offset=cursor_x,
            metres_per_unit=metres_per_unit,
            collection=edges_collection,
            seam_material=seam_material,
            inferred_material=inferred_material,
            boundary_material=boundary_material,
            seam_map=seam_map,
        )
        cursor_x += width + args.piece_gap_mm * 0.001
        layout_height = max(layout_height, height)

    mannequin_x = cursor_x + 0.15
    if args.mannequin:
        import_mannequin_reference(
            Path(args.mannequin).expanduser().resolve(),
            x_offset=mannequin_x,
            collection=mannequin_collection,
        )

    scene["fitted_profile"] = document.get("profile_name", "unknown")
    scene["pattern_units"] = document["units"]
    scene["physical_scale_status"] = document.get(
        "physical_scale", {}
    ).get("status", "unknown")
    scene["pattern_piece_count"] = len(document["pieces"])
    scene["sewing_seam_count"] = len(document.get("seams", []))
    scene["sewing_seams_json"] = json.dumps(document.get("seams", []))
    scene["note"] = (
        "Flat pattern layout for Blender inspection only. Panels are not "
        "positioned or sewn onto the mannequin."
    )

    bpy.context.view_layer.update()
    # The mannequin is a viewport-only reference (hide_render=True). Do not
    # include its source-unit bounds when framing the rendered 2D pattern:
    # HMR/OBJ exports may use a different scale or axis convention, which can
    # make the actual pattern panels occupy only a few pixels.
    scene_objects = list(pieces_collection.objects) + list(edges_collection.objects)
    configure_top_down_camera(scene, scene_objects)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path))

    if args.render:
        render_path = Path(args.render).expanduser().resolve()
        render_path.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(render_path)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered layout preview: {render_path}")

    print("FITTED Blender pattern scene created.")
    print(f"Pattern pieces: {len(mesh_objects)}")
    print(f"Document units: {document['units']}")
    print(
        "Physical scale status:",
        document.get("physical_scale", {}).get("status", "unknown"),
    )
    print(f"Sewing seams in source topology: {len(document.get('seams', []))}")
    print(f"Output: {output_path}")
    if args.mannequin:
        print("Mannequin imported as a wireframe reference only; no fitting was run.")


if __name__ == "__main__":
    main()
