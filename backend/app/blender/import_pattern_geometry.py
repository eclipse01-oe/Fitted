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
from math import atan2, cos, degrees, hypot, pi, sin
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
                "Scale overrides cannot be applied to JSON already expressed in mm."
            )
        physical_scale_status = document.get("physical_scale", {}).get("status")
        if physical_scale_status == "calibrated":
            return 0.001, "calibrated_mm"
        if physical_scale_status == "pattern_unit_conversion":
            return 0.001, "pattern_unit_conversion_mm"
        return 0.001, f"{physical_scale_status or 'declared'}_mm"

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
    """Create an unlit material so preview colors survive headless EEVEE renders."""
    material = bpy.data.materials.new(name=name)
    material.diffuse_color = color
    material.use_nodes = True

    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = 1.0
    material.node_tree.links.new(
        emission.outputs["Emission"],
        output.inputs["Surface"],
    )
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


LayoutTransform = tuple[float, float, float, float]


def _polyline_midpoint(points: list[list[float]]) -> tuple[float, float]:
    """Return the point halfway along a sampled polyline's arc length."""
    if len(points) < 2:
        raise ValueError("Cannot find the midpoint of an incomplete sewing edge.")

    lengths = [
        hypot(
            float(points[index + 1][0]) - float(points[index][0]),
            float(points[index + 1][1]) - float(points[index][1]),
        )
        for index in range(len(points) - 1)
    ]
    total = sum(lengths)
    if total <= 1e-8:
        raise ValueError("Cannot find the midpoint of a zero-length sewing edge.")

    remaining = total / 2.0
    for index, segment_length in enumerate(lengths):
        if segment_length <= 1e-8:
            continue
        if remaining <= segment_length:
            ratio = remaining / segment_length
            start = points[index]
            end = points[index + 1]
            return (
                float(start[0]) + (float(end[0]) - float(start[0])) * ratio,
                float(start[1]) + (float(end[1]) - float(start[1])) * ratio,
            )
        remaining -= segment_length

    return float(points[-1][0]), float(points[-1][1])


def piece_layout_transform(piece: dict[str, Any]) -> LayoutTransform:
    """Rotate sleeve panels for a readable flat layout without editing source data.

    Image coordinates have +Y downward. The rigid rotation maps the vector from
    the sleeve-cap midpoint to the cuff midpoint to +Y, so the cap is horizontal
    at the top of the Blender layout and the cuff sits below it.
    """
    if piece.get("kind") != "sleeve":
        return 1.0, 0.0, 0.0, 0.0

    cap_paths = [
        edge.get("points", [])
        for edge in piece.get("edges", [])
        if edge.get("role") == "sleeve_cap"
    ]
    cuff_paths = [
        edge.get("points", [])
        for edge in piece.get("edges", [])
        if edge.get("role") == "cuff"
    ]
    if not cap_paths or not cuff_paths:
        raise ValueError(
            f"Sleeve '{piece.get('name')}' needs cap and cuff edges for layout."
        )

    cap_midpoints = [_polyline_midpoint(path) for path in cap_paths]
    cuff_midpoints = [_polyline_midpoint(path) for path in cuff_paths]
    cap_center = (
        sum(point[0] for point in cap_midpoints) / len(cap_midpoints),
        sum(point[1] for point in cap_midpoints) / len(cap_midpoints),
    )
    cuff_center = (
        sum(point[0] for point in cuff_midpoints) / len(cuff_midpoints),
        sum(point[1] for point in cuff_midpoints) / len(cuff_midpoints),
    )

    dx = cuff_center[0] - cap_center[0]
    dy = cuff_center[1] - cap_center[1]
    if hypot(dx, dy) <= 1e-8:
        raise ValueError(
            f"Sleeve '{piece.get('name')}' has coincident cap and cuff centres."
        )

    angle = (pi / 2.0) - atan2(dy, dx)
    return cos(angle), sin(angle), cap_center[0], cap_center[1]


def transform_layout_point(
    point: list[float] | tuple[float, float],
    transform: LayoutTransform,
) -> tuple[float, float]:
    cosine, sine, origin_x, origin_y = transform
    dx = float(point[0]) - origin_x
    dy = float(point[1]) - origin_y
    return (
        cosine * dx - sine * dy,
        sine * dx + cosine * dy,
    )


def create_panel_mesh(
    piece: dict[str, Any],
    *,
    x_offset: float,
    metres_per_unit: float,
    collection: bpy.types.Collection,
    material: bpy.types.Material,
    layout_transform: LayoutTransform,
) -> tuple[bpy.types.Object, float, float]:
    outline = piece.get("outline")
    if not isinstance(outline, list) or len(outline) < 3:
        raise ValueError(f"Pattern piece '{piece.get('name')}' has no valid outline.")

    points = [transform_layout_point(point, layout_transform) for point in outline]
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
    obj["layout_rotation_degrees"] = round(
        degrees(atan2(layout_transform[1], layout_transform[0])),
        6,
    )
    obj["layout_only_transform"] = True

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
    layout_transform: LayoutTransform,
) -> None:
    outline = [
        transform_layout_point(point, layout_transform)
        for point in piece["outline"]
    ]
    min_x = min(point[0] for point in outline)
    max_y = max(point[1] for point in outline)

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
        curve.bevel_depth = 0.001
        curve.bevel_resolution = 1
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)

        for index, point in enumerate(points):
            layout_x, layout_y = transform_layout_point(point, layout_transform)
            x = x_offset + (layout_x - min_x) * metres_per_unit
            y = (max_y - layout_y) * metres_per_unit
            spline.points[index].co = (x, y, 0.0025, 1.0)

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
        (0.20, 0.43, 0.68, 1.0),
        (0.24, 0.58, 0.38, 1.0),
        (0.82, 0.43, 0.16, 1.0),
        (0.56, 0.37, 0.72, 1.0),
    )
    materials = [
        create_material(f"Pattern_{index + 1}", color)
        for index, color in enumerate(palette)
    ]
    seam_material = create_material("Sewing_Edge_Guides", (0.95, 0.12, 0.10, 1.0))
    inferred_material = create_material("Inferred_Edge_Guides", (1.0, 0.58, 0.05, 1.0))
    boundary_material = create_material("Pattern_Boundary_Guides", (0.025, 0.035, 0.05, 1.0))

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
        layout_transform = piece_layout_transform(piece)
        obj, width, height = create_panel_mesh(
            piece,
            x_offset=cursor_x,
            metres_per_unit=metres_per_unit,
            collection=pieces_collection,
            material=materials[index % len(materials)],
            layout_transform=layout_transform,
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
            layout_transform=layout_transform,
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
