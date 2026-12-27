"""Validate an image-guided FITTED garment OBJ and its assembly report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate image-guided garment mesh bounds, topology and sewing report."
    )
    parser.add_argument("--obj", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--require-simulation", action="store_true")
    return parser.parse_args()


def _load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Assembly report does not exist: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Assembly report must be a JSON object.")
    return report


def read_obj_surface_topology(path: Path) -> tuple[int, int, int]:
    """Count raw OBJ polygon components and non-manifold edges.

    Do this from the serialized polygon records, not from trimesh.face_adjacency:
    trimesh triangulates OBJ polygons on load, and that triangulation changes
    adjacency around some concave/ngon panel boundaries. The exporter's actual
    vertex indices and polygon edge loops are the authoritative topology here.
    """
    faces: list[list[int]] = []
    referenced_vertices: set[int] = set()
    vertex_count = 0

    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "v":
                vertex_count += 1
            elif parts[0] == "f":
                if len(parts) < 4:
                    raise ValueError(f"OBJ face on line {line_number} has fewer than three vertices.")
                face_indices = []
                for token in parts[1:]:
                    raw_index = int(token.split("/", 1)[0])
                    if raw_index == 0:
                        raise ValueError(f"OBJ face on line {line_number} uses invalid vertex index 0.")
                    vertex_index = raw_index - 1 if raw_index > 0 else vertex_count + raw_index
                    if not 0 <= vertex_index < vertex_count:
                        raise ValueError(
                            f"OBJ face on line {line_number} references vertex {raw_index}, "
                            f"but only {vertex_count} vertices have been declared."
                        )
                    face_indices.append(vertex_index)
                if len(set(face_indices)) < 3:
                    raise ValueError(f"OBJ face on line {line_number} is degenerate.")
                faces.append(face_indices)
                referenced_vertices.update(face_indices)

    if not faces:
        raise ValueError("Garment OBJ contains no polygon faces.")

    parent = list(range(len(faces)))
    edge_owners: dict[tuple[int, int], int] = {}
    edge_count: dict[tuple[int, int], int] = {}
    non_manifold_edges: set[tuple[int, int]] = set()

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for face_index, face in enumerate(faces):
        for first, second in zip(face, face[1:] + face[:1]):
            edge = (min(first, second), max(first, second))
            owner = edge_owners.get(edge)
            if owner is None:
                edge_owners[edge] = face_index
                edge_count[edge] = 1
                continue
            root_first = find(face_index)
            root_second = find(owner)
            if root_first != root_second:
                parent[root_second] = root_first
            if edge in non_manifold_edges:
                continue
            # A second face is manifold. A third occurrence makes the edge
            # non-manifold; counting owners separately avoids false positives
            # from the union-find structure.
            edge_count[edge] += 1
            if edge_count[edge] > 2:
                non_manifold_edges.add(edge)

    component_count = len({find(index) for index in range(len(faces))})
    return vertex_count, len(referenced_vertices), component_count, len(non_manifold_edges)


def validate_mesh(path: Path) -> trimesh.Trimesh:
    if not path.is_file():
        raise FileNotFoundError(f"Image-guided garment OBJ does not exist: {path}")
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("Image-guided OBJ did not load as one mesh.")
    if len(mesh.vertices) < 300 or len(mesh.faces) < 300:
        raise ValueError(
            f"Garment mesh is unexpectedly small: {len(mesh.vertices)} vertices, "
            f"{len(mesh.faces)} faces."
        )
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Garment mesh contains non-finite vertices.")
    if mesh.faces.size == 0 or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("Garment mesh contains invalid face indices.")
    areas = mesh.area_faces
    if not np.isfinite(areas).all() or np.count_nonzero(areas > 1e-10) < 250:
        raise ValueError("Garment mesh contains too few valid non-degenerate faces.")

    obj_vertex_count, referenced_vertex_count, component_count, non_manifold_edge_count = read_obj_surface_topology(path)
    if obj_vertex_count != referenced_vertex_count:
        raise ValueError(
            "Garment OBJ contains unreferenced vertices: "
            f"{obj_vertex_count - referenced_vertex_count} of {obj_vertex_count} vertices are unused."
        )
    if referenced_vertex_count != len(mesh.vertices):
        raise ValueError(
            "OBJ referenced vertex count changed during geometry loading: "
            f"{referenced_vertex_count} referenced vertices versus {len(mesh.vertices)} loaded vertices."
        )
    if component_count != 1:
        raise ValueError(
            "Garment OBJ must be one connected sewn surface; "
            f"found {component_count} face components in the raw OBJ."
        )
    if non_manifold_edge_count:
        raise ValueError(
            "Garment OBJ contains non-manifold edges: "
            f"{non_manifold_edge_count}."
        )

    extents = mesh.extents
    for label, value in zip(("width X", "height Y", "depth Z"), extents):
        if not np.isfinite(value) or value <= 0.03:
            raise ValueError(f"Garment {label} extent is invalid: {value!r} m.")
    if not 0.25 < float(extents[0]) < 1.5:
        raise ValueError(f"Garment width looks implausible: {extents[0]:.3f} m.")
    # The canonical HMR2 body fixture is 1.60 m tall, so the image-guided
    # garment may approach that extent when the full torso/shoulder silhouette
    # is retained. Keep a generous but finite upper bound.
    if not 0.35 < float(extents[1]) < 1.8:
        raise ValueError(f"Garment height looks implausible: {extents[1]:.3f} m.")
    if float(extents[2]) >= 1.0:
        raise ValueError(f"Garment depth looks implausible: {extents[2]:.3f} m.")
    return mesh


def validate_report(
    report: dict[str, Any],
    *,
    require_simulation: bool,
) -> None:
    if report.get("panel_count") != 4:
        raise ValueError(f"Expected four physical panels, got {report.get('panel_count')!r}.")
    if report.get("seam_count") != 10:
        raise ValueError(f"Expected ten sewing seams, got {report.get('seam_count')!r}.")
    if report.get("physical_scale_status") not in {"calibrated", "affine_estimated"}:
        raise ValueError(
            f"Unexpected physical scale status: {report.get('physical_scale_status')!r}."
        )

    seam_gaps = report.get("seam_gaps_before_simulation")
    if not isinstance(seam_gaps, list) or len(seam_gaps) != 10:
        raise ValueError("Assembly report must contain ten seam-gap checks.")
    for seam in seam_gaps:
        maximum = float(seam["max_gap_mm"])
        if not np.isfinite(maximum) or maximum > 2.0:
            raise ValueError(
                f"Sewing seam {seam.get('name')} has an excessive gap: {maximum:.3f} mm."
            )

    projection = report.get("edge_projection")
    if not isinstance(projection, dict) or set(projection) != {
        "front_bodice", "back_bodice", "left_sleeve", "right_sleeve"
    }:
        raise ValueError("Assembly report is missing one or more panel edge projections.")
    limit = float(report.get("edge_snap_tolerance_mm", 0))
    if limit <= 0:
        raise ValueError("Assembly report has no valid edge projection tolerance.")
    for panel_name, edges in projection.items():
        for edge_name, item in edges.items():
            maximum = float(item["max_distance_mm"])
            if not np.isfinite(maximum) or maximum > limit + 1e-6:
                raise ValueError(
                    f"{panel_name}.{edge_name} projection exceeds the declared snap tolerance."
                )

    topology_before = report.get("seam_topology_before_simulation", {})
    topology_after = report.get("seam_topology_after_assembly", {})
    if topology_before.get("face_component_count") != 4:
        raise ValueError("Assembly report must confirm four separate fabric panels before simulation.")
    if topology_after.get("face_component_count") != 1:
        raise ValueError("Assembly report must confirm one connected sewn garment surface after assembly.")
    if topology_before.get("non_manifold_edge_count") != 0:
        raise ValueError("Assembly report reports non-manifold edges before simulation.")
    if topology_after.get("non_manifold_edge_count") != 0:
        raise ValueError("Assembly report reports non-manifold edges after assembly.")
    welded_pairs = int(report.get("seam_vertex_pairs_welded", 0))
    if welded_pairs <= 0:
        raise ValueError("Assembly report does not confirm welded sewing vertices.")
    if report.get("seams_remain_separate_panel_boundaries") is not False:
        raise ValueError("Assembly report still marks sewn panel boundaries as separate.")
    weld_report = report.get("seam_weld")
    if not isinstance(weld_report, dict) or int(weld_report.get("merged_vertex_count", 0)) <= 0:
        raise ValueError("Assembly report is missing successful seam-weld diagnostics.")
    sewing_spring_edges = int(report.get("sewing_spring_edges", 0))
    if sewing_spring_edges <= 0:
        raise ValueError(
            "Image-guided garment has no sewing-spring constraints. "
            "Coincident seam positions do not replace the constraints required "
            "to keep separate fabric panels sewn during cloth simulation."
        )

    simulation_status = report.get("simulation", {}).get("status")
    if require_simulation and simulation_status != "completed":
        raise ValueError(
            f"Cloth simulation was required but status is {simulation_status!r}."
        )


def main() -> None:
    args = parse_args()
    mesh = validate_mesh(args.obj)
    report = _load_report(args.report)
    validate_report(report, require_simulation=args.require_simulation)
    print(f"OBJ: {args.obj}")
    print(f"Vertices: {len(mesh.vertices)}")
    print(f"Faces: {len(mesh.faces)}")
    print("Connected sewn garment surface components: 1")
    print(f"Bounds (m): {mesh.bounds.tolist()}")
    print(f"Extents (m): {mesh.extents.tolist()}")
    print(f"Panels: {report['panel_count']}")
    print(f"Sewing seams: {report['seam_count']}")
    print(f"Physical scale: {report['physical_scale_status']}")
    print(f"Simulation: {report['simulation']['status']}")
    print("Image-guided garment validation: PASS")


if __name__ == "__main__":
    main()
