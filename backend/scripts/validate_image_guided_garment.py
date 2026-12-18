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


def connected_face_component_count(mesh: trimesh.Trimesh) -> int:
    """Count surface islands through manifold two-face edge adjacency.

    A non-manifold edge shared by three or more faces must not be allowed to
    make otherwise disconnected panels appear connected. trimesh.face_adjacency
    only includes valid two-face adjacencies.
    """
    face_count = len(mesh.faces)
    if face_count == 0:
        return 0

    parent = list(range(face_count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first, second in mesh.face_adjacency:
        root_first = find(int(first))
        root_second = find(int(second))
        if root_first != root_second:
            parent[root_second] = root_first

    return len({find(index) for index in range(face_count)})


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

    component_count = connected_face_component_count(mesh)
    if component_count != 4:
        raise ValueError(
            "Garment OBJ must retain four separate fabric-panel surfaces; "
            f"found {component_count} face components."
        )

    triangle_edges = np.concatenate(
        [
            mesh.faces[:, [0, 1]],
            mesh.faces[:, [1, 2]],
            mesh.faces[:, [2, 0]],
        ],
        axis=0,
    )
    triangle_edges.sort(axis=1)
    _unique_edges, edge_incidence = np.unique(
        triangle_edges,
        axis=0,
        return_counts=True,
    )
    non_manifold_edge_count = int(np.count_nonzero(edge_incidence > 2))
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
    if topology_after.get("face_component_count") != 4:
        raise ValueError("Assembly report must retain four separate fabric panels after assembly.")
    if topology_before.get("non_manifold_edge_count") != 0:
        raise ValueError("Assembly report reports non-manifold edges before simulation.")
    if topology_after.get("non_manifold_edge_count") != 0:
        raise ValueError("Assembly report reports non-manifold edges after assembly.")
    if report.get("seam_vertex_pairs_welded") != 0:
        raise ValueError("Fabric-panel boundaries must remain separate rather than vertex-welded.")
    if report.get("seams_remain_separate_panel_boundaries") is not True:
        raise ValueError("Assembly report does not confirm separate fabric-panel boundaries.")
    if int(report.get("sewing_spring_edges", 0)) < 100:
        raise ValueError("Assembly report is missing the expected sewing-spring edge constraints.")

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
    print("Fabric panel surface components: 4")
    print(f"Bounds (m): {mesh.bounds.tolist()}")
    print(f"Extents (m): {mesh.extents.tolist()}")
    print(f"Panels: {report['panel_count']}")
    print(f"Sewing seams: {report['seam_count']}")
    print(f"Physical scale: {report['physical_scale_status']}")
    print(f"Simulation: {report['simulation']['status']}")
    print("Image-guided garment validation: PASS")


if __name__ == "__main__":
    main()
