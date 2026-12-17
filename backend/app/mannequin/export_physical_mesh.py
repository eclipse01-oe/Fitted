"""Re-export a saved HMR2 metadata record as a physical mannequin OBJ.

This avoids rerunning HMR2 inference when converting an existing camera-space OBJ.
Run from the backend directory:
    python -m app.mannequin.export_physical_mesh --uuid <mannequin-uuid>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.config.settings import root_path, test_uuid
from app.mannequin.physical_mesh import create_physical_mannequin_mesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a metre-scaled mannequin OBJ from saved HMR2 metadata."
    )
    parser.add_argument(
        "--uuid",
        default=test_uuid,
        help="UUID of the saved metadata record (defaults to the configured test UUID).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional metadata JSON path. Defaults to metadata/<uuid>.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output OBJ path. Defaults to image/blender/<uuid>.obj.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    metadata_path = (
        args.metadata
        if args.metadata is not None
        else root_path / "metadata" / f"{args.uuid}.json"
    )
    output_path = (
        args.output
        if args.output is not None
        else root_path / "image" / "blender" / f"{args.uuid}.obj"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Mannequin metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_uuid = metadata.get("uuid")
    if metadata_uuid is not None and metadata_uuid != args.uuid:
        raise ValueError(
            f"Metadata UUID {metadata_uuid!r} does not match requested UUID "
            f"{args.uuid!r}."
        )

    vertices = np.asarray(metadata["pred_vertices"], dtype=np.float64)
    if vertices.ndim == 3:
        if vertices.shape[0] != 1:
            raise ValueError("Expected metadata for exactly one reconstructed person.")
        vertices = vertices[0]

    faces = np.asarray(metadata["faces"], dtype=np.int64)
    height_cm = float(metadata["height"])

    mesh = create_physical_mannequin_mesh(
        vertices=vertices,
        faces=faces,
        height_cm=height_cm,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="obj")

    print(f"Physical mannequin exported: {output_path}")
    print(f"Vertices: {len(mesh.vertices)}")
    print(f"Faces: {len(mesh.faces)}")
    print(f"Height: {mesh.extents[1]:.6f} m")
    print(
        "Bounds (m): "
        f"X {mesh.bounds[0][0]:.6f} to {mesh.bounds[1][0]:.6f}; "
        f"Y {mesh.bounds[0][1]:.6f} to {mesh.bounds[1][1]:.6f}; "
        f"Z {mesh.bounds[0][2]:.6f} to {mesh.bounds[1][2]:.6f}"
    )
    print(
        "Extents (m): "
        f"X {mesh.extents[0]:.6f}; "
        f"Y {mesh.extents[1]:.6f}; "
        f"Z {mesh.extents[2]:.6f}"
    )


if __name__ == "__main__":
    main()
