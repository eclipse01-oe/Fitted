"""Validate the exported FITTED men's XL shirt OBJ.

Run from the backend directory:
    python scripts/validate_mens_xl_shirt_obj.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


DEFAULT_OBJ = Path("image/garments/fitted/mens_xl_shirt.obj")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check FITTED garment OBJ topology, finite geometry, and Y-up metre bounds."
    )
    parser.add_argument(
        "--obj",
        type=Path,
        default=DEFAULT_OBJ,
        help=f"OBJ file to validate (default: {DEFAULT_OBJ}).",
    )
    return parser.parse_args()


def validate(path: Path) -> trimesh.Trimesh:
    if not path.is_file():
        raise FileNotFoundError(f"Garment OBJ was not created: {path}")

    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("Garment OBJ did not load as a single mesh.")

    if len(mesh.vertices) < 500 or len(mesh.faces) < 500:
        raise ValueError(
            f"Garment mesh is unexpectedly small: "
            f"{len(mesh.vertices)} vertices, {len(mesh.faces)} faces."
        )

    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Garment mesh contains non-finite vertex coordinates.")

    if not np.isfinite(mesh.faces).all():
        raise ValueError("Garment mesh contains invalid face indices.")

    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("Garment mesh contains a face index outside the vertex array.")

    face_areas = mesh.area_faces
    if not np.isfinite(face_areas).all():
        raise ValueError("Garment mesh contains non-finite face areas.")
    if np.count_nonzero(face_areas > 1e-10) < 500:
        raise ValueError("Garment mesh contains too few non-degenerate faces.")

    extents = mesh.extents

    # FITTED's Blender/OBJ handoff is Y-up and uses metres. The bodice must
    # retain its long torso dimension on Y; X is width and Z is depth.
    limits = {
        "X/width": (0.55, 1.10, float(extents[0])),
        "Y/height": (0.65, 1.10, float(extents[1])),
        "Z/depth": (0.15, 0.65, float(extents[2])),
    }
    for axis, (minimum, maximum, value) in limits.items():
        if not minimum < value < maximum:
            raise ValueError(
                f"Unexpected garment {axis} extent: {value:.4f} m "
                f"(expected between {minimum:.2f} and {maximum:.2f} m)."
            )

    return mesh


def main() -> None:
    args = parse_args()
    mesh = validate(args.obj)

    print(f"OBJ: {args.obj}")
    print(f"Vertices: {len(mesh.vertices)}")
    print(f"Faces: {len(mesh.faces)}")
    print(f"Bounds (m): {mesh.bounds.tolist()}")
    print(f"Extents (m): {mesh.extents.tolist()}")
    print("Validation: PASS")


if __name__ == "__main__":
    main()
