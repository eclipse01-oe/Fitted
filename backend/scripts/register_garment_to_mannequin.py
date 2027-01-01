"""Register an image-reconstructed garment mesh in mannequin world coordinates.

The sewn mesh is authored in millimetres with X horizontal, Y up and Z depth.
The mannequin OBJ is already authored in metres with the same axis convention.
This stage converts units, applies the existing uniform height ratio, and
centres the garment's local bounds on the mannequin's world-space bounds.
It does not deform the garment or perform mannequin fitting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.garment.utils.scale_garment_to_mannequin import MannequinScale


def _read_obj_vertices(path: Path) -> np.ndarray:
    vertices = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("v "):
            values = line.split()
            if len(values) < 4:
                raise ValueError(f"{path}:{line_number}: malformed OBJ vertex.")
            point = np.asarray([float(value) for value in values[1:4]], dtype=np.float64)
            if not np.isfinite(point).all():
                raise ValueError(f"{path}:{line_number}: non-finite OBJ vertex.")
            vertices.append(point)
    if not vertices:
        raise ValueError(f"No vertices found in OBJ: {path}")
    return np.asarray(vertices, dtype=np.float64)


def register_garment_obj(
    garment_obj: Path,
    mannequin_obj: Path,
    output_obj: Path,
    *,
    human_reference_height_cm: float,
    mannequin_height_cm: float,
) -> dict:
    scale = MannequinScale.from_heights(
        human_reference_height_cm, mannequin_height_cm
    )
    garment_vertices = _read_obj_vertices(garment_obj)
    mannequin_vertices = _read_obj_vertices(mannequin_obj)

    # Current sewing/shaping outputs use millimetres (1 px per mm in the
    # pipeline); the HMR2 mannequin OBJ is already in metres.
    converted = garment_vertices * (0.001 * scale.factor)
    garment_center = (converted.min(axis=0) + converted.max(axis=0)) * 0.5
    mannequin_min = mannequin_vertices.min(axis=0)
    mannequin_max = mannequin_vertices.max(axis=0)
    mannequin_center = (mannequin_min + mannequin_max) * 0.5
    translation = mannequin_center - garment_center
    registered = converted + translation

    source_lines = garment_obj.read_text(encoding="utf-8").splitlines()
    output_lines = []
    vertex_index = 0
    for line in source_lines:
        if line.startswith("v "):
            x, y, z = registered[vertex_index]
            output_lines.append(f"v {x:.9f} {y:.9f} {z:.9f}")
            vertex_index += 1
        else:
            output_lines.append(line)
    if vertex_index != len(garment_vertices):
        raise RuntimeError("OBJ vertex rewrite count did not match parsed vertices.")

    output_obj.parent.mkdir(parents=True, exist_ok=True)
    output_obj.write_text("\n".join(output_lines) + "\n", encoding="utf-8")

    garment_span = registered.max(axis=0) - registered.min(axis=0)
    mannequin_span = mannequin_max - mannequin_min
    report = {
        "status": "registered",
        "coordinate_system": {
            "name": "mannequin_world",
            "up_axis": "Y",
            "horizontal_axis": "X",
            "depth_axis": "Z",
            "unit": "metre",
        },
        "scale": {
            "method": "existing_uniform_height_ratio",
            "human_reference_height_cm": scale.human_reference_height_cm,
            "mannequin_height_cm": scale.mannequin_height_cm,
            "factor": scale.factor,
            "source_mesh_unit": "millimetre",
            "target_mesh_unit": "metre",
        },
        "translation_m": translation.tolist(),
        "garment_bounds_m": {
            "min": registered.min(axis=0).tolist(),
            "max": registered.max(axis=0).tolist(),
            "dimensions": garment_span.tolist(),
        },
        "mannequin_bounds_m": {
            "min": mannequin_min.tolist(),
            "max": mannequin_max.tolist(),
            "dimensions": mannequin_span.tolist(),
        },
        "mannequin_fitted": False,
        "garment_deformed": False,
        "depth_source": "existing_image_shell_depth_prior",
        "depth_note": (
            "Coordinate registration does not make garment depth mannequin-derived. "
            "Surface-based depth transfer is a separate geometry stage and must not "
            "be represented as completed by this transform."
        ),
        "measurement_policy": (
            "Original garment measurements remain unchanged; this transform changes "
            "only mesh units and world-space translation."
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garment-obj", type=Path, required=True)
    parser.add_argument("--mannequin-obj", type=Path, required=True)
    parser.add_argument("--human-reference-height-cm", type=float, required=True)
    parser.add_argument("--mannequin-height-cm", type=float, required=True)
    parser.add_argument("--output-obj", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = register_garment_obj(
        args.garment_obj,
        args.mannequin_obj,
        args.output_obj,
        human_reference_height_cm=args.human_reference_height_cm,
        mannequin_height_cm=args.mannequin_height_cm,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
