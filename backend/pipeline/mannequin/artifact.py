"""Validate the physical mannequin OBJ and its anatomical metadata as one artifact."""
from pathlib import Path
import json
import numpy as np
from app.utils.scale import height_scale

def load_mannequin_artifact(obj_path, metadata_path):
    obj_path, metadata_path = Path(obj_path), Path(metadata_path)
    if not obj_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Mannequin OBJ and metadata JSON are both required.")
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    vertices = np.asarray(data.get("pred_vertices"), dtype=np.float64)
    if vertices.ndim == 3:
        if vertices.shape[0] != 1: raise ValueError("Expected exactly one mannequin.")
        vertices = vertices[0]
    faces = np.asarray(data.get("faces"), dtype=np.int64)
    joints = np.asarray(data.get("keypoints_3d", data.get("joints")), dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Invalid mannequin vertices.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not faces.size or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid mannequin triangle topology.")
    if joints.ndim != 2 or joints.shape[1] != 3 or not np.isfinite(joints).all():
        raise ValueError("Invalid mannequin anatomical joints.")
    if not data.get("height"): raise ValueError("Mannequin reference height is missing.")
    count = sum(line.startswith("v ") for line in obj_path.read_text(encoding="utf-8").splitlines())
    if count != len(vertices): raise ValueError(f"OBJ/metadata vertex mismatch: {count} != {len(vertices)}.")
    scale_m_per_model_unit = height_scale(vertices, float(data["height"])) / 100.0
    # Match create_physical_mannequin_mesh(): 180-degree X rotation then metres.
    physical_vertices_m = vertices.copy()
    physical_vertices_m[:, 1:] *= -1.0
    physical_vertices_m *= scale_m_per_model_unit
    physical_joints_m = joints.copy()
    physical_joints_m[:, 1:] *= -1.0
    physical_joints_m *= scale_m_per_model_unit
    return {"obj_path": obj_path, "metadata_path": metadata_path, "uuid": data.get("uuid"),
            "vertices": vertices, "faces": faces, "joints": joints,
            "physical_vertices_m": physical_vertices_m, "physical_joints_m": physical_joints_m,
            "scale_m_per_model_unit": scale_m_per_model_unit,
            "height_cm": float(data["height"]),
            "coordinate_system": "physical_obj_y_up_metres"}
