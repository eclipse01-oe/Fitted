"""Resolve semantic garment landmarks onto the loaded mannequin surface.

This stage establishes landmark position in the mannequin's lateral/vertical
plane. It deliberately does not assign garment depth; regional depth profiling
is a subsequent, separate operation.
"""
from __future__ import annotations

import numpy as np

from app.utils.joint_utils import get_joint, get_spine
from app.utils.smpl_seg_utils import get_region
from app.garment.utils.garment_landmark_utils import resolve_panel_landmark_vertex


def _physical_joint(joint: np.ndarray, scale: float) -> np.ndarray:
    point = np.asarray(joint, dtype=np.float64).copy()
    point[1:] *= -1.0
    return point * scale


def _surface_candidates(vertices: np.ndarray, region: str | None) -> tuple[np.ndarray, np.ndarray]:
    if region is None:
        ids = np.arange(len(vertices), dtype=np.int64)
    elif region == "torso_surface":
        # Compose existing HMR2 semantic torso regions. This includes lateral
        # torso surface vertices, unlike spine1's narrow central band.
        ids = np.unique(np.concatenate([
            np.asarray(get_region(name), dtype=np.int64)
            for name in ("spine", "spine1", "spine2", "hips")
        ]))
        ids = ids[(ids >= 0) & (ids < len(vertices))]
    else:
        ids = np.asarray(get_region(region), dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < len(vertices))]
    if not len(ids):
        raise ValueError(f"Mannequin region {region!r} contains no valid vertices.")
    return ids, vertices[ids]


def resolve_mannequin_target(target, *, vertices_m: np.ndarray, joints_model: np.ndarray,
                             scale_m_per_model_unit: float) -> dict:
    """Resolve a semantic joint/region target to a real surface vertex.

    Vertex IDs are resolved at runtime and never stored in garment profiles.
    Front/back selection uses the mannequin depth axis (physical Z).
    """
    vertices = np.asarray(vertices_m, dtype=np.float64)
    joints = np.asarray(joints_model, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices_m must be a finite (N,3) array.")
    if joints.ndim != 2 or joints.shape[1] != 3 or not np.isfinite(joints).all():
        raise ValueError("joints_model must be a finite (N,3) array.")
    virtual = get_spine(joints)
    if target.joint:
        anchor = _physical_joint(get_joint(joints, target.joint), scale_m_per_model_unit)
    elif target.region in ("spine", "spine1", "spine2", "torso_surface"):
        key = {"spine": "spine1", "spine1": "spine1", "spine2": "spine2", "torso_surface": "spine1"}[target.region]
        anchor = _physical_joint(virtual[key], scale_m_per_model_unit)
    else:
        anchor = vertices.mean(axis=0)

    if target.joint_fraction is not None:
        if not target.joint:
            raise ValueError("joint_fraction requires a target joint.")
        side_joint = "left_elbow" if target.side == "left" else "right_elbow"
        limb_end = _physical_joint(get_joint(joints, side_joint), scale_m_per_model_unit)
        anchor = anchor + float(target.joint_fraction) * (limb_end - anchor)

    anchor = anchor + np.array([target.lateral_offset_m, target.vertical_offset_m, 0.0])
    ids, candidates = _surface_candidates(vertices, target.region)
    # Restrict lateral half-space for left/right targets in physical X.
    if target.side == "left":
        keep = candidates[:, 0] >= np.median(vertices[:, 0])
    elif target.side == "right":
        keep = candidates[:, 0] <= np.median(vertices[:, 0])
    else:
        keep = np.ones(len(candidates), dtype=bool)
    # Side-seam targets use a torso-wide semantic union. A simple half-space
    # still admits vertices almost on the centreline, so constrain these targets
    # to the outer lateral band on the requested anatomical side.
    if target.region == "torso_surface" and target.side in ("left", "right"):
        side_x = candidates[keep, 0]
        lateral_cutoff = float(np.quantile(side_x, 0.65 if target.side == "left" else 0.35))
        keep &= candidates[:, 0] >= lateral_cutoff if target.side == "left" else candidates[:, 0] <= lateral_cutoff
    if not np.any(keep):
        raise ValueError(f"No mannequin vertices remain on requested side for {target}.")
    # Split front/back within the selected anatomical region and side. A global
    # body-wide depth threshold incorrectly removes shoulder/arm candidates.
    if target.surface in ("front", "back"):
        local_depth_midpoint = float(np.median(candidates[keep, 2]))
        if target.surface == "front":
            keep &= candidates[:, 2] >= local_depth_midpoint
        else:
            keep &= candidates[:, 2] <= local_depth_midpoint
    if not np.any(keep):
        raise ValueError(f"No mannequin surface candidates remain for {target}.")
    candidate_ids, candidate_points = ids[keep], candidates[keep]
    distances = np.linalg.norm(candidate_points - anchor[None, :], axis=1)
    chosen = int(np.argmin(distances))
    vertex_id = int(candidate_ids[chosen])
    return {
        "vertex_index": vertex_id,
        "point_m": vertices[vertex_id].tolist(),
        "anchor_m": anchor.tolist(),
        "distance_m": float(distances[chosen]),
        "joint": target.joint,
        "region": target.region,
        "side": target.side,
        "surface": target.surface,
    }


def build_correspondence_report(mapping_profile, pattern: dict, normalized_landmarks: dict,
                                mannequin: dict, *, scale_m_per_model_unit: float) -> dict:
    """Resolve every declared landmark and report missing/low-quality matches."""
    panels = {item["name"]: item for item in pattern.get("panels", [])}
    records, errors = [], []
    for rule in mapping_profile.correspondences:
        key = f"{rule.view}.{rule.garment_landmark}"
        try:
            panel = panels[rule.panel]
            panel_anchor_names = tuple(
                item.garment_landmark for item in mapping_profile.correspondences
                if item.panel == rule.panel and item.view == rule.view
            )
            garment = resolve_panel_landmark_vertex(
                panel, rule.garment_landmark, normalized_landmarks, rule.view,
                anchor_names=panel_anchor_names,
                image_to_pattern=pattern.get("image_to_pattern", {}),
            )
            body = resolve_mannequin_target(
                rule.target, vertices_m=mannequin["vertices_m"],
                joints_model=mannequin["joints"], scale_m_per_model_unit=scale_m_per_model_unit,
            )
            records.append({
                "landmark": key, "panel": rule.panel,
                "garment_vertex_index": garment["vertex_index"],
                "garment_point_mm": garment["point_mm"],
                "garment_resolution": garment["method"],
                "garment_resolution_approximate": garment.get("approximate", False),
                "garment_target_mm": garment.get("target_mm"),
                "mannequin_vertex_index": body["vertex_index"],
                "mannequin_point_m": body["point_m"],
                "mannequin_anchor_m": body["anchor_m"],
                "surface_resolution_distance_m": body["distance_m"],
                "target": {"joint": body["joint"], "region": body["region"],
                           "side": body["side"], "surface": body["surface"]},
                "surface_validation": "passed" if body["distance_m"] <= mapping_profile.max_surface_resolution_distance_m else "failed",
                "status": "resolved",
            })
            if body["distance_m"] > mapping_profile.max_surface_resolution_distance_m:
                errors.append({
                    "landmark": key,
                    "error": "mannequin surface resolution exceeds tolerance",
                    "distance_m": body["distance_m"],
                    "tolerance_m": mapping_profile.max_surface_resolution_distance_m,
                })
        except (KeyError, ValueError, IndexError) as exc:
            records.append({"landmark": key, "panel": rule.panel,
                            "status": "missing", "error": str(exc)})
            if rule.required:
                errors.append({"landmark": key, "error": str(exc)})
    placements = {}
    for panel_name in sorted({item["panel"] for item in records if item["status"] == "resolved"}):
        matches = [item for item in records if item["panel"] == panel_name and item["status"] == "resolved"]
        source = np.asarray([item["garment_point_mm"][:2] for item in matches], dtype=np.float64) / 1000.0
        target = np.asarray([item["mannequin_point_m"][:2] for item in matches], dtype=np.float64)
        design = np.column_stack((source, np.ones(len(source))))
        rank = int(np.linalg.matrix_rank(design))
        if len(matches) >= 3 and rank == 3:
            # Fit an orthogonal 2D transform (rotation/reflection + translation)
            # with unit scale. Garment measurements are authoritative: registration
            # may position/orient a panel but must never shrink/stretch it to fit
            # this mannequin. Residuals therefore report real size/shape mismatch.
            source_center = source.mean(axis=0)
            target_center = target.mean(axis=0)
            source_centered = source - source_center
            target_centered = target - target_center
            u, _, vt = np.linalg.svd(source_centered.T @ target_centered)
            rotation = u @ vt
            translation = target_center - source_center @ rotation
            coefficients = np.vstack((rotation, translation))
            predicted = source @ rotation + translation
            residuals = np.linalg.norm(predicted - target, axis=1)
            placements[panel_name] = {
                "method": "2d_rigid_landmark_registration",
                "xy_coefficients": coefficients.tolist(),
                "scale_policy": "fixed_unit_scale_preserve_garment_measurements",
                "anchor_count": len(matches),
                "rank": rank,
                "residual_max_m": float(residuals.max()),
                "residual_mean_m": float(residuals.mean()),
                "depth_assignment": "deferred_to_regional_depth_stage",
                "status": "passed" if float(residuals.max()) <= mapping_profile.max_landmark_error_m else "failed",
            }
        else:
            placements[panel_name] = {
                "method": "insufficient_non_collinear_landmarks",
                "anchor_count": len(matches), "rank": rank, "status": "incomplete",
                "depth_assignment": "deferred_to_regional_depth_stage",
            }
    placement_failures = [name for name, item in placements.items() if item["status"] == "failed"]
    return {
        "schema_version": 1,
        "mapping_profile": mapping_profile.name,
        "coordinate_stage": "landmark_position_only_depth_not_assigned",
        "correspondence_count": len(records),
        "resolved_count": sum(item["status"] == "resolved" for item in records),
        "required_error_count": len(errors),
        "panel_placements": placements,
        "placement_failure_panels": placement_failures,
        "status": "passed" if not errors and not placement_failures else "failed",
        "correspondences": records,
        "errors": errors,
    }



def place_pattern_panels_in_mannequin_plane(pattern: dict, correspondence_report: dict) -> dict:
    """Position each panel from schema-declared anatomical anchors without scaling it.

    Two stable anchors define only a 2D rigid frame (rotation + translation).
    Remaining correspondences are retained as fit diagnostics; they do not
    pull the panel out of shape or turn measurement differences into scaling.
    """
    import math

    panels = {item["name"]: item for item in pattern.get("panels", [])}
    records = correspondence_report.get("correspondences", [])
    positioned = []
    diagnostics = {}

    # Use anatomical anchor pairs appropriate to each panel. Bodice shoulder
    # pairs establish the torso frame; each sleeve uses its shoulder and cuff
    # to establish its independent arm direction.
    anchor_names = {
        "front_bodice": ("front.shoulder_l", "front.shoulder_r"),
        "back_bodice": ("back.shoulder_r", "back.shoulder_l"),
        "left_sleeve": ("front.shoulder_l", "front.cuff_l_center"),
        "right_sleeve": ("front.shoulder_r", "front.cuff_r_center"),
    }

    for panel_name, panel in panels.items():
        lookup = {item.get("landmark"): item for item in records
                  if item.get("panel") == panel_name and item.get("status") == "resolved"}
        selected = []
        for landmark_key in anchor_names.get(panel_name, ()):
            selected.append(lookup.get(landmark_key))
        if len(selected) != 2 or any(item is None for item in selected):
            positioned.append({"panel": panel_name, "status": "not_placed",
                               "reason": "required anatomical anchor pair is unresolved"})
            diagnostics[panel_name] = {"status": "incomplete"}
            continue

        source = np.asarray([item["garment_point_mm"][:2] for item in selected],
                            dtype=np.float64) / 1000.0
        target = np.asarray([item["mannequin_point_m"][:2] for item in selected],
                            dtype=np.float64)
        source_axis = source[1] - source[0]
        target_axis = target[1] - target[0]
        source_length = float(np.linalg.norm(source_axis))
        target_length = float(np.linalg.norm(target_axis))
        if source_length <= 1e-8 or target_length <= 1e-8:
            positioned.append({"panel": panel_name, "status": "not_placed",
                               "reason": "degenerate anatomical anchor pair"})
            diagnostics[panel_name] = {"status": "failed"}
            continue

        vertices = np.asarray(panel.get("vertices_mm"), dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or not np.isfinite(vertices).all():
            raise ValueError(f"Panel {panel_name!r} has invalid 2D pattern vertices.")
        source_m = vertices / 1000.0
        if panel_name in ("front_bodice", "back_bodice"):
            # Pattern Y increases downward. Build the torso frame explicitly so
            # the garment's top remains at the shoulders and its hem remains
            # below them, even when the anatomical left/right axis is mirrored.
            source_basis = np.column_stack((source_axis / source_length, np.array([0.0, 1.0])))
            target_basis = np.column_stack((target_axis / target_length, np.array([0.0, -1.0])))
            transform = target_basis @ np.linalg.inv(source_basis)
        else:
            # Sleeve Y increases from cap to cuff. Rotate that axis onto the
            # corresponding shoulder-to-elbow direction without scaling it.
            source_angle = math.atan2(source_axis[1], source_axis[0])
            target_angle = math.atan2(target_axis[1], target_axis[0])
            angle = target_angle - source_angle
            transform = np.array([[math.cos(angle), -math.sin(angle)],
                                  [math.sin(angle), math.cos(angle)]], dtype=np.float64)
        xy = (source_m - source[0]) @ transform.T + target[0]
        positioned.append({
            "panel": panel_name,
            "status": "positioned",
            "vertices_m": np.column_stack((xy, np.zeros(len(xy)))).tolist(),
            "faces": panel.get("faces", []),
            "anchor_landmarks": [item["landmark"] for item in selected],
            "anchor_garment_vertices": [item["garment_vertex_index"] for item in selected],
            "anchor_mannequin_vertices": [item["mannequin_vertex_index"] for item in selected],
            "anchor_pair_source_length_m": source_length,
            "anchor_pair_target_length_m": target_length,
            "anchor_pair_length_difference_m": target_length - source_length,
            "coordinate_stage": "schema_anchor_xy_position_depth_pending",
            "scale_policy": "unit_scale_preserve_original_garment_dimensions",
        })

        # All other mapped landmarks remain independent validation probes.
        residuals = []
        for item in lookup.values():
            point = np.asarray(item["garment_point_mm"][:2], dtype=np.float64) / 1000.0
            predicted = point @ rotation + translation
            actual = np.asarray(item["mannequin_point_m"][:2], dtype=np.float64)
            residuals.append({"landmark": item["landmark"],
                              "residual_m": float(np.linalg.norm(predicted - actual))})
        diagnostics[panel_name] = {
            "status": "positioned",
            "anchor_count": 2,
            "fit_probe_count": len(residuals),
            "fit_probe_residuals": residuals,
            "max_fit_probe_residual_m": max((item["residual_m"] for item in residuals), default=0.0),
        }

    return {
        "schema_version": 2,
        "mapping_profile": correspondence_report.get("mapping_profile"),
        "coordinate_system": "mannequin_physical_xy_m",
        "depth_assignment": "pending_blender_anatomical_surface_projection",
        "position_method": "schema_anchor_pair_rigid_transform_no_scale",
        "panels": positioned,
        "panel_diagnostics": diagnostics,
        "status": "positioned" if len(positioned) == len(panels)
                  and all(item["status"] == "positioned" for item in positioned) else "incomplete",
    }
