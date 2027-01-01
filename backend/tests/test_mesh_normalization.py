from types import SimpleNamespace

import cv2
import numpy as np

from app.garment.utils.mesh_normalization import (
    _build_edge_regularization_weights,
    _preserve_triangle_areas,
    _triangle_areas,
    normalize_garment_mesh,
)


def _constraint(name, start, end, target):
    source = float(np.linalg.norm(np.subtract(end, start)))
    return SimpleNamespace(
        constraint_id=name,
        path=(start, end),
        source_pixels=source,
        target_pixels=target,
        weight=1.0,
        tolerance_mm=0.5,
    )


def test_chest_upper_chest_bridge_smooths_displacement_without_relaxing_anchor():
    edges = np.asarray([
        [0, 1],  # chest <-> upper chest
        [1, 2],  # upper chest <-> chest
        [2, 3],  # chest <-> lower torso
        [3, 4],  # lower torso <-> left sleeve (not a priority bridge)
        [4, 5],  # left sleeve <-> upper chest / armhole bridge
    ], dtype=np.int32)
    vertex_regions = np.asarray([1, 4, 1, 5, 2, 4], dtype=np.int16)

    edge_preservation, displacement_smoothing = _build_edge_regularization_weights(
        edges,
        vertex_regions,
        base_edge_weight=1.0,
    )

    # The chest/upper-chest bridge is deliberately more flexible in edge
    # length, but more strongly coupled in displacement to avoid a sharp step.
    assert edge_preservation[0] < 1.0
    assert edge_preservation[1] < 1.0
    assert displacement_smoothing[0] > 2.5
    assert displacement_smoothing[1] > 2.5
    assert displacement_smoothing[0] == 6.0

    # The waist and sleeve are not given the same freedom as the chest bridge.
    assert displacement_smoothing[2] == 3.5
    assert displacement_smoothing[3] == 2.5
    assert displacement_smoothing[4] == 3.5


def test_invalid_mesh_deformation_is_backed_off_before_triangle_flip():
    baseline = np.asarray(
        [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]],
        dtype=np.float64,
    )
    proposed = np.asarray(
        [[0.0, 0.0], [10.0, 0.0], [0.0, -10.0]],
        dtype=np.float64,
    )
    triangles = np.asarray([[0, 1, 2]], dtype=np.int32)
    orientation = np.asarray([1.0], dtype=np.float64)
    minimum_areas = np.asarray([0.5], dtype=np.float64)

    safe_vertices, blend, clamped = _preserve_triangle_areas(
        baseline,
        proposed,
        triangles,
        orientation,
        minimum_areas,
    )

    assert clamped is True
    assert 0.0 < blend < 1.0
    assert np.all(
        _triangle_areas(safe_vertices, triangles) * orientation > minimum_areas
    )
    assert np.allclose(safe_vertices, baseline + (proposed - baseline) * blend)


def test_uniform_measurement_scale_warps_rgba_and_landmarks_without_xy_resize():
    image = np.zeros((100, 120, 4), dtype=np.uint8)
    image[20:80, 20:100, :3] = (120, 180, 210)
    image[20:80, 20:100, 3] = 255
    landmarks = {
        "left": (20.0, 50.0),
        "right": (99.0, 50.0),
        "top": (60.0, 20.0),
        "bottom": (60.0, 79.0),
    }
    constraints = [
        _constraint("width", landmarks["left"], landmarks["right"], 118.5),
        _constraint("height", landmarks["top"], landmarks["bottom"], 88.5),
    ]

    result = normalize_garment_mesh(
        image,
        landmarks=landmarks,
        constraints=constraints,
        target_pixels_per_mm=1.0,
    )

    assert result.image_rgba.ndim == 3 and result.image_rgba.shape[2] == 4
    assert result.image_rgba[:, :, 3].max() == 255
    assert result.image_rgba[:, :, 3].sum() > 0
    assert set(result.landmarks) == set(landmarks)
    assert result.triangles.ndim == 2 and result.triangles.shape[1] == 3
    assert len(result.triangles) > 0
    assert all(abs(item.error_mm) < 0.1 for item in result.residuals)
    assert np.isfinite(result.target_vertices).all()
    assert result.evaluations > 0



def test_conflicting_measurements_cannot_squash_the_mesh_with_unbounded_local_motion():
    # Width and height deliberately demand incompatible scale factors.
    image = np.zeros((100, 120, 4), dtype=np.uint8)
    image[20:80, 20:100, 3] = 255
    landmarks = {"left": (20.0, 50.0), "right": (99.0, 50.0)}
    constraints = [
        _constraint("width", landmarks["left"], landmarks["right"], 200.0),
        _constraint("height", (60.0, 20.0), (60.0, 79.0), 60.0),
    ]

    result = normalize_garment_mesh(
        image,
        landmarks=landmarks,
        constraints=constraints,
        target_pixels_per_mm=1.0,
        max_local_deformation_fraction=0.02,
    )

    global_scale = float(np.median([200.0 / 79.0, 60.0 / 59.0]))
    centre = result.source_vertices.mean(axis=0)
    baseline = (result.source_vertices - centre) * global_scale + centre
    maximum_shift = float(np.max(np.abs(result.target_vertices - baseline)))
    mesh_span = max(float(np.ptp(baseline[:, 0])), float(np.ptp(baseline[:, 1])), 1.0)

    assert maximum_shift <= mesh_span * 0.0201
    assert not all(item.within_tolerance for item in result.residuals)




def test_constrained_triangulation_preserves_concavity_and_neckline_hole():
    image = np.zeros((120, 140, 4), dtype=np.uint8)
    alpha = np.zeros((120, 140), dtype=np.uint8)
    polygon = np.asarray([
        [20, 15], [120, 15], [120, 105], [20, 105],
        [20, 75], [45, 75], [45, 45], [20, 45],
    ], dtype=np.int32)
    cv2.fillPoly(alpha, [polygon], 255)
    cv2.circle(alpha, (70, 28), 9, 0, thickness=-1)
    image[:, :, 3] = alpha
    landmarks = {
        "left": (20.0, 90.0),
        "right": (120.0, 90.0),
        "neck_center": (70.0, 28.0),  # semantic anchor inside the transparent neckline
    }
    constraints = [
        _constraint("hem_width", landmarks["left"], landmarks["right"], 100.0),
        _constraint("shoulder_width", (45.0, 60.0), (120.0, 60.0), 75.0),
    ]

    result = normalize_garment_mesh(
        image,
        landmarks=landmarks,
        constraints=constraints,
        target_pixels_per_mm=1.0,
    )

    triangles = result.source_vertices[result.triangles]
    centroids = triangles.mean(axis=1)
    cx = np.clip(np.rint(centroids[:, 0]).astype(int), 0, image.shape[1] - 1)
    cy = np.clip(np.rint(centroids[:, 1]).astype(int), 0, image.shape[0] - 1)
    assert np.all(image[cy, cx, 3] > 0)
    assert "neck_center" in result.landmarks
    triangle_area = np.abs(
        (triangles[:, 1, 0] - triangles[:, 0, 0]) * (triangles[:, 2, 1] - triangles[:, 0, 1])
        - (triangles[:, 1, 1] - triangles[:, 0, 1]) * (triangles[:, 2, 0] - triangles[:, 0, 0])
    ).sum() / 2.0
    mask_area = float(np.count_nonzero(image[:, :, 3]))
    assert abs(triangle_area - mask_area) / mask_area < 0.06



def test_solver_rejects_empty_constraints():
    image = np.zeros((40, 40, 4), dtype=np.uint8)
    image[5:35, 5:35, 3] = 255
    try:
        normalize_garment_mesh(image, landmarks={}, constraints=[])
    except ValueError as exc:
        assert "At least one measurement" in str(exc)
    else:
        raise AssertionError("Expected missing constraints to be rejected.")



def test_uniform_normalization_preserves_silhouette_proportions():
    image = np.zeros((120, 160, 4), dtype=np.uint8)
    image[15:105, 25:135, :3] = (90, 130, 170)
    image[15:105, 25:135, 3] = 255
    landmarks = {"left": (25.0, 60.0), "right": (134.0, 60.0)}
    constraints = [_constraint("width", landmarks["left"], landmarks["right"], 218.0)]

    result = normalize_garment_mesh(
        image, landmarks=landmarks, constraints=constraints,
        target_pixels_per_mm=1.0,
    )

    ys, xs = np.where(result.image_rgba[:, :, 3] > 0)
    output_width = xs.max() - xs.min() + 1
    output_height = ys.max() - ys.min() + 1
    assert abs(output_width / output_height - 110 / 90) < 0.03
    assert np.all(result.image_rgba[ys, xs, :3] == (90, 130, 170))


def test_chest_measurement_stays_within_tolerance_with_upper_chest_smoothing():
    image = np.zeros((120, 140, 4), dtype=np.uint8)
    image[10:110, 20:120, 3] = 255

    labels = np.zeros((120, 140), dtype=np.uint8)
    labels[10:45, 30:110] = 4   # upper chest / shoulder bridge
    labels[45:75, 20:120] = 1   # chest
    labels[75:110, 25:115] = 5  # lower torso

    chest = _constraint(
        "flat_chest_width",
        (20.0, 58.0),
        (119.0, 58.0),
        108.0,
    )
    chest.measurement_name = "flat_chest_width"
    shoulder = _constraint(
        "shoulder_width",
        (40.0, 25.0),
        (100.0, 25.0),
        60.0,
    )
    shoulder.measurement_name = "shoulder_width"

    result = normalize_garment_mesh(
        image,
        landmarks={
            "armpit_l": (20.0, 58.0),
            "armpit_r": (119.0, 58.0),
            "shoulder_l": (40.0, 25.0),
            "shoulder_r": (100.0, 25.0),
        },
        constraints=[chest, shoulder],
        region_labels=labels,
        max_local_deformation_fraction=0.04,
    )

    chest_residual = next(
        item for item in result.residuals
        if item.constraint_id == "flat_chest_width"
    )
    shoulder_residual = next(
        item for item in result.residuals
        if item.constraint_id == "shoulder_width"
    )
    assert chest_residual.within_tolerance
    assert shoulder_residual.within_tolerance
    assert abs(chest_residual.error_mm) <= 0.5
    assert abs(shoulder_residual.error_mm) <= 0.5


def test_semantic_torso_region_allows_local_fit_without_releasing_sleeves():
    image = np.zeros((120, 160, 4), dtype=np.uint8)
    image[15:105, 20:140, 3] = 255
    labels = np.zeros((120, 160), dtype=np.uint8)
    labels[15:105, 20:140] = 1
    labels[15:105, 20:55] = 2
    labels[15:105, 105:140] = 3
    landmarks = {"left": (60.0, 60.0), "right": (100.0, 60.0)}
    constraints = [
        _constraint("flat_chest_width", landmarks["left"], landmarks["right"], 82.0),
        _constraint("body_length", (80.0, 15.0), (80.0, 104.0), 89.0),
    ]

    result = normalize_garment_mesh(
        image,
        landmarks=landmarks,
        constraints=constraints,
        region_labels=labels,
        max_local_deformation_fraction=0.04,
    )

    centre = result.source_vertices.mean(axis=0)
    scales = [c.target_pixels / c.source_pixels for c in constraints]
    baseline = (result.source_vertices - centre) * float(np.median(scales)) + centre
    displacement = np.abs(result.target_vertices - baseline).max(axis=1)
    span = max(float(np.ptp(baseline[:, 0])), float(np.ptp(baseline[:, 1])), 1.0)
    px = np.clip(np.rint(result.source_vertices[:, 0]).astype(int), 0, 159)
    py = np.clip(np.rint(result.source_vertices[:, 1]).astype(int), 0, 119)
    vertex_regions = labels[py, px]

    assert displacement[vertex_regions == 1].max() <= span * 0.1801
    assert displacement[vertex_regions == 2].max() <= span * 0.0501
    assert displacement[vertex_regions == 3].max() <= span * 0.0501



def test_flat_chest_width_anchor_moves_horizontally_without_lifting_armhole():
    image = np.zeros((100, 140, 4), dtype=np.uint8)
    image[10:90, 20:120, 3] = 255
    labels = np.zeros((100, 140), dtype=np.uint8)
    labels[10:90, 20:120] = 1
    start, end = (30.0, 50.0), (110.0, 50.0)
    chest = _constraint("flat_chest_width", start, end, 104.0)
    chest.measurement_name = "flat_chest_width"

    result = normalize_garment_mesh(
        image,
        landmarks={"armpit_l": start, "armpit_r": end},
        constraints=[chest],
        region_labels=labels,
        max_local_deformation_fraction=0.04,
    )

    centre = result.source_vertices.mean(axis=0)
    baseline = (result.source_vertices - centre) * (104.0 / 80.0) + centre
    start_index = int(np.argmin(np.linalg.norm(result.source_vertices - start, axis=1)))
    end_index = int(np.argmin(np.linalg.norm(result.source_vertices - end, axis=1)))
    vertical_shift = np.abs(result.target_vertices[[start_index, end_index], 1] - baseline[[start_index, end_index], 1])
    horizontal_shift = np.abs(result.target_vertices[[start_index, end_index], 0] - baseline[[start_index, end_index], 0])

    assert float(vertical_shift.max()) <= max(np.ptp(baseline[:, 0]), np.ptp(baseline[:, 1])) * 0.0401
    assert float(horizontal_shift.max()) <= max(np.ptp(baseline[:, 0]), np.ptp(baseline[:, 1])) * 0.1801




def test_body_length_constraint_can_correct_vertical_torso_dimension():
    image = np.zeros((140, 160, 4), dtype=np.uint8)
    image[10:130, 20:140, 3] = 255
    labels = np.zeros((140, 160), dtype=np.uint8)
    labels[10:130, 20:140] = 5
    top = (80.0, 20.0)
    hem = (80.0, 119.0)
    width = _constraint("flat_chest_width", (35.0, 65.0), (124.0, 65.0), 89.0)
    width.measurement_name = "flat_chest_width"
    body = _constraint("body_length", top, hem, 97.0)
    body.measurement_name = "body_length"

    result = normalize_garment_mesh(
        image,
        landmarks={"high_point_shoulder_center": top, "hem_center": hem},
        constraints=[width, body],
        region_labels=labels,
        max_local_deformation_fraction=0.04,
        max_nfev=360,
    )

    body_residual = next(item for item in result.residuals if item.constraint_id == "body_length")
    assert body_residual.within_tolerance
    assert abs(body_residual.error_mm) <= 0.5

def test_cuff_center_is_live_midpoint_not_an_independent_mesh_vertex():
    image = np.zeros((120, 160, 4), dtype=np.uint8)
    image[10:110, 10:150, 3] = 255

    shoulder = (100.0, 20.0)
    cuff_outer = (20.0, 70.0)
    cuff_inner = (50.0, 100.0)
    cuff_center = (
        (cuff_outer[0] + cuff_inner[0]) / 2.0,
        (cuff_outer[1] + cuff_inner[1]) / 2.0,
    )
    chest_left, chest_right = (35.0, 45.0), (115.0, 45.0)

    sleeve_source = float(np.linalg.norm(np.subtract(shoulder, cuff_center)))
    sleeve = _constraint("sleeve_length", shoulder, cuff_center, sleeve_source)
    sleeve.measurement_name = "sleeve_length"
    chest = _constraint("flat_chest_width", chest_left, chest_right, 84.0)
    chest.measurement_name = "flat_chest_width"

    result = normalize_garment_mesh(
        image,
        landmarks={
            "shoulder_l": shoulder,
            "cuff_l": cuff_outer,
            "cuff_l_inner": cuff_inner,
            "cuff_l_center": cuff_center,
        },
        constraints=[sleeve, chest],
        max_local_deformation_fraction=0.04,
    )

    output_outer = np.asarray(result.landmarks["cuff_l"])
    output_inner = np.asarray(result.landmarks["cuff_l_inner"])
    output_centre = np.asarray(result.landmarks["cuff_l_center"])
    output_shoulder = np.asarray(result.landmarks["shoulder_l"])

    assert np.allclose(
        output_centre, (output_outer + output_inner) * 0.5, atol=1e-6
    )
    # The residual report must use that same live endpoint midpoint.
    actual_sleeve_length = float(np.linalg.norm(output_shoulder - output_centre))
    assert abs(result.residuals[0].actual_pixels - actual_sleeve_length) < 1e-6

    # The derived centre is not part of the optimization mesh.
    assert np.min(
        np.linalg.norm(result.source_vertices - np.asarray(cuff_center), axis=1)
    ) > 1e-3