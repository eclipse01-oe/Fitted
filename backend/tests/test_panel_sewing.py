import cv2
import numpy as np
import pytest

from app.garment.utils.panel_sewing import PanelSewingError, _extract_simple_silhouette, _validate_simple_outline, sew_two_panels
from app.garment.utils.panel_sewing_boundaries import build_two_panel_geometry
from app.garment.utils.garment_3d_shape import shape_garment_3d

from test_panel_sewing_boundaries import _garment


def _garment_with_synthetic_back():
    garment = _garment()
    back = garment.back
    back.image_rgba = cv2.flip(back.image_rgba, 1)
    from app.garment.utils.preprocess_garment_image import PreprocessGarmentImage
    back.landmarks = PreprocessGarmentImage._mirror_landmarks_to_back_view(
        back.landmarks, image_width=back.image_rgba.shape[1]
    )
    return garment


def test_sews_four_panel_joins_into_one_connected_mesh_and_preserves_openings():
    garment = _garment_with_synthetic_back()
    geometry = build_two_panel_geometry(garment)
    mesh = sew_two_panels(
        geometry,
        garment.front,
        garment.back,
        panel_separation_px=24.0,
        grid_step=10,
        seam_samples=32,
        require_compatible_seams=True,
    )

    assert mesh.status == "connected"
    assert mesh.connected_component_count == 1
    assert mesh.seam_face_count == mesh.seam_boundary_edges_total
    assert set(mesh.seam_vertex_pairs) == {
        "left_upper_panel_join",
        "right_upper_panel_join",
        "left_lower_panel_join",
        "right_lower_panel_join",
    }
    assert mesh.open_edges == ("neckline", "left_cuff", "right_cuff", "hem")
    assert mesh.vertices.shape[1] == 3
    assert mesh.faces.shape[1] == 3
    assert np.isfinite(mesh.vertices).all()
    assert mesh.seam_boundary_edges_present == mesh.seam_boundary_edges_total, mesh.seam_boundary_edge_missing
    assert mesh.boundary_loop_count == 4
    assert mesh.boundary_branch_vertex_count == 0
    assert mesh.nonmanifold_edge_count == 0
    assert mesh.zero_area_face_count == 0


def test_measured_3d_shaping_adds_torso_and_sleeve_depth_and_uvs():
    garment = _garment_with_synthetic_back()
    geometry = build_two_panel_geometry(garment)
    mesh = sew_two_panels(
        geometry, garment.front, garment.back,
        panel_separation_px=24.0, grid_step=10, seam_samples=32,
        require_compatible_seams=True,
    )
    shaped = shape_garment_3d(
        mesh,
        garment.front.image_rgba[:, :, 3],
        garment.front.landmarks,
        chest_circumference_px=1180.0,
    )

    assert shaped.vertices.shape == mesh.vertices.shape
    assert shaped.faces.shape == mesh.faces.shape
    assert shaped.uv_coordinates.shape == (len(shaped.vertices), 2)
    assert np.isfinite(shaped.vertices).all()
    assert np.isfinite(shaped.uv_coordinates).all()
    # The fixture silhouette is only ~120 px wide; the shell depth is
    # derived from that image-space width and the configured 0.72 depth prior.
    # Do not compare this small synthetic fixture against the 1180 px test
    # circumference as though it were a circular radius.
    assert np.ptp(shaped.vertices[:, 2]) > 80.0
    assert shaped.connected_component_count == mesh.connected_component_count
    assert shaped.boundary_loop_count == mesh.boundary_loop_count
    assert shaped.nonmanifold_edge_count == 0
    assert shaped.zero_area_face_count == 0



def test_3d_torso_uses_independent_shoulder_width_measurement():
    garment = _garment_with_synthetic_back()
    geometry = build_two_panel_geometry(garment)
    mesh = sew_two_panels(
        geometry, garment.front, garment.back,
        panel_separation_px=24.0, grid_step=10, seam_samples=32,
        require_compatible_seams=True,
    )
    shoulder_width_px = 80.0
    shaped = shape_garment_3d(
        mesh,
        garment.front.image_rgba[:, :, 3],
        garment.front.landmarks,
        chest_circumference_px=1180.0,
        shoulder_width_px=shoulder_width_px,
        sleeve_length_px=40.0,
    )

    front = mesh.vertices[:mesh.front_vertex_count]
    left = np.asarray(garment.front.landmarks["shoulder_l"], dtype=np.float64)
    right = np.asarray(garment.front.landmarks["shoulder_r"], dtype=np.float64)
    left_index = int(np.argmin(np.linalg.norm(front[:, :2] - np.asarray([left[0], -left[1]]), axis=1)))
    right_index = int(np.argmin(np.linalg.norm(front[:, :2] - np.asarray([right[0], -right[1]]), axis=1)))
    projected_span = abs(float(shaped.vertices[right_index, 0] - shaped.vertices[left_index, 0]))
    # The silhouette-driven shell keeps the measured shoulder chord;
    # chest circumference no longer compresses it through a circular map.
    assert projected_span == pytest.approx(shoulder_width_px, abs=2.0)

    cuff = np.mean(
        np.asarray([
            garment.front.landmarks["cuff_l"],
            garment.front.landmarks["cuff_l_inner"],
        ], dtype=np.float64),
        axis=0,
    )
    shoulder_index = left_index
    cuff_index = int(np.argmin(np.linalg.norm(front[:, :2] - np.asarray([cuff[0], -cuff[1]]), axis=1)))
    source_dx = float(left[0] - cuff[0])
    source_length = float(np.hypot(source_dx, left[1] - cuff[1]))
    expected_sleeve_dx = 40.0 * source_dx / source_length
    assert abs(float(shaped.vertices[shoulder_index, 0] - shaped.vertices[cuff_index, 0])) == pytest.approx(
        expected_sleeve_dx, abs=2.0
    )



def test_refuses_incompatible_seams_when_strict_sewing_requested():
    garment = _garment_with_synthetic_back()
    geometry = build_two_panel_geometry(garment)
    geometry = type(geometry)(
        front=geometry.front,
        back=geometry.back,
        sewing_pairs=tuple(
            type(pair)(
                name=pair.name,
                front=pair.front,
                back=pair.back,
                relative_length_difference=0.5,
                normalized_shape_difference=0.5,
                status="review",
            )
            for pair in geometry.sewing_pairs
        ),
        length_tolerance=geometry.length_tolerance,
        shape_tolerance=geometry.shape_tolerance,
        status="review",
    )

    with pytest.raises(PanelSewingError, match="need review"):
        sew_two_panels(
            geometry, garment.front, garment.back,
            require_compatible_seams=True,
        )


def test_duplicate_pslg_points_are_merged_and_segments_remapped():
    from app.garment.utils.panel_sewing import _merge_duplicate_points

    points = np.asarray([
        [0.0, 0.0], [1.0, 0.0], [1.0 + 1e-7, 0.0],
        [1.0, 1.0], [0.0, 1.0], [0.5, 0.5],
    ])
    segments = np.asarray([[0, 1], [2, 3], [3, 4], [4, 0]], dtype=np.int32)

    merged, remapped = _merge_duplicate_points(points, segments, tolerance=1e-5)

    assert len(merged) == 5
    assert remapped.tolist() == [[0, 1], [1, 2], [2, 3], [3, 0]]
    assert len({tuple(sorted(edge)) for edge in remapped.tolist()}) == len(remapped)


@pytest.mark.parametrize("outline", [
    np.asarray([[0, 0], [2, 2], [0, 2], [2, 0]], dtype=float),
    np.asarray([[0, 0], [2, 0], [1, 0], [2, 2], [0, 2]], dtype=float),
])
def test_rejects_self_crossing_or_self_touching_panel_outline(outline):
    from app.garment.utils.panel_sewing import _validate_simple_outline

    with pytest.raises(PanelSewingError, match="zero area|self-touches or crosses"):
        _validate_simple_outline(outline)


def test_isotonic_contour_positions_remove_projection_backtracking():
    from app.garment.utils.panel_sewing import _isotonic_positions

    fitted = _isotonic_positions(np.asarray([0.0, 2.0, 1.0, 3.0, 2.5, 5.0]), 5.0)

    assert fitted[0] == 0.0
    assert fitted[-1] == 5.0
    assert np.all(np.diff(fitted) >= 0.0)



def test_diagonal_pixel_contact_is_resolved_without_changing_source_mask():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:10, 2:10] = 255
    mask[10:18, 10:18] = 255
    original = mask.copy()

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    raw = contours[0].reshape(-1, 2).astype(float)
    with pytest.raises(PanelSewingError, match="self-touches or crosses"):
        _validate_simple_outline(raw)

    simple = _extract_simple_silhouette(mask, view_name="diagonal-contact")

    _validate_simple_outline(simple)
    assert np.array_equal(mask, original)
    assert len(simple) < len(raw)
