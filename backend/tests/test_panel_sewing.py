import cv2
import numpy as np
import pytest

from app.garment.utils.panel_sewing import PanelSewingError, sew_two_panels
from app.garment.utils.panel_sewing_boundaries import build_two_panel_geometry

from test_panel_sewing_boundaries import _garment


def _garment_with_synthetic_back():
    garment = _garment()
    back = garment.back
    width = back.image_rgba.shape[1]
    back.image_rgba = cv2.flip(back.image_rgba, 1)
    back.landmarks = {
        name: (float(width - 1 - point[0]), float(point[1]))
        for name, point in back.landmarks.items()
    }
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
