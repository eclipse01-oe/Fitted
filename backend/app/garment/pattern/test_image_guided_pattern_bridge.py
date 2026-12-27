"""Tests for the calibrated image-to-physical-pattern bridge."""

import unittest
from dataclasses import replace
from math import hypot
from types import SimpleNamespace

from app.garment.garment_config.garment_profiles import (
    SHORT_SLEEVE_SHIRT_CONSTRUCTION,
)
from app.garment.pattern.coordinate_calibration import (
    FrontBackCoordinateCalibrator,
    ViewScaleReference,
)
from app.garment.pattern.image_guided_pattern_bridge import (
    ImageGuidedPatternBridge,
)
from app.garment.pattern.measurement_geometry_normalization import (
    _distance,
    _fit_path_length,
    _reconcile_synthetic_back_seams,
)
from app.garment.pattern.panel_geometry_reconstruction import (
    PatternPanelGeometryReconstructor,
)
from app.garment.pattern.edge_geometry_reconstruction import (
    PatternEdgeGeometryReconstructor,
)
from app.garment.pattern.reconstruction_types import (
    GarmentReconstruction,
    GarmentViewReconstruction,
    ReconstructedBoundarySegment,
    ObservedFeaturePath,
)


_BASE_LANDMARKS = {
    "collar_l": (42.0, 10.0),
    "collar_r": (58.0, 10.0),
    "collar_inner_edge_anchor_1": (45.0, 14.0),
    "collar_center_inner": (50.0, 15.0),
    "collar_inner_edge_anchor_2": (55.0, 14.0),
    "shoulder_l": (30.0, 20.0),
    "shoulder_r": (70.0, 20.0),
    "armpit_l": (34.0, 42.0),
    "armpit_r": (66.0, 42.0),
    "side_seam_l_upper": (32.0, 55.0),
    "side_seam_l_mid": (33.0, 72.0),
    "side_seam_r_upper": (68.0, 55.0),
    "side_seam_r_mid": (67.0, 72.0),
    "hem_l_corner": (37.0, 90.0),
    "hem_center": (50.0, 92.0),
    "hem_r_corner": (63.0, 90.0),
    "sleeve_l_outer_edge_mid": (14.0, 27.0),
    "sleeve_l_inner_edge": (28.0, 46.0),
    "cuff_l": (10.0, 45.0),
    "cuff_l_inner": (22.0, 48.0),
    "sleeve_r_outer_edge_mid": (86.0, 27.0),
    "sleeve_r_inner_edge": (72.0, 46.0),
    "cuff_r": (90.0, 45.0),
    "cuff_r_inner": (78.0, 48.0),
}


def _curve_path(start, end, bend):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    normal = (-dy / length, dx / length)
    return tuple(
        (
            start[0] + dx * (index / 8)
            + normal[0] * 4.0 * bend * (index / 8) * (1 - index / 8),
            start[1] + dy * (index / 8)
            + normal[1] * 4.0 * bend * (index / 8) * (1 - index / 8),
        )
        for index in range(9)
    )


def _make_view(view, scale, offset):
    landmarks = {
        name: (
            point[0] * scale + offset[0],
            point[1] * scale + offset[1],
        )
        for name, point in _BASE_LANDMARKS.items()
    }
    silhouette_pairs = (
        ("shoulder_l", "sleeve_l_outer_edge_mid"),
        ("sleeve_l_outer_edge_mid", "cuff_l"),
        ("cuff_l", "cuff_l_inner"),
        ("shoulder_r", "sleeve_r_outer_edge_mid"),
        ("sleeve_r_outer_edge_mid", "cuff_r"),
        ("cuff_r", "cuff_r_inner"),
        ("hem_l_corner", "hem_center"),
        ("hem_center", "hem_r_corner"),
    )
    segments = tuple(
        ReconstructedBoundarySegment(
            start_landmark=start,
            end_landmark=end,
            connection="line",
            contour_index=0,
            points=(landmarks[start], landmarks[end]),
            max_deviation_px=0.0,
            geometry_source="silhouette",
        )
        for start, end in silhouette_pairs
    )
    feature_paths = []
    bends = (
        {"l": 5.0, "r": -3.0}
        if view == "front"
        else {"l": 7.0, "r": -6.0}
    )
    for side in ("l", "r"):
        base_path = _curve_path(
            _BASE_LANDMARKS[f"shoulder_{side}"],
            _BASE_LANDMARKS[f"armpit_{side}"],
            bends[side],
        )
        path = tuple(
            (point[0] * scale + offset[0], point[1] * scale + offset[1])
            for point in base_path
        )
        side_name = "left" if side == "l" else "right"
        feature_paths.extend((
            ObservedFeaturePath(
                name=f"{view}_{side_name}_armhole",
                points=path,
                source="synthetic_ground_truth",
            ),
        ))

    return GarmentViewReconstruction(
        view=view,
        silhouette_contours=(
            (
                (0.0, 0.0),
                (150.0 * scale, 0.0),
                (150.0 * scale, 150.0 * scale),
                (0.0, 150.0 * scale),
            ),
        ),
        silhouette_hole_contours=(),
        landmarks=landmarks,
        regions=(),
        construction_junctions={
            "armpit_l": landmarks["armpit_l"],
            "armpit_r": landmarks["armpit_r"],
        },
        landmark_contour_projections={},
        original_shape=(150, 150),
        processed_shape=(150, 150),
        coordinate_scale=(1.0, 1.0),
        outer_boundary_segments=segments,
        observed_feature_paths=tuple(feature_paths),
    )


def _make_reconstruction():
    return GarmentReconstruction(
        garment_id="image-bridge-test",
        profile_name="short_sleeve_shirt",
        # The bridge tests geometry and does not need real image payloads.
        source_images=SimpleNamespace(front=b"", back=b""),
        views={
            "front": _make_view("front", 1.0, (0.0, 0.0)),
            "back": _make_view("back", 1.05, (4.0, 3.0)),
        },
    )


def _polyline_length(points):
    return sum(
        hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(points, points[1:])
    )


def calibrated_references():
    return (
        ViewScaleReference(
            view="front",
            start_landmark="shoulder_l",
            end_landmark="shoulder_r",
            physical_length=400.0,
            unit="mm",
            label="front shoulder width",
            physical_axis="horizontal",
        ),
        ViewScaleReference(
            view="front",
            start_landmark="collar_center_inner",
            end_landmark="hem_center",
            physical_length=770.0,
            unit="mm",
            label="front centre-neckline-to-hem length",
            physical_axis="vertical",
        ),
        ViewScaleReference(
            view="back",
            start_landmark="shoulder_l",
            end_landmark="shoulder_r",
            physical_length=400.0,
            unit="mm",
            label="back shoulder width",
            physical_axis="horizontal",
        ),
        ViewScaleReference(
            view="back",
            start_landmark="collar_center_inner",
            end_landmark="hem_center",
            physical_length=770.0,
            unit="mm",
            label="back centre-neckline-to-hem length",
            physical_axis="vertical",
        ),
    )


class SyntheticBackSeamReconciliationTests(unittest.TestCase):
    def test_estimated_back_shoulders_and_sleeves_mate_to_adjusted_front(self):
        front_left = ((-250.0, 30.0), (-130.0, 20.0))
        front_right = ((130.0, 20.0), (250.0, 30.0))
        back_left = ((-70.0, 10.0), (-240.0, 30.0))
        back_right = ((240.0, 30.0), (70.0, 10.0))
        front_cap = ((-10.0, 0.0), (-10.0, 30.0))
        front_outline = ((-10.0, 30.0), (20.0, 30.0))
        front_cuff = ((20.0, 30.0), (20.0, 0.0))
        front_underarm = ((-10.0, 0.0), (20.0, 0.0))
        back_body = {
            "name": "back_bodice",
            "outline": [
                [-240.0, 30.0], [-70.0, 10.0], [70.0, 10.0],
                [240.0, 30.0], [250.0, 200.0], [-250.0, 200.0],
            ],
            "edges": [
                {"name": "back_left_shoulder", "points": [list(p) for p in back_left]},
                {"name": "back_right_shoulder", "points": [list(p) for p in back_right]},
                {"name": "back_left_armhole", "points": [[-240.0, 30.0], [-240.0, 50.0]]},
                {"name": "back_right_armhole", "points": [[240.0, 30.0], [240.0, 50.0]]},
            ],
            "landmarks_mm": {
                "collar_l": [-70.0, 10.0],
                "collar_r": [70.0, 10.0],
                "shoulder_l": [-240.0, 30.0],
                "shoulder_r": [240.0, 30.0],
            },
        }

        def sleeve(name):
            features = {
                "cap": (front_cap, ((-10.0, 0.0), (-10.0, 24.0))),
                "outline": (front_outline, ((-10.0, 24.0), (25.0, 24.0))),
                "cuff": (front_cuff, ((25.0, 24.0), (25.0, 0.0))),
                "underarm": (front_underarm, ((-10.0, 0.0), (25.0, 0.0))),
            }
            edges = []
            for feature, (front_path, back_path) in features.items():
                edges.append({
                    "name": f"{name}_front_{feature}",
                    "points": [list(point) for point in front_path],
                })
                edges.append({
                    "name": f"{name}_back_{feature}",
                    "points": [list(point) for point in back_path],
                })
            return {
                "name": name,
                "outline": [[-10.0, 0.0], [-10.0, 30.0], [20.0, 30.0], [20.0, 0.0]],
                "edges": edges,
            }

        pieces = {
            "front_bodice": {"name": "front_bodice"},
            "back_bodice": back_body,
            "left_sleeve": sleeve("left_sleeve"),
            "right_sleeve": sleeve("right_sleeve"),
        }
        transformed_edges = {
            "front_left_shoulder": front_left,
            "front_right_shoulder": front_right,
            "back_left_shoulder": back_left,
            "back_right_shoulder": back_right,
        }
        for piece_name in ("left_sleeve", "right_sleeve"):
            for feature, path_points in (
                ("cap", front_cap),
                ("outline", front_outline),
                ("cuff", front_cuff),
                ("underarm", front_underarm),
            ):
                transformed_edges[f"{piece_name}_front_{feature}"] = path_points
                transformed_edges[f"{piece_name}_back_{feature}"] = tuple(reversed(path_points))

        landmarks = {
            "back_bodice": {
                "collar_l": (-70.0, 10.0),
                "collar_r": (70.0, 10.0),
                "shoulder_l": (-240.0, 30.0),
                "shoulder_r": (240.0, 30.0),
            }
        }

        reconciled = _reconcile_synthetic_back_seams(
            piece_by_name=pieces,
            transformed_edges=transformed_edges,
            transformed_landmarks_by_piece=landmarks,
        )
        self.assertEqual(len(reconciled), 6)
        for side in ("left", "right"):
            for feature in ("cap", "outline"):
                self.assertEqual(
                    transformed_edges[f"{side}_sleeve_back_{feature}"],
                    transformed_edges[f"{side}_sleeve_front_{feature}"],
                )
            for feature in ("cuff", "underarm"):
                self.assertEqual(
                    transformed_edges[f"{side}_sleeve_back_{feature}"],
                    tuple(reversed(transformed_edges[f"{side}_sleeve_front_{feature}"])),
                )
            self.assertAlmostEqual(
                _polyline_length(transformed_edges[f"{side}_sleeve_back_underarm"]),
                _polyline_length(front_underarm),
                delta=0.2,
            )
        for side in ("left", "right"):
            self.assertAlmostEqual(
                _polyline_length(transformed_edges[f"back_{side}_armhole"]),
                _polyline_length(front_cap),
                delta=0.2,
            )
        self.assertAlmostEqual(
            _distance(
                landmarks["back_bodice"]["shoulder_l"],
                landmarks["back_bodice"]["shoulder_r"],
            ),
            480.0,
            places=6,
        )

    def test_synthetic_curve_length_fit_preserves_endpoints(self):
        source = ((0.0, 0.0), (0.0, 100.0))
        fitted = _fit_path_length(list(source), 130.0)
        self.assertEqual(fitted[0], source[0])
        self.assertAlmostEqual(fitted[-1][0], source[-1][0], places=8)
        self.assertAlmostEqual(fitted[-1][1], source[-1][1], places=8)
        self.assertAlmostEqual(_polyline_length(fitted), 130.0, delta=0.2)



class ImageGuidedPatternBridgeTests(unittest.TestCase):
    def setUp(self):
        self.reconstruction = _make_reconstruction()
        self.construction = SHORT_SLEEVE_SHIRT_CONSTRUCTION
        self.references = calibrated_references()
        self.document = ImageGuidedPatternBridge().build_document(
            self.reconstruction,
            self.construction,
            self.references,
        )
        self.pieces = {
            piece["name"]: piece
            for piece in self.document["pieces"]
        }

    def test_exports_six_point_view_alignment_diagnostics(self):
        diagnostics = self.document["view_alignment_diagnostics"]
        self.assertEqual(
            diagnostics["method"],
            "six_point_rigid_per_view_mm",
        )
        self.assertEqual(
            diagnostics["diagnostic_stage"],
            "pre_measurement_normalization",
        )
        self.assertEqual(diagnostics["fit_space"], "per_view_mm_from_references")
        self.assertEqual(diagnostics["residual_units"], "front_image_pixels")
        self.assertEqual(len(diagnostics["sleeves"]), 2)

        for piece_name in ("left_sleeve", "right_sleeve"):
            piece = self.pieces[piece_name]
            alignment = piece["view_alignment"]
            self.assertEqual(alignment["landmark_count"], 6)
            self.assertEqual(
                len(alignment["landmarks_ranked_by_residual"]),
                6,
            )
            residuals = [
                item["residual_px"]
                for item in alignment["landmarks_ranked_by_residual"]
            ]
            self.assertEqual(residuals, sorted(residuals, reverse=True))
            self.assertEqual(
                alignment["largest_residual_landmark"],
                alignment["landmarks_ranked_by_residual"][0]["name"],
            )
            if sum(value * value for value in residuals) > 0:
                self.assertAlmostEqual(
                    sum(
                        item["squared_error_share"]
                        for item in alignment["landmarks_ranked_by_residual"]
                    ),
                    1.0,
                )

    def test_back_sleeve_edge_keeps_its_calibrated_physical_length(self):
        calibration = FrontBackCoordinateCalibrator().calibrate(
            self.reconstruction,
            self.references,
        )
        edge_definitions = {
            edge.name: edge
            for edge in self.construction.edges
        }
        raw_back_path = PatternEdgeGeometryReconstructor().resolve_edge(
            edge_definitions["left_sleeve_back_underarm"],
            self.reconstruction.views["back"],
        ).points
        back_matrix = calibration.views["back"].pixel_to_mm_matrix
        self.assertIsNotNone(back_matrix)

        mapped_back_path = [
            (
                back_matrix[0][0] * x + back_matrix[0][1] * y,
                back_matrix[1][0] * x + back_matrix[1][1] * y,
            )
            for x, y in raw_back_path
        ]
        source_physical_length = sum(
            ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            for a, b in zip(mapped_back_path, mapped_back_path[1:])
        )

        sleeve_edges = {
            edge["name"]: edge
            for edge in self.pieces["left_sleeve"]["edges"]
        }
        exported_back_path = sleeve_edges["left_sleeve_back_underarm"]["points"]
        exported_physical_length = sum(
            ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            for a, b in zip(exported_back_path, exported_back_path[1:])
        )

        self.assertAlmostEqual(
            exported_physical_length,
            source_physical_length,
            places=6,
        )

    def test_back_view_local_shape_difference_survives_rigid_alignment(self):
        back = self.reconstruction.views["back"]
        landmarks = dict(back.landmarks)
        x, y = landmarks["sleeve_l_inner_edge"]
        landmarks["sleeve_l_inner_edge"] = (x + 4.0, y + 2.0)
        changed_back = replace(back, landmarks=landmarks)
        changed_reconstruction = replace(
            self.reconstruction,
            views={
                **self.reconstruction.views,
                "back": changed_back,
            },
        )

        document = ImageGuidedPatternBridge().build_document(
            changed_reconstruction,
            self.construction,
            self.references,
        )
        sleeve = next(
            piece for piece in document["pieces"]
            if piece["name"] == "left_sleeve"
        )
        edges = {edge["name"]: edge["points"] for edge in sleeve["edges"]}
        front_length = _polyline_length(edges["left_sleeve_front_underarm"])
        back_length = _polyline_length(edges["left_sleeve_back_underarm"])

        self.assertGreater(abs(front_length - back_length), 5.0)

    def test_requires_affine_transforms_for_both_views(self):
        with self.assertRaisesRegex(ValueError, "requires usable horizontal/vertical affine transforms"):
            ImageGuidedPatternBridge().build_document(
                self.reconstruction,
                self.construction,
                self.references[:2],
            )

    def test_rejects_collinear_scale_references(self):
        collinear = (
            self.references[0],
            ViewScaleReference(
                "front", "armpit_l", "armpit_r", 320.0, "mm",
                "front underarm width",
            ),
            self.references[2],
            ViewScaleReference(
                "back", "armpit_l", "armpit_r", 320.0, "mm",
                "back underarm width",
            ),
        )
        with self.assertRaisesRegex(ValueError, "missing vertical"):
            ImageGuidedPatternBridge().build_document(
                self.reconstruction,
                self.construction,
                collinear,
            )

    def test_rejects_inconsistent_reference_scales(self):
        inconsistent = (
            *self.references[:2],
            ViewScaleReference(
                "front", "armpit_l", "armpit_r", 200.0, "mm",
                "inconsistent repeated horizontal underarm span",
                physical_axis="horizontal",
            ),
            *self.references[2:],
        )
        with self.assertRaisesRegex(ValueError, "requires usable horizontal/vertical affine transforms"):
            ImageGuidedPatternBridge().build_document(
                self.reconstruction,
                self.construction,
                inconsistent,
            )

    def test_exports_four_distinct_panels_in_millimetres(self):
        self.assertEqual(self.document["units"], "mm")
        self.assertEqual(self.document["physical_scale"]["status"], "affine_estimated")
        self.assertEqual(self.document["physical_scale"]["calibration_method"], "two_axis_affine")
        self.assertFalse(self.document["physical_scale"]["independently_validated"])
        self.assertTrue(self.document["requires_visual_review"])
        self.assertEqual(
            set(self.pieces),
            {
                "front_bodice",
                "back_bodice",
                "left_sleeve",
                "right_sleeve",
            },
        )
        for piece in self.pieces.values():
            self.assertEqual(piece["coordinate_space"], "physical_pattern_mm")
            self.assertGreater(len(piece["outline"]), 20)
            self.assertTrue(all(len(point) == 2 for point in piece["outline"]))

    def test_bodice_shoulder_line_is_normalized_to_thirty_millimetres(self):
        front = self.pieces["front_bodice"]
        edges = {edge["name"]: edge for edge in front["edges"]}
        left_shoulder_point = edges["front_left_shoulder"]["points"][-1]
        right_shoulder_point = edges["front_right_shoulder"]["points"][0]
        self.assertAlmostEqual(left_shoulder_point[1], 30.0, places=6)
        self.assertAlmostEqual(right_shoulder_point[1], 30.0, places=6)

    def test_sleeve_cuff_is_centered_and_below_the_shoulder(self):
        sleeve = self.pieces["left_sleeve"]
        edges = {edge["name"]: edge for edge in sleeve["edges"]}
        cuff_points = edges["left_sleeve_front_cuff"]["points"]
        cuff_center_x = sum(point[0] for point in cuff_points) / len(cuff_points)
        shoulder = edges["left_sleeve_front_cap"]["points"][-1]
        cuff_center_y = sum(point[1] for point in cuff_points) / len(cuff_points)

        self.assertAlmostEqual(cuff_center_x, 0.0, places=6)
        self.assertAlmostEqual(shoulder[1], 30.0, places=6)
        self.assertGreater(cuff_center_y, 30.0)

    def test_every_configured_seam_has_a_provenance_aware_length_check(self):
        checks = self.document["sewing_validation"]["checks"]
        self.assertEqual(len(checks), len(self.construction.seams))
        self.assertFalse(self.document["sewing_validation"]["all_seams_compatible"])
        self.assertFalse(self.document["sewing_validation"]["length_compatibility_passed"])
        self.assertFalse(self.document["sewing_validation"]["sewing_ready"])
        self.assertEqual(
            self.document["sewing_validation"]["readiness_status"],
            "not_verified",
        )
        shared_inference_seams = {
            "left_front_armhole",
            "left_back_armhole",
            "right_front_armhole",
            "right_back_armhole",
        }
        for check in checks:
            self.assertGreater(check["length_a_mm"], 0.0)
            self.assertGreater(check["length_b_mm"], 0.0)
            self.assertGreaterEqual(check["relative_difference"], 0.0)
            self.assertIn(
                check["diagnostic_status"],
                ("within_tolerance", "mismatch"),
            )
            self.assertEqual(check["status"], "provisional")
            self.assertTrue(check["review_reasons"])
            if check["name"] in shared_inference_seams:
                self.assertEqual(check["comparison_basis"], "shared_inference")
                self.assertAlmostEqual(check["relative_difference"], 0.0)
            else:
                self.assertEqual(
                    check["comparison_basis"],
                    "cross_view_physical_estimate",
                )

        self.assertEqual(
            self.document["sewing_validation"]["provisional_seam_count"],
            10,
        )
        self.assertEqual(
            self.document["sewing_validation"]["shared_inference_seam_count"],
            4,
        )

    def test_verified_flat_lay_views_and_validated_scales_allow_cross_view_checks(self):
        references = (
            *self.references,
            ViewScaleReference(
                "front", "side_seam_l_upper", "side_seam_r_upper",
                360.0, "mm", "front second horizontal reference",
                physical_axis="horizontal",
            ),
            ViewScaleReference(
                "front", "side_seam_l_upper", "side_seam_l_mid",
                170.0, "mm", "front second vertical reference",
                physical_axis="vertical",
            ),
            ViewScaleReference(
                "back", "side_seam_l_upper", "side_seam_r_upper",
                360.0, "mm", "back second horizontal reference",
                physical_axis="horizontal",
            ),
            ViewScaleReference(
                "back", "side_seam_l_upper", "side_seam_l_mid",
                170.0, "mm", "back second vertical reference",
                physical_axis="vertical",
            ),
        )
        back = self.reconstruction.views["back"]
        landmarks = dict(back.landmarks)
        x, y = landmarks["sleeve_r_inner_edge"]
        landmarks["sleeve_r_inner_edge"] = (x + 12.0, y + 6.0)
        changed_back = replace(back, landmarks=landmarks)
        changed_reconstruction = replace(
            self.reconstruction,
            views={
                **self.reconstruction.views,
                "back": changed_back,
            },
        )
        document = ImageGuidedPatternBridge().build_document(
            changed_reconstruction,
            self.construction,
            references,
            source_types_by_view={
                "front": "flat_lay",
                "back": "flat_lay",
            },
        )
        self.assertEqual(document["physical_scale"]["status"], "calibrated")
        cross_view_checks = [
            item for item in document["sewing_validation"]["checks"]
            if item["comparison_basis"] == "cross_view_physical_estimate"
        ]
        self.assertEqual(len(cross_view_checks), 6)
        self.assertEqual(
            document["sewing_validation"]["shared_inference_seam_count"],
            4,
        )
        self.assertEqual(
            document["sewing_validation"]["provisional_seam_count"],
            4,
        )
        self.assertTrue(
            all(item["status"] in ("within_tolerance", "mismatch")
                for item in cross_view_checks)
        )
        self.assertFalse(
            any(item["status"] == "provisional" for item in cross_view_checks)
        )
        right_underarm = next(
            item for item in cross_view_checks
            if item["name"] == "right_sleeve_underarm"
        )
        self.assertEqual(right_underarm["status"], "mismatch")
        self.assertEqual(right_underarm["diagnostic_status"], "mismatch")
        self.assertGreater(right_underarm["relative_difference"], 0.15)
        self.assertEqual(right_underarm["review_reasons"], [])

    def test_measurement_constraints_are_checked_against_image_geometry(self):
        measurements = {
            name: {"value_mm": 1000.0}
            for name in (
                "flat_chest_width",
                "body_length",
                "shoulder_width",
                "sleeve_length",
            )
        }
        document = ImageGuidedPatternBridge().build_document(
            self.reconstruction,
            self.construction,
            self.references,
            measurements_mm=measurements,
            source_types_by_view={
                "front": "catalog_product_image",
                "back": "synthetic_estimated",
            },
        )
        self.assertEqual(document["measurement_validation"]["status"], "review_required")
        self.assertGreaterEqual(len(document["measurement_validation"]["checks"]), 4)
        self.assertTrue(
            all(
                item["status"] == "provisional"
                for item in document["measurement_validation"]["checks"]
            )
        )
        self.assertTrue(
            all(
                item["diagnostic_status"] in ("within_tolerance", "mismatch")
                for item in document["measurement_validation"]["checks"]
            )
        )
        self.assertTrue(
            any(
                item["diagnostic_status"] == "mismatch"
                for item in document["measurement_validation"]["checks"]
            )
        )

    def test_edge_provenance_distinguishes_traced_and_provisional_geometry(self):
        edges = [
            edge
            for piece in self.document["pieces"]
            for edge in piece["edges"]
        ]
        self.assertTrue(edges)
        self.assertTrue(all("provenance" in edge for edge in edges))

        traced = next(
            edge for edge in edges
            if edge["provenance"]["type"] == "synthetic_ground_truth"
        )
        self.assertEqual(traced["geometry_status"], "resolved")
        self.assertIsNone(traced["provenance"]["confidence"]["score"])
        self.assertEqual(
            traced["provenance"]["confidence"]["status"],
            "unscored",
        )

        provisional = next(
            edge for edge in edges if edge["geometry_status"] == "provisional"
        )
        self.assertEqual(provisional["provenance"]["type"], "provisional")
        self.assertIsNone(provisional["provenance"]["confidence"]["score"])
        self.assertEqual(
            provisional["provenance"]["confidence"]["status"],
            "unscored",
        )

    def test_image_source_provenance_distinguishes_synthetic_back_edges(self):
        back = self.reconstruction.views["back"]
        landmarks = dict(back.landmarks)
        x, y = landmarks["sleeve_r_inner_edge"]
        landmarks["sleeve_r_inner_edge"] = (x + 12.0, y + 6.0)
        changed_back = replace(back, landmarks=landmarks)
        changed_reconstruction = replace(
            self.reconstruction,
            views={
                **self.reconstruction.views,
                "back": changed_back,
            },
        )
        document = ImageGuidedPatternBridge().build_document(
            changed_reconstruction,
            self.construction,
            self.references,
            source_types_by_view={
                "front": "catalog_product_image",
                "back": "synthetic_estimated",
            },
        )
        edges = {
            edge["name"]: edge
            for piece in document["pieces"]
            for edge in piece["edges"]
        }

        front_edge = edges["left_sleeve_front_underarm"]
        self.assertEqual(
            front_edge["provenance"]["type"],
            "provisional",
        )
        self.assertEqual(front_edge["geometry_status"], "provisional")
        self.assertEqual(
            front_edge["provenance"]["source_type"],
            "catalog_product_image",
        )

        back_edge = edges["left_sleeve_back_underarm"]
        self.assertEqual(
            back_edge["provenance"]["type"],
            "provisional",
        )
        self.assertEqual(back_edge["geometry_status"], "provisional")
        self.assertEqual(
            back_edge["provenance"]["source_type"],
            "synthetic_estimated",
        )
        self.assertIsNone(back_edge["provenance"]["confidence"]["score"])
        self.assertEqual(
            back_edge["provenance"]["confidence"]["status"],
            "synthetic_estimate_unscored",
        )

        source_counts = document["geometry_provenance"]
        front_resolved = sum(
            1 for edge in edges.values()
            if edge["geometry_status"] == "resolved"
            and edge["provenance"]["source_view"] == "front"
        )
        back_resolved = sum(
            1 for edge in edges.values()
            if edge["geometry_status"] == "resolved"
            and edge["provenance"]["source_view"] == "back"
        )
        self.assertEqual(source_counts["observed_edge_count"], 0)
        self.assertEqual(
            source_counts["catalog_reference_edge_count"],
            front_resolved,
        )
        self.assertEqual(
            source_counts["synthetic_estimated_edge_count"],
            back_resolved,
        )

        seam_checks = {
            item["name"]: item
            for item in document["sewing_validation"]["checks"]
        }
        right_underarm = seam_checks["right_sleeve_underarm"]
        self.assertEqual(right_underarm["status"], "provisional")
        self.assertEqual(right_underarm["diagnostic_status"], "within_tolerance")
        self.assertLessEqual(right_underarm["relative_difference"], 0.15)
        self.assertTrue(right_underarm["review_reasons"])
        self.assertEqual(
            document["sewing_validation"]["diagnostic_mismatch_count"],
            sum(
                item["diagnostic_status"] == "mismatch"
                for item in document["sewing_validation"]["checks"]
            ),
        )

    def test_real_measurements_normalize_local_geometry_and_preserve_observations(self):
        measurements = {
            "shoulder_width": {
                "value_mm": 350.0,
                "source": "tape_measure",
                "confidence": 1.0,
                "apply_to_geometry": True,
            },
            "sleeve_length": {
                "value_mm": 220.0,
                "source": "tape_measure",
                "confidence": 1.0,
                "apply_to_geometry": True,
                "measurement_path": "straight_line_shoulder_to_cuff_center_chord",
            },
        }
        document = ImageGuidedPatternBridge().build_document(
            self.reconstruction,
            self.construction,
            self.references,
            measurements_mm=measurements,
            source_types_by_view={
                "front": "catalog_product_image",
                "back": "synthetic_estimated",
            },
        )
        pieces = {piece["name"]: piece for piece in document["pieces"]}

        for view_name in ("front", "back"):
            bodice = pieces[f"{view_name}_bodice"]
            landmarks = bodice["landmarks_mm"]
            normalized_width = hypot(
                landmarks["shoulder_r"][0] - landmarks["shoulder_l"][0],
                landmarks["shoulder_r"][1] - landmarks["shoulder_l"][1],
            )
            observed_landmarks = bodice["observed_geometry"]["landmarks_mm"]
            observed_width = hypot(
                observed_landmarks["shoulder_r"][0] - observed_landmarks["shoulder_l"][0],
                observed_landmarks["shoulder_r"][1] - observed_landmarks["shoulder_l"][1],
            )
            self.assertAlmostEqual(normalized_width, 350.0, places=6)
            self.assertGreater(observed_width, normalized_width)
            self.assertNotEqual(
                bodice["observed_geometry"]["landmarks_mm"]["shoulder_l"],
                landmarks["shoulder_l"],
            )

        for piece_name in ("left_sleeve", "right_sleeve"):
            sleeve = pieces[piece_name]
            edges = {edge["name"]: edge for edge in sleeve["edges"]}
            for view_name in ("front", "back"):
                cap = edges[f"{piece_name}_{view_name}_cap"]["points"]
                cuff = edges[f"{piece_name}_{view_name}_cuff"]["points"]
                cuff_center = (
                    (cuff[0][0] + cuff[-1][0]) / 2.0,
                    (cuff[0][1] + cuff[-1][1]) / 2.0,
                )
                chord = hypot(
                    cuff_center[0] - cap[-1][0],
                    cuff_center[1] - cap[-1][1],
                )
                self.assertAlmostEqual(chord, 220.0, places=6)

            observed_front_cap = sleeve["observed_geometry"]["edges"][
                f"{piece_name}_front_cap"
            ]
            observed_front_cuff = sleeve["observed_geometry"]["edges"][
                f"{piece_name}_front_cuff"
            ]
            observed_center = (
                (observed_front_cuff[0][0] + observed_front_cuff[-1][0]) / 2.0,
                (observed_front_cuff[0][1] + observed_front_cuff[-1][1]) / 2.0,
            )
            observed_chord = hypot(
                observed_center[0] - observed_front_cap[-1][0],
                observed_center[1] - observed_front_cap[-1][1],
            )
            self.assertGreater(observed_chord, 220.0)

        report = document["measurement_normalization"]
        self.assertTrue(report["preserved_observed_geometry"])
        self.assertEqual(len(report["adjustments"]), 6)
        self.assertFalse(report["skipped_constraints"])
        self.assertEqual(
            document["measurement_validation"]["normalized_diagnostic_mismatch_count"],
            0,
        )
        self.assertGreater(
            document["measurement_validation"]["diagnostic_mismatch_count"],
            0,
        )

    def test_measurements_are_validation_only_without_explicit_geometry_opt_in(self):
        document = ImageGuidedPatternBridge().build_document(
            self.reconstruction,
            self.construction,
            self.references,
            measurements_mm={
                "shoulder_width": {"value_mm": 480.0, "source": "tape_measure"},
                "sleeve_length": {"value_mm": 220.0, "source": "tape_measure"},
            },
            source_types_by_view={
                "front": "catalog_product_image",
                "back": "synthetic_estimated",
            },
        )
        report = document["measurement_normalization"]
        self.assertFalse(report["adjustments"])
        self.assertEqual(
            {item["measurement_name"] for item in report["skipped_constraints"]},
            {"shoulder_width", "sleeve_length"},
        )
        for piece in document["pieces"]:
            self.assertEqual(piece["outline"], piece["observed_geometry"]["outline"])
            for edge in piece["edges"]:
                self.assertEqual(
                    edge["points"],
                    piece["observed_geometry"]["edges"][edge["name"]],
                )
        sleeve_check = next(
            item for item in document["measurement_validation"]["checks"]
            if item["measurement_name"] == "sleeve_length"
        )
        self.assertIn("diagnostic only", " ".join(sleeve_check["review_reasons"]))
        self.assertEqual(
            sleeve_check["comparison_definition"],
            "diagnostic_straight_line_shoulder_to_cuff_center_chord_proxy",
        )

    def test_front_and_back_shoulder_corrections_propagate_to_their_own_sleeve_caps(self):
        references = (
            ViewScaleReference(
                "front", "armpit_l", "armpit_r", 320.0, "mm",
                "front underarm width", physical_axis="horizontal",
            ),
            ViewScaleReference(
                "front", "collar_center_inner", "hem_center", 770.0, "mm",
                "front body length", physical_axis="vertical",
            ),
            ViewScaleReference(
                "back", "armpit_l", "armpit_r", 320.0, "mm",
                "back underarm width", physical_axis="horizontal",
            ),
            ViewScaleReference(
                "back", "collar_center_inner", "hem_center", 770.0, "mm",
                "back body length", physical_axis="vertical",
            ),
        )
        back = self.reconstruction.views["back"]
        back_landmarks = dict(back.landmarks)
        left_x, left_y = back_landmarks["shoulder_l"]
        right_x, right_y = back_landmarks["shoulder_r"]
        back_landmarks["shoulder_l"] = (left_x, left_y + 1.0)
        back_landmarks["shoulder_r"] = (right_x, right_y - 1.0)
        changed_back = replace(back, landmarks=back_landmarks)
        reconstruction = replace(
            self.reconstruction,
            views={**self.reconstruction.views, "back": changed_back},
        )

        before = ImageGuidedPatternBridge().build_document(
            reconstruction, self.construction, references
        )
        after = ImageGuidedPatternBridge().build_document(
            reconstruction,
            self.construction,
            references,
            measurements_mm={
                "shoulder_width": {
                    "value_mm": 350.0,
                    "source": "tape_measure",
                    "apply_to_geometry": True,
                }
            },
            source_types_by_view={"front": "flat_lay", "back": "flat_lay"},
        )
        before_sleeve = next(
            piece for piece in before["pieces"] if piece["name"] == "left_sleeve"
        )
        after_sleeve = next(
            piece for piece in after["pieces"] if piece["name"] == "left_sleeve"
        )

        def edge(piece, name):
            return next(item for item in piece["edges"] if item["name"] == name)["points"]

        before_back_cap_shoulder = edge(
            before_sleeve, "left_sleeve_back_cap"
        )[-1]
        after_back_cap_shoulder = edge(
            after_sleeve, "left_sleeve_back_cap"
        )[-1]
        back_adjustment = next(
            item for item in after["measurement_normalization"]["adjustments"]
            if item["feature"] == "back_shoulder_width"
        )
        sleeve_axes = after_sleeve["normalization"]
        body_delta = back_adjustment["left_anchor_displacement_mm"]
        expected_local_delta = (
            body_delta[0] * sleeve_axes["transverse_axis"][0]
            + body_delta[1] * sleeve_axes["transverse_axis"][1],
            body_delta[0] * sleeve_axes["longitudinal_axis"][0]
            + body_delta[1] * sleeve_axes["longitudinal_axis"][1],
        )
        actual_local_delta = (
            after_back_cap_shoulder[0] - before_back_cap_shoulder[0],
            after_back_cap_shoulder[1] - before_back_cap_shoulder[1],
        )
        self.assertAlmostEqual(actual_local_delta[0], expected_local_delta[0], places=6)
        self.assertAlmostEqual(actual_local_delta[1], expected_local_delta[1], places=6)

        front_adjustment = next(
            item for item in after["measurement_normalization"]["adjustments"]
            if item["feature"] == "front_shoulder_width"
        )
        self.assertNotEqual(
            front_adjustment["left_anchor_displacement_mm"],
            back_adjustment["left_anchor_displacement_mm"],
        )

    def test_non_tape_measurements_remain_provisional(self):
        document = ImageGuidedPatternBridge().build_document(
            self.reconstruction,
            self.construction,
            self.references,
            measurements_mm={
                "shoulder_width": {
                    "value_mm": 400.0,
                    "source": "size_chart",
                    "confidence": 0.8,
                }
            },
            source_types_by_view={
                "front": "flat_lay",
                "back": "flat_lay",
            },
        )
        shoulder_checks = [
            item for item in document["measurement_validation"]["checks"]
            if item["measurement_name"] == "shoulder_width"
        ]
        self.assertEqual(len(shoulder_checks), 2)
        self.assertTrue(all(item["status"] == "provisional" for item in shoulder_checks))
        self.assertTrue(
            all(item["measurement_source"] == "size_chart" for item in shoulder_checks)
        )
        self.assertTrue(
            all(item["measurement_confidence"] == 0.8 for item in shoulder_checks)
        )
        self.assertTrue(
            all(
                any("not a direct tape measurement" in reason
                    for reason in item["review_reasons"])
                for item in shoulder_checks
            )
        )

    def test_measurement_adjustments_above_bound_are_flagged_not_applied(self):
        measurements = {
            "shoulder_width": {"value_mm": 1000.0, "apply_to_geometry": True},
            "sleeve_length": {
                "value_mm": 1000.0,
                "apply_to_geometry": True,
                "measurement_path": "straight_line_shoulder_to_cuff_center_chord",
            },
        }
        document = ImageGuidedPatternBridge().build_document(
            self.reconstruction,
            self.construction,
            self.references,
            measurements_mm=measurements,
            source_types_by_view={"front": "flat_lay", "back": "flat_lay"},
        )
        report = document["measurement_normalization"]
        self.assertFalse(report["adjustments"])
        self.assertEqual(len(report["skipped_constraints"]), 6)
        self.assertTrue(
            all(
                item["status"] == "not_applied"
                for item in report["skipped_constraints"]
            )
        )

    def test_provisional_geometry_is_disclosed_and_never_marked_as_inferred(self):
        self.assertEqual(self.document["inferred_edge_count"], 0)
        self.assertGreater(
            self.document["geometry_provenance"]["provisional_edge_count"],
            0,
        )
        self.assertTrue(self.document["requires_visual_review"])


if __name__ == "__main__":
    unittest.main()
