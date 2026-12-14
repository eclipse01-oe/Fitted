"""Tests for resolving pattern edges from image reconstruction evidence."""

import unittest

from app.garment.garment_config.garment_profiles import SHORT_SLEEVE_SHIRT
from app.garment.garment_config.garment_types import (
    GarmentConstruction,
    PatternEdgeDefinition,
    PatternPieceDefinition,
    SewingSeamDefinition,
)
from app.garment.garment_panel.garment_instance import GarmentImages
from app.garment.pattern.coordinate_calibration import (
    FrontBackCoordinateCalibrator,
    ViewScaleReference,
)
from app.garment.pattern.armhole_annotations import ManualArmholeAnnotation
from app.garment.pattern.edge_geometry_reconstruction import (
    PatternEdgeGeometryReconstructor,
    ResolvedPatternEdge,
)
from app.garment.pattern.reconstruction_types import (
    ContourProjection,
    GarmentReconstruction,
    GarmentViewReconstruction,
    LandmarkCorrection,
    ReconstructedBoundarySegment,
)


def make_view(
    view: str,
    landmarks: dict[str, tuple[float, float]],
    segments: tuple[ReconstructedBoundarySegment, ...] = (),
    projections: dict[str, ContourProjection] | None = None,
    corrections: dict[str, LandmarkCorrection] | None = None,
) -> GarmentViewReconstruction:
    return GarmentViewReconstruction(
        view=view,
        silhouette_contours=(((0.0, 0.0), (20.0, 0.0), (20.0, 20.0)),),
        silhouette_hole_contours=(),
        landmarks=landmarks,
        regions=(),
        construction_junctions={},
        landmark_contour_projections=projections or {},
        original_shape=(30, 30),
        processed_shape=(30, 30),
        coordinate_scale=(1.0, 1.0),
        outer_boundary_segments=segments,
        landmark_corrections=corrections or {},
    )


class PatternEdgeGeometryReconstructionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reconstructor = PatternEdgeGeometryReconstructor()

    def test_joins_silhouette_segments_in_requested_order(self) -> None:
        segments = (
            ReconstructedBoundarySegment(
                start_landmark="a",
                end_landmark="b",
                connection="curve",
                contour_index=0,
                points=((0.0, 0.0), (5.0, 1.0), (10.0, 0.0)),
                max_deviation_px=1.0,
                geometry_source="silhouette",
            ),
            ReconstructedBoundarySegment(
                start_landmark="b",
                end_landmark="c",
                connection="curve",
                contour_index=0,
                points=((10.0, 0.0), (12.0, 5.0), (10.0, 10.0)),
                max_deviation_px=5.0,
                geometry_source="silhouette",
            ),
        )
        edge = PatternEdgeDefinition(
            name="visible_edge",
            piece_name="bodice",
            source_view="front",
            role="hem",
            landmark_path=("a", "b", "c"),
            geometry="curve",
            geometry_source="silhouette",
        )

        resolved = self.reconstructor.resolve_edge(
            edge,
            make_view("front", {
                "a": (0.0, 0.0), "b": (10.0, 0.0), "c": (10.0, 10.0)
            }, segments),
        )

        self.assertEqual(resolved.status, "resolved")
        self.assertEqual(
            resolved.points,
            (
                (0.0, 0.0), (5.0, 1.0), (10.0, 0.0),
                (12.0, 5.0), (10.0, 10.0),
            ),
        )
        self.assertGreater(resolved.length_px, 20.0)

    def test_reverses_silhouette_segments_when_edge_direction_is_opposite(self) -> None:
        segment = ReconstructedBoundarySegment(
            start_landmark="a",
            end_landmark="b",
            connection="curve",
            contour_index=0,
            points=((0.0, 0.0), (5.0, 2.0), (10.0, 0.0)),
            max_deviation_px=2.0,
            geometry_source="silhouette",
        )
        edge = PatternEdgeDefinition(
            name="reverse_edge",
            piece_name="bodice",
            source_view="front",
            role="hem",
            landmark_path=("b", "a"),
            geometry="curve",
            geometry_source="silhouette",
        )

        resolved = self.reconstructor.resolve_edge(
            edge,
            make_view("front", {"a": (0.0, 0.0), "b": (10.0, 0.0)}, (segment,)),
        )

        self.assertEqual(resolved.status, "resolved")
        self.assertEqual(
            resolved.points,
            ((10.0, 0.0), (5.0, 2.0), (0.0, 0.0)),
        )

    def test_landmark_path_uses_accepted_geometry_correction(self) -> None:
        original = (5.0, 2.0)
        candidate = (5.0, 0.0)
        view = make_view(
            "front",
            {"a": original, "b": (15.0, 0.0)},
            projections={
                "a": ContourProjection(0, 0, candidate, 2.0),
            },
            corrections={
                "a": LandmarkCorrection(
                    original_point=original,
                    candidate_point=candidate,
                    distance_px=2.0,
                    maximum_distance_px=4.0,
                    status="accepted",
                ),
            },
        )
        edge = PatternEdgeDefinition(
            name="corrected_edge",
            piece_name="bodice",
            source_view="front",
            role="hem",
            landmark_path=("a", "b"),
            geometry="line",
            geometry_source="landmark_path",
        )

        resolved = self.reconstructor.resolve_edge(edge, view)

        self.assertEqual(resolved.status, "resolved")
        self.assertEqual(resolved.anchor_points, (candidate, (15.0, 0.0)))
        self.assertEqual(view.landmarks["a"], original)

    def test_curve_from_landmark_path_is_provisional_not_a_fitted_curve(self) -> None:
        edge = PatternEdgeDefinition(
            name="side_seam",
            piece_name="bodice",
            source_view="front",
            role="side_seam",
            landmark_path=("a", "mid", "b"),
            geometry="curve",
            geometry_source="landmark_path",
        )
        view = make_view("front", {
            "a": (0.0, 0.0), "mid": (5.0, 2.0), "b": (10.0, 0.0)
        })

        resolved = self.reconstructor.resolve_edge(edge, view)

        self.assertEqual(resolved.status, "provisional")
        self.assertEqual(resolved.points, ((0.0, 0.0), (5.0, 2.0), (10.0, 0.0)))
        self.assertAlmostEqual(resolved.length_px, 10.7703296143)
        self.assertIn("curve fitting has not been performed", resolved.reason)

    def test_one_manual_armhole_path_resolves_bodice_and_sleeve_cap_edges(self) -> None:
        pieces = (
            PatternPieceDefinition(
                "front_bodice", "bodice", ("front",),
                ("shoulder_l", "armpit_l"),
            ),
            PatternPieceDefinition(
                "left_sleeve", "sleeve", ("front",),
                ("shoulder_l", "armpit_l"),
            ),
        )
        edges = (
            PatternEdgeDefinition(
                "front_left_armhole", "front_bodice", "front", "armhole",
                ("shoulder_l", "armpit_l"), "curve", "construction_inference",
            ),
            PatternEdgeDefinition(
                "left_sleeve_front_cap", "left_sleeve", "front", "sleeve_cap",
                ("armpit_l", "shoulder_l"), "curve", "construction_inference",
            ),
        )
        construction = GarmentConstruction(
            pieces=pieces,
            edges=edges,
            seams=(
                SewingSeamDefinition(
                    "left_front_armhole",
                    "front_left_armhole",
                    "left_sleeve_front_cap",
                    "armhole",
                ),
            ),
        )
        points = (
            (5.0, 2.0),
            (4.0, 4.0),
            (5.0, 7.0),
            (8.0, 9.0),
            (15.0, 18.0),
        )
        annotation = ManualArmholeAnnotation(
            seam_name="left_front_armhole",
            view="front",
            start_landmark="shoulder_l",
            end_landmark="armpit_l",
            points=points,
        )
        reconstruction = GarmentReconstruction(
            garment_id="annotated-armhole",
            profile_name="short_sleeve_shirt",
            source_images=GarmentImages(front=b"", back=b""),
            views={
                "front": make_view("front", {
                    "shoulder_l": points[0],
                    "armpit_l": points[-1],
                }),
                "back": make_view("back", {
                    "shoulder_l": (5.0, 2.0),
                    "armpit_l": (15.0, 18.0),
                }),
            },
        )

        report = self.reconstructor.reconstruct(
            reconstruction,
            construction,
            armhole_annotations={"left_front_armhole": annotation},
        )
        resolved = report.edge_map["front_left_armhole"]
        sleeve_cap = report.edge_map["left_sleeve_front_cap"]

        self.assertEqual(resolved.status, "resolved")
        self.assertEqual(sleeve_cap.status, "resolved")
        self.assertEqual(resolved.geometry_source, "manual_annotation")
        self.assertEqual(sleeve_cap.geometry_source, "manual_annotation")
        self.assertEqual(resolved.points, points)
        self.assertEqual(sleeve_cap.points, tuple(reversed(points)))
        self.assertAlmostEqual(resolved.length_px, sleeve_cap.length_px, places=10)
        self.assertEqual(report.seams[0].status, "within_tolerance")

    def test_hidden_construction_curve_remains_unresolved(self) -> None:
        edge = PatternEdgeDefinition(
            name="armhole",
            piece_name="bodice",
            source_view="front",
            role="armhole",
            landmark_path=("shoulder", "armpit"),
            geometry="curve",
            geometry_source="construction_inference",
        )
        view = make_view("front", {
            "shoulder": (5.0, 0.0), "armpit": (8.0, 10.0)
        })

        resolved = self.reconstructor.resolve_edge(edge, view)

        self.assertEqual(resolved.status, "unresolved")
        self.assertEqual(resolved.points, ())
        self.assertEqual(
            resolved.anchor_points,
            ((5.0, 0.0), (8.0, 10.0)),
        )
        self.assertIsNone(resolved.length_px)
        self.assertIn("additional construction evidence", resolved.reason)

    def test_silhouette_edge_without_a_validated_contour_segment_is_unresolved(self) -> None:
        edge = PatternEdgeDefinition(
            name="missing_outline",
            piece_name="bodice",
            source_view="front",
            role="hem",
            landmark_path=("a", "b"),
            geometry="curve",
            geometry_source="silhouette",
        )
        view = make_view("front", {"a": (0.0, 0.0), "b": (10.0, 0.0)})

        resolved = self.reconstructor.resolve_edge(edge, view)

        self.assertEqual(resolved.status, "unresolved")
        self.assertEqual(resolved.points, ())
        self.assertIsNone(resolved.length_px)
        self.assertIn("No validated outer-silhouette segment", resolved.reason)

    def test_missing_landmark_does_not_become_a_straight_edge(self) -> None:
        edge = PatternEdgeDefinition(
            name="side_edge",
            piece_name="bodice",
            source_view="front",
            role="side_seam",
            landmark_path=("a", "missing"),
            geometry="curve",
            geometry_source="landmark_path",
        )

        resolved = self.reconstructor.resolve_edge(
            edge,
            make_view("front", {"a": (1.0, 2.0)}),
        )

        self.assertEqual(resolved.status, "unresolved")
        self.assertEqual(resolved.points, ())
        self.assertEqual(resolved.anchor_points, ((1.0, 2.0),))
        self.assertIsNone(resolved.length_px)

    def test_discontinuous_silhouette_segments_are_rejected(self) -> None:
        segments = (
            ReconstructedBoundarySegment(
                start_landmark="a",
                end_landmark="b",
                connection="curve",
                contour_index=0,
                points=((0.0, 0.0), (5.0, 0.0), (10.0, 0.0)),
                max_deviation_px=0.0,
                geometry_source="silhouette",
            ),
            ReconstructedBoundarySegment(
                start_landmark="b",
                end_landmark="c",
                connection="curve",
                contour_index=0,
                points=((12.0, 0.0), (15.0, 5.0), (20.0, 10.0)),
                max_deviation_px=2.0,
                geometry_source="silhouette",
            ),
        )
        edge = PatternEdgeDefinition(
            name="broken_outline",
            piece_name="bodice",
            source_view="front",
            role="hem",
            landmark_path=("a", "b", "c"),
            geometry="curve",
            geometry_source="silhouette",
        )

        resolved = self.reconstructor.resolve_edge(
            edge,
            make_view("front", {
                "a": (0.0, 0.0), "b": (10.0, 0.0), "c": (20.0, 10.0)
            }, segments),
        )

        self.assertEqual(resolved.status, "unresolved")
        self.assertIsNone(resolved.length_px)
        self.assertIn("do not meet", resolved.reason)

    def test_same_view_resolved_seam_edges_are_compared_with_tolerance(self) -> None:
        seam = SewingSeamDefinition(
            "same_view_pair", "edge_a", "edge_b", "shoulder"
        )
        edge_a = ResolvedPatternEdge(
            name="edge_a", piece_name="piece_a", source_view="front",
            role="shoulder_seam", geometry="line", geometry_source="landmark_path",
            status="resolved", points=((0.0, 0.0), (100.0, 0.0)),
            anchor_points=((0.0, 0.0), (100.0, 0.0)), length_px=100.0,
        )
        edge_b = ResolvedPatternEdge(
            name="edge_b", piece_name="piece_b", source_view="front",
            role="shoulder_seam", geometry="line", geometry_source="landmark_path",
            status="resolved", points=((0.0, 0.0), (96.0, 0.0)),
            anchor_points=((0.0, 0.0), (96.0, 0.0)), length_px=96.0,
        )

        result = self.reconstructor._compare_seam(
            seam, {"edge_a": edge_a, "edge_b": edge_b}
        )

        self.assertEqual(result.status, "within_tolerance")
        self.assertAlmostEqual(result.difference_px, 4.0)
        self.assertAlmostEqual(result.relative_difference, 0.04)

    def test_full_short_sleeve_shirt_construction_produces_edge_report(self) -> None:
        construction = SHORT_SLEEVE_SHIRT.construction
        self.assertIsNotNone(construction)
        views = {}

        for view_name in ("front", "back"):
            landmark_names = {
                landmark
                for piece in construction.pieces
                if view_name in piece.source_views
                for landmark in piece.landmark_names
            }
            landmarks = {
                name: (float(index * 3), float(index * 2))
                for index, name in enumerate(sorted(landmark_names))
            }
            silhouette_segments = []
            seen_pairs = set()
            for edge in construction.edges:
                if edge.source_view != view_name or edge.geometry_source != "silhouette":
                    continue
                for start_name, end_name in zip(
                    edge.landmark_path, edge.landmark_path[1:]
                ):
                    pair = (start_name, end_name)
                    if pair in seen_pairs or pair[::-1] in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    start = landmarks[start_name]
                    end = landmarks[end_name]
                    midpoint = (
                        (start[0] + end[0]) / 2,
                        (start[1] + end[1]) / 2,
                    )
                    silhouette_segments.append(
                        ReconstructedBoundarySegment(
                            start_landmark=start_name,
                            end_landmark=end_name,
                            connection="curve",
                            contour_index=0,
                            points=(start, midpoint, end),
                            max_deviation_px=0.0,
                            geometry_source="silhouette",
                        )
                    )
            views[view_name] = make_view(
                view_name, landmarks, tuple(silhouette_segments)
            )

        reconstruction = GarmentReconstruction(
            garment_id="short-shirt-test",
            profile_name="short_sleeve_shirt",
            source_images=GarmentImages(front=b"", back=b""),
            views=views,
        )
        report = self.reconstructor.reconstruct(reconstruction, construction)

        self.assertEqual(len(report.edges), len(construction.edges))
        cuff_edges = tuple(edge for edge in report.edges if edge.role == "cuff")
        self.assertEqual(len(cuff_edges), 4)
        self.assertTrue(all(edge.status == "resolved" for edge in cuff_edges))
        underarm_edges = tuple(
            edge for edge in report.edges if edge.role == "underarm_seam"
        )
        self.assertEqual(len(underarm_edges), 4)
        self.assertTrue(all(edge.status == "provisional" for edge in underarm_edges))
        self.assertTrue(all(len(edge.points) == 3 for edge in underarm_edges))
        self.assertEqual(
            sum(edge.status == "unresolved" for edge in report.edges),
            sum(edge.geometry_source == "construction_inference" for edge in construction.edges),
        )
        self.assertEqual(len(report.seams), len(construction.seams))
        self.assertEqual(
            sum(seam.status == "unresolved" for seam in report.seams),
            4,
        )
        self.assertEqual(
            sum(seam.status == "provisional" for seam in report.seams),
            4,
        )
        self.assertEqual(
            sum(seam.status == "scale_unverified" for seam in report.seams),
            2,
        )

    def test_calibrated_cross_view_seam_lengths_are_compared_in_millimetres(self) -> None:
        pieces = (
            PatternPieceDefinition(
                "front_piece", "bodice", ("front",), ("a", "b", "c", "d", "e")
            ),
            PatternPieceDefinition(
                "back_piece", "bodice", ("back",), ("a", "b", "c", "d", "e")
            ),
        )
        edges = (
            PatternEdgeDefinition(
                "front_shoulder", "front_piece", "front", "shoulder_seam",
                ("a", "b"), "line", "landmark_path",
            ),
            PatternEdgeDefinition(
                "back_shoulder", "back_piece", "back", "shoulder_seam",
                ("b", "a"), "line", "landmark_path",
            ),
        )
        construction = GarmentConstruction(
            pieces=pieces,
            edges=edges,
            seams=(
                SewingSeamDefinition(
                    "shoulder", "front_shoulder", "back_shoulder", "shoulder"
                ),
            ),
        )
        reconstruction = GarmentReconstruction(
            garment_id="calibrated-test",
            profile_name="test",
            source_images=GarmentImages(front=b"", back=b""),
            views={
                "front": make_view("front", {
                    "a": (0.0, 0.0), "b": (10.0, 0.0),
                    "c": (0.0, 0.0), "d": (0.0, 200.0), "e": (100.0, 0.0),
                }),
                "back": make_view("back", {
                    "a": (0.0, 0.0), "b": (20.0, 0.0),
                    "c": (0.0, 0.0), "d": (0.0, 400.0), "e": (200.0, 0.0),
                }),
            },
        )
        calibration = FrontBackCoordinateCalibrator().calibrate(
            reconstruction,
            references=(
                ViewScaleReference("front", "c", "e", 500.0, "mm", "front reference A"),
                ViewScaleReference("front", "c", "d", 1000.0, "mm", "front reference B"),
                ViewScaleReference("back", "c", "e", 500.0, "mm", "back reference A"),
                ViewScaleReference("back", "c", "d", 1000.0, "mm", "back reference B"),
            ),
        )

        self.assertTrue(calibration.is_calibrated)
        report = self.reconstructor.reconstruct(
            reconstruction,
            construction,
            coordinate_calibration=calibration,
        )

        seam = report.seams[0]
        self.assertEqual(seam.status, "within_tolerance")
        self.assertAlmostEqual(seam.length_a_mm, 50.0)
        self.assertAlmostEqual(seam.length_b_mm, 50.0)
        self.assertAlmostEqual(seam.difference_mm, 0.0)
        self.assertIsNone(seam.difference_px)

    def test_cross_view_seam_lengths_are_not_compared_without_scale_calibration(self) -> None:
        pieces = (
            PatternPieceDefinition("front_piece", "bodice", ("front",), ("a", "b")),
            PatternPieceDefinition("back_piece", "bodice", ("back",), ("a", "b")),
        )
        edges = (
            PatternEdgeDefinition(
                "front_shoulder", "front_piece", "front", "shoulder_seam",
                ("a", "b"), "line", "landmark_path",
            ),
            PatternEdgeDefinition(
                "back_shoulder", "back_piece", "back", "shoulder_seam",
                ("b", "a"), "line", "landmark_path",
            ),
        )
        construction = GarmentConstruction(
            pieces=pieces,
            edges=edges,
            seams=(
                SewingSeamDefinition(
                    "shoulder", "front_shoulder", "back_shoulder", "shoulder"
                ),
            ),
        )
        reconstruction = GarmentReconstruction(
            garment_id="test-garment",
            profile_name="test",
            source_images=GarmentImages(front=b"", back=b""),
            views={
                "front": make_view("front", {"a": (0.0, 0.0), "b": (10.0, 0.0)}),
                "back": make_view("back", {"a": (0.0, 0.0), "b": (20.0, 0.0)}),
            },
        )

        report = self.reconstructor.reconstruct(reconstruction, construction)

        seam = report.seams[0]
        self.assertEqual(seam.status, "scale_unverified")
        self.assertEqual(seam.length_a_px, 10.0)
        self.assertEqual(seam.length_b_px, 20.0)
        self.assertIsNone(seam.difference_px)
        self.assertIsNone(seam.relative_difference)


if __name__ == "__main__":
    unittest.main()
