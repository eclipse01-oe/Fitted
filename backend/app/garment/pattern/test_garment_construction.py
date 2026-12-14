"""Tests for short-sleeved shirt pattern-piece construction topology."""

import unittest
from dataclasses import replace

from app.garment.garment_config.garment_profiles import SHORT_SLEEVE_SHIRT
from app.garment.garment_config.garment_types import GarmentConstruction


class ShortSleeveShirtConstructionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.construction = SHORT_SLEEVE_SHIRT.construction
        self.assertIsNotNone(self.construction)
        self.pieces = {piece.name: piece for piece in self.construction.pieces}
        self.edges = {edge.name: edge for edge in self.construction.edges}

    def test_defines_two_bodices_and_two_sleeves(self) -> None:
        self.assertEqual(
            set(self.pieces),
            {"front_bodice", "back_bodice", "left_sleeve", "right_sleeve"},
        )
        self.assertEqual(self.pieces["front_bodice"].source_views, ("front",))
        self.assertEqual(self.pieces["back_bodice"].source_views, ("back",))
        self.assertEqual(self.pieces["left_sleeve"].source_views, ("front", "back"))
        self.assertEqual(self.pieces["right_sleeve"].source_views, ("front", "back"))

    def test_defines_front_and_back_armhole_to_sleeve_cap_connections(self) -> None:
        armhole_seams = [
            seam for seam in self.construction.seams
            if seam.seam_type == "armhole"
        ]
        self.assertEqual(len(armhole_seams), 4)

        for seam in armhole_seams:
            edge_a = self.edges[seam.edge_a]
            edge_b = self.edges[seam.edge_b]
            self.assertEqual({edge_a.role, edge_b.role}, {"armhole", "sleeve_cap"})
            self.assertEqual(edge_a.source_view, edge_b.source_view)
            self.assertEqual(edge_a.landmark_path, tuple(reversed(edge_b.landmark_path)))

    def test_defines_shoulder_side_and_sleeve_underarm_seams(self) -> None:
        seam_counts = {
            seam_type: sum(seam.seam_type == seam_type for seam in self.construction.seams)
            for seam_type in ("shoulder", "side", "sleeve_underarm")
        }
        self.assertEqual(seam_counts, {
            "shoulder": 2,
            "side": 2,
            "sleeve_underarm": 2,
        })

        for seam in self.construction.seams:
            edge_a = self.edges[seam.edge_a]
            edge_b = self.edges[seam.edge_b]
            self.assertEqual(edge_a.landmark_path, tuple(reversed(edge_b.landmark_path)))

    def test_underarm_seams_use_observed_intermediate_landmarks(self) -> None:
        underarm_edges = [
            edge for edge in self.construction.edges
            if edge.role == "underarm_seam"
        ]
        self.assertEqual(len(underarm_edges), 4)
        expected_paths = {
            ("armpit_l", "sleeve_l_inner_edge", "cuff_l_inner"),
            ("cuff_l_inner", "sleeve_l_inner_edge", "armpit_l"),
            ("armpit_r", "sleeve_r_inner_edge", "cuff_r_inner"),
            ("cuff_r_inner", "sleeve_r_inner_edge", "armpit_r"),
        }
        self.assertEqual(
            {edge.landmark_path for edge in underarm_edges},
            expected_paths,
        )
        for edge in underarm_edges:
            self.assertEqual(edge.geometry, "curve")
            self.assertEqual(edge.geometry_source, "landmark_path")

    def test_hidden_armhole_and_sleeve_cap_curves_are_marked_as_inferred(self) -> None:
        inferred_edges = [
            edge for edge in self.construction.edges
            if edge.role in {"armhole", "sleeve_cap"}
        ]
        self.assertEqual(len(inferred_edges), 8)
        for edge in inferred_edges:
            self.assertEqual(edge.geometry, "curve")
            self.assertEqual(edge.geometry_source, "construction_inference")

    def test_neckline_hem_cuff_and_outer_outline_are_not_sewing_pairs(self) -> None:
        sewn_edge_names = {
            edge_name
            for seam in self.construction.seams
            for edge_name in (seam.edge_a, seam.edge_b)
        }
        finished_roles = {"neckline", "hem", "cuff", "outer_sleeve_outline"}
        for edge in self.construction.edges:
            if edge.role in finished_roles:
                self.assertNotIn(edge.name, sewn_edge_names)

    def test_invalid_seam_role_combination_is_rejected(self) -> None:
        first_seam = self.construction.seams[0]
        invalid_seam = replace(first_seam, seam_type="side")
        with self.assertRaises(ValueError):
            GarmentConstruction(
                pieces=self.construction.pieces,
                edges=self.construction.edges,
                seams=(invalid_seam, *self.construction.seams[1:]),
            )


if __name__ == "__main__":
    unittest.main()
