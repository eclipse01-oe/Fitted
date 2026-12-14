"""Tests for validated manual armhole path annotations."""

import json
import tempfile
import unittest
from pathlib import Path

from app.garment.garment_config.garment_types import (
    GarmentConstruction,
    PatternEdgeDefinition,
    PatternPieceDefinition,
    SewingSeamDefinition,
)
from app.garment.garment_panel.garment_instance import GarmentImages
from app.garment.pattern.armhole_annotations import (
    ManualArmholeAnnotation,
    load_armhole_annotations,
)
from app.garment.pattern.reconstruction_types import (
    GarmentReconstruction,
    GarmentViewReconstruction,
)


def make_view(view, landmarks):
    return GarmentViewReconstruction(
        view=view,
        silhouette_contours=(
            ((0.0, 0.0), (99.0, 0.0), (99.0, 99.0), (0.0, 99.0)),
        ),
        silhouette_hole_contours=(),
        landmarks=landmarks,
        regions=(),
        construction_junctions={},
        landmark_contour_projections={},
        original_shape=(100, 100),
        processed_shape=(100, 100),
        coordinate_scale=(1.0, 1.0),
    )


def make_inputs():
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
    reconstruction = GarmentReconstruction(
        garment_id="annotation-test",
        profile_name="short_sleeve_shirt",
        source_images=GarmentImages(front=b"", back=b""),
        views={
            "front": make_view("front", {
                "shoulder_l": (10.0, 10.0),
                "armpit_l": (50.0, 60.0),
            }),
            "back": make_view("back", {
                "shoulder_l": (10.0, 10.0),
                "armpit_l": (50.0, 60.0),
            }),
        },
    )
    payload = {
        "schema_version": 1,
        "profile_name": "short_sleeve_shirt",
        "source_images": {"front": "front.jpg", "back": "back.jpg"},
        "annotations": {
            "left_front_armhole": {
                "view": "front",
                "start_landmark": "shoulder_l",
                "end_landmark": "armpit_l",
                "points": [
                    [11.0, 11.0],
                    [20.0, 18.0],
                    [34.0, 42.0],
                    [51.0, 59.0],
                ],
            },
        },
    }
    return construction, reconstruction, payload


class ManualArmholeAnnotationTests(unittest.TestCase):
    def test_manual_annotation_requires_a_sampled_curve(self):
        with self.assertRaises(ValueError):
            ManualArmholeAnnotation(
                seam_name="left_front_armhole",
                view="front",
                start_landmark="shoulder_l",
                end_landmark="armpit_l",
                points=((1.0, 2.0), (3.0, 4.0)),
            )

    def test_loads_annotation_and_snaps_nearby_endpoints(self):
        construction, reconstruction, payload = make_inputs()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            annotations = load_armhole_annotations(
                path,
                reconstruction=reconstruction,
                construction=construction,
            )

        annotation = annotations["left_front_armhole"]
        self.assertEqual(annotation.points[0], (10.0, 10.0))
        self.assertEqual(annotation.points[-1], (50.0, 60.0))
        self.assertEqual(annotation.points[1:-1], ((20.0, 18.0), (34.0, 42.0)))
        self.assertEqual(annotation.view, "front")

    def test_rejects_annotation_for_a_different_profile(self):
        construction, reconstruction, payload = make_inputs()
        payload["profile_name"] = "long_sleeve_shirt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "profile does not match"):
                load_armhole_annotations(
                    path,
                    reconstruction=reconstruction,
                    construction=construction,
                )

    def test_rejects_annotation_far_from_detected_endpoint(self):
        construction, reconstruction, payload = make_inputs()
        payload["annotations"]["left_front_armhole"]["points"][0] = [35.0, 35.0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "starts .* from 'shoulder_l'"):
                load_armhole_annotations(
                    path,
                    reconstruction=reconstruction,
                    construction=construction,
                )

    def test_rejects_annotations_from_different_source_images(self):
        construction, reconstruction, payload = make_inputs()
        reconstruction = GarmentReconstruction(
            garment_id=reconstruction.garment_id,
            profile_name=reconstruction.profile_name,
            source_images=GarmentImages(
                front=Path("/tmp/other_front.jpg"),
                back=Path("/tmp/other_back.jpg"),
            ),
            views=reconstruction.views,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "different front image"):
                load_armhole_annotations(
                    path,
                    reconstruction=reconstruction,
                    construction=construction,
                )

    def test_rejects_points_outside_processed_image(self):
        construction, reconstruction, payload = make_inputs()
        payload["annotations"]["left_front_armhole"]["points"][1] = [120.0, 20.0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "outside the processed image"):
                load_armhole_annotations(
                    path,
                    reconstruction=reconstruction,
                    construction=construction,
                )


if __name__ == "__main__":
    unittest.main()
