"""Manual smoke test for the unified image-space garment reconstruction."""

from pathlib import Path
from urllib.request import Request, urlopen

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from app.garment.pattern.image_guided_reconstruction import (
    ImageGuidedGarmentReconstructor,
)
from app.garment.pattern.panel_geometry_reconstruction import (
    PatternPanelGeometryReconstructor,
)
from app.garment.pattern.panel_geometry_visualization import (
    save_panel_geometry_visualization,
)
from app.garment.pattern.pattern_geometry_export import (
    save_pattern_geometry_document,
)
from app.garment.pattern.boundary_visualization import (
    save_boundary_visualizations,
)
from app.garment.pattern.edge_geometry_reconstruction import (
    PatternEdgeGeometryReconstructor,
)
from app.garment.pattern.landmark_quality import LandmarkQualityAssessor
from app.garment.pattern.coordinate_calibration import (
    FrontBackCoordinateCalibrator,
)


MODEL_PATH = root_path / "models" / "garmentiq" / "hrnet.pth"
IMAGE_PATH = root_path / "images" / "reference"

# Matched front/back photos of the same Printstar 00095-CVE T-shirt.
REFERENCE_IMAGES = {
    "front": {
        "path": IMAGE_PATH / "printstar_00095_cve_front.jpg",
        "url": (
            "https://kyoyupublish-onde.com/wp/wp-content/themes/"
            "welcart_basic-child/images/page/goods/original-tshirts/"
            "printstar-00095/slide_img_01.jpg"
        ),
    },
    "back": {
        "path": IMAGE_PATH / "printstar_00095_cve_back.jpg",
        "url": (
            "https://kyoyupublish-onde.com/wp/wp-content/themes/"
            "welcart_basic-child/images/page/goods/original-tshirts/"
            "printstar-00095/slide_img_03.jpg"
        ),
    },
}


def ensure_reference_image(path: Path, url: str) -> Path:
    """Download a reference image only when a valid local copy is absent."""

    if path.is_file():
        with path.open("rb") as image_file:
            if image_file.read(2) == b"\xff\xd8":
                return path

    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(
        url,
        headers={"User-Agent": "FITTED development reconstruction test"},
    )

    try:
        with urlopen(request, timeout=30) as response:
            image_bytes = response.read()
    except OSError as exc:
        raise RuntimeError(
            f"Could not download the reference image from {url}. "
            "Check the network connection and try again."
        ) from exc

    if not image_bytes.startswith(b"\xff\xd8"):
        raise ValueError(f"The reference image URL did not return a JPEG: {url}")

    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_bytes(image_bytes)
    temporary_path.replace(path)
    return path


front_image = ensure_reference_image(
    REFERENCE_IMAGES["front"]["path"],
    REFERENCE_IMAGES["front"]["url"],
)
back_image = ensure_reference_image(
    REFERENCE_IMAGES["back"]["path"],
    REFERENCE_IMAGES["back"]["url"],
)

landmark_service = GarmentLandmarkService(MODEL_PATH)
creator = CreateGarment(
    landmark_service=landmark_service,
    output_dir=root_path / "image" / "test" / "garments",
)

instance = creator.create(
    front_image=front_image,
    back_image=back_image,
    profile_name="short_sleeve_shirt",
)

reconstruction = ImageGuidedGarmentReconstructor().reconstruct(instance)

visualization_paths = save_boundary_visualizations(
    reconstruction,
    root_path / "image" / "test" / "boundary_visualization",
)

print("Garment created:", instance.id)
print("Profile:", reconstruction.profile_name)
print("Original front/back inputs retained:", reconstruction.source_images is not None)
print("Coordinate space:", reconstruction.coordinate_space)
print(
    "Raster resize scales (original/processed pixels):",
    {view: geometry.coordinate_scale for view, geometry in reconstruction.views.items()},
)

construction = instance.profile.construction
if construction is not None:
    edge_map = {edge.name: edge for edge in construction.edges}
    print("\nPATTERN CONSTRUCTION")
    print("Physical pattern pieces:", len(construction.pieces))
    for piece in construction.pieces:
        print(
            f"  {piece.name}: {piece.kind}, "
            f"source views={', '.join(piece.source_views)}"
        )
    print("Sewing seam pairs:", len(construction.seams))
    for seam in construction.seams:
        edge_a = edge_map[seam.edge_a]
        edge_b = edge_map[seam.edge_b]
        print(
            f"  {seam.name} ({seam.seam_type}): "
            f"{edge_a.piece_name}.{edge_a.name} <-> "
            f"{edge_b.piece_name}.{edge_b.name}"
        )
    inferred_curve_count = sum(
        edge.geometry_source == "construction_inference"
        for edge in construction.edges
    )
    print("Construction-inferred edges:", inferred_curve_count)

    panel_geometries = PatternPanelGeometryReconstructor().reconstruct(
        reconstruction,
        construction,
    )
    pattern_geometry_path = save_pattern_geometry_document(
        panel_geometries,
        construction,
        root_path / "image" / "test" / "pattern_geometry" / "pattern_geometry.json",
        profile_name=reconstruction.profile_name,
    )
    panel_visualization_path = save_panel_geometry_visualization(
        panel_geometries,
        root_path / "image" / "test" / "pattern_geometry" / "pattern_piece_outlines.png",
    )
    print("\n2D PATTERN PIECE GEOMETRY")
    for panel_geometry in panel_geometries:
        print(
            f"  {panel_geometry.piece_name}: "
            f"{len(panel_geometry.outline)} outline points; "
            f"space={panel_geometry.coordinate_space}; "
            f"inferred edges={len(panel_geometry.inferred_edges)}"
        )
    print("  Pattern panel visualization:", panel_visualization_path)
    print("  Blender pattern JSON:", pattern_geometry_path)

    calibration_report = FrontBackCoordinateCalibrator().calibrate(
        reconstruction,
        references=(),
    )
    edge_report = PatternEdgeGeometryReconstructor().reconstruct(
        reconstruction,
        construction,
        coordinate_calibration=calibration_report,
    )
    print("\nPATTERN EDGE GEOMETRY")
    print("Resolved edges:", sum(edge.status == "resolved" for edge in edge_report.edges))
    print("Provisional edges:", sum(edge.status == "provisional" for edge in edge_report.edges))
    print("Unresolved edges:", sum(edge.status == "unresolved" for edge in edge_report.edges))
    for edge in edge_report.edges:
        length = f"{edge.length_px:.2f}px" if edge.length_px is not None else "not available"
        print(
            f"  {edge.name}: {edge.status}, {length}"
            + (f" — {edge.reason}" if edge.reason else "")
        )

    print("\nSEWING EDGE LENGTH CHECKS")
    for seam in edge_report.seams:
        if seam.length_a_mm is not None and seam.length_b_mm is not None:
            lengths = f"{seam.length_a_mm:.2f}mm / {seam.length_b_mm:.2f}mm"
        elif seam.length_a_px is not None and seam.length_b_px is not None:
            lengths = f"{seam.length_a_px:.2f}px / {seam.length_b_px:.2f}px"
        else:
            lengths = "length unavailable"
        print(
            f"  {seam.name}: {seam.status}, {lengths}"
            + (f" — {seam.reason}" if seam.reason else "")
        )

for view, path in visualization_paths.items():
    print(f"{view.upper()} boundary visualization: {path}")

for view, geometry in reconstruction.views.items():
    print(f"\n{view.upper()} VIEW")
    print("Original image shape:", geometry.original_shape)
    print("Processed image shape:", geometry.processed_shape)
    print("Raster resize scale (original/processed pixels):", geometry.coordinate_scale)
    print("Outer silhouette contours:", len(geometry.silhouette_contours))
    print("Enclosed silhouette holes:", len(geometry.silhouette_hole_contours))
    print("Mapped landmarks:", len(geometry.landmarks))
    print("Reconstructed outer boundary segments:", len(geometry.outer_boundary_segments))
    landmark_bridge_count = sum(
        segment.geometry_source == "landmark_bridge"
        for segment in geometry.outer_boundary_segments
    )
    print("Landmark-bridged segments:", landmark_bridge_count)
    if geometry.outer_boundary_missing_landmarks:
        print("Missing outer-boundary landmarks:", ", ".join(geometry.outer_boundary_missing_landmarks))
    for segment in geometry.outer_boundary_segments:
        print(
            f"  {segment.start_landmark} -> {segment.end_landmark}: "
            f"{segment.connection} via {segment.geometry_source} "
            f"({len(segment.points)} points, "
            f"max deviation {segment.max_deviation_px:.2f}px)"
        )

    for region in geometry.regions:
        print(
            f"{region.name}: "
            f"{len(region.anchors)}/{len(region.anchor_names)} anchors tracked"
        )
        if region.missing_anchors:
            print("  Missing anchors:", ", ".join(region.missing_anchors))

    panel_definition = next(
        panel for panel in instance.profile.panels if panel.view == view
    )
    quality_report = LandmarkQualityAssessor().assess(
        geometry,
        outer_boundary_landmarks=panel_definition.outer_boundary_landmarks,
        construction_junction_landmarks=panel_definition.construction_junction_landmarks,
        internal_landmarks=panel_definition.internal_landmarks,
    )
    internal_landmark_count = sum(
        item.is_internal_landmark for item in quality_report.assessments
    )
    print("\nLANDMARK CORRECTIONS")
    print(
        "Accepted geometry corrections:",
        sum(correction.accepted for correction in geometry.landmark_corrections.values()),
    )
    for name, correction in geometry.landmark_corrections.items():
        print(
            f"  {name}: {correction.status}; "
            f"detector={correction.original_point}; "
            f"candidate={correction.candidate_point}; "
            f"offset={correction.distance_px:.1f}px / "
            f"limit={correction.maximum_distance_px:.1f}px"
        )

    print("\nLANDMARK QUALITY")
    print(
        f"Boundary review tolerance: {quality_report.boundary_tolerance_px:.1f}px; "
        f"landmarks needing review: {quality_report.review_count}; "
        f"internal landmarks excluded from silhouette checks: {internal_landmark_count}"
    )
    for assessment in quality_report.review_assessments:
        confidence = (
            f"{assessment.confidence:.3f}"
            if assessment.confidence is not None
            else "unavailable"
        )
        offset = (
            f"{assessment.boundary_distance_px:.1f}px"
            if assessment.boundary_distance_px is not None
            else "not applicable"
        )
        candidate = (
            f", nearest contour candidate={assessment.nearest_boundary_point}"
            if assessment.nearest_boundary_point is not None
            else ""
        )
        print(
            f"  {assessment.name}: {', '.join(assessment.issues)}; "
            f"confidence={confidence}; boundary offset={offset}{candidate}"
        )

print("\nFRONT/BACK PHYSICAL SCALE CALIBRATION")
for view, estimate in calibration_report.views.items():
    print(
        f"  {view}: {estimate.status}; "
        f"references={estimate.reference_count}; "
        f"pixels/mm={estimate.pixels_per_mm}"
    )
    for issue in estimate.issues:
        print(f"    {issue}")
print(
    "  Physical front/back comparison enabled:",
    calibration_report.is_calibrated,
)

print(
    "\nNote: body and sleeve tracks are landmark groups within each complete "
    "source view. No source images are cropped. Outer contours and enclosed "
    "holes are retained separately; holes are not automatically classified "
    "as necklines or other garment openings. Boundary sections follow the "
    "silhouette only when adjacent landmark projections are close and support "
    "one consistent local contour direction. Only profile-whitelisted "
    "landmarks may use bounded contour corrections; original detector "
    "coordinates remain available. Other displaced or out-of-order sections "
    "are connected using their detected coordinates and shown as magenta "
    "dashed bridges in the visualizations."
)
