from pathlib import Path
from urllib.request import Request, urlopen

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from app.garment.pattern.image_guided_pattern import ImageGuidedPatternGenerator


MODEL_PATH = root_path / "models" / "garmentiq" / "hrnet.pth"
IMAGE_PATH = root_path / "images" / "reference"

# Matched front/back photos of the same Printstar 00095-CVE T-shirt.
# Source and measurement provenance are documented in:
# images/reference/printstar_00095_cve_reference.md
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

# Printstar 00095-CVE, size-L chart values:
# - Flat body width (half chest): 55 cm
# - Full chest circumference used by this calibration: 55 * 2 = 110 cm
# - Body length: 74 cm
# The product listing does not identify the size worn in the photos, so this
# is a nominal reference fixture rather than a ground-truth photo calibration.
REFERENCE_MEASUREMENTS_CM = {
    "chest": 110.0,
    "length": 74.0,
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
        headers={"User-Agent": "FITTED development calibration test"},
    )

    try:
        with urlopen(request, timeout=30) as response:
            image_bytes = response.read()
    except OSError as exc:
        raise RuntimeError(
            f"Could not download the Printstar reference image from {url}. "
            "Check the network connection and try again."
        ) from exc

    if not image_bytes.startswith(b"\xff\xd8"):
        raise ValueError(
            f"The reference image URL did not return a JPEG image: {url}"
        )

    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_bytes(image_bytes)
    temporary_path.replace(path)
    return path


FRONT_IMAGE = ensure_reference_image(
    REFERENCE_IMAGES["front"]["path"],
    REFERENCE_IMAGES["front"]["url"],
)
BACK_IMAGE = ensure_reference_image(
    REFERENCE_IMAGES["back"]["path"],
    REFERENCE_IMAGES["back"]["url"],
)

landmark_service = GarmentLandmarkService(MODEL_PATH)

creator = CreateGarment(
    landmark_service=landmark_service,
    output_dir=root_path / "image" / "test" / "garments",
)

instance = creator.create(
    front_image=FRONT_IMAGE,
    back_image=BACK_IMAGE,
    profile_name="short_sleeve_shirt",
    measurements=REFERENCE_MEASUREMENTS_CM,
    measurement_unit="cm",
)

print("Garment created:", instance.id)
print("Profile:", instance.profile.name)
print("GarmentIQ class:", instance.garmentiq_class)
print("Reference product: Printstar 00095-CVE")
print("Measurement chart size: L")
print("Reference measurements:", REFERENCE_MEASUREMENTS_CM)
print(
    "Source size-chart values: flat body width 55 cm, body length 74 cm, "
    "shoulder width 50 cm, sleeve length 22 cm"
)
print(
    "Note: chest circumference is derived as 2 x flat body width; "
    "the size worn in the product photos is not specified."
)

for view, panel in instance.panels.items():
    print(f"\n{view.upper()} PANEL")
    print("Mask shape:", panel.boundary.mask.shape)
    print("Components:", len(panel.boundary.components))
    print("Detected landmarks:", panel.landmark_detection["landmark_count"])
    print(
        "Landmarks in boundary space:",
        len(panel.landmarks_in_boundary_space),
    )
    print("Profile-mapped landmarks:", len(panel.mapped_landmarks))

    for fitted_name, landmark in panel.mapped_landmarks.items():
        print(
            f"  {fitted_name}: "
            f"ID={landmark['landmark_id']}, "
            f"x={landmark['x']:.1f}, "
            f"y={landmark['y']:.1f}, "
            f"confidence={landmark['confidence']:.3f}"
        )

pattern_generator = ImageGuidedPatternGenerator()
calibration = pattern_generator.calibrate(instance)

print("\nPATTERN CALIBRATION")
print(f"Target chest circumference: {calibration.chest_target_cm:.2f} cm")
print(f"Target garment length: {calibration.length_target_cm:.2f} cm")
print(
    "Combined front/back armpit span: "
    f"{calibration.total_chest_pixel_width:.2f} px"
)
print(f"Shared scale: {calibration.scale_cm_per_pixel:.6f} cm/px")
print(
    "Calibrated chest circumference: "
    f"{calibration.front.width_cm + calibration.back.width_cm:.2f} cm"
)

for view in ("front", "back"):
    result = getattr(calibration, view)
    print(f"\n{view.upper()} CALIBRATION")
    print(f"Armpit span: {result.chest_pixel_width:.2f} px")
    print(f"Shoulder-to-hem height: {result.body_pixel_length:.2f} px")
    print(f"Calibrated flat width: {result.width_cm:.2f} cm")
    print(f"Predicted garment length: {result.predicted_length_cm:.2f} cm")
    print(f"Length difference from target: {result.length_error_cm:+.2f} cm")
    print(f"Length difference: {result.length_error_percent:+.2f}%")
    print(
        "Distortion required if length were forced independently: "
        f"{result.distortion_percent:+.2f}%"
    )

pattern = pattern_generator.generate(instance)
print("\nGENERATED PATTERN")
print("Pieces:", len(pattern.pieces))
print("Seams:", len(pattern.seams))
print("Openings:", len(pattern.openings))
for piece in pattern.pieces:
    points = [
        point
        for edge in piece.boundary
        for point in (edge.start, *edge.control_points, edge.end)
    ]
    width = max(point[0] for point in points) - min(point[0] for point in points)
    height = max(point[1] for point in points) - min(point[1] for point in points)
    print(f"{piece.name}: {width:.2f} cm wide x {height:.2f} cm high")
