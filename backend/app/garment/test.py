from pathlib import Path

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from app.garment.pattern.image_guided_pattern import ImageGuidedPatternGenerator


MODEL_PATH = root_path / "models" / "garmentiq" / "hrnet.pth"

IMAGE_PATH = Path("/workspace/backend/images/")
FRONT_IMAGE = IMAGE_PATH / "short_sleeve_top_front.png"
BACK_IMAGE = IMAGE_PATH / "short_sleeve_top_back.png"

landmark_service = GarmentLandmarkService(MODEL_PATH)

creator = CreateGarment(
    landmark_service=landmark_service,
    output_dir=root_path / "image" / "test" / "garments",
)

instance = creator.create(
    front_image=FRONT_IMAGE,
    back_image=BACK_IMAGE,
    profile_name="short_sleeve_shirt",
    measurements={
        # Arbitrary development values; replace with measured garment values
        # when validating physical accuracy.
        "chest": 96.0,
        "waist": 88.0,
        "length": 65.0,
    },
    measurement_unit="cm",
)

print("Garment created:", instance.id)
print("Profile:", instance.profile.name)
print("GarmentIQ class:", instance.garmentiq_class)
print("Measurements:", instance.measurements)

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
print(f"Combined front/back armpit span: {calibration.total_chest_pixel_width:.2f} px")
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
