from pathlib import Path

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment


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
