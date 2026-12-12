from pathlib import Path

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment


MODEL_PATH = root_path / "models" / "garmentiq" / "hrnet.pth"

IMAGE_PATH = Path("/workspace/backend/images/")
FRONT_IMAGE = IMAGE_PATH / "short_sleeve_top_example2_front.png"
BACK_IMAGE = IMAGE_PATH / "short_sleeve_top_example2_back.png"

landmark_service = GarmentLandmarkService(MODEL_PATH)

creator = CreateGarment(
    landmark_service=landmark_service,
    output_dir=root_path / "image" / "test" / "garments",
)

instance = creator.create(
    front_image=FRONT_IMAGE,
    back_image=BACK_IMAGE,
    profile_name="short_sleeve_shirt",
    garmentiq_class="short sleeve top",
    measurements={
        "chest": 96.0,
        "waist": 88.0,
        "length": 65.0,
    },
    measurement_unit="cm",
)

print("Garment created:", instance.id)
print("Profile:", instance.profile.name)
print("Measurements:", instance.measurements)

for view, panel in instance.panels.items():
    print(f"\n{view.upper()} PANEL")
    print("Mask shape:", panel.boundary.mask.shape)
    print("Components:", len(panel.boundary.components))
    print("Landmarks:", panel.landmark_detection["landmark_count"])
    print("Mapped coordinates:", len(panel.landmarks_in_boundary_space))
