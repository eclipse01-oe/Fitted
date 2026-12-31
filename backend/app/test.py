from app.config import settings as s
from app.mannequin import Measurement_service

image_path = s.load_image("Human.png")

with open(image_path, "rb") as file:
    image_bytes = file.read()

measurement_service = Measurement_service(
    img=image_bytes,
    height=160.0,
)

result = measurement_service.calculate()

print({
    "measurement": result["measurement"],
    "mannequin": result["mannequin"],
    "uuid": result["mannequin_uuid"],
})
