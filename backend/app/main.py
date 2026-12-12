"""imports"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import File, Form, FastAPI, UploadFile

from .config import settings as s

from app.mannequin import Measurement_service



from app.garment.landmark.landmark_service import (
    GarmentLandmarkService,
)

@asynccontextmanager
async def lifespan(apps: FastAPI):
    """Initialize shared application services."""

    model_path = (
        Path(__file__).resolve().parent
        / "models"
        / "garmentiq"
        / "hrnet.pth"
    )

    app.state.garment_landmark_service = GarmentLandmarkService(
        model_path=model_path,
        device="cpu",
    )

    print("GarmentIQ landmark service initialized.")

    yield

    apps.state.garment_landmark_service = None

app = FastAPI(
    title=s.settings.APP_NAME,
    lifespan=lifespan,
)

@app.get("/")
async def root():
    """fast api root link"""
    return {
        "message": "Welcome to FITTED API<"
    }


@app.post("/upload")
async def upload(
    image: UploadFile = File(),
    height: float = Form(),
    gender: str = Form(),
):
    """
    Args:
        image (UploadFile, optional): [description]. Defaults to File().
        height (float, optional): [description]. Defaults to Form().
        gender (str, optional): [description]. Defaults to Form().
    """
    image_bytes = await image.read()

    measurement_service = Measurement_service(
        img=image_bytes,
        height=height,
    )

    result = measurement_service.calculate()

    return result
