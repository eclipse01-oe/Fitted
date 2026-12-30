"""FITTED API application entry point."""

from fastapi import File, Form, FastAPI, UploadFile

from .config import settings as s
from app.mannequin import Measurement_service


app = FastAPI(title=s.settings.APP_NAME)


@app.get("/")
async def root():
    """FastAPI root endpoint."""
    return {"message": "Welcome to FITTED API"}


@app.post("/upload")
async def upload(
    image: UploadFile = File(),
    height: float = Form(),
    gender: str = Form(),
):
    """Estimate mannequin measurements from an uploaded image."""
    image_bytes = await image.read()
    measurement_service = Measurement_service(
        img=image_bytes,
        height=height,
    )
    return measurement_service.calculate()
