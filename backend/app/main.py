"""imports"""
from fastapi import File, Form, FastAPI, UploadFile

from .config import settings as s

from app.mannequin import Measurement_service



app = FastAPI(
    title=s.settings.APP_NAME,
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
