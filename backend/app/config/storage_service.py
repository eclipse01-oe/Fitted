from app.config.settings import settings as s
import cv2
import json
import numpy as np
from numpy._core.defchararray import encode
import trimesh
import trimesh.exchange.obj
from supabase import create_client


class SupabaseStorage:

    def __init__(self):
        self.url = s.SUPABASE_URL
        self.key = s.SUPABASE_SECRET_KEY
        self.bucket = s.SUPABASE_BUCKET

        self.client = create_client(
            self.url,
            self.key,
        )
        

    def upload_image(
        self,
        image: np.ndarray | trimesh.Trimesh,
        storage_path: str,
        content_type: str,
    ) -> str:

        if isinstance(image, trimesh.Trimesh):

            obj_text = trimesh.exchange.obj.export_obj(image)

            file_bytes = obj_text.encode("utf-8")

        elif isinstance(image, np.ndarray):

            success, encoded = cv2.imencode(
                ".png",
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            )

            if not success:
                raise ValueError(
                    "Failed to encode image as PNG"
                )

            file_bytes = encoded.tobytes()

        else:
            raise TypeError(
                "image must be a NumPy array or trimesh.Trimesh"
            )

        self.client.storage.from_(self.bucket).upload(
            path=storage_path,
            file=file_bytes,
            file_options={
                "content-type": content_type,
                "upsert": "true",
            },
        )

        return storage_path


    def create_signed_url(
        self,
        storage_path: str,
        expires_in: int = 3600,
    ) -> str:

        result = self.client.storage.from_(self.bucket).create_signed_url(
            storage_path,
            expires_in,
        )

        if not result["signedURL"]: raise ValueError("does not exists")

        return result["signedURL"]

    def download_upload(
            self,
            section: str,
            uuid: str,
            file_format: str
    ):
        """
        Args:
            section (str):
                where the file is stored in supabase
                [blender, mannequine]

            uuid (str):
                the uuid of the user

            file_format (str):
                - png --> for mannequine
                - obj --> for blender

        Returns:
            File: downloads the uploaded file from supabase
        """

        file_path = f"{section}/{uuid}.{file_format}"

        file = self.client.storage.from_(self.bucket).download(file_path)

        return file

    def upload_json(
    self,
    data: dict,
    storage_path: str,
    ):
        json_data = json.dumps(
            data,
            indent=2,
        )   

        result = self.client.storage.from_(
            self.bucket
        ).upload(
            storage_path,
            json_data.encode("utf-8"),
            {
                "content-type": "application/json",
                "upsert": "true",
            },
        )   

        return result
