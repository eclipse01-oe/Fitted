from uuid import uuid4
import numpy as np
import cv2

from app.config.settings import load_image, root_path

from app.utils import image
from app.utils.storage_utils import BodyMetadata

from app.mannequin.measurement import Measurements
from app.mannequin.hmr2.hmr2_mesh_service import Render
from app.mannequin.hmr2.hmr2_service import HMR2Model
from app.mannequin.hmr2 import mediapipe_service as mps
from app.config.storage_service import SupabaseStorage as storage


class Measurement_service:

    def __init__(self, img: bytes, height: float):
        
        self.height = height
        self.img = img

        self.hmr2 = HMR2Model()

        prepd_img = image.preprocess_image(
            image_bytes=img
        )

        self.mp_img = prepd_img["mp_image"]
        self.np_img = prepd_img["np_image"]
        self.cv_img = prepd_img["cv_image"]
        self.batch_image = prepd_img["batch_image"]

        self.img_h = prepd_img["org_h"]
        self.img_w = prepd_img["org_w"]

        self.mp = mps.Mediapipe()

        mp_result = self.mp.get_mp_data(
            mp_image=self.mp_img,
            np_image=self.np_img,
        )

        self.boxes = mp_result["boxes"]

        self.hmr2_result = self.hmr2.predict(
            cv_img=self.cv_img,
            boxes=self.boxes,
        )

        self.pred_cam = (
            self.hmr2_result["pred_cam"]
        )

        self.vertices = (
            self.hmr2_result["pred_vertices"]
        )

        self.joints = (
            self.hmr2_result["pred_keypoints_3d"]
        )

        self.camera_translation = (
            self.hmr2_result["pred_cam_t"]
        )

        self.focal_length = (
            self.hmr2_result["focal_length"]
        )

        self.img_size = (
            self.hmr2.cfg.MODEL.IMAGE_SIZE
        )

        self.measurements = Measurements(
            vertices=self.vertices[0],
            joints=self.joints[0],
            height=self.height
        )

        self.render = Render(
            faces=self.hmr2.faces,
            config=self.hmr2.cfg
        )

        self.storage = storage()

        self.uuid = uuid4()

    def calculate(self):
        """
        Calculate body measurements and render a digital mannequin.
        Returns:
            dict: A dictionary containing body measurements and a rendered digital mannequin.
                - "measurement": A dictionary of body measurements.
                - "mannequin": An image representing the rendered digital mannequin.
        """

        full_measurement = self.measurements.all_measurements()

        # The saved OBJ is used as a physical Blender mannequin. Keep it in
        # metres and exclude the camera translation used by the image renderer.
        physical_mannequin = self.render.create_physical_mesh(
            pred_vertices=self.vertices,
            height_cm=self.height,
        )

        print("=======Saving Physical Mannequin obj======= \n")
        blender_file = f"blender/{self.uuid}.obj"
        mannequine_obj = load_image(blender_file)
        mannequine_obj.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        pred_obj = physical_mannequin.export(file_type="obj").encode("utf-8")

        mannequine_obj.write_bytes(
            pred_obj
        )

        self.storage.upload_image(
            image=physical_mannequin,
            storage_path=blender_file,
            content_type="text/plain",
        )

        # Keep the image-rendering path unchanged: its camera translation is
        # required to place the HMR2 mesh in the render camera's view.
        digital_mannequin = self.render.render_mannequin(
            pred_vertices=self.vertices,
            pred_cam_t=self.camera_translation,
            mesh_base_color=(1.0, 1.0, 1.0),
            scene_bg_color=(0.92, 0.92, 0.92),
            render_res=[512, 512],
        )

        digital_mannequin = (
            digital_mannequin[:, :, :3] * 255
        ).astype(np.uint8)

        print("=======Loading Mannequin png======= \n")
        mannequin_file = f"mannequin/{self.uuid}.png"

        mannequine_png = load_image(mannequin_file)
        mannequine_png.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        success, png_buffer = cv2.imencode(".png", digital_mannequin)

        if not success:
            raise ValueError("Failed to encode mannequin image as PNG.")

        mannequin_bytes = png_buffer.tobytes()

        mannequine_png.write_bytes(mannequin_bytes)

        mannequin_upload_path = self.storage.upload_image(
            image=digital_mannequin,
            storage_path=mannequin_file,
            content_type="image/png",
        )

        mannequin_image = self.storage.create_signed_url(
            storage_path=mannequin_upload_path,
            expires_in=360000000,
        )

        metadata = BodyMetadata.serialize(
            uuid=str(self.uuid),
            joints=self.joints[0],
            camera_translation=self.camera_translation,
            focal_length=self.focal_length,
            pred_cam=self.pred_cam,
            pred_vertices=self.vertices,
            height=self.height,
            faces=self.hmr2.faces,
        )

        metadata_file = (
            f"metadata/{self.uuid}.json"
        )

        upload_json = getattr(self.storage, "upload_json", None)
        if upload_json is None:
            raise AttributeError("SupabaseStorage does not provide upload_json")

        upload_json(
            data=metadata,
            storage_path=metadata_file,
        )

        return {
            "measurement": full_measurement,
            "mannequin": mannequin_image,
            "mannequin_uuid": str(self.uuid),
        }
