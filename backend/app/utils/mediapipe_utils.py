import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles


# Create the detector (call once when the app starts)
def create_detector(model_path: str):
    base_options = python.BaseOptions(model_asset_path=str(model_path))

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=True,
    )

    return vision.PoseLandmarker.create_from_options(options)

# Create detection result
def detect_pose(detector, image: mp.Image):
    return detector.detect(image)


# Draw landmarks using an already computed detection result
def draw_landmarks(image: mp.Image, detection_result):
    np_image = image.numpy_view()
    annotated_image = np.copy(np_image)

    pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = drawing_utils.DrawingSpec(
        color=(0, 255, 0),
        thickness=2,
    )

    for pose_landmarks in detection_result.pose_landmarks:
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style,
        )

    return annotated_image
