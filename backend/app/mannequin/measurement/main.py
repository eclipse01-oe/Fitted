import numpy as np

from .upper_body.upper_body_joints import (
    shoulder_width,
    arm_length,
    back_length,
    shoulder_to_waist,
    shoulder_to_hip,
)

from .upper_body.upper_body_vertices import (
    chest_width,
    chest_depth,
    chest_circumference,
    waist_width,
    waist_circumference,
    neck_circumference,
    shoulder_depth,
    region_girth,
)

from .lower_body.lower_body_joints import (
    inseam,
    knee_length_inseam,
    knee_length_outseam,
    outseam,
)

from .lower_body.lower_body_vertices import (
    hip_width,
    hip_circumference,
    thigh_circumference,
    knee_circumference,
    calf_circumference,
    ankle_circumference,
)

from ...utils.scale import height_scale


class Measurements:
    """
    Computes body measurements from HMR2 predictions.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        joints: np.ndarray,
        height: float
    ):
        self.vertices = vertices
        self.joints = joints

        self.scale = height_scale(
            vertices=vertices,
            real_height=height,
        )

    def _scale(self, value: float) -> dict:
        return {
            "smpl": round(value, 4),
            "real": f"{value * self.scale:.2f} cm",
        }

    def upper_body_measurements(self) -> dict:

        return {
            "shoulder_width":
                self._scale(
                    shoulder_width(self.joints)
                ),

            "left_arm_length":
                self._scale(
                    arm_length(self.joints, "left")
                ),

            "right_arm_length":
                self._scale(
                    arm_length(self.joints, "right")
                ),

            "back_length":
                self._scale(
                    back_length(self.joints)
                ),

            "left_shoulder_to_waist":
                self._scale(
                    shoulder_to_waist(
                        self.joints,
                        self.vertices,
                        "left",
                    )
                ),

            "right_shoulder_to_waist":
                self._scale(
                    shoulder_to_waist(
                        self.joints,
                        self.vertices,
                        "right",
                    )
                ),

            "left_shoulder_to_hip":
                self._scale(
                    shoulder_to_hip(
                        self.joints,
                        "left",
                    )
                ),

            "right_shoulder_to_hip":
                self._scale(
                    shoulder_to_hip(
                        self.joints,
                        "right",
                    )
                ),

            "chest_width":
                self._scale(
                    chest_width(self.vertices)
                ),

            "chest_depth":
                self._scale(
                    chest_depth(self.vertices)
                ),

            "chest_circumference":
                self._scale(
                    chest_circumference(self.vertices)
                ),

            "waist_width":
                self._scale(
                    waist_width(
                        self.vertices,
                        self.joints,
                    )
                ),

            "waist_circumference":
                self._scale(
                    waist_circumference(
                        self.vertices,
                        self.joints,
                    )
                ),

            "neck_circumference":
                self._scale(
                    neck_circumference(self.vertices)
                ),

            "left_shoulder_depth":
                self._scale(
                    shoulder_depth(
                        self.vertices,
                        "left",
                    )
                ),

            "right_shoulder_depth":
                self._scale(
                    shoulder_depth(
                        self.vertices,
                        "right",
                    )
                ),

            "left_region_girth":
                self._scale(
                    region_girth(
                        self.vertices,
                        "left",
                        "arm",
                    )
                ),

            "right_region_girth":
                self._scale(
                    region_girth(
                        self.vertices,
                        "right",
                        "arm",
                    )
                ),

            "left_foreregion_girth":
                self._scale(
                    region_girth(
                        self.vertices,
                        "left",
                        "forearm",
                    )
                ),

            "right_foreregion_girth":
                self._scale(
                    region_girth(
                        self.vertices,
                        "right",
                        "forearm",
                    )
                ),

            "left_wrist_girth":
                self._scale(
                    region_girth(
                        self.vertices,
                        "left",
                        "wrist",
                    )
                ),

            "right_wrist_girth":
                self._scale(
                    region_girth(
                        self.vertices,
                        "right",
                        "wrist",
                    )
                ),
        }

    def lower_body_measurements(self) -> dict:

        return {
            "left_inseam":
                self._scale(
                    inseam(
                        self.joints,
                        "left",
                    )
                ),

            "right_inseam":
                self._scale(
                    inseam(
                        self.joints,
                        "right",
                    )
                ),

            "left_outseam":
                self._scale(
                    outseam(
                        self.joints,
                        self.vertices,
                        "left",
                    )
                ),

            "right_outseam":
                self._scale(
                    outseam(
                        self.joints,
                        self.vertices,
                        "right",
                    )
                ),

            "left_knee_length_inseam":
                self._scale(
                    knee_length_inseam(
                        self.joints,
                        "left",
                    )
                ),

            "right_knee_length_inseam":
                self._scale(
                    knee_length_inseam(
                        self.joints,
                        "right",
                    )
                ),

            "left_knee_length_outseam":
                self._scale(
                    knee_length_outseam(
                        self.joints,
                        self.vertices,
                        "left",
                    )
                ),

            "right_knee_length_outseam":
                self._scale(
                    knee_length_outseam(
                        self.joints,
                        self.vertices,
                        "right",
                    )
                ),

            "hip_width":
                self._scale(
                    hip_width(self.vertices)
                ),

            "hip_circumference":
                self._scale(
                    hip_circumference(self.vertices)
                ),

            "left_thigh_circumference":
                self._scale(
                    thigh_circumference(
                        self.vertices,
                        "left",
                    )
                ),

            "right_thigh_circumference":
                self._scale(
                    thigh_circumference(
                        self.vertices,
                        "right",
                    )
                ),

            "left_knee_circumference":
                self._scale(
                    knee_circumference(
                        self.vertices,
                        self.joints,
                        "left",
                    )
                ),

            "right_knee_circumference":
                self._scale(
                    knee_circumference(
                        self.vertices,
                        self.joints,
                        "right",
                    )
                ),

            "left_calf_circumference":
                self._scale(
                    calf_circumference(
                        self.vertices,
                        self.joints,
                        "left",
                    )
                ),

            "right_calf_circumference":
                self._scale(
                    calf_circumference(
                        self.vertices,
                        self.joints,
                        "right",
                    )
                ),

            "left_ankle_circumference":
                self._scale(
                    ankle_circumference(
                        self.vertices,
                        self.joints,
                        "left",
                    )
                ),

            "right_ankle_circumference":
                self._scale(
                    ankle_circumference(
                        self.vertices,
                        self.joints,
                        "right",
                    )
                ),
        }

    def all_measurements(self) -> dict:

        return {
            **self.upper_body_measurements(),
            **self.lower_body_measurements(),
        }