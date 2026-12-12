from app.garment.garment_config.garment_iq_schema import (
    GARMENTIQ_SCHEMAS,
)

from app.garment.garment_config.garment_types import GarmentProfile


def validate_profile_mappings(profile: GarmentProfile) -> None:
    """Validate FITTED mappings against GarmentIQ schemas."""

    for mapping in profile.landmark_mappings:

        if mapping.garmentiq_class not in GARMENTIQ_SCHEMAS:
            raise ValueError(
                f"Unknown GarmentIQ class: "
                f"{mapping.garmentiq_class}"
            )

        schema = GARMENTIQ_SCHEMAS[mapping.garmentiq_class]

        if not 1 <= mapping.landmark_id <= len(schema.keypoints):
            raise ValueError(
                f"Invalid landmark ID {mapping.landmark_id} "
                f"for {mapping.garmentiq_class}"
            )

        keypoint = schema.keypoints[mapping.landmark_id - 1]

        if keypoint.name != mapping.garmentiq_name:
            raise ValueError(
                f"Landmark mismatch: ID {mapping.landmark_id} "
                f"for {mapping.garmentiq_class}. "
                f"Expected {keypoint.name}, "
                f"received {mapping.garmentiq_name}."
            )

        if mapping.view not in ("front", "back"):
            raise ValueError(
                f"Invalid garment view: {mapping.view}"
            )

        panel = next(
            (p for p in profile.panels if p.view == mapping.view),
            None,
        )

        if panel is None:
            raise ValueError(
                f"No {mapping.view} panel in {profile.name}"
            )

        if (
            mapping.fitted_name is not None
            and mapping.fitted_name not in panel.landmark_names
        ):
            raise ValueError(
                f"{mapping.fitted_name} is not defined "
                f"for the {mapping.view} panel "
                f"of {profile.name}"
            )