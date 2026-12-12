from app.garment.garment_config.garment_iq_schema import (
    GARMENTIQ_SCHEMAS,
)

from app.garment.garment_config.garment_types import GarmentProfile


def validate_profile_mappings(profile: GarmentProfile) -> None:
    """Validate detector mappings and semantic edge references in a profile."""

    panels_by_view = {panel.view: panel for panel in profile.panels}
    seen_source_mappings: set[tuple[str, str, int]] = set()
    seen_fitted_mappings: set[tuple[str, str, str]] = set()

    for mapping in profile.landmark_mappings:
        if mapping.garmentiq_class not in GARMENTIQ_SCHEMAS:
            raise ValueError(
                f"Unknown GarmentIQ class: {mapping.garmentiq_class}"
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
                f"Expected {keypoint.name}, received {mapping.garmentiq_name}."
            )

        panel = panels_by_view.get(mapping.view)
        if panel is None:
            raise ValueError(
                f"No {mapping.view} panel in {profile.name}"
            )

        if mapping.view not in ("front", "back"):
            raise ValueError(f"Invalid garment view: {mapping.view}")

        if (
            mapping.fitted_name is not None
            and mapping.fitted_name not in panel.landmark_names
        ):
            raise ValueError(
                f"{mapping.fitted_name} is not defined for the "
                f"{mapping.view} panel of {profile.name}"
            )

        source_key = (
            mapping.garmentiq_class,
            mapping.view,
            mapping.landmark_id,
        )
        if source_key in seen_source_mappings:
            raise ValueError(
                f"Duplicate GarmentIQ mapping for {mapping.garmentiq_class} "
                f"ID {mapping.landmark_id} in the {mapping.view} view."
            )
        seen_source_mappings.add(source_key)

        if mapping.fitted_name is not None:
            fitted_key = (
                mapping.garmentiq_class,
                mapping.view,
                mapping.fitted_name,
            )
            if fitted_key in seen_fitted_mappings:
                raise ValueError(
                    f"Duplicate FITTED name {mapping.fitted_name!r} "
                    f"for {mapping.garmentiq_class} in the {mapping.view} view."
                )
            seen_fitted_mappings.add(fitted_key)

    profile_edges = [
        edge
        for paired_edges in profile.seams
        for edge in paired_edges
    ]
    profile_edges.extend(profile.front_openings)
    profile_edges.extend(profile.back_openings)

    for edge in profile_edges:
        panel = panels_by_view.get(edge.panel)
        if panel is None:
            raise ValueError(
                f"Edge references unknown panel {edge.panel!r} "
                f"in profile {profile.name!r}."
            )

        for landmark_name in (edge.landmark_a, edge.landmark_b):
            if landmark_name not in panel.landmark_names:
                raise ValueError(
                    f"Edge on {edge.panel!r} panel references undefined "
                    f"landmark {landmark_name!r} in profile {profile.name!r}."
                )
