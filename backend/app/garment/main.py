from __future__ import annotations

from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from .garment_config.garment_profiles import get_garment_profile
from .garment_config.garment_types import GarmentProfile, ImageInput
from .landmark.landmark_service import GarmentLandmarkService
from .garment_panel.garment_instance import (
    GarmentImages,
    GarmentInput,
    GarmentInstance,
    GarmentPanelInstance,
    MeasurementUnit,
)
from .garment_panel.panel import create_panel
from .garment_config.garment_types import (
    GarmentProfile,
    GarmentView,
    ImageInput,
)

from .landmark.landmark_validator import validate_profile_mappings



class CreateGarment:
    """Prepare the front and back views and assemble a garment instance.

    This class resolves the reusable garment profile, validates its GarmentIQ
    mappings, runs panel preparation for both views, and combines the results
    into one ``GarmentInstance``.

    It does not upload to Supabase or insert a database row. Those persistence
    operations can be added separately once the instance format is settled.
    """

    def __init__(
        self,
        landmark_service: GarmentLandmarkService,
        *,
        output_dir: str | Path | None = None,
        max_width: int | None = 1000,
    ) -> None:
        self.landmark_service = landmark_service
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.max_width = max_width

    def create(
        self,
        *,
        front_image: ImageInput,
        back_image: ImageInput,
        profile_name: str,
        garmentiq_class: str,
        measurements: dict[str, float] | None = None,
        measurement_unit: MeasurementUnit = "cm",
    ) -> GarmentInstance:
        """Create and return a prepared garment instance."""

        profile = get_garment_profile(profile_name)

        garment_input = GarmentInput(
            images=GarmentImages(
                front=front_image,
                back=back_image,
            ),
            profile=profile,
            garmentiq_class=garmentiq_class,
            measurements=measurements or {},
            measurement_unit=measurement_unit,
        )

        # This validates the garment profile data.
        # Throws a value error if something is invalid.
        # Returns None and continues if everything checks out.
        validate_profile_mappings(garment_input.profile)

        garment_id = GarmentInstance.new_id()

        created_at = datetime.now(timezone.utc)
        timestamp = created_at.strftime("%Y-%m-%d_%H-%M-%S")

        front_result = create_panel(
            image=garment_input.images.front,
            view="front",
            garment_class=garment_input.garmentiq_class,
            landmark_service=self.landmark_service,
            **self._panel_output_options(garment_id, timestamp, "front"),
            max_width=self.max_width,
        )

        back_result = create_panel(
            image=garment_input.images.back,
            view="back",
            garment_class=garment_input.garmentiq_class,
            landmark_service=self.landmark_service,
            **self._panel_output_options(garment_id, timestamp, "back"),
            max_width=self.max_width,
        )

        panels: dict[GarmentView, GarmentPanelInstance] = {
            "front": GarmentPanelInstance.from_panel_result(
                front_result,
                expected_view="front",
            ),
            "back": GarmentPanelInstance.from_panel_result(
                back_result,
                expected_view="back",
            ),
        }

        image_inputs: tuple[tuple[GarmentView, ImageInput], ...] = (
            ("front", garment_input.images.front),
            ("back", garment_input.images.back),
        )

        local_image_paths: dict[GarmentView, str] = {}

        for view, image in image_inputs:
            if isinstance(image, (str, Path)):
                local_image_paths[view] = str(
                    Path(image).expanduser().resolve()
                )

        return GarmentInstance(
            id=garment_id,
            profile=garment_input.profile,
            garmentiq_class=garment_input.garmentiq_class,
            panels=panels,
            measurements=dict(garment_input.measurements),
            measurement_unit=garment_input.measurement_unit,
            local_image_paths=local_image_paths,
        )

    def _panel_output_options(
        self,
        garment_id: str,
        timestamp: str,
        view: str,
    ) -> dict[str, Any]:
        """Build optional local debug-output paths for one view."""

        if self.output_dir is None:
            return {}

        view_dir = self.output_dir / timestamp / garment_id / view
        view_dir.mkdir(parents=True, exist_ok=True)

        return {
        "save_path": view_dir / "cutout.png",
        "save_mask_path": view_dir / "mask.png",
        "save_visualization_path": view_dir / "boundaries.png",
        "save_landmark_visualization_path": view_dir / "landmarks.png",
    }


__all__ = ["CreateGarment"]
