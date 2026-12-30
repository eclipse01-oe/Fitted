from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .garment_config.garment_profiles import get_garment_profile
from .garment_config.garment_types import (
    GarmentProfile,
    GarmentView,
    ImageInput,
)
from .garment_panel.garment_instance import (
    GarmentFaceInput,
    GarmentImages,
    GarmentInput,
    GarmentInstance,
    GarmentPanelInstance,
    MeasurementUnit,
)
from .garment_panel.panel import create_panel
from .garment_panel.synthetic_panel import create_synthetic_panel
from .landmark.landmark_service import GarmentLandmarkService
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
        measurements: dict[str, float] | None = None,
        measurement_unit: MeasurementUnit = "cm",
        synthetic_back_landmarks: dict[str, tuple[float, float]] | None = None,
        presegmented_front: bool = False,
        presegmented_back: bool = False,
    ) -> GarmentInstance:
        """Create and return a prepared garment instance."""

        profile = get_garment_profile(profile_name)

        garment_input = GarmentInput(
            images=GarmentImages(
                front=GarmentFaceInput(garment_face="front", image=front_image),
                back=GarmentFaceInput(garment_face="back", image=back_image),
            ),
            profile=profile,
            measurements=measurements or {},
            measurement_unit=measurement_unit,
        )

        garmentiq_class = garment_input.profile.garmentiq_class
        if garmentiq_class is None:
            raise ValueError(
                f"Profile '{profile_name}' has no supported GarmentIQ class."
            )

        validate_profile_mappings(garment_input.profile)

        garment_id = GarmentInstance.new_id()
        created_at = datetime.now(timezone.utc)
        timestamp = created_at.strftime("%Y-%m-%d_%H-%M-%S")

        front_result = create_panel(
            image=garment_input.images.front.image,
            view=garment_input.images.front.garment_face,
            garment_class=garmentiq_class,
            landmark_service=self.landmark_service,
            **self._panel_output_options(garment_id, timestamp, "front"),
            max_width=self.max_width,
            segmentation=profile.segmentation,
            presegmented_alpha=presegmented_front,
        )

        if presegmented_back:
            back_result = create_panel(
                image=garment_input.images.back.image,
                view=garment_input.images.back.garment_face,
                garment_class=garmentiq_class,
                landmark_service=self.landmark_service,
                **self._panel_output_options(garment_id, timestamp, "back"),
                max_width=self.max_width,
                segmentation=profile.segmentation,
                presegmented_alpha=True,
            )
        elif synthetic_back_landmarks is not None:
            back_result = create_synthetic_panel(
                image=garment_input.images.back.image,
                view=garment_input.images.back.garment_face,
                profile=profile,
                semantic_landmarks=synthetic_back_landmarks,
                **self._panel_output_options(garment_id, timestamp, "back"),
            )
        else:
            back_result = create_panel(
                image=garment_input.images.back.image,
                view=garment_input.images.back.garment_face,
                garment_class=garmentiq_class,
                landmark_service=self.landmark_service,
                **self._panel_output_options(garment_id, timestamp, "back"),
                max_width=self.max_width,
                segmentation=profile.segmentation,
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

        for panel in panels.values():
            self._map_panel_landmarks(
                panel=panel,
                profile=profile,
                garmentiq_class=garmentiq_class,
            )

        image_inputs: tuple[tuple[GarmentView, ImageInput], ...] = (
            (garment_input.images.front.garment_face, garment_input.images.front.image),
            (garment_input.images.back.garment_face, garment_input.images.back.image),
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
            panels=panels,
            source_images=garment_input.images,
            measurements=dict(garment_input.measurements),
            measurement_unit=garment_input.measurement_unit,
            local_image_paths=local_image_paths,
            created_at=created_at,
        )

    @staticmethod
    def _map_panel_landmarks(
        *,
        panel: GarmentPanelInstance,
        profile: GarmentProfile,
        garmentiq_class: str,
    ) -> None:
        """Attach FITTED semantic names to detected coordinates for one view.

        Coordinates are copied from landmarks_in_boundary_space, so mapped
        landmarks use the same processed-image coordinate system. The raw
        GarmentIQ detection remains available on the panel unchanged.
        """

        detected_by_id: dict[int, dict[str, Any]] = {}

        for landmark in panel.landmarks_in_boundary_space:
            landmark_id = landmark.get("landmark_id")

            if not isinstance(landmark_id, int) or isinstance(landmark_id, bool):
                raise TypeError(
                    "Every detected landmark must have an integer landmark_id."
                )

            if landmark_id in detected_by_id:
                raise ValueError(
                    f"Duplicate detected landmark ID {landmark_id} "
                    f"in the {panel.view} view."
                )

            detected_by_id[landmark_id] = landmark

        for mapping in profile.landmark_mappings:
            if (
                mapping.garmentiq_class != garmentiq_class
                or mapping.view != panel.view
                or mapping.fitted_name is None
            ):
                continue

            detected = detected_by_id.get(mapping.landmark_id)
            if detected is None:
                # Keep the mapping absent when the detector did not return
                # that point; never fabricate a coordinate here.
                continue

            if mapping.fitted_name in panel.mapped_landmarks:
                raise ValueError(
                    f"Duplicate FITTED landmark name {mapping.fitted_name!r} "
                    f"for the {panel.view} view."
                )

            panel.mapped_landmarks[mapping.fitted_name] = {
                **detected,
                "view": panel.view,
                "fitted_name": mapping.fitted_name,
                "garmentiq_name": mapping.garmentiq_name,
                "mapping_status": mapping.status,
            }

    def _panel_output_options(
        self,
        garment_id: str,
        timestamp: str,
        view: GarmentView,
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
