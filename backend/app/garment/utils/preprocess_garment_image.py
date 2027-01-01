"""Measurement-driven preprocessing for FITTED's two-panel garment pipeline.

The preprocessor detects landmarks on original images, segments/crops each
real view, solves its measurement constraints on a shape-preserving 2D mesh,
then creates a mirrored synthetic back only when no real back is supplied.
Mannequin scaling is intentionally a separate downstream stage.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image

from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.garment_config.measurement_landmark_schema import (
    get_measurement_landmark_schema,
)
from app.garment.utils.measurement_constraints import (
    MeasurementConstraintError,
    MeasurementConstraint,
    build_measurement_constraints,
)
from app.garment.utils.mesh_normalization import (
    MeasurementResidual,
    MeshNormalizationError,
    normalize_garment_mesh,
)
from app.garment.utils.garment_region_segmentation import build_garment_region_map

Point = tuple[float, float]
Landmarks = Mapping[str, Point]
View = str


class LandmarkDetector(Protocol):
    """Detect semantic garment landmarks in the original, unmodified image."""
    def __call__(self, image_rgb: np.ndarray, *, view: View, profile_name: str) -> Landmarks: ...


@dataclass(frozen=True)
class NormalizedGarmentView:
    view: View
    image_rgba: np.ndarray
    landmarks: dict[str, Point]
    source_type: str
    synthetic: bool
    pixels_per_mm: float
    source_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]


@dataclass(frozen=True)
class PreprocessedGarment:
    garment_id: str
    profile_name: str
    front: NormalizedGarmentView
    back: NormalizedGarmentView
    measurements: dict[str, float]
    measurement_unit: str
    synthetic_back: bool
    target_pixels_per_mm: float
    normalization_residuals: Mapping[str, tuple[MeasurementResidual, ...]]
    normalization_warnings: tuple[str, ...]


class GarmentInputError(ValueError):
    """Raised when input images or measurements cannot support preprocessing."""


class PreprocessGarmentImage:
    """Prepare and measurement-normalize front/back garment images."""

    def __init__(
        self,
        landmark_detector: LandmarkDetector | None = None,
        *,
        target_pixels_per_mm: float = 1.0,
        max_image_dimension: int = 6000,
        segmentation_session=None,
        cloth_category: str = "upper",
    ) -> None:
        if not np.isfinite(target_pixels_per_mm) or target_pixels_per_mm <= 0:
            raise ValueError("target_pixels_per_mm must be positive and finite.")
        if max_image_dimension < 64:
            raise ValueError("max_image_dimension must be at least 64.")
        if cloth_category not in ("upper", "lower", "full"):
            raise ValueError("cloth_category must be 'upper', 'lower' or 'full'.")
        self.landmark_detector = landmark_detector
        self.target_pixels_per_mm = float(target_pixels_per_mm)
        self.max_image_dimension = int(max_image_dimension)
        self.segmentation_session = segmentation_session
        self.cloth_category = cloth_category

    def process(self, input_data: str | Path | Mapping, *, input_root: str | Path | None = None) -> PreprocessedGarment:
        data, root = self._load_input(input_data, input_root)
        self._validate_input(data)
        profile_name = str(data["profile_name"])
        measurements, unit = self._read_measurements(data["measurements"])

        try:
            profile = get_garment_profile(profile_name)
            schema = get_measurement_landmark_schema(profile_name)
        except (KeyError, ValueError) as exc:
            raise GarmentInputError(f"Unsupported garment profile {profile_name!r}: {exc}") from exc
        profile_errors = schema.validate_against_profile(profile)
        if profile_errors:
            raise GarmentInputError("Invalid measurement/landmark profile: " + " ".join(profile_errors))

        # Detect on original pixels first; crop coordinates are transformed only
        # after segmentation so the solver sees landmarks in its own image space.
        front_spec = data["images"]["front"]
        front_rgb = self._load_image(front_spec["path"], root)
        front_original = self._detect_original(front_rgb, "front", profile_name)
        front_rgba, front_crop = self._segment_and_crop(front_rgb)
        front_points = self._crop_landmarks(front_original, front_crop)
        front_points = self._anchor_high_point_shoulder_center(
            front_points, view="front"
        )
        front_points = self._anchor_underarm_junctions(
            front_rgba, front_points, view="front"
        )
        if profile_name in {"short_sleeve_shirt", "short_sleeve_jacket"}:
            front_points = self._anchor_cuff_inner_from_underarm(
                front_points, view="front"
            )
        front_points = self._anchor_sleeve_centres(front_points, view="front")
        front_points = self._anchor_hem_corners(
            front_rgba, front_points, view="front"
        )
        front_points = self._anchor_hem_center(
            front_rgba, front_points, view="front"
        )

        back_spec = data["images"].get("back")
        back_path = back_spec.get("path") if isinstance(back_spec, Mapping) else None
        back_supplied = bool(back_path) and not str(back_path).startswith("generated:")
        back_rgba = None
        back_crop = None
        back_points = None
        if back_supplied:
            back_rgb = self._load_image(back_path, root)
            back_original = self._detect_original(back_rgb, "back", profile_name)
            back_rgba, back_crop = self._segment_and_crop(back_rgb)
            back_points = self._crop_landmarks(back_original, back_crop)
            back_points = self._anchor_high_point_shoulder_center(
                back_points, view="back"
            )
            back_points = self._anchor_underarm_junctions(
                back_rgba, back_points, view="back"
            )
            if profile_name in {"short_sleeve_shirt", "short_sleeve_jacket"}:
                back_points = self._anchor_cuff_inner_from_underarm(
                    back_points, view="back"
                )
            back_points = self._anchor_sleeve_centres(back_points, view="back")
            back_points = self._anchor_hem_corners(
                back_rgba, back_points, view="back"
            )
            back_points = self._anchor_hem_center(
                back_rgba, back_points, view="back"
            )

        landmarks_by_view = {"front": front_points}
        if back_points is not None:
            landmarks_by_view["back"] = back_points
        try:
            build_report = build_measurement_constraints(
                measurement_data=data["measurements"],
                schema=schema,
                landmarks_by_view=landmarks_by_view,
                target_pixels_per_mm=self.target_pixels_per_mm,
                default_unit=unit,
                synthetic_views=("back",) if not back_supplied else (),
                strict=True,
            )
        except MeasurementConstraintError as exc:
            raise GarmentInputError(f"Cannot normalize garment measurements: {exc}") from exc

        front_constraints = tuple(c for c in build_report.constraints if c.view == "front")
        normalization_warnings = list(build_report.warnings + build_report.ignored)
        front_result = self._solve_view(front_rgba, front_points, front_constraints)
        if front_result.topology_clamped:
            normalization_warnings.append(
                "front: measurement deformation was reduced to "
                f"{front_result.deformation_blend:.1%} of the optimizer proposal "
                "to preserve triangle topology; inspect the residuals before approval."
            )
        front = NormalizedGarmentView(
            view="front",
            image_rgba=front_result.image_rgba,
            landmarks=front_result.landmarks,
            source_type=front_spec.get("source_type", "user_upload"),
            synthetic=False,
            pixels_per_mm=self.target_pixels_per_mm,
            source_size=(front_rgba.shape[1], front_rgba.shape[0]),
            crop_box=front_crop,
        )
        residuals = {"front": front_result.residuals}

        if back_supplied:
            back_constraints = tuple(c for c in build_report.constraints if c.view == "back")
            if back_constraints:
                back_result = self._solve_view(back_rgba, back_points, back_constraints)
                back_image, back_landmarks = back_result.image_rgba, back_result.landmarks
                residuals["back"] = back_result.residuals
                if back_result.topology_clamped:
                    normalization_warnings.append(
                        "back: measurement deformation was reduced to "
                        f"{back_result.deformation_blend:.1%} of the optimizer proposal "
                        "to preserve triangle topology; inspect the residuals before approval."
                    )
            else:
                # A real back image can still be retained if its optional
                # landmarks are incomplete; it is never fabricated or mirrored.
                back_image, back_landmarks = back_rgba, dict(back_points)
                residuals["back"] = ()
            back_image = self._remove_inner_neckline_trace(back_image, back_landmarks)
            back = NormalizedGarmentView(
                view="back",
                image_rgba=back_image,
                landmarks=back_landmarks,
                source_type=back_spec.get("source_type", "user_upload"),
                synthetic=False,
                pixels_per_mm=self.target_pixels_per_mm,
                source_size=(back_rgba.shape[1], back_rgba.shape[0]),
                crop_box=back_crop,
            )
        else:
            # Synthetic back is made only from the fully normalized front.
            mirrored = cv2.flip(front.image_rgba, 1)
            mirrored_landmarks = self._mirror_landmarks_to_back_view(
                front.landmarks, image_width=mirrored.shape[1]
            )
            # The synthetic back keeps the outer neckline construction. Remove
            # the copied inner/front collar trace from its texture so the
            # front-only neckline detail is not duplicated on the back.
            mirrored = self._remove_inner_neckline_trace(mirrored, mirrored_landmarks)
            back = NormalizedGarmentView(
                view="back",
                image_rgba=mirrored,
                landmarks=mirrored_landmarks,
                source_type="synthetic_estimated",
                synthetic=True,
                pixels_per_mm=front.pixels_per_mm,
                source_size=front.source_size,
                crop_box=front.crop_box,
            )
            residuals["back"] = ()

        # Keep the complete measurement groups authoritative; this flattened
        # compatibility map is only the legacy convenience representation.
        return PreprocessedGarment(
            garment_id=str(data["garment_id"]),
            profile_name=profile_name,
            front=front,
            back=back,
            measurements=measurements,
            measurement_unit=unit,
            synthetic_back=back.synthetic,
            target_pixels_per_mm=self.target_pixels_per_mm,
            normalization_residuals=residuals,
            normalization_warnings=tuple(normalization_warnings),
        )

    @staticmethod
    def _mirror_landmarks_to_back_view(landmarks: Mapping[str, Point], *, image_width: int) -> dict[str, Point]:
        """Mirror front landmarks into back-view image coordinates.

        Left/right markers are view-relative: after turning the garment over,
        a point on the front image's left edge appears on the back image's
        right edge. Reflect coordinates and exchange every standalone l/r
        token, including tokens embedded in compound landmark names.
        """
        if image_width < 1:
            raise ValueError("image_width must be positive.")
        mirrored: dict[str, Point] = {}
        for name, (x, y) in landmarks.items():
            # Side markers are standalone underscore-delimited tokens, not
            # necessarily terminal suffixes. Handle compound names such as
            # sleeve_l_outer_edge_mid, side_seam_l_upper and cuff_l_inner.
            parts = name.split("_")
            target_name = "_".join(
                "r" if part == "l" else "l" if part == "r" else part
                for part in parts
            )
            if target_name in mirrored:
                raise GarmentInputError(
                    f"Mirroring landmarks produced a duplicate key: {target_name!r}."
                )
            mirrored[target_name] = (float(image_width - 1 - x), float(y))
        return mirrored

    @staticmethod
    def _remove_inner_neckline_trace(rgba: np.ndarray, landmarks: Mapping[str, Point]) -> np.ndarray:
        """Inpaint the front inner-collar trace copied into a synthetic back."""
        names = (
            "collar_inner_edge_anchor_1",
            "collar_center_inner",
            "collar_inner_edge_anchor_2",
        )
        if any(name not in landmarks for name in names):
            return np.asarray(rgba).copy()
        image = np.asarray(rgba)
        if image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
            raise GarmentInputError("Synthetic back neckline cleanup requires an RGBA uint8 image.")
        points = np.rint([landmarks[name] for name in names]).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, image.shape[1] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, image.shape[0] - 1)
        repair_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        thickness = max(5, int(round(image.shape[1] * 0.007)))
        cv2.polylines(
            repair_mask,
            [points.reshape(-1, 1, 2)],
            isClosed=False,
            color=255,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
        repair_mask[image[:, :, 3] == 0] = 0
        if not np.any(repair_mask):
            return image.copy()
        repaired = image.copy()
        repaired[:, :, :3] = cv2.inpaint(
            np.ascontiguousarray(image[:, :, :3]),
            repair_mask,
            inpaintRadius=3.0,
            flags=cv2.INPAINT_TELEA,
        )
        return repaired

    def _solve_view(self, rgba, landmarks, constraints):
        if not constraints:
            raise GarmentInputError("No usable measurement constraints were found for the front garment view.")
        try:
            # Region labels partition one continuous panel domain. They are
            # passed into the solver as deformation weights, never as separate
            # meshes or independently scaled pieces.
            region_labels = None
            required_region_landmarks = {
                "armpit_l", "side_seam_l_mid", "hem_l_corner", "hem_center",
                "hem_r_corner", "side_seam_r_mid", "armpit_r",
                "shoulder_l", "sleeve_l_outer_edge_mid", "cuff_l",
                "cuff_l_inner", "sleeve_l_inner_edge", "shoulder_r",
                "sleeve_r_outer_edge_mid", "cuff_r", "cuff_r_inner",
                "sleeve_r_inner_edge", "collar_l", "collar_r",
            }
            if required_region_landmarks.issubset(landmarks):
                region_labels = build_garment_region_map(rgba, landmarks).labels
            return normalize_garment_mesh(
                rgba,
                landmarks=landmarks,
                constraints=constraints,
                target_pixels_per_mm=self.target_pixels_per_mm,
                region_labels=region_labels,
                # The full garment mesh has many coupled vertices; allow the
                # optimizer enough evaluations to converge all dimensions.
                max_nfev=360,
            )
        except MeshNormalizationError as exc:
            raise GarmentInputError(f"Mesh normalization failed: {exc}") from exc

    @staticmethod
    def _anchor_high_point_shoulder_center(landmarks, *, view):
        """Derive the body-length start from both outer neckline landmarks."""
        required = ("collar_l", "collar_r", "shoulder_l", "shoulder_r")
        missing = [name for name in required if name not in landmarks]
        if missing:
            if view == "back":
                return dict(landmarks)
            raise GarmentInputError(
                f"{view} body-length normalization requires neckline landmarks {missing}."
            )
        left = np.asarray(landmarks["collar_l"], dtype=np.float64)
        right = np.asarray(landmarks["collar_r"], dtype=np.float64)
        if left.shape != (2,) or right.shape != (2,) or not np.all(np.isfinite([left, right])):
            raise GarmentInputError(f"{view} neckline landmarks must be finite 2D points.")
        if right[0] <= left[0]:
            raise GarmentInputError(f"{view} neckline landmarks are not ordered left-to-right.")
        anchored = dict(landmarks)
        shoulder_left = np.asarray(landmarks["shoulder_l"], dtype=np.float64)
        shoulder_right = np.asarray(landmarks["shoulder_r"], dtype=np.float64)
        left_junction = (left + shoulder_left) / 2.0
        right_junction = (right + shoulder_right) / 2.0
        centre = (left_junction + right_junction) / 2.0
        anchored["high_point_shoulder_center"] = (float(centre[0]), float(centre[1]))
        return anchored

    @staticmethod
    def _anchor_cuff_inner_from_underarm(landmarks, *, view):
        """Derive short-sleeve inner cuff endpoints from refined underarms.

        On a continuous short-sleeve panel, the inner end of the cuff opening
        meets the sleeve/body underarm junction. GarmentIQ IDs 10 and 22 were
        observed well inside the torso rather than on this silhouette junction,
        so they are intentionally not used as cuff anchors.
        """
        required = ("armpit_l", "armpit_r")
        missing = [name for name in required if name not in landmarks]
        if missing:
            raise GarmentInputError(
                f"{view} short-sleeve cuff derivation requires refined underarm landmarks {missing}."
            )
        derived = dict(landmarks)
        for side in ("l", "r"):
            point = tuple(float(value) for value in landmarks[f"armpit_{side}"])
            derived[f"cuff_{side}_inner"] = point
        return derived


    @staticmethod
    def _anchor_sleeve_centres(landmarks, *, view):
        """Derive each cuff centre from its detected inner and outer corners."""
        required = ("cuff_l", "cuff_l_inner", "cuff_r", "cuff_r_inner")
        missing = [name for name in required if name not in landmarks]
        if missing:
            if view == "back":
                return dict(landmarks)
            raise GarmentInputError(
                f"{view} sleeve-length normalization requires cuff landmarks {missing}."
            )
        anchored = dict(landmarks)
        for side in ("l", "r"):
            outer = np.asarray(landmarks[f"cuff_{side}"], dtype=np.float64)
            inner = np.asarray(landmarks[f"cuff_{side}_inner"], dtype=np.float64)
            if outer.shape != (2,) or inner.shape != (2,) or not np.all(np.isfinite([outer, inner])):
                raise GarmentInputError(f"{view} {side} cuff landmarks must be finite 2D points.")
            centre = (outer + inner) / 2.0
            anchored[f"cuff_{side}_center"] = (float(centre[0]), float(centre[1]))
        return anchored

    @staticmethod
    def _anchor_underarm_junctions(rgba, landmarks, *, view):
        """Refine detector underarm points using concavities in the cloth mask.

        The detector coordinates are search hints, not accepted blindly as
        chest-width endpoints. Convexity defects identify inward silhouette
        corners; the nearest credible defect on each garment side is used.
        If the mask has no reliable pair (for example a test fixture or a
        genuinely convex/occluded silhouette), preserve the detector points
        rather than inventing an offset.
        """
        required = ("armpit_l", "armpit_r")
        if any(name not in landmarks for name in required):
            return dict(landmarks)

        image = np.asarray(rgba)
        if image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
            raise GarmentInputError(
                f"{view} underarm detection requires an RGBA uint8 segmentation."
            )
        mask = np.where(image[:, :, 3] > 0, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            return dict(landmarks)
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 8:
            return dict(landmarks)
        hull = cv2.convexHull(contour, returnPoints=False)
        if hull is None or len(hull) < 4:
            return dict(landmarks)
        defects = cv2.convexityDefects(contour, hull)
        if defects is None:
            return dict(landmarks)

        height, width = mask.shape
        centre_x = width / 2.0
        max_distance = max(12.0, min(height, width) * 0.22)
        min_depth = max(3.0, min(height, width) * 0.015)
        candidates = []
        for defect in np.asarray(defects).reshape(-1, 4):
            start_i, end_i, far_i, depth_fixed = (int(value) for value in defect)
            point = contour[far_i, 0].astype(np.float64)
            depth = float(depth_fixed) / 256.0
            if depth < min_depth:
                continue
            candidates.append((point, depth))

        refined = dict(landmarks)
        for side, is_left in (("l", True), ("r", False)):
            name = f"armpit_{side}"
            hint = np.asarray(landmarks[name], dtype=np.float64)
            side_candidates = [
                (point, depth)
                for point, depth in candidates
                if (point[0] < centre_x if is_left else point[0] > centre_x)
                and np.linalg.norm(point - hint) <= max_distance
            ]
            if not side_candidates:
                continue
            # Prefer a defect close to the detector's semantic prediction;
            # depth breaks ties in favour of a genuine inward junction.
            point, _ = min(
                side_candidates,
                key=lambda item: (
                    np.linalg.norm(item[0] - hint) / max_distance
                    - 0.15 * min(item[1] / max(min(height, width) * 0.08, 1.0), 1.0)
                ),
            )
            refined[name] = (float(point[0]), float(point[1]))
        return refined

    @staticmethod
    def _anchor_hem_corners(rgba, landmarks, *, view):
        """Derive missing hem-corner anchors from the lower silhouette contour.

        HRNet's hem-corner predictions are retained when available. If a
        detector/test fixture omits them, the lower contour supplies the two
        outer hem endpoints; no image pixels are moved to create these anchors.
        """
        if {"hem_l_corner", "hem_r_corner"} <= set(landmarks):
            return dict(landmarks)
        mask = np.where(np.asarray(rgba)[:, :, 3] > 0, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise GarmentInputError(f"{view} segmentation has no contour for hem-corner derivation.")
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        lower = contour[contour[:, 1] >= np.percentile(contour[:, 1], 78)]
        if len(lower) < 2:
            raise GarmentInputError(f"{view} segmentation has insufficient lower contour for hem-corner derivation.")
        left = lower[int(np.argmin(lower[:, 0]))]
        right = lower[int(np.argmax(lower[:, 0]))]
        if right[0] - left[0] < max(8.0, rgba.shape[1] * 0.15):
            raise GarmentInputError(f"{view} derived hem corners are too close to define the garment hem.")
        anchored = dict(landmarks)
        anchored.setdefault("hem_l_corner", (float(left[0]), float(left[1])))
        anchored.setdefault("hem_r_corner", (float(right[0]), float(right[1])))
        return anchored

    @staticmethod
    def _anchor_hem_center(rgba, landmarks, *, view):
        """Derive the centre hem anchor from the segmented garment contour.

        GarmentIQ does not provide a hem-centre landmark. The two hem-corner
        landmarks define its horizontal neighbourhood; the alpha silhouette
        supplies the actual contour point. This is a derived geometric anchor,
        not a fabricated detector output.
        """
        required = ("hem_l_corner", "hem_r_corner")
        missing = [name for name in required if name not in landmarks]
        if missing:
            raise GarmentInputError(
                f"{view} hem-centre derivation requires hem-corner landmarks {missing}."
            )

        left = np.asarray(landmarks["hem_l_corner"], dtype=np.float64)
        right = np.asarray(landmarks["hem_r_corner"], dtype=np.float64)
        if left.shape != (2,) or right.shape != (2,) or not np.all(np.isfinite([left, right])):
            raise GarmentInputError(f"{view} hem-corner landmarks must be finite 2D points.")
        if right[0] <= left[0]:
            raise GarmentInputError(f"{view} hem-corner landmarks are not ordered left-to-right.")

        mask = np.where(np.asarray(rgba)[:, :, 3] > 0, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise GarmentInputError(f"{view} segmentation has no contour for hem-centre derivation.")
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)

        centre_x = float((left[0] + right[0]) / 2.0)
        lower_band = contour[contour[:, 1] >= np.percentile(contour[:, 1], 70)]
        if not len(lower_band):
            raise GarmentInputError(f"{view} segmentation has no lower contour for hem-centre derivation.")
        candidate = lower_band[int(np.argmin(np.abs(lower_band[:, 0] - centre_x)))]
        if candidate[1] < max(left[1], right[1]) - max(4.0, rgba.shape[0] * 0.03):
            raise GarmentInputError(
                f"{view} derived hem centre is inconsistent with the detected hem corners."
            )

        anchored = dict(landmarks)
        anchored["hem_center"] = (float(candidate[0]), float(candidate[1]))
        return anchored

    @staticmethod
    def _crop_landmarks(landmarks, crop_box):
        x0, y0, width, height = crop_box
        local = {}
        for name, (x, y) in landmarks.items():
            if x0 <= x < x0 + width and y0 <= y < y0 + height:
                local[name] = (float(x - x0), float(y - y0))
        return local

    @staticmethod
    def _load_input(input_data, input_root):
        if isinstance(input_data, Mapping):
            return dict(input_data), Path(input_root or ".").resolve()
        path = Path(input_data).expanduser().resolve()
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise GarmentInputError(f"Cannot read garment input JSON: {exc}") from exc
        return data, Path(input_root).resolve() if input_root else path.parent

    @staticmethod
    def _validate_input(data):
        required = ("garment_id", "profile_name", "images", "measurements")
        missing = [key for key in required if key not in data]
        if missing:
            raise GarmentInputError(f"Missing required garment input fields: {missing}")
        if not isinstance(data["images"], Mapping) or "front" not in data["images"]:
            raise GarmentInputError("images.front is required.")
        if not isinstance(data["images"]["front"], Mapping) or not data["images"]["front"].get("path"):
            raise GarmentInputError("images.front.path is required.")

    @staticmethod
    def _read_measurements(measurement_data):
        if not isinstance(measurement_data, Mapping):
            raise GarmentInputError("measurements must be an object.")
        values, units = {}, set()
        for group in ("body", "finished_garment", "pattern", "back_view"):
            entries = measurement_data.get(group, [])
            if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
                raise GarmentInputError(f"measurements.{group} must be a list.")
            for item in entries:
                if not isinstance(item, Mapping):
                    raise GarmentInputError(f"Every measurements.{group} entry must be an object.")
                name, value = item.get("name"), item.get("value")
                if name and value is not None:
                    try:
                        number = float(value)
                    except (TypeError, ValueError) as exc:
                        raise GarmentInputError(f"Measurement {name!r} must be numeric.") from exc
                    if not np.isfinite(number) or number <= 0:
                        raise GarmentInputError(f"Measurement {name!r} must be positive and finite.")
                    values[str(name)] = number
                    if item.get("unit"):
                        units.add(str(item["unit"]).lower())
        if len(units) > 1:
            raise GarmentInputError("Convert measurements to one common unit before preprocessing.")
        unit = next(iter(units), "cm")
        if unit not in ("mm", "cm", "m", "in"):
            raise GarmentInputError(f"Unsupported measurement unit: {unit}")
        if not values:
            raise GarmentInputError("No usable measurements were supplied.")
        return values, unit

    def _load_image(self, image_path, root):
        path = Path(str(image_path)).expanduser()
        if not path.is_absolute():
            path = root / path
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise GarmentInputError(f"Cannot open garment image {path}: {exc}") from exc
        return self._validate_rgb(rgb)

    def _detect_original(self, rgb, view, profile_name):
        detected = self.landmark_detector(rgb.copy(), view=view, profile_name=profile_name)
        if not isinstance(detected, Mapping) or not detected:
            raise GarmentInputError(f"Landmark detection returned no landmarks for {view}.")
        result = {}
        for name, point in detected.items():
            if not isinstance(point, Sequence) or len(point) != 2:
                raise GarmentInputError(f"Invalid coordinate for landmark {name!r}.")
            x, y = float(point[0]), float(point[1])
            if not np.isfinite(x + y):
                raise GarmentInputError(f"Non-finite coordinate for landmark {name!r}.")
            if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
                raise GarmentInputError(f"Landmark {name!r} lies outside the original image.")
            result[str(name)] = (x, y)
        return result

    def _segment_and_crop(self, rgb):
        try:
            from rembg import new_session, remove
        except ImportError as exc:
            raise RuntimeError("Background removal requires the rembg[cpu] dependency.") from exc
        if self.segmentation_session is None:
            self.segmentation_session = new_session("u2net_cloth_seg")
        mask_result = remove(
            Image.fromarray(rgb).convert("RGB"),
            only_mask=True,
            post_process_mask=True,
            session=self.segmentation_session,
            cloth_category=self.cloth_category,
        )
        if isinstance(mask_result, Image.Image):
            mask = np.asarray(mask_result.convert("L"))
        else:
            mask = np.asarray(Image.open(BytesIO(mask_result)).convert("L"))
        if mask.shape != rgb.shape[:2]:
            raise GarmentInputError("Background-removal mask dimensions do not match the source image.")
        alpha = np.where(mask >= 128, 255, 0).astype(np.uint8)
        if cv2.countNonZero(alpha) == 0:
            raise GarmentInputError("Background removal produced an empty garment mask.")
        rgba = np.dstack((rgb, alpha))
        x, y, width, height = cv2.boundingRect(alpha)
        cropped = rgba[y:y + height, x:x + width].copy()
        if width < 16 or height < 16:
            raise GarmentInputError("Detected garment crop is too small to reconstruct.")
        return cropped, (x, y, width, height)

    def _validate_rgb(self, image):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise GarmentInputError("Garment image must decode to an 8-bit RGB image.")
        height, width = image.shape[:2]
        if min(height, width) < 32:
            raise GarmentInputError("Garment image is too small.")
        if max(height, width) > self.max_image_dimension:
            raise GarmentInputError(
                f"Image dimensions exceed the {self.max_image_dimension}px safety limit."
            )
        return image


def preprocess_garment_image(
    input_data: str | Path | Mapping,
    *,
    landmark_detector: LandmarkDetector,
    input_root: str | Path | None = None,
    target_pixels_per_mm: float = 1.0,
    cloth_category: str = "upper",
    segmentation_session=None,
) -> PreprocessedGarment:
    """Run the full measurement-driven image preparation stage.

    A detector is injected so model loading and image inference remain explicit.
    """
    processor = PreprocessGarmentImage(
        landmark_detector,
        target_pixels_per_mm=target_pixels_per_mm,
        cloth_category=cloth_category,
        segmentation_session=segmentation_session,
    )
    return processor.process(input_data, input_root=input_root)