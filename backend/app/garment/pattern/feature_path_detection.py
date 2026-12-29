"""Trace visible internal garment seams from image evidence.

The returned confidence is a heuristic quality score, not a calibrated probability.
Candidates must remain reviewable and must never be silently promoted to production
pattern geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

Point2D = tuple[float, float]


@dataclass(frozen=True)
class FeaturePathCandidate:
    name: str
    points: tuple[Point2D, ...]
    confidence: float
    mean_ridge_contrast: float
    ridge_continuity: float
    offset_std_px: float
    mask_coverage: float
    accepted: bool
    method: str = "opencv_multiscale_ridge_dp_bezier_v2"
    curve_type: str = "sampled_polyline"
    control_points: tuple[Point2D, ...] = ()
    curve_fit_max_deviation_px: float = 0.0


def _fit_cubic_bezier(
    points: np.ndarray,
) -> tuple[tuple[Point2D, Point2D], np.ndarray, float]:
    """Fit a cubic Bézier to an observed path while preserving its endpoints."""
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        raise ValueError("A cubic Bézier fit requires at least four 2D points.")

    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    if cumulative[-1] <= 1e-8:
        raise ValueError("Cannot fit a curve to a zero-length path.")
    parameters = cumulative / cumulative[-1]
    t = parameters
    u = 1.0 - t
    p0, p3 = points[0], points[-1]
    basis_1 = 3.0 * u * u * t
    basis_2 = 3.0 * u * t * t
    residual = (
        points
        - (u ** 3)[:, None] * p0
        - (t ** 3)[:, None] * p3
    )
    design = np.column_stack((basis_1, basis_2))
    controls, *_ = np.linalg.lstsq(design, residual, rcond=None)
    p1, p2 = controls[0], controls[1]

    sample_t = np.linspace(0.0, 1.0, len(points))
    sample_u = 1.0 - sample_t
    fitted = (
        (sample_u ** 3)[:, None] * p0
        + (3.0 * sample_u ** 2 * sample_t)[:, None] * p1
        + (3.0 * sample_u * sample_t ** 2)[:, None] * p2
        + (sample_t ** 3)[:, None] * p3
    )
    # Compare at the original arc-length parameters, not merely at the
    # equally spaced output samples.
    fitted_at_observations = (
        (u ** 3)[:, None] * p0
        + (3.0 * u ** 2 * t)[:, None] * p1
        + (3.0 * u * t ** 2)[:, None] * p2
        + (t ** 3)[:, None] * p3
    )
    max_deviation = float(
        np.max(np.linalg.norm(fitted_at_observations - points, axis=1))
    )
    control_points = (
        (float(p1[0]), float(p1[1])),
        (float(p2[0]), float(p2[1])),
    )
    return control_points, fitted, max_deviation


def _sample(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    map_x = points[:, 0].astype(np.float32).reshape(1, -1)
    map_y = points[:, 1].astype(np.float32).reshape(1, -1)
    return cv2.remap(
        image.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).ravel()


def trace_dark_ridge_path(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    name: str,
    start: Point2D,
    end: Point2D,
    band_px: int = 48,
    sample_count: int = 160,
    ridge_offset_px: float = 3.0,
    smoothness_penalty: float = 0.12,
) -> FeaturePathCandidate:
    """Find a smooth dark seam ridge between two semantic garment landmarks.

    image_rgb and mask must use the same processed-image coordinate space.
    The path is constrained to the garment mask and anchored exactly at both
    landmarks. A low-confidence candidate is returned as rejected rather than
    fabricating a curve.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        raise ValueError("image_rgb must be an RGB image with at least three channels.")
    if mask.ndim != 2 or mask.shape != image_rgb.shape[:2]:
        raise ValueError("mask must be a 2D image matching image_rgb dimensions.")
    if band_px < 1 or sample_count < 8 or ridge_offset_px <= 0:
        raise ValueError("Path tracing resolution and band parameters must be positive.")
    if smoothness_penalty < 0 or not isfinite(smoothness_penalty):
        raise ValueError("smoothness_penalty must be finite and non-negative.")

    start_point = np.asarray(start, dtype=np.float64)
    end_point = np.asarray(end, dtype=np.float64)
    if start_point.shape != (2,) or end_point.shape != (2,):
        raise ValueError("start and end must be two-dimensional points.")
    if not np.isfinite(start_point).all() or not np.isfinite(end_point).all():
        raise ValueError("start and end coordinates must be finite.")

    direction = end_point - start_point
    length = float(np.linalg.norm(direction))
    if length < 8:
        raise ValueError("Seam anchors are too close to trace a stable path.")
    tangent = direction / length
    normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)

    gray = cv2.cvtColor(image_rgb[:, :, :3], cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0.8)
    gradient_x = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    gradient_scale = max(float(np.percentile(gradient, 99)), 1.0)
    gradient_normalized = np.clip(gradient / gradient_scale, 0.0, 1.0)

    binary_mask = (mask > 127).astype(np.uint8)
    scoring_mask = cv2.erode(
        binary_mask, np.ones((3, 3), dtype=np.uint8), iterations=1
    )

    offsets = np.arange(-band_px, band_px + 1, dtype=np.float64)
    center_index = int(np.argmin(np.abs(offsets)))
    scores = np.zeros((sample_count, len(offsets)), dtype=np.float64)
    ridge_grid = np.zeros_like(scores)
    positions: list[np.ndarray] = []

    for sample_index, fraction in enumerate(np.linspace(0.0, 1.0, sample_count)):
        base = start_point + fraction * direction
        candidates = base[None, :] + offsets[:, None] * normal[None, :]
        center_intensity = _sample(enhanced, candidates)
        # Armhole stitching varies in width and contrast. Evaluate several
        # ridge scales and retain the strongest dark-line response instead of
        # assuming one fixed seam width for every photograph.
        ridge_responses = []
        for ridge_distance in (
            ridge_offset_px * 0.67,
            ridge_offset_px,
            ridge_offset_px * 1.5,
        ):
            minus_intensity = _sample(
                enhanced, candidates - ridge_distance * normal[None, :]
            )
            plus_intensity = _sample(
                enhanced, candidates + ridge_distance * normal[None, :]
            )
            ridge_responses.append(
                (0.5 * (minus_intensity + plus_intensity) - center_intensity) / 255.0
            )
        ridge = np.max(np.stack(ridge_responses, axis=0), axis=0)
        ridge_grid[sample_index] = ridge

        x_indices = np.clip(
            np.rint(candidates[:, 0]).astype(int), 0, mask.shape[1] - 1
        )
        y_indices = np.clip(
            np.rint(candidates[:, 1]).astype(int), 0, mask.shape[0] - 1
        )
        valid = scoring_mask[y_indices, x_indices].astype(np.float64)
        scores[sample_index] = (
            np.maximum(ridge, 0.0) * 2.5
            + 0.12 * gradient_normalized[y_indices, x_indices]
        ) * valid
        positions.append(candidates)

    # Dynamic programming with fixed start/end anchors and smooth offset changes.
    accumulated = np.full_like(scores, -1e12)
    backpointers = np.zeros_like(scores, dtype=np.int32)
    accumulated[0, center_index] = scores[0, center_index]
    for sample_index in range(1, sample_count):
        for offset_index in range(len(offsets)):
            transition_scores = (
                accumulated[sample_index - 1]
                - smoothness_penalty * np.abs(offsets[offset_index] - offsets)
            )
            previous_index = int(np.argmax(transition_scores))
            accumulated[sample_index, offset_index] = (
                transition_scores[previous_index] + scores[sample_index, offset_index]
            )
            backpointers[sample_index, offset_index] = previous_index

    # The path must terminate at the supplied armpit/shoulder anchor, not drift.
    offset_index = center_index
    selected_indices = [offset_index]
    for sample_index in range(sample_count - 1, 0, -1):
        offset_index = int(backpointers[sample_index, offset_index])
        selected_indices.append(offset_index)
    selected_indices.reverse()

    observed_path = np.asarray(
        [positions[index][offset_index] for index, offset_index in enumerate(selected_indices)],
        dtype=np.float64,
    )
    control_points, bezier_path, fit_deviation = _fit_cubic_bezier(observed_path)
    # Keep the exact image-traced polyline when a single cubic cannot represent
    # the observed shape within 3 px. Otherwise store a smooth Bézier sample
    # sequence plus its two explicit control landmarks.
    use_bezier = fit_deviation <= 3.0
    path = bezier_path if use_bezier else observed_path
    ridge_values = np.asarray(
        [ridge_grid[index, offset_index] for index, offset_index in enumerate(selected_indices)],
        dtype=np.float64,
    )
    selected_offsets = offsets[np.asarray(selected_indices, dtype=np.int32)]

    x_indices = np.clip(np.rint(path[:, 0]).astype(int), 0, mask.shape[1] - 1)
    y_indices = np.clip(np.rint(path[:, 1]).astype(int), 0, mask.shape[0] - 1)
    mask_values = binary_mask[y_indices, x_indices].astype(bool)
    # Allow the two detector anchors to sit just outside a segmented silhouette.
    mask_coverage = float(np.mean(mask_values[2:-2])) if len(mask_values) > 4 else float(np.mean(mask_values))

    mean_ridge = float(np.mean(np.maximum(ridge_values, 0.0)))
    continuity = float(np.mean(ridge_values >= 0.02))
    offset_std = float(np.std(selected_offsets))
    ridge_score = min(1.0, mean_ridge / 0.12)
    smoothness_score = max(0.0, 1.0 - min(1.0, offset_std / 20.0))
    confidence = float(np.clip(
        0.50 * ridge_score
        + 0.25 * continuity
        + 0.15 * smoothness_score
        + 0.10 * mask_coverage,
        0.0,
        1.0,
    ))
    accepted = bool(
        confidence >= 0.72
        and mean_ridge >= 0.04
        and continuity >= 0.70
        and offset_std <= 18.0
        and mask_coverage >= 0.95
    )

    return FeaturePathCandidate(
        name=name,
        points=tuple((float(point[0]), float(point[1])) for point in path),
        confidence=confidence,
        mean_ridge_contrast=mean_ridge,
        ridge_continuity=continuity,
        offset_std_px=offset_std,
        mask_coverage=mask_coverage,
        accepted=accepted,
        curve_type="cubic_bezier" if use_bezier else "sampled_polyline",
        control_points=control_points if use_bezier else (),
        curve_fit_max_deviation_px=fit_deviation,
    )


__all__ = ["FeaturePathCandidate", "trace_dark_ridge_path"]
