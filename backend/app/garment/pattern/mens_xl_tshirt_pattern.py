"""Build the men's XL regular-fit T-shirt bodice from its measurement profile.

Coordinates are centimetres, with the centre line at x=0 and y increasing
from the shoulder/neck reference toward the hem. The generated front and back
are full-width, symmetric panels. Their centre lines are intended as fold
references when laying out the fabric.

This first construction stage produces stitch-line geometry only. Seam
allowances remain in the source measurement profile and are not added here.
The armhole curves are provisional cubic approximations because the profile
does not contain measured armhole contours or sleeve-cap lengths. They must be
checked against the generated sleeve before the pattern is treated as final.
The approximate neckline circumference in the profile is retained as source
data but is not forced onto curves defined by the supplied neckline width and
front/back depths.

Sleeve pieces are deliberately outside this builder.
"""

from __future__ import annotations

import json
from math import hypot, isclose, isfinite
from pathlib import Path
from typing import Any, Mapping

from .pattern_types import (
    GarmentPattern,
    PatternEdge,
    PatternEdgeRef,
    PatternOpening,
    PatternPiece,
    PatternSeam,
)

DEFAULT_MEASUREMENT_PROFILE = (
    Path(__file__).resolve().parents[1]
    / "garment_config"
    / "measurement_profiles"
    / "mens_xl_regular_fit_tshirt.json"
)


def load_mens_xl_measurement_profile(
    path: str | Path = DEFAULT_MEASUREMENT_PROFILE,
) -> dict[str, Any]:
    """Load the XL T-shirt measurement profile from JSON."""
    profile_path = Path(path)
    with profile_path.open("r", encoding="utf-8") as profile_file:
        profile = json.load(profile_file)

    if not isinstance(profile, dict):
        raise ValueError("The measurement profile must contain a JSON object.")
    return profile


def _measurement(
    measurements: Mapping[str, Any],
    name: str,
    section_name: str,
) -> float:
    try:
        value = float(measurements[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Missing or invalid '{name}' in {section_name}."
        ) from exc

    if not isfinite(value) or value <= 0:
        raise ValueError(
            f"'{name}' in {section_name} must be a positive finite number."
        )
    return value


def _side_seam_vertical_span(
    side_seam_length: float,
    upper_width_change: float,
    lower_width_change: float,
) -> float:
    """Find the vertical span for two straight side-seam segments.

    The waist landmark is halfway down the side seam vertically. The returned
    span makes the sum of the two segment lengths equal the supplied side-seam
    measurement, accounting for the horizontal changes in width.
    """
    minimum_length = abs(upper_width_change) + abs(lower_width_change)
    if side_seam_length <= minimum_length:
        raise ValueError(
            "Side-seam length is too short for the supplied chest, waist, "
            "and hem widths."
        )

    low = 0.0
    high = side_seam_length
    for _ in range(64):
        vertical_half = (low + high) / 2
        calculated_length = (
            hypot(vertical_half, upper_width_change)
            + hypot(vertical_half, lower_width_change)
        )
        if calculated_length < side_seam_length:
            low = vertical_half
        else:
            high = vertical_half

    return low + high


def _build_bodice_piece(
    *,
    name: str,
    body_length: float,
    underarm_y: float,
    waist_y: float,
    chest_half_width: float,
    waist_half_width: float,
    hem_half_width: float,
    shoulder_half_width: float,
    neck_half_width: float,
    shoulder_slope: float,
    neck_depth: float,
) -> PatternPiece:
    """Construct one closed, symmetric bodice perimeter."""
    left_hem = (-hem_half_width, body_length)
    right_hem = (hem_half_width, body_length)
    left_waist = (-waist_half_width, waist_y)
    right_waist = (waist_half_width, waist_y)
    left_underarm = (-chest_half_width, underarm_y)
    right_underarm = (chest_half_width, underarm_y)
    left_shoulder = (-shoulder_half_width, shoulder_slope)
    right_shoulder = (shoulder_half_width, shoulder_slope)
    left_neck = (-neck_half_width, 0.0)
    right_neck = (neck_half_width, 0.0)

    armhole_vertical = underarm_y - shoulder_slope
    right_armhole_control_1 = (
        shoulder_half_width
        + (chest_half_width - shoulder_half_width) * 0.55,
        shoulder_slope + armhole_vertical * 0.05,
    )
    right_armhole_control_2 = (
        chest_half_width,
        underarm_y - armhole_vertical * 0.35,
    )
    left_armhole_control_1 = (
        -right_armhole_control_2[0],
        right_armhole_control_2[1],
    )
    left_armhole_control_2 = (
        -right_armhole_control_1[0],
        right_armhole_control_1[1],
    )

    def midpoint(
        point_a: tuple[float, float],
        point_b: tuple[float, float],
    ) -> tuple[float, float]:
        return (
            (point_a[0] + point_b[0]) / 2,
            (point_a[1] + point_b[1]) / 2,
        )

    # The perimeter is ordered continuously from the right hem corner.
    # Each side seam remains one polyline edge, with the waist as a vertex.
    boundary = (
        PatternEdge(
            name="hem",
            start=right_hem,
            end=left_hem,
        ),
        PatternEdge(
            name="left_side_seam",
            start=left_hem,
            end=left_underarm,
            curve_type="polyline",
            control_points=(
                midpoint(left_hem, left_waist),
                left_waist,
                midpoint(left_waist, left_underarm),
            ),
        ),
        PatternEdge(
            name="left_armhole",
            start=left_underarm,
            end=left_shoulder,
            curve_type="cubic_bezier",
            control_points=(
                left_armhole_control_1,
                left_armhole_control_2,
            ),
        ),
        PatternEdge(
            name="left_shoulder",
            start=left_shoulder,
            end=left_neck,
        ),
        PatternEdge(
            name="neckline",
            start=left_neck,
            end=right_neck,
            curve_type="quadratic_bezier",
            control_points=((0.0, neck_depth * 2),),
        ),
        PatternEdge(
            name="right_shoulder",
            start=right_neck,
            end=right_shoulder,
        ),
        PatternEdge(
            name="right_armhole",
            start=right_shoulder,
            end=right_underarm,
            curve_type="cubic_bezier",
            control_points=(
                right_armhole_control_1,
                right_armhole_control_2,
            ),
        ),
        PatternEdge(
            name="right_side_seam",
            start=right_underarm,
            end=right_hem,
            curve_type="polyline",
            control_points=(
                midpoint(right_underarm, right_waist),
                right_waist,
                midpoint(right_waist, right_hem),
            ),
        ),
    )

    landmarks = {
        "center_neckline": (0.0, neck_depth),
        "center_hem": (0.0, body_length),
        "left_neck": left_neck,
        "right_neck": right_neck,
        "left_shoulder": left_shoulder,
        "right_shoulder": right_shoulder,
        "left_underarm": left_underarm,
        "right_underarm": right_underarm,
        "left_waist": left_waist,
        "right_waist": right_waist,
        "left_hem": left_hem,
        "right_hem": right_hem,
        "left_armhole_control_1": left_armhole_control_1,
        "left_armhole_control_2": left_armhole_control_2,
        "right_armhole_control_1": right_armhole_control_1,
        "right_armhole_control_2": right_armhole_control_2,
        "neckline_control": (0.0, neck_depth * 2),
    }

    return PatternPiece(
        name=name,
        boundary=boundary,
        landmarks=landmarks,
        cut_quantity=1,
    )


def build_mens_xl_regular_fit_tshirt_pattern(
    profile: Mapping[str, Any],
) -> GarmentPattern:
    """Build front and back bodice pieces from an XL T-shirt profile.

    The supplied armhole depth is treated as the nominal average of the front
    and back underarm depths. Body lengths and the independently supplied side
    seam length determine each panel's underarm position.
    """
    profile_metadata = profile.get("profile")
    if not isinstance(profile_metadata, Mapping):
        raise ValueError("The measurement profile is missing its 'profile' object.")
    if profile_metadata.get("id") != "mens_xl_regular_fit_tshirt":
        raise ValueError("Unsupported measurement profile for this builder.")
    if profile_metadata.get("unit") != "cm":
        raise ValueError("The XL T-shirt pattern builder requires centimetres.")

    finished = profile.get("finished_garment_measurements")
    pattern_measurements = profile.get("pattern_measurements")
    if not isinstance(finished, Mapping) or not isinstance(pattern_measurements, Mapping):
        raise ValueError("The profile is missing finished or pattern measurements.")

    chest_width = _measurement(finished, "chest_flat_width", "finished_garment_measurements")
    waist_width = _measurement(finished, "waist_flat_width", "finished_garment_measurements")
    hem_width = _measurement(finished, "hem_flat_width", "finished_garment_measurements")
    chest_circumference = _measurement(
        finished, "chest_circumference", "finished_garment_measurements"
    )
    waist_circumference = _measurement(
        finished, "waist_circumference", "finished_garment_measurements"
    )
    hem_circumference = _measurement(
        finished, "hem_circumference", "finished_garment_measurements"
    )

    for label, flat_width, circumference in (
        ("chest", chest_width, chest_circumference),
        ("waist", waist_width, waist_circumference),
        ("hem", hem_width, hem_circumference),
    ):
        if not isclose(flat_width * 2, circumference, abs_tol=0.05):
            raise ValueError(
                f"The {label} flat width and circumference measurements disagree."
            )

    front_length = _measurement(
        finished, "front_body_length", "finished_garment_measurements"
    )
    back_length = _measurement(
        finished, "back_body_length", "finished_garment_measurements"
    )
    side_seam_length = _measurement(
        finished, "side_seam_length", "finished_garment_measurements"
    )
    shoulder_width = _measurement(
        finished, "shoulder_width", "finished_garment_measurements"
    )
    shoulder_slope = _measurement(
        finished, "shoulder_slope", "finished_garment_measurements"
    )
    neck_width = _measurement(
        finished, "neck_opening_width", "finished_garment_measurements"
    )
    front_neck_depth = _measurement(
        finished, "front_neck_depth", "finished_garment_measurements"
    )
    back_neck_depth = _measurement(
        finished, "back_neck_depth", "finished_garment_measurements"
    )
    nominal_armhole_depth = _measurement(
        finished, "armhole_depth", "finished_garment_measurements"
    )

    if neck_width >= shoulder_width:
        raise ValueError("Neck opening width must be less than shoulder width.")

    upper_width_change = chest_width / 2 - waist_width / 2
    lower_width_change = hem_width / 2 - waist_width / 2
    side_seam_vertical_span = _side_seam_vertical_span(
        side_seam_length,
        upper_width_change,
        lower_width_change,
    )

    front_underarm_y = front_length - side_seam_vertical_span
    back_underarm_y = back_length - side_seam_vertical_span
    if min(front_underarm_y, back_underarm_y) <= shoulder_slope:
        raise ValueError("The supplied body and side-seam lengths produce invalid armholes.")

    average_armhole_depth = (front_underarm_y + back_underarm_y) / 2
    if not isclose(average_armhole_depth, nominal_armhole_depth, abs_tol=0.1):
        raise ValueError(
            "The body lengths and side-seam length imply an average armhole depth "
            f"of {average_armhole_depth:.2f} cm, not the supplied "
            f"{nominal_armhole_depth:.2f} cm."
        )

    waist_half_width = waist_width / 2
    waist_y_front = front_underarm_y + side_seam_vertical_span / 2
    waist_y_back = back_underarm_y + side_seam_vertical_span / 2

    front_bodice = _build_bodice_piece(
        name="front_bodice",
        body_length=front_length,
        underarm_y=front_underarm_y,
        waist_y=waist_y_front,
        chest_half_width=chest_width / 2,
        waist_half_width=waist_half_width,
        hem_half_width=hem_width / 2,
        shoulder_half_width=shoulder_width / 2,
        neck_half_width=neck_width / 2,
        shoulder_slope=shoulder_slope,
        neck_depth=front_neck_depth,
    )
    back_bodice = _build_bodice_piece(
        name="back_bodice",
        body_length=back_length,
        underarm_y=back_underarm_y,
        waist_y=waist_y_back,
        chest_half_width=chest_width / 2,
        waist_half_width=waist_half_width,
        hem_half_width=hem_width / 2,
        shoulder_half_width=shoulder_width / 2,
        neck_half_width=neck_width / 2,
        shoulder_slope=shoulder_slope,
        neck_depth=back_neck_depth,
    )

    def ref(piece_name: str, edge_name: str) -> PatternEdgeRef:
        return PatternEdgeRef(piece_name=piece_name, edge_name=edge_name)

    seams = (
        PatternSeam(
            "left_shoulder",
            ref("front_bodice", "left_shoulder"),
            ref("back_bodice", "left_shoulder"),
            reverse_b=True,
        ),
        PatternSeam(
            "right_shoulder",
            ref("front_bodice", "right_shoulder"),
            ref("back_bodice", "right_shoulder"),
            reverse_b=True,
        ),
        PatternSeam(
            "left_side_seam",
            ref("front_bodice", "left_side_seam"),
            ref("back_bodice", "left_side_seam"),
            reverse_b=True,
        ),
        PatternSeam(
            "right_side_seam",
            ref("front_bodice", "right_side_seam"),
            ref("back_bodice", "right_side_seam"),
            reverse_b=True,
        ),
    )

    openings = (
        PatternOpening(
            "front_neckline",
            ref("front_bodice", "neckline"),
        ),
        PatternOpening(
            "front_bottom_hem",
            ref("front_bodice", "hem"),
        ),
        PatternOpening(
            "back_neckline",
            ref("back_bodice", "neckline"),
        ),
        PatternOpening(
            "back_bottom_hem",
            ref("back_bodice", "hem"),
        ),
    )

    return GarmentPattern(
        profile_name="mens_xl_regular_fit_tshirt",
        pieces=(front_bodice, back_bodice),
        seams=seams,
        openings=openings,
        unit="cm",
    )


def load_mens_xl_regular_fit_tshirt_pattern(
    profile_path: str | Path = DEFAULT_MEASUREMENT_PROFILE,
) -> GarmentPattern:
    """Load the committed measurement profile and generate its bodice pattern."""
    return build_mens_xl_regular_fit_tshirt_pattern(
        load_mens_xl_measurement_profile(profile_path)
    )


__all__ = [
    "DEFAULT_MEASUREMENT_PROFILE",
    "load_mens_xl_measurement_profile",
    "build_mens_xl_regular_fit_tshirt_pattern",
    "load_mens_xl_regular_fit_tshirt_pattern",
]
