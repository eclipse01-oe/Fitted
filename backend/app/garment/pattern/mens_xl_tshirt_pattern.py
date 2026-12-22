"""Build the men's XL regular-fit T-shirt pattern from its measurement profile.

Coordinates are centimetres, with y increasing from the shoulder/neck
reference toward the hems. The front and back bodices are full-width symmetric
panels; one sleeve piece is generated and marked to be cut twice.

The original piece boundaries remain the stitch lines. Separate cutting
outlines are generated using the profile's per-edge seam and hem allowances.
The bodice armholes are provisional cubic approximations. The sleeve cap is
fitted to their calculated lengths using a circular-arc approximation, so its
geometry must still be visually and physically validated before the pattern is
treated as final.

The approximate neckline circumference in the profile is retained as source
data but is not forced onto curves defined by the supplied neckline width and
front/back depths.
"""

from __future__ import annotations

import json
from math import cos, hypot, isclose, isfinite, pi, sin, tan
from pathlib import Path
from typing import Any, Mapping

from .pattern_cutting import apply_seam_allowances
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


def _cubic_bezier_length(edge: PatternEdge, samples: int = 2048) -> float:
    """Approximate a cubic Bézier edge length using uniform parameter samples."""
    if edge.curve_type != "cubic_bezier":
        raise ValueError(
            f"Expected a cubic Bézier armhole edge, received '{edge.curve_type}'."
        )

    p0 = edge.start
    p1, p2 = edge.control_points
    p3 = edge.end
    previous = p0
    length = 0.0

    for index in range(1, samples + 1):
        t = index / samples
        one_minus_t = 1.0 - t
        point = (
            one_minus_t**3 * p0[0]
            + 3 * one_minus_t**2 * t * p1[0]
            + 3 * one_minus_t * t**2 * p2[0]
            + t**3 * p3[0],
            one_minus_t**3 * p0[1]
            + 3 * one_minus_t**2 * t * p1[1]
            + 3 * one_minus_t * t**2 * p2[1]
            + t**3 * p3[1],
        )
        length += hypot(point[0] - previous[0], point[1] - previous[1])
        previous = point

    return length


def _circular_arc_angle(arc_length: float, chord_length: float) -> float:
    """Solve the minor circular-arc angle from its length and chord."""
    ratio = arc_length / chord_length
    if ratio <= 1.0:
        raise ValueError(
            "Combined bodice armhole length must exceed the upper-sleeve width."
        )
    if ratio >= pi / 2:
        raise ValueError(
            "The armhole-to-sleeve measurements require an impractically deep "
            "cap for a minor circular arc. Review the sleeve width or bodice "
            "armhole geometry."
        )

    low = 0.0
    high = pi
    for _ in range(80):
        angle = (low + high) / 2
        calculated_ratio = angle / (2 * sin(angle / 2))
        if calculated_ratio < ratio:
            low = angle
        else:
            high = angle

    return (low + high) / 2


def _build_sleeve_piece(
    *,
    finished: Mapping[str, Any],
    body: Mapping[str, Any],
    pattern_measurements: Mapping[str, Any],
    front_armhole: PatternEdge,
    back_armhole: PatternEdge,
) -> PatternPiece:
    """Build one symmetric-cut sleeve with front/back cap lengths matched.

    The cap is a circular-arc approximation. Its total arc length is the sum
    of the measured front and back bodice armhole curves, while its chord is
    the finished upper-sleeve circumference. The front/back notch is placed
    along that arc at the exact front armhole length, so the two cap sections
    correspond to their respective bodice armholes.

    Sleeve length is measured from the cap's highest point to the centre of
    the finished sleeve hem. Seam allowances are not added at this stage.
    """
    upper_flat_width = _measurement(
        finished, "upper_sleeve_flat_width", "finished_garment_measurements"
    )
    upper_circumference = _measurement(
        finished, "upper_sleeve_circumference", "finished_garment_measurements"
    )
    opening_flat_width = _measurement(
        finished, "sleeve_opening_flat_width", "finished_garment_measurements"
    )
    opening_circumference = _measurement(
        finished, "sleeve_opening_circumference", "finished_garment_measurements"
    )
    sleeve_length = _measurement(
        finished, "sleeve_length", "finished_garment_measurements"
    )
    upper_arm_circumference = _measurement(
        body, "upper_arm_circumference", "body_measurements"
    )

    if not isclose(upper_flat_width * 2, upper_circumference, abs_tol=0.05):
        raise ValueError(
            "Upper-sleeve flat width and circumference measurements disagree."
        )
    if not isclose(opening_flat_width * 2, opening_circumference, abs_tol=0.05):
        raise ValueError(
            "Sleeve-opening flat width and circumference measurements disagree."
        )

    ease = pattern_measurements.get("ease")
    if not isinstance(ease, Mapping):
        raise ValueError("The pattern measurements are missing their 'ease' object.")
    upper_arm_ease = _measurement(ease, "upper_arm", "pattern_measurements.ease")
    if not isclose(
        upper_arm_circumference + upper_arm_ease,
        upper_circumference,
        abs_tol=0.05,
    ):
        raise ValueError(
            "Upper-arm body circumference plus upper-arm ease must equal the "
            "finished upper-sleeve circumference."
        )

    front_length = _cubic_bezier_length(front_armhole)
    back_length = _cubic_bezier_length(back_armhole)
    total_cap_length = front_length + back_length
    total_cap_angle = _circular_arc_angle(total_cap_length, upper_circumference)
    radius = total_cap_length / total_cap_angle
    half_angle = total_cap_angle / 2

    def point_at(angle: float) -> tuple[float, float]:
        return (
            radius * sin(angle),
            radius * (cos(half_angle) - cos(angle)),
        )

    def circular_edge(
        name: str,
        start_angle: float,
        end_angle: float,
    ) -> PatternEdge:
        start = point_at(start_angle)
        end = point_at(end_angle)
        handle_length = (4.0 / 3.0) * radius * tan(
            (end_angle - start_angle) / 4.0
        )
        start_tangent = (cos(start_angle), sin(start_angle))
        end_tangent = (cos(end_angle), sin(end_angle))
        control_1 = (
            start[0] + handle_length * start_tangent[0],
            start[1] + handle_length * start_tangent[1],
        )
        control_2 = (
            end[0] - handle_length * end_tangent[0],
            end[1] - handle_length * end_tangent[1],
        )
        return PatternEdge(
            name=name,
            start=start,
            end=end,
            curve_type="cubic_bezier",
            control_points=(control_1, control_2),
        )

    start_angle = -half_angle
    notch_angle = start_angle + front_length / radius
    end_angle = half_angle

    front_cap = circular_edge(
        "front_sleeve_cap",
        start_angle,
        notch_angle,
    )
    back_cap = circular_edge(
        "back_sleeve_cap",
        notch_angle,
        end_angle,
    )

    cap_top = point_at(0.0)
    hem_y = cap_top[1] + sleeve_length
    left_underarm = (-upper_circumference / 2, 0.0)
    right_underarm = (upper_circumference / 2, 0.0)
    left_hem = (-opening_circumference / 2, hem_y)
    right_hem = (opening_circumference / 2, hem_y)
    center_hem = (0.0, hem_y)

    boundary = (
        front_cap,
        back_cap,
        PatternEdge(
            name="right_underarm_seam",
            start=right_underarm,
            end=right_hem,
        ),
        PatternEdge(
            name="sleeve_hem",
            start=right_hem,
            end=left_hem,
        ),
        PatternEdge(
            name="left_underarm_seam",
            start=left_hem,
            end=left_underarm,
        ),
    )

    return PatternPiece(
        name="sleeve",
        boundary=boundary,
        landmarks={
            "left_underarm": left_underarm,
            "right_underarm": right_underarm,
            "sleeve_cap_top": cap_top,
            "front_back_cap_notch": front_cap.end,
            "left_hem": left_hem,
            "right_hem": right_hem,
            "center_hem": center_hem,
        },
        cut_quantity=2,
    )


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


def build_measurement_driven_short_sleeve_tshirt_pattern(
    profile: Mapping[str, Any],
) -> GarmentPattern:
    """Build front/back bodices and a sleeve from a T-shirt measurement profile.

    The supplied armhole depth is treated as the nominal average of the front
    and back underarm depths. Body lengths and the independently supplied side
    seam length determine each panel's underarm position. The sleeve cap is
    then fitted to the resulting front and back armhole curve lengths.
    """
    profile_metadata = profile.get("profile")
    if not isinstance(profile_metadata, Mapping):
        raise ValueError("The measurement profile is missing its 'profile' object.")
    if profile_metadata.get("garment_type") != "short_sleeve_tshirt":
        raise ValueError(
            "This builder supports measurement profiles with "
            "garment_type='short_sleeve_tshirt'."
        )
    profile_id = profile_metadata.get("id")
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError("The measurement profile requires a non-empty id.")
    if profile_metadata.get("unit") != "cm":
        raise ValueError("The short-sleeve T-shirt pattern builder requires centimetres.")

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

    allowance_profile = pattern_measurements.get("seam_allowances")
    if not isinstance(allowance_profile, Mapping):
        raise ValueError("The pattern measurements are missing their 'seam_allowances' object.")

    allowance_values = {
        name: _measurement(
            allowance_profile,
            name,
            "pattern_measurements.seam_allowances",
        )
        for name in (
            "shoulder",
            "side_seam",
            "armhole",
            "neckline",
            "sleeve_underarm",
            "sleeve_hem",
            "bottom_hem",
        )
    }

    front_bodice = apply_seam_allowances(
        front_bodice,
        {
            edge.name: {
                "hem": allowance_values["bottom_hem"],
                "left_side_seam": allowance_values["side_seam"],
                "left_armhole": allowance_values["armhole"],
                "left_shoulder": allowance_values["shoulder"],
                "neckline": allowance_values["neckline"],
                "right_shoulder": allowance_values["shoulder"],
                "right_armhole": allowance_values["armhole"],
                "right_side_seam": allowance_values["side_seam"],
            }[edge.name]
            for edge in front_bodice.boundary
        },
    )
    back_bodice = apply_seam_allowances(
        back_bodice,
        {
            edge.name: {
                "hem": allowance_values["bottom_hem"],
                "left_side_seam": allowance_values["side_seam"],
                "left_armhole": allowance_values["armhole"],
                "left_shoulder": allowance_values["shoulder"],
                "neckline": allowance_values["neckline"],
                "right_shoulder": allowance_values["shoulder"],
                "right_armhole": allowance_values["armhole"],
                "right_side_seam": allowance_values["side_seam"],
            }[edge.name]
            for edge in back_bodice.boundary
        },
    )

    body_measurements = profile.get("body_measurements")
    if not isinstance(body_measurements, Mapping):
        raise ValueError("The measurement profile is missing its 'body_measurements' object.")

    front_armhole = next(
        edge for edge in front_bodice.boundary if edge.name == "left_armhole"
    )
    back_armhole = next(
        edge for edge in back_bodice.boundary if edge.name == "left_armhole"
    )
    sleeve = _build_sleeve_piece(
        finished=finished,
        body=body_measurements,
        pattern_measurements=pattern_measurements,
        front_armhole=front_armhole,
        back_armhole=back_armhole,
    )
    sleeve = apply_seam_allowances(
        sleeve,
        {
            "front_sleeve_cap": allowance_values["armhole"],
            "back_sleeve_cap": allowance_values["armhole"],
            "right_underarm_seam": allowance_values["sleeve_underarm"],
            "sleeve_hem": allowance_values["sleeve_hem"],
            "left_underarm_seam": allowance_values["sleeve_underarm"],
        },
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
        PatternSeam(
            "front_sleeve_armhole",
            ref("front_bodice", "left_armhole"),
            ref("sleeve", "front_sleeve_cap"),
        ),
        PatternSeam(
            "back_sleeve_armhole",
            ref("back_bodice", "left_armhole"),
            ref("sleeve", "back_sleeve_cap"),
            reverse_b=True,
        ),
        PatternSeam(
            "sleeve_underarm",
            ref("sleeve", "left_underarm_seam"),
            ref("sleeve", "right_underarm_seam"),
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
        PatternOpening(
            "sleeve_hem",
            ref("sleeve", "sleeve_hem"),
        ),
    )

    return GarmentPattern(
        profile_name=profile_id,
        pieces=(front_bodice, back_bodice, sleeve),
        seams=seams,
        openings=openings,
        unit="cm",
    )


def build_mens_xl_regular_fit_tshirt_pattern(
    profile: Mapping[str, Any],
) -> GarmentPattern:
    """Backward-compatible entry point for the original men's XL T-shirt profile."""
    return build_measurement_driven_short_sleeve_tshirt_pattern(profile)


def load_mens_xl_regular_fit_tshirt_pattern(
    profile_path: str | Path = DEFAULT_MEASUREMENT_PROFILE,
) -> GarmentPattern:
    """Load a short-sleeve T-shirt measurement profile and generate its pattern."""
    return build_measurement_driven_short_sleeve_tshirt_pattern(
        load_mens_xl_measurement_profile(profile_path)
    )


__all__ = [
    "DEFAULT_MEASUREMENT_PROFILE",
    "load_mens_xl_measurement_profile",
    "build_measurement_driven_short_sleeve_tshirt_pattern",
    "build_mens_xl_regular_fit_tshirt_pattern",
    "load_mens_xl_regular_fit_tshirt_pattern",
]
