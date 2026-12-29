"""Experimental two-panel cut-on-sleeve T-shirt pattern builder.

This module is intentionally isolated from the established three-piece pattern
builder. It creates one continuous front panel and one continuous back panel;
each panel includes both sleeve extensions. The front and back are joined along
the shoulder/sleeve-top, side/underarm seams. Neckline, cuffs and bottom hems
remain openings.

This is an experimental simplified cut-on/kimono sleeve construction, not a
replacement for a conventional set-in-sleeve production pattern.
"""
from __future__ import annotations

from math import hypot, isclose, isfinite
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


def _positive(data: Mapping[str, Any], key: str, section: str) -> float:
    try:
        value = float(data[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid '{key}' in {section}.") from exc
    if not isfinite(value) or value <= 0:
        raise ValueError(f"'{key}' in {section} must be positive and finite.")
    return value


def _side_vertical_span(length: float, upper_change: float, lower_change: float) -> float:
    minimum = abs(upper_change) + abs(lower_change)
    if length <= minimum:
        raise ValueError("Side-seam length is too short for the supplied widths.")
    low, high = 0.0, length
    for _ in range(64):
        half = (low + high) / 2
        measured = hypot(half, upper_change) + hypot(half, lower_change)
        if measured < length:
            low = half
        else:
            high = half
    return low + high


def _matched_underarm_controls(
    start: tuple[float, float],
    end: tuple[float, float],
    target_length: float,
    outward_sign: float,
) -> tuple[tuple[float, float], ...]:
    """Create a shallow outward curve with an exact target seam length."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    chord = hypot(dx, dy)
    if target_length < chord - 1e-7:
        raise ValueError("Target underarm seam is shorter than its endpoint chord.")
    if target_length <= chord + 1e-7:
        return (
            (start[0] + dx / 4, start[1] + dy / 4),
            (start[0] + dx / 2, start[1] + dy / 2),
            (start[0] + 3 * dx / 4, start[1] + 3 * dy / 4),
        )
    # The underarm curve should bulge horizontally away from the torso.
    # A full perpendicular offset also shifts the left and right edges in
    # different vertical directions because their point orders are reversed.
    normal = (outward_sign, 0.0)

    def controls(amplitude: float):
        return tuple(
            (
                start[0] + dx * t + normal[0] * amplitude * sin_weight,
                start[1] + dy * t + normal[1] * amplitude * sin_weight,
            )
            for t, sin_weight in ((0.25, 0.75), (0.5, 1.0), (0.75, 0.75))
        )

    def length(points):
        chain = (start, *points, end)
        return sum(hypot(b[0] - a[0], b[1] - a[1])
                   for a, b in zip(chain, chain[1:]))

    low, high = 0.0, target_length
    for _ in range(64):
        amplitude = (low + high) / 2
        if length(controls(amplitude)) < target_length:
            low = amplitude
        else:
            high = amplitude
    return controls((low + high) / 2)


def _panel(
    *,
    name: str,
    body_length: float,
    side_span: float,
    chest_half: float,
    waist_half: float,
    hem_half: float,
    shoulder_half: float,
    neck_half: float,
    shoulder_slope: float,
    neck_depth: float,
    sleeve_length: float,
    upper_sleeve_width: float,
    cuff_width: float,
    underarm_seam_target: float,
) -> PatternPiece:
    underarm_y = body_length - side_span
    waist_y = underarm_y + side_span / 2
    if underarm_y <= shoulder_slope:
        raise ValueError(f"{name} has an invalid sleeve/underarm junction.")

    # Both sleeves are cut-on extensions of the torso panel. The cuff opening
    # is the front/back half of the finished sleeve circumference.
    right_shoulder = (shoulder_half, shoulder_slope)
    left_shoulder = (-shoulder_half, shoulder_slope)
    right_cuff_top = (shoulder_half + sleeve_length, shoulder_slope - upper_sleeve_width / 2)
    right_cuff_bottom = (right_cuff_top[0], right_cuff_top[1] + cuff_width)
    left_cuff_top = (-right_cuff_top[0], right_cuff_top[1])
    left_cuff_bottom = (left_cuff_top[0], left_cuff_top[1] + cuff_width)

    right_underarm = (chest_half, underarm_y)
    left_underarm = (-chest_half, underarm_y)
    right_waist = (waist_half, waist_y)
    left_waist = (-waist_half, waist_y)
    right_hem = (hem_half, body_length)
    left_hem = (-hem_half, body_length)
    right_neck = (neck_half, 0.0)
    left_neck = (-neck_half, 0.0)

    # Ordered perimeter. The sleeve's top seam is one continuous shoulder
    # seam; its lower edge joins the opposite panel from cuff to underarm.
    edges = (
        PatternEdge("right_shoulder_sleeve_top", right_shoulder, right_cuff_top),
        PatternEdge("right_cuff_opening", right_cuff_top, right_cuff_bottom),
        PatternEdge(
            "right_sleeve_underarm", right_cuff_bottom, right_underarm,
            "polyline", _matched_underarm_controls(
                right_cuff_bottom, right_underarm, underarm_seam_target, 1.0
            ),
        ),
        PatternEdge(
            "right_side_seam", right_underarm, right_hem, "polyline",
            (
                ((right_underarm[0] + right_waist[0]) / 2,
                 (right_underarm[1] + right_waist[1]) / 2),
                right_waist,
                ((right_waist[0] + right_hem[0]) / 2,
                 (right_waist[1] + right_hem[1]) / 2),
            ),
        ),
        PatternEdge("hem", right_hem, left_hem),
        PatternEdge(
            "left_side_seam", left_hem, left_underarm, "polyline",
            (
                ((left_hem[0] + left_waist[0]) / 2,
                 (left_hem[1] + left_waist[1]) / 2),
                left_waist,
                ((left_waist[0] + left_underarm[0]) / 2,
                 (left_waist[1] + left_underarm[1]) / 2),
            ),
        ),
        PatternEdge(
            "left_sleeve_underarm", left_underarm, left_cuff_bottom,
            "polyline", _matched_underarm_controls(
                left_underarm, left_cuff_bottom, underarm_seam_target, -1.0
            ),
        ),
        PatternEdge("left_cuff_opening", left_cuff_bottom, left_cuff_top),
        PatternEdge("left_shoulder_sleeve_top", left_cuff_top, left_shoulder),
        PatternEdge("left_shoulder_neck", left_shoulder, left_neck),
        PatternEdge(
            "neckline", left_neck, right_neck, "quadratic_bezier",
            ((0.0, neck_depth * 2),),
        ),
        PatternEdge("right_neck_shoulder", right_neck, right_shoulder),
    )
    return PatternPiece(
        name=name,
        boundary=edges,
        cut_quantity=1,
        landmarks={
            "left_shoulder": left_shoulder,
            "right_shoulder": right_shoulder,
            "left_underarm": left_underarm,
            "right_underarm": right_underarm,
            "left_cuff_top": left_cuff_top,
            "left_cuff_bottom": left_cuff_bottom,
            "right_cuff_top": right_cuff_top,
            "right_cuff_bottom": right_cuff_bottom,
            "left_waist": left_waist,
            "right_waist": right_waist,
            "left_hem": left_hem,
            "right_hem": right_hem,
            "center_hem": (0.0, body_length),
        },
    )


def build_two_panel_cut_on_sleeve_tshirt_pattern(
    profile: Mapping[str, Any],
) -> GarmentPattern:
    """Build the isolated two-piece front/back cut-on-sleeve experiment."""
    metadata = profile.get("profile")
    finished = profile.get("finished_garment_measurements")
    pattern = profile.get("pattern_measurements")
    if not isinstance(metadata, Mapping) or metadata.get("garment_type") != "short_sleeve_tshirt":
        raise ValueError("Expected a short_sleeve_tshirt measurement profile.")
    if metadata.get("unit") != "cm":
        raise ValueError("The experimental two-panel builder requires centimetres.")
    if not isinstance(finished, Mapping) or not isinstance(pattern, Mapping):
        raise ValueError("Profile is missing finished or pattern measurements.")

    chest = _positive(finished, "chest_flat_width", "finished_garment_measurements")
    waist = _positive(finished, "waist_flat_width", "finished_garment_measurements")
    hem = _positive(finished, "hem_flat_width", "finished_garment_measurements")
    chest_c = _positive(finished, "chest_circumference", "finished_garment_measurements")
    waist_c = _positive(finished, "waist_circumference", "finished_garment_measurements")
    hem_c = _positive(finished, "hem_circumference", "finished_garment_measurements")
    for label, flat, circumference in (
        ("chest", chest, chest_c), ("waist", waist, waist_c), ("hem", hem, hem_c)
    ):
        if not isclose(flat * 2, circumference, abs_tol=0.05):
            raise ValueError(f"{label} flat width and circumference disagree.")

    shoulder = _positive(finished, "shoulder_width", "finished_garment_measurements")
    neck = _positive(finished, "neck_opening_width", "finished_garment_measurements")
    if neck >= shoulder:
        raise ValueError("Neck opening width must be less than shoulder width.")
    slope = _positive(finished, "shoulder_slope", "finished_garment_measurements")
    side_length = _positive(finished, "side_seam_length", "finished_garment_measurements")
    front_length = _positive(finished, "front_body_length", "finished_garment_measurements")
    back_length = _positive(finished, "back_body_length", "finished_garment_measurements")
    sleeve_length = _positive(finished, "sleeve_length", "finished_garment_measurements")
    upper_width = _positive(finished, "upper_sleeve_flat_width", "finished_garment_measurements")
    cuff_width = _positive(finished, "sleeve_opening_flat_width", "finished_garment_measurements")

    side_span = _side_vertical_span(
        side_length, chest / 2 - waist / 2, hem / 2 - waist / 2
    )
    seam_allowances = pattern.get("seam_allowances")
    if not isinstance(seam_allowances, Mapping):
        raise ValueError("Pattern measurements require seam_allowances.")

    cuff_bottom_y = slope - upper_width / 2 + cuff_width
    cuff_x = shoulder / 2 + sleeve_length
    front_underarm_y = front_length - side_span
    back_underarm_y = back_length - side_span
    underarm_seam_target = max(
        hypot(cuff_x - chest / 2, cuff_bottom_y - front_underarm_y),
        hypot(cuff_x - chest / 2, cuff_bottom_y - back_underarm_y),
    )

    front = _panel(
        name="front_panel", body_length=front_length, side_span=side_span,
        chest_half=chest / 2, waist_half=waist / 2, hem_half=hem / 2,
        shoulder_half=shoulder / 2, neck_half=neck / 2, shoulder_slope=slope,
        neck_depth=_positive(finished, "front_neck_depth", "finished_garment_measurements"),
        sleeve_length=sleeve_length, upper_sleeve_width=upper_width,
        cuff_width=cuff_width, underarm_seam_target=underarm_seam_target,
    )
    back = _panel(
        name="back_panel", body_length=back_length, side_span=side_span,
        chest_half=chest / 2, waist_half=waist / 2, hem_half=hem / 2,
        shoulder_half=shoulder / 2, neck_half=neck / 2, shoulder_slope=slope,
        neck_depth=_positive(finished, "back_neck_depth", "finished_garment_measurements"),
        sleeve_length=sleeve_length, upper_sleeve_width=upper_width,
        cuff_width=cuff_width, underarm_seam_target=underarm_seam_target,
    )

    allowances = {
        "right_shoulder_sleeve_top": float(seam_allowances["shoulder"]),
        "right_cuff_opening": float(seam_allowances["sleeve_hem"]),
        "right_sleeve_underarm": float(seam_allowances["sleeve_underarm"]),
        "right_side_seam": float(seam_allowances["side_seam"]),
        "hem": float(seam_allowances["bottom_hem"]),
        "left_side_seam": float(seam_allowances["side_seam"]),
        "left_sleeve_underarm": float(seam_allowances["sleeve_underarm"]),
        "left_cuff_opening": float(seam_allowances["sleeve_hem"]),
        "left_shoulder_sleeve_top": float(seam_allowances["shoulder"]),
        "left_shoulder_neck": float(seam_allowances["shoulder"]),
        "neckline": float(seam_allowances["neckline"]),
        "right_neck_shoulder": float(seam_allowances["shoulder"]),
    }
    front = apply_seam_allowances(front, allowances)
    back = apply_seam_allowances(back, allowances)

    def ref(piece: str, edge: str) -> PatternEdgeRef:
        return PatternEdgeRef(piece, edge)

    seams = (
        PatternSeam("left_shoulder", ref("front_panel", "left_shoulder_neck"),
                    ref("back_panel", "left_shoulder_neck"), reverse_b=True),
        PatternSeam("right_shoulder", ref("front_panel", "right_neck_shoulder"),
                    ref("back_panel", "right_neck_shoulder"), reverse_b=True),
        PatternSeam("left_shoulder_sleeve_top", ref("front_panel", "left_shoulder_sleeve_top"),
                    ref("back_panel", "left_shoulder_sleeve_top"), reverse_b=True),
        PatternSeam("right_shoulder_sleeve_top", ref("front_panel", "right_shoulder_sleeve_top"),
                    ref("back_panel", "right_shoulder_sleeve_top"), reverse_b=True),
        PatternSeam("left_sleeve_underarm", ref("front_panel", "left_sleeve_underarm"),
                    ref("back_panel", "left_sleeve_underarm"), reverse_b=True),
        PatternSeam("right_sleeve_underarm", ref("front_panel", "right_sleeve_underarm"),
                    ref("back_panel", "right_sleeve_underarm"), reverse_b=True),
        PatternSeam("left_side_seam", ref("front_panel", "left_side_seam"),
                    ref("back_panel", "left_side_seam"), reverse_b=True),
        PatternSeam("right_side_seam", ref("front_panel", "right_side_seam"),
                    ref("back_panel", "right_side_seam"), reverse_b=True),
    )
    openings = (
        PatternOpening("front_neckline", ref("front_panel", "neckline")),
        PatternOpening("back_neckline", ref("back_panel", "neckline")),
        PatternOpening("front_bottom_hem", ref("front_panel", "hem")),
        PatternOpening("back_bottom_hem", ref("back_panel", "hem")),
        PatternOpening("front_left_cuff", ref("front_panel", "left_cuff_opening")),
        PatternOpening("front_right_cuff", ref("front_panel", "right_cuff_opening")),
        PatternOpening("back_left_cuff", ref("back_panel", "left_cuff_opening")),
        PatternOpening("back_right_cuff", ref("back_panel", "right_cuff_opening")),
    )
    return GarmentPattern(
        profile_name=f"{metadata.get('id', 'tshirt')}_two_panel_cut_on_sleeve",
        pieces=(front, back), seams=seams, openings=openings, unit="cm",
    )


def validate_two_panel_pattern(pattern: GarmentPattern, tolerance: float = 0.02) -> dict[str, Any]:
    """Validate piece count, unique edge assignments and front/back seam lengths."""
    if len(pattern.pieces) != 2 or {piece.name for piece in pattern.pieces} != {
        "front_panel", "back_panel"
    }:
        raise ValueError("Expected exactly one front_panel and one back_panel.")

    def edge_length(edge: PatternEdge) -> float:
        points = [edge.start, *edge.control_points, edge.end]
        return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))

    piece_map = {piece.name: piece for piece in pattern.pieces}
    checks = []
    for seam in pattern.seams:
        a = next(e for e in piece_map[seam.edge_a.piece_name].boundary if e.name == seam.edge_a.edge_name)
        b = next(e for e in piece_map[seam.edge_b.piece_name].boundary if e.name == seam.edge_b.edge_name)
        length_a, length_b = edge_length(a), edge_length(b)
        difference = abs(length_a - length_b) / max((length_a + length_b) / 2, 1e-9)
        checks.append({"seam": seam.name, "front_length_cm": length_a,
                       "back_length_cm": length_b, "relative_difference": difference,
                       "status": "pass" if difference <= tolerance else "fail"})
        if difference > tolerance:
            raise ValueError(
                f"Seam '{seam.name}' differs by {difference:.2%}, above {tolerance:.2%}."
            )
    return {"status": "pass", "piece_count": 2, "seam_count": len(checks),
            "checks": checks, "construction": "experimental_cut_on_sleeve"}
