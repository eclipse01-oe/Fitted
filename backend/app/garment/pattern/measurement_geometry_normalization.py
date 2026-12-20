"""Measurement-constrained local normalization of reconstructed shirt panels.

Image-derived geometry is retained as observed_geometry. Declared finished-garment
measurements drive bounded, feature-local adjustments; they never trigger a
whole-garment resize that would silently change unrelated dimensions.
"""
from __future__ import annotations

from math import hypot, isfinite
from typing import Any

Point = tuple[float, float]
_ZERO: Point = (0.0, 0.0)
_MAX_NORMALIZATION_RATIO = 0.35
_SLEEVE_OUTLINE_SAMPLES = 24


def _point(value: Any) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected a 2D point, received {value!r}.")
    x, y = float(value[0]), float(value[1])
    if not isfinite(x) or not isfinite(y):
        raise ValueError("Pattern coordinates must be finite.")
    return (x, y)


def _add(first: Point, second: Point) -> Point:
    return (first[0] + second[0], first[1] + second[1])


def _scale(vector: Point, factor: float) -> Point:
    return (vector[0] * factor, vector[1] * factor)


def _subtract(first: Point, second: Point) -> Point:
    return (first[0] - second[0], first[1] - second[1])


def _distance(first: Point, second: Point) -> float:
    return hypot(second[0] - first[0], second[1] - first[1])


def _measurement(
    measurements: dict[str, Any] | None,
    name: str,
) -> tuple[float, str | None, float | None] | None:
    if not measurements or name not in measurements:
        return None
    item = measurements[name]
    if isinstance(item, dict):
        value = item.get("value_mm")
        source = item.get("source")
        confidence = item.get("confidence")
    else:
        value, source, confidence = item, None, None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Measurement '{name}' must contain a numeric value_mm.")
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"Measurement '{name}' must be positive and finite.")
    return value, source, confidence


def _polyline_length(points: tuple[Point, ...] | list[Point]) -> float:
    return sum(
        _distance(start, end)
        for start, end in zip(points, points[1:])
    )


def _warp_path_endpoints(
    points: list[Point],
    start_delta: Point = _ZERO,
    end_delta: Point = _ZERO,
) -> list[Point]:
    """Distribute endpoint movements smoothly along a path's arc length."""
    if len(points) < 2:
        raise ValueError("Cannot deform a path with fewer than two points.")
    lengths = [
        _distance(start, end)
        for start, end in zip(points, points[1:])
    ]
    total = sum(lengths)
    if total <= 1e-9:
        return list(points)

    output: list[Point] = []
    travelled = 0.0
    for index, point in enumerate(points):
        ratio = travelled / total
        displacement = _add(
            _scale(start_delta, 1.0 - ratio),
            _scale(end_delta, ratio),
        )
        output.append(_add(point, displacement))
        if index < len(lengths):
            travelled += lengths[index]
    return output


def _smooth_support(distance: float, radius: float) -> float:
    if radius <= 1e-9 or distance >= radius:
        return 0.0
    ratio = max(0.0, distance / radius)
    # Cubic smoothstep complement: 1 at the anchor, 0 at the support boundary.
    return 1.0 - (3.0 * ratio * ratio - 2.0 * ratio * ratio * ratio)


def _warp_closed_outline(
    points: list[Point],
    anchors: list[tuple[Point, Point, float]],
) -> list[Point]:
    """Apply bounded local displacements around measured anchor corrections."""
    output: list[Point] = []
    for point in points:
        weighted_x = 0.0
        weighted_y = 0.0
        total_weight = 0.0
        for origin, displacement, radius in anchors:
            weight = _smooth_support(_distance(point, origin), radius)
            weighted_x += displacement[0] * weight
            weighted_y += displacement[1] * weight
            total_weight += weight
        denominator = max(1.0, total_weight)
        output.append((
            point[0] + weighted_x / denominator,
            point[1] + weighted_y / denominator,
        ))
    return output


def _resample_path(points: list[Point], sample_count: int) -> list[Point]:
    if len(points) < 2:
        raise ValueError("Cannot resample a path with fewer than two points.")
    lengths = [
        _distance(start, end)
        for start, end in zip(points, points[1:])
    ]
    total = sum(lengths)
    if total <= 1e-9:
        raise ValueError("Cannot resample a zero-length path.")
    cumulative = [0.0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)

    result: list[Point] = []
    for sample_index in range(sample_count):
        target = total * sample_index / (sample_count - 1)
        segment_index = min(
            next(
                (index for index, end in enumerate(cumulative[1:])
                 if end >= target),
                len(lengths) - 1,
            ),
            len(lengths) - 1,
        )
        segment_length = lengths[segment_index]
        ratio = (
            0.0 if segment_length <= 1e-9
            else (target - cumulative[segment_index]) / segment_length
        )
        start, end = points[segment_index], points[segment_index + 1]
        result.append((
            start[0] + ratio * (end[0] - start[0]),
            start[1] + ratio * (end[1] - start[1]),
        ))
    return result


def _average_paths(
    first: list[Point],
    second: list[Point],
    start: Point,
    end: Point,
) -> list[Point]:
    a = _resample_path(first, _SLEEVE_OUTLINE_SAMPLES)
    b = _resample_path(second, _SLEEVE_OUTLINE_SAMPLES)
    averaged = [
        ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)
        for p, q in zip(a, b)
    ]
    averaged[0] = start
    averaged[-1] = end
    return averaged


def _edge_points(
    piece: dict[str, Any],
    edge_name: str,
) -> list[Point] | None:
    edge = next(
        (item for item in piece["edges"] if item["name"] == edge_name),
        None,
    )
    return None if edge is None else [_point(item) for item in edge["points"]]


def _store_edge(
    piece: dict[str, Any],
    edge_name: str,
    points: list[Point],
    transformed_edges: dict[str, tuple[Point, ...]],
) -> None:
    edge = next(
        (item for item in piece["edges"] if item["name"] == edge_name),
        None,
    )
    if edge is None:
        raise ValueError(f"Pattern piece is missing edge '{edge_name}'.")
    edge["points"] = [list(item) for item in points]
    transformed_edges[edge_name] = tuple(points)


def _record_adjustment(
    adjustments: list[dict[str, Any]],
    *,
    feature: str,
    piece_name: str,
    source_view: str,
    measurement_name: str,
    measured_mm: float,
    observed_mm: float,
    source: str | None,
    confidence: float | None,
    method: str,
    details: dict[str, Any] | None = None,
) -> None:
    adjustments.append({
        "feature": feature,
        "piece_name": piece_name,
        "source_view": source_view,
        "measurement_name": measurement_name,
        "measurement_source": source,
        "measurement_confidence": confidence,
        "measured_mm": measured_mm,
        "observed_mm": observed_mm,
        "normalized_mm": measured_mm,
        "adjustment_mm": measured_mm - observed_mm,
        "relative_adjustment": (
            (measured_mm - observed_mm) / observed_mm
            if observed_mm > 1e-9 else 0.0
        ),
        "method": method,
        "status": "applied",
        **(details or {}),
    })


def _rebuild_sleeve_outline(
    piece: dict[str, Any],
    transformed_edges: dict[str, tuple[Point, ...]],
    piece_name: str,
) -> None:
    def get(view: str, part: str) -> list[Point]:
        name = f"{piece_name}_{view}_{part}"
        if name not in transformed_edges:
            raise ValueError(f"Cannot rebuild '{piece_name}': missing edge '{name}'.")
        return list(transformed_edges[name])

    front_cap = get("front", "cap")
    back_cap = get("back", "cap")
    front_outline = get("front", "outline")
    back_outline = get("back", "outline")
    front_cuff = get("front", "cuff")
    back_cuff = list(reversed(get("back", "cuff")))
    front_underarm = get("front", "underarm")
    back_underarm = list(reversed(get("back", "underarm")))

    armpit_start = (
        (front_cap[0][0] + back_cap[0][0]) / 2.0,
        (front_cap[0][1] + back_cap[0][1]) / 2.0,
    )
    shoulder = (
        (front_cap[-1][0] + back_cap[-1][0]) / 2.0,
        (front_cap[-1][1] + back_cap[-1][1]) / 2.0,
    )
    cuff_front = (
        (front_cuff[0][0] + front_cuff[-1][0]) / 2.0,
        (front_cuff[0][1] + front_cuff[-1][1]) / 2.0,
    )
    cuff_back = (
        (back_cuff[0][0] + back_cuff[-1][0]) / 2.0,
        (back_cuff[0][1] + back_cuff[-1][1]) / 2.0,
    )
    cuff = (
        (cuff_front[0] + cuff_back[0]) / 2.0,
        (cuff_front[1] + cuff_back[1]) / 2.0,
    )
    inner_front = front_cuff[-1]
    inner_back = back_cuff[-1]
    cuff_inner = (
        (inner_front[0] + inner_back[0]) / 2.0,
        (inner_front[1] + inner_back[1]) / 2.0,
    )

    cap = _average_paths(front_cap, back_cap, armpit_start, shoulder)
    outer = _average_paths(front_outline, back_outline, shoulder, cuff)
    cuff_path = _average_paths(front_cuff, back_cuff, cuff, cuff_inner)
    underarm = _average_paths(
        front_underarm,
        back_underarm,
        armpit_start,
        cuff_inner,
    )

    joined = cap + outer[1:] + cuff_path[1:] + list(reversed(underarm))[1:]
    if len(joined) > 1 and _distance(joined[-1], joined[0]) <= 1e-5:
        joined.pop()
    piece["outline"] = [list(point) for point in joined]


def normalize_measurement_geometry(
    *,
    piece_documents: list[dict[str, Any]],
    transformed_edges: dict[str, tuple[Point, ...]],
    transformed_landmarks_by_piece: dict[str, dict[str, Point]],
    edge_definitions: dict[str, Any],
    measurements_mm: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply measured shoulder-width and sleeve-length constraints locally.

    flat_chest_width and body_length are already applied by the two-axis
    per-view scale calibration. This function performs local shoulder and
    sleeve normalization without globally resizing the garment.
    """
    piece_by_name = {piece["name"]: piece for piece in piece_documents}
    adjustments: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    # Preserve every unadjusted physical-space outline, edge and landmark.
    for piece in piece_documents:
        piece["observed_geometry"] = {
            "outline": [list(_point(point)) for point in piece["outline"]],
            "edges": {
                edge["name"]: [list(_point(point)) for point in edge["points"]]
                for edge in piece["edges"]
            },
            "landmarks_mm": {
                name: list(_point(point))
                for name, point in piece.get("landmarks_mm", {}).items()
            },
        }
        for edge in piece["edges"]:
            edge["observed_points"] = [
                list(_point(point)) for point in edge["points"]
            ]

    shoulder_measurement = _measurement(measurements_mm, "shoulder_width")
    shoulder_deltas_by_view: dict[str, dict[str, Point]] = {}

    if shoulder_measurement is not None:
        target_mm, source, confidence = shoulder_measurement
        for view_name, piece_name in (
            ("front", "front_bodice"),
            ("back", "back_bodice"),
        ):
            landmarks = transformed_landmarks_by_piece.get(piece_name, {})
            if not all(name in landmarks for name in ("shoulder_l", "shoulder_r")):
                skipped.append({
                    "feature": f"{view_name}_shoulder_width",
                    "measurement_name": "shoulder_width",
                    "status": "not_applied",
                    "reason": "Both shoulder landmarks are required for a local width constraint.",
                })
                continue
            left = landmarks["shoulder_l"]
            right = landmarks["shoulder_r"]
            observed_mm = _distance(left, right)
            if observed_mm <= 1e-6:
                skipped.append({
                    "feature": f"{view_name}_shoulder_width",
                    "measurement_name": "shoulder_width",
                    "status": "not_applied",
                    "reason": "Observed shoulder landmarks are coincident.",
                })
                continue
            relative_adjustment = abs(target_mm - observed_mm) / observed_mm
            if relative_adjustment > _MAX_NORMALIZATION_RATIO:
                skipped.append({
                    "feature": f"{view_name}_shoulder_width",
                    "measurement_name": "shoulder_width",
                    "status": "not_applied",
                    "reason": (
                        f"Required adjustment {relative_adjustment:.1%} exceeds "
                        f"the {_MAX_NORMALIZATION_RATIO:.0%} automatic limit."
                    ),
                    "measured_mm": target_mm,
                    "observed_mm": observed_mm,
                })
                continue

            axis = _scale(_subtract(right, left), 1.0 / observed_mm)
            center = _scale(_add(left, right), 0.5)
            target_left = _subtract(center, _scale(axis, target_mm / 2.0))
            target_right = _add(center, _scale(axis, target_mm / 2.0))
            delta_left = _subtract(target_left, left)
            delta_right = _subtract(target_right, right)
            deltas = {
                "shoulder_l": delta_left,
                "shoulder_r": delta_right,
            }

            body_piece = piece_by_name.get(piece_name)
            if body_piece is None:
                raise ValueError(f"Missing required pattern piece '{piece_name}'.")
            for edge_document in body_piece["edges"]:
                edge_name = edge_document["name"]
                definition = edge_definitions.get(edge_name)
                if definition is None:
                    continue
                path = definition.landmark_path
                start_delta = deltas.get(path[0], _ZERO)
                end_delta = deltas.get(path[-1], _ZERO)
                if start_delta != _ZERO or end_delta != _ZERO:
                    points = _warp_path_endpoints(
                        [_point(item) for item in edge_document["points"]],
                        start_delta,
                        end_delta,
                    )
                    _store_edge(body_piece, edge_name, points, transformed_edges)

            anchors = []
            for side, shoulder_name, collar_name, armpit_name, displacement in (
                ("left", "shoulder_l", "collar_l", "armpit_l", delta_left),
                ("right", "shoulder_r", "collar_r", "armpit_r", delta_right),
            ):
                shoulder = landmarks[shoulder_name]
                collar = landmarks.get(collar_name, shoulder)
                armpit = landmarks.get(armpit_name, shoulder)
                radius = 0.9 * min(
                    _distance(shoulder, collar),
                    _distance(shoulder, armpit),
                )
                anchors.append((shoulder, displacement, radius))
            body_piece["outline"] = [
                list(point)
                for point in _warp_closed_outline(
                    [_point(item) for item in body_piece["outline"]],
                    anchors,
                )
            ]

            landmarks["shoulder_l"] = target_left
            landmarks["shoulder_r"] = target_right
            body_piece["landmarks_mm"] = {
                name: list(point) for name, point in landmarks.items()
            }
            _record_adjustment(
                adjustments,
                feature=f"{view_name}_shoulder_width",
                piece_name=piece_name,
                source_view=view_name,
                measurement_name="shoulder_width",
                measured_mm=target_mm,
                observed_mm=observed_mm,
                source=source,
                confidence=confidence,
                method="symmetric_shoulder_anchor_adjustment_with_local_outline_warp",
                details={
                    "left_anchor_displacement_mm": list(delta_left),
                    "right_anchor_displacement_mm": list(delta_right),
                    "preserved_constraints": ["underarm_width", "body_length"],
                },
            )
            shoulder_deltas_by_view[view_name] = {
                "l": delta_left,
                "r": delta_right,
            }

    # Keep each source-view sleeve cap joined to its corresponding bodice
    # shoulder. Back sleeve paths already share the front sleeve-local frame
    # after rigid registration, while each view's displacement remains in the
    # common garment-plane physical axes defined by the per-view references.
    for view_name, side_deltas in shoulder_deltas_by_view.items():
        for side, displacement in side_deltas.items():
            piece_name = "left_sleeve" if side == "l" else "right_sleeve"
            sleeve_piece = piece_by_name.get(piece_name)
            if sleeve_piece is None:
                continue
            normalization = sleeve_piece.get("normalization", {})
            axis_x = normalization.get("transverse_axis")
            axis_y = normalization.get("longitudinal_axis")
            if not axis_x or not axis_y:
                skipped.append({
                    "feature": f"{piece_name}_{view_name}_shoulder_join",
                    "measurement_name": "shoulder_width",
                    "status": "not_applied",
                    "reason": "Sleeve-local axes are unavailable for shoulder correction propagation.",
                })
                continue
            local_delta = (
                displacement[0] * float(axis_x[0]) + displacement[1] * float(axis_x[1]),
                displacement[0] * float(axis_y[0]) + displacement[1] * float(axis_y[1]),
            )
            cap_name = f"{piece_name}_{view_name}_cap"
            outline_name = f"{piece_name}_{view_name}_outline"
            cap = _edge_points(sleeve_piece, cap_name)
            outline = _edge_points(sleeve_piece, outline_name)
            if cap is not None:
                _store_edge(
                    sleeve_piece, cap_name,
                    _warp_path_endpoints(cap, _ZERO, local_delta),
                    transformed_edges,
                )
            if outline is not None:
                _store_edge(
                    sleeve_piece, outline_name,
                    _warp_path_endpoints(outline, local_delta, _ZERO),
                    transformed_edges,
                )
            if view_name == "front":
                sleeve_landmarks = transformed_landmarks_by_piece.get(piece_name, {})
                shoulder_name = f"shoulder_{side}"
                if shoulder_name in sleeve_landmarks:
                    sleeve_landmarks[shoulder_name] = _add(
                        sleeve_landmarks[shoulder_name],
                        local_delta,
                    )
                sleeve_piece["landmarks_mm"] = {
                    name: list(point) for name, point in sleeve_landmarks.items()
                }
            sleeve_piece["measurement_adjustments"] = {
                **sleeve_piece.get("measurement_adjustments", {}),
                "shoulder_width": {
                    **sleeve_piece.get("measurement_adjustments", {}).get(
                        "shoulder_width", {}
                    ),
                    view_name: {
                        "method": "view_specific_shoulder_endpoint_displacement",
                        "local_displacement_mm": list(local_delta),
                    },
                },
            }

    sleeve_measurement = _measurement(measurements_mm, "sleeve_length")
    if sleeve_measurement is not None:
        target_mm, source, confidence = sleeve_measurement
        for piece_name, side in (
            ("left_sleeve", "l"),
            ("right_sleeve", "r"),
        ):
            sleeve_piece = piece_by_name.get(piece_name)
            if sleeve_piece is None:
                skipped.append({
                    "feature": f"{piece_name}_sleeve_length",
                    "measurement_name": "sleeve_length",
                    "status": "not_applied",
                    "reason": "Required sleeve pattern piece is missing.",
                })
                continue
            for view_name in ("front", "back"):
                cap_name = f"{piece_name}_{view_name}_cap"
                outline_name = f"{piece_name}_{view_name}_outline"
                cuff_name = f"{piece_name}_{view_name}_cuff"
                underarm_name = f"{piece_name}_{view_name}_underarm"
                cap = _edge_points(sleeve_piece, cap_name)
                outline = _edge_points(sleeve_piece, outline_name)
                cuff = _edge_points(sleeve_piece, cuff_name)
                underarm = _edge_points(sleeve_piece, underarm_name)
                if any(path is None for path in (cap, outline, cuff, underarm)):
                    skipped.append({
                        "feature": f"{piece_name}_{view_name}_sleeve_length",
                        "measurement_name": "sleeve_length",
                        "status": "not_applied",
                        "reason": "Shoulder, cuff, outline and underarm paths are required.",
                    })
                    continue

                assert cap is not None and outline is not None
                assert cuff is not None and underarm is not None
                shoulder = cap[-1]
                cuff_center = _scale(_add(cuff[0], cuff[-1]), 0.5)
                observed_mm = _distance(shoulder, cuff_center)
                if observed_mm <= 1e-6:
                    skipped.append({
                        "feature": f"{piece_name}_{view_name}_sleeve_length",
                        "measurement_name": "sleeve_length",
                        "status": "not_applied",
                        "reason": "Shoulder and cuff centre are coincident.",
                    })
                    continue
                relative_adjustment = abs(target_mm - observed_mm) / observed_mm
                if relative_adjustment > _MAX_NORMALIZATION_RATIO:
                    skipped.append({
                        "feature": f"{piece_name}_{view_name}_sleeve_length",
                        "measurement_name": "sleeve_length",
                        "status": "not_applied",
                        "reason": (
                            f"Required adjustment {relative_adjustment:.1%} exceeds "
                            f"the {_MAX_NORMALIZATION_RATIO:.0%} automatic limit."
                        ),
                        "measured_mm": target_mm,
                        "observed_mm": observed_mm,
                    })
                    continue

                direction = _scale(_subtract(cuff_center, shoulder), 1.0 / observed_mm)
                displacement = _scale(direction, target_mm - observed_mm)
                # The shoulder/cap joint stays fixed. Both cuff edges move the
                # same distance, preserving cuff width; underarm movement is
                # distributed from the armpit anchor to the inner cuff corner.
                _store_edge(
                    sleeve_piece, outline_name,
                    _warp_path_endpoints(outline, _ZERO, displacement),
                    transformed_edges,
                )
                _store_edge(
                    sleeve_piece, cuff_name,
                    [_add(point, displacement) for point in cuff],
                    transformed_edges,
                )
                armpit = cap[0]
                start_is_armpit = (
                    _distance(underarm[0], armpit)
                    <= _distance(underarm[-1], armpit)
                )
                underarm_start_delta = _ZERO if start_is_armpit else displacement
                underarm_end_delta = displacement if start_is_armpit else _ZERO
                _store_edge(
                    sleeve_piece, underarm_name,
                    _warp_path_endpoints(
                        underarm,
                        underarm_start_delta,
                        underarm_end_delta,
                    ),
                    transformed_edges,
                )
                _record_adjustment(
                    adjustments,
                    feature=f"{piece_name}_{view_name}_sleeve_length",
                    piece_name=piece_name,
                    source_view=view_name,
                    measurement_name="sleeve_length",
                    measured_mm=target_mm,
                    observed_mm=observed_mm,
                    source=source,
                    confidence=confidence,
                    method="shoulder_anchored_cuff_translation_with_edge_interpolation",
                    details={
                        "cuff_displacement_mm": list(displacement),
                        "comparison_definition": "straight_line_shoulder_to_cuff_center_chord",
                        "measurement_path_declared": False,
                        "review_note": (
                            "The current input contract does not declare the sleeve-length "
                            "measurement path; normalization follows the existing straight-chord "
                            "definition and remains subject to review."
                        ),
                    },
                )

                if view_name == "front":
                    landmarks = transformed_landmarks_by_piece.get(piece_name, {})
                    for landmark_name in (
                        f"cuff_{side}",
                        f"cuff_{side}_inner",
                    ):
                        if landmark_name in landmarks:
                            landmarks[landmark_name] = _add(
                                landmarks[landmark_name],
                                displacement,
                            )
                    sleeve_piece["landmarks_mm"] = {
                        name: list(point) for name, point in landmarks.items()
                    }

            # The sleeve preview outline is rebuilt from the normalized front
            # and back edge paths so the cutting outline cannot remain stale.
            if (
                f"{piece_name}_front_cap" in transformed_edges
                and f"{piece_name}_back_cap" in transformed_edges
            ):
                _rebuild_sleeve_outline(
                    sleeve_piece,
                    transformed_edges,
                    piece_name,
                )

    # A shoulder-only correction also changes the sleeve cap/outline endpoints.
    # Rebuild the preview in that case even when sleeve_length was not supplied.
    if shoulder_deltas_by_view and sleeve_measurement is None:
        for piece_name in ("left_sleeve", "right_sleeve"):
            sleeve_piece = piece_by_name.get(piece_name)
            if sleeve_piece is not None:
                _rebuild_sleeve_outline(
                    sleeve_piece,
                    transformed_edges,
                    piece_name,
                )

    return {
        "method": "measurement_constrained_local_geometry_v1",
        "preserved_observed_geometry": True,
        "maximum_automatic_adjustment_ratio": _MAX_NORMALIZATION_RATIO,
        "adjustments": adjustments,
        "skipped_constraints": skipped,
        "inference_policy": {
            "existing_profile_inferred_edges_are_adjusted_at_their_anchors": True,
            "unmeasured_hidden_edge_shapes_remain_profile_construction_estimates": True,
            "missing_required_landmarks_are_not_fabricated": True,
            "missing_required_landmarks_block_reconstruction": True,
        },
        "notes": [
            "flat_chest_width and body_length are applied by per-view affine calibration before local geometry normalization.",
            "shoulder_width is enforced symmetrically about the detected shoulder midpoint while the underarm span remains fixed.",
            "sleeve_length uses the existing straight shoulder-to-cuff-centre chord definition; the manifest does not yet declare an alternate measurement path.",
            "Original physical outlines, edge paths and landmarks are retained under observed_geometry.",
            "Adjustments above the automatic bound are flagged and left unchanged rather than forcing implausible geometry.",
        ],
    }


__all__ = ["normalize_measurement_geometry"]
