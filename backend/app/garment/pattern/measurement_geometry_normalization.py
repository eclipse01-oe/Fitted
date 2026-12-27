"""Measurement-constrained local normalization of reconstructed shirt panels.

Image-derived geometry is retained as observed_geometry. Declared finished-garment
measurements drive bounded, feature-local adjustments; they never trigger a
whole-garment resize that would silently change unrelated dimensions.
"""
from __future__ import annotations

from math import hypot, isfinite, pi, sin
from typing import Any

Point = tuple[float, float]
_ZERO: Point = (0.0, 0.0)
_MAX_NORMALIZATION_RATIO = 0.35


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


def _geometry_application_blockers(
    measurements: dict[str, Any] | None,
    measurement_name: str,
    source_types_by_view: dict[str, str] | None,
) -> list[str]:
    """Return reasons a measured value must remain diagnostic rather than deform geometry."""
    item = (measurements or {}).get(measurement_name)
    blockers: list[str] = []
    if not isinstance(item, dict) or item.get("apply_to_geometry") is not True:
        blockers.append(
            "The measurement is validation-only by default; set apply_to_geometry=true "
            "only when the value is intended to reshape the pattern."
        )
    # Measurement authority is independent of image provenance. Catalogue and
    # synthetic views may have uncertain silhouettes, but an explicitly approved
    # finished-garment measurement remains a physical constraint. Provenance is
    # retained in diagnostics; it must not disable the constraint.
    if measurement_name == "sleeve_length":
        measurement_path = item.get("measurement_path") if isinstance(item, dict) else None
        if measurement_path != "straight_line_shoulder_to_cuff_center_chord":
            blockers.append(
                "sleeve_length normalization requires "
                "measurement_path='straight_line_shoulder_to_cuff_center_chord'. "
                "The input does not establish that the tape measurement uses this exact path."
            )
    return blockers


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


def _warp_point(
    point: Point,
    anchors: list[tuple[Point, Point, float]],
) -> Point:
    """Apply the shared local displacement field at one physical point."""
    weighted_x = 0.0
    weighted_y = 0.0
    total_weight = 0.0
    for origin, displacement, radius in anchors:
        weight = _smooth_support(_distance(point, origin), radius)
        weighted_x += displacement[0] * weight
        weighted_y += displacement[1] * weight
        total_weight += weight
    denominator = max(1.0, total_weight)
    return (
        point[0] + weighted_x / denominator,
        point[1] + weighted_y / denominator,
    )


def _warp_closed_outline(
    points: list[Point],
    anchors: list[tuple[Point, Point, float]],
) -> list[Point]:
    """Apply the same local displacement field used by every named edge."""
    return [_warp_point(point, anchors) for point in points]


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


def _deform_sleeve_outline(
    piece: dict[str, Any],
    piece_name: str,
) -> None:
    """Move the existing preview boundary with averaged source-view anchor deltas.

    Keeping the original polygon vertices and applying a continuous local field
    preserves its topology. Rebuilding from separately sampled front/back
    curves can introduce crossings when the two source outlines disagree.
    """
    observed_edges = piece["observed_geometry"]["edges"]
    current_edges = {
        edge["name"]: [_point(point) for point in edge["points"]]
        for edge in piece["edges"]
    }

    def oriented(
        edge_map: dict[str, Any],
        view_name: str,
        edge_part: str,
    ) -> list[Point]:
        name = f"{piece_name}_{view_name}_{edge_part}"
        values = edge_map.get(name)
        if values is None:
            raise ValueError(
                f"Cannot deform '{piece_name}' preview: missing edge '{name}'."
            )
        points = [_point(point) for point in values]
        if view_name == "back" and edge_part in {"cuff", "underarm"}:
            points.reverse()
        return points

    original_front_cap = oriented(observed_edges, "front", "cap")
    original_back_cap = oriented(observed_edges, "back", "cap")
    current_front_cap = oriented(current_edges, "front", "cap")
    current_back_cap = oriented(current_edges, "back", "cap")

    original_front_cuff = oriented(observed_edges, "front", "cuff")
    original_back_cuff = oriented(observed_edges, "back", "cuff")
    current_front_cuff = oriented(current_edges, "front", "cuff")
    current_back_cuff = oriented(current_edges, "back", "cuff")

    original_shoulder = (
        (original_front_cap[-1][0] + original_back_cap[-1][0]) / 2.0,
        (original_front_cap[-1][1] + original_back_cap[-1][1]) / 2.0,
    )
    current_shoulder = (
        (current_front_cap[-1][0] + current_back_cap[-1][0]) / 2.0,
        (current_front_cap[-1][1] + current_back_cap[-1][1]) / 2.0,
    )
    original_cuff_outer = (
        (original_front_cuff[0][0] + original_back_cuff[0][0]) / 2.0,
        (original_front_cuff[0][1] + original_back_cuff[0][1]) / 2.0,
    )
    current_cuff_outer = (
        (current_front_cuff[0][0] + current_back_cuff[0][0]) / 2.0,
        (current_front_cuff[0][1] + current_back_cuff[0][1]) / 2.0,
    )
    original_cuff_inner = (
        (original_front_cuff[-1][0] + original_back_cuff[-1][0]) / 2.0,
        (original_front_cuff[-1][1] + original_back_cuff[-1][1]) / 2.0,
    )
    current_cuff_inner = (
        (current_front_cuff[-1][0] + current_back_cuff[-1][0]) / 2.0,
        (current_front_cuff[-1][1] + current_back_cuff[-1][1]) / 2.0,
    )

    anchors = [
        (
            original_shoulder,
            _subtract(current_shoulder, original_shoulder),
        ),
        (
            original_cuff_outer,
            _subtract(current_cuff_outer, original_cuff_outer),
        ),
        (
            original_cuff_inner,
            _subtract(current_cuff_inner, original_cuff_inner),
        ),
    ]
    if all(_distance(delta, _ZERO) <= 1e-7 for _, delta in anchors):
        return

    cuff_midpoint = (
        (original_cuff_outer[0] + original_cuff_inner[0]) / 2.0,
        (original_cuff_outer[1] + original_cuff_inner[1]) / 2.0,
    )
    sleeve_length = _distance(original_shoulder, cuff_midpoint)
    if sleeve_length <= 1e-6:
        raise ValueError(
            f"Cannot deform '{piece_name}' preview: shoulder and cuff are coincident."
        )
    support_radius = sleeve_length * 0.35
    weighted_anchors = [
        (origin, displacement, support_radius)
        for origin, displacement in anchors
    ]
    observed_outline = [
        _point(point) for point in piece["observed_geometry"]["outline"]
    ]
    piece["outline"] = [
        list(point)
        for point in _warp_closed_outline(observed_outline, weighted_anchors)
    ]


def _path_length(points: list[Point]) -> float:
    return sum(_distance(a, b) for a, b in zip(points, points[1:]))


def _fit_path_length(points: list[Point], target_length: float) -> list[Point]:
    """Fit a smooth endpoint-preserving curve to a requested length.

    This is used only for an estimated synthetic-back seam. The endpoint chord
    is a hard lower bound; no endpoint is moved to manufacture a shorter seam.
    """
    if len(points) < 2 or target_length <= 0:
        raise ValueError("A seam-length fit requires a positive target and two points.")
    start, end = points[0], points[-1]
    chord_x, chord_y = end[0] - start[0], end[1] - start[1]
    chord = hypot(chord_x, chord_y)
    if chord <= 1e-8 or target_length < chord - 1e-6:
        return list(points)
    if abs(target_length - chord) <= 1e-6:
        return [start, end]

    normal = (-chord_y / chord, chord_x / chord)
    signed_deviation = 0.0
    for index, point in enumerate(points[1:-1], start=1):
        t = index / (len(points) - 1)
        baseline = (start[0] + chord_x * t, start[1] + chord_y * t)
        signed_deviation += (
            (point[0] - baseline[0]) * normal[0]
            + (point[1] - baseline[1]) * normal[1]
        )
    sign = -1.0 if signed_deviation < 0 else 1.0
    sample_count = max(24, len(points))
    
    def candidate(amplitude: float) -> list[Point]:
        return [
            (
                start[0] + chord_x * (index / (sample_count - 1))
                + normal[0] * sign * amplitude * sin(pi * index / (sample_count - 1)),
                start[1] + chord_y * (index / (sample_count - 1))
                + normal[1] * sign * amplitude * sin(pi * index / (sample_count - 1)),
            )
            for index in range(sample_count)
        ]

    low, high = 0.0, max(target_length, chord)
    for _ in range(60):
        middle = (low + high) / 2.0
        if _path_length(candidate(middle)) < target_length:
            low = middle
        else:
            high = middle
    return candidate((low + high) / 2.0)


def _resample_path_by_index(points: list[Point], count: int) -> list[Point]:
    if count <= 1 or len(points) < 2:
        return list(points)
    if len(points) == count:
        return list(points)
    sampled = []
    for index in range(count):
        position = index * (len(points) - 1) / (count - 1)
        left = int(position)
        right = min(left + 1, len(points) - 1)
        factor = position - left
        sampled.append((
            points[left][0] + (points[right][0] - points[left][0]) * factor,
            points[left][1] + (points[right][1] - points[left][1]) * factor,
        ))
    return sampled


def _path_change_anchors(
    old_points: list[Point],
    new_points: list[Point],
    *,
    radius: float = 32.0,
) -> list[tuple[Point, Point, float]]:
    old_samples = _resample_path_by_index(old_points, len(new_points))
    return [
        (old, _subtract(new, old), radius)
        for old, new in zip(old_samples, new_points)
    ]


def _reconcile_synthetic_back_seams(
    *,
    piece_by_name: dict[str, dict[str, Any]],
    transformed_edges: dict[str, tuple[Point, ...]],
    transformed_landmarks_by_piece: dict[str, dict[str, Point]],
) -> list[dict[str, Any]]:
    """Carry final normalized front geometry into the estimated back proxy."""
    if "front_bodice" not in piece_by_name or "back_bodice" not in piece_by_name:
        return []
    reconciliations: list[dict[str, Any]] = []
    back_bodice = piece_by_name["back_bodice"]
    back_landmarks = transformed_landmarks_by_piece.get("back_bodice", {})

    # First reconcile the synthetic back neckline anchors to the measured
    # front shoulder seams while preserving the declared shoulder span.
    for side in ("l", "r"):
        front_name = f"front_{'left' if side == 'l' else 'right'}_shoulder"
        back_name = f"back_{'left' if side == 'l' else 'right'}_shoulder"
        front_points = transformed_edges.get(front_name)
        back_edge = next(
            (item for item in back_bodice["edges"] if item["name"] == back_name),
            None,
        )
        if front_points is None or back_edge is None:
            continue
        target_length = _path_length(list(front_points))
        back_points = [_point(point) for point in back_edge["points"]]
        if len(back_points) < 2:
            continue
        collar_name = f"collar_{side}"
        shoulder_name = f"shoulder_{side}"
        collar = back_landmarks.get(collar_name)
        shoulder = back_landmarks.get(shoulder_name)
        if collar is None or shoulder is None:
            continue
        collar_index = (
            0
            if _distance(back_points[0], collar) <= _distance(back_points[-1], collar)
            else -1
        )
        fixed_point = shoulder
        ray = _subtract(collar, fixed_point)
        current_distance = hypot(*ray)
        if current_distance <= 1e-8 or target_length <= 1e-8:
            continue
        new_collar = _add(fixed_point, _scale(ray, target_length / current_distance))
        displacement = _subtract(new_collar, collar)
        if _distance(displacement, _ZERO) > 1e-5:
            anchors = [(collar, displacement, max(current_distance, target_length) * 1.001)]
            back_bodice["outline"] = [
                list(_warp_point(_point(point), anchors))
                for point in back_bodice["outline"]
            ]
            for edge_document in back_bodice["edges"]:
                edge_points = [
                    _warp_point(_point(point), anchors)
                    for point in edge_document["points"]
                ]
                edge_document["points"] = [list(point) for point in edge_points]
                transformed_edges[edge_document["name"]] = tuple(edge_points)
            reconciled_shoulder = _fit_path_length(
                [new_collar, fixed_point],
                target_length,
            )
            if collar_index == -1:
                reconciled_shoulder.reverse()
            back_edge["points"] = [list(point) for point in reconciled_shoulder]
            transformed_edges[back_name] = tuple(reconciled_shoulder)
            back_landmarks[collar_name] = new_collar
            back_bodice["landmarks_mm"] = {
                name: list(point) for name, point in back_landmarks.items()
            }
            reconciliations.append({
                "feature": back_name,
                "method": "synthetic_back_neck_anchor_to_front_seam_length",
                "target_length_mm": target_length,
                "previous_length_mm": _path_length(back_points),
                "new_collar_landmark_mm": list(new_collar),
            })

    # The back sleeve is a synthetic estimate. Reapply the final normalized
    # front sleeve paths after all independent front measurement adjustments;
    # otherwise separate cuff shifts create a false back underarm mismatch.
    for piece_name in ("left_sleeve", "right_sleeve"):
        sleeve_piece = piece_by_name.get(piece_name)
        if sleeve_piece is None:
            continue
        edge_documents = {item["name"]: item for item in sleeve_piece["edges"]}
        required = ("cap", "outline", "cuff", "underarm")
        if not all(
            f"{piece_name}_front_{feature}" in transformed_edges
            and f"{piece_name}_back_{feature}" in edge_documents
            for feature in required
        ):
            continue
        previous_lengths = {}
        for feature in required:
            front_name = f"{piece_name}_front_{feature}"
            back_name = f"{piece_name}_back_{feature}"
            front_points = tuple(transformed_edges[front_name])
            previous_lengths[feature] = _path_length(
                [_point(point) for point in edge_documents[back_name]["points"]]
            )
            # Back cuff and underarm edges run in the opposite sewing direction.
            back_points = (
                tuple(reversed(front_points))
                if feature in ("cuff", "underarm")
                else front_points
            )
            edge_documents[back_name]["points"] = [list(point) for point in back_points]
            transformed_edges[back_name] = back_points

        boundary_paths = [
            transformed_edges[f"{piece_name}_front_cap"],
            transformed_edges[f"{piece_name}_front_outline"],
            transformed_edges[f"{piece_name}_front_cuff"],
            tuple(reversed(transformed_edges[f"{piece_name}_front_underarm"])),
        ]
        outline: list[Point] = []
        for path_points in boundary_paths:
            points = [_point(point) for point in path_points]
            if not points:
                continue
            if not outline:
                outline.extend(points)
                continue
            if _distance(outline[-1], points[0]) > 1e-4:
                outline.append(points[0])
            outline.extend(points[1:])
        if len(outline) > 2 and _distance(outline[0], outline[-1]) <= 1e-4:
            outline.pop()
        sleeve_piece["outline"] = [list(point) for point in outline]
        reconciliations.append({
            "feature": f"{piece_name}_synthetic_back_sleeve",
            "method": "copy_final_normalized_front_sleeve_paths_and_rebuild_outline",
            "previous_back_edge_lengths_mm": previous_lengths,
            "final_front_edge_lengths_mm": {
                feature: _path_length(list(transformed_edges[f"{piece_name}_front_{feature}"]))
                for feature in required
            },
        })

    # Match each estimated back bodice armhole to its now front-derived sleeve
    # cap. Endpoints stay fixed; only the synthetic curve is reshaped.
    for side, sleeve_name in (("l", "left_sleeve"), ("r", "right_sleeve")):
        sleeve_cap_name = f"{sleeve_name}_back_cap"
        armhole_name = f"back_{'left' if side == 'l' else 'right'}_armhole"
        target_points = transformed_edges.get(sleeve_cap_name)
        armhole_edge = next(
            (item for item in back_bodice["edges"] if item["name"] == armhole_name),
            None,
        )
        if target_points is None or armhole_edge is None:
            continue
        old_points = [_point(point) for point in armhole_edge["points"]]
        old_length = _path_length(old_points)
        target_length = _path_length(list(target_points))
        if old_length <= 1e-8 or target_length <= 1e-8:
            continue
        new_points = _fit_path_length(old_points, target_length)
        new_length = _path_length(new_points)
        if abs(new_length - old_length) <= 1e-5:
            continue
        anchors = _path_change_anchors(old_points, new_points, radius=36.0)
        back_bodice["outline"] = [
            list(_warp_point(_point(point), anchors))
            for point in back_bodice["outline"]
        ]
        armhole_edge["points"] = [list(point) for point in new_points]
        transformed_edges[armhole_name] = tuple(new_points)
        reconciliations.append({
            "feature": armhole_name,
            "method": "synthetic_back_armhole_to_front_derived_sleeve_cap_length",
            "target_length_mm": target_length,
            "previous_length_mm": old_length,
            "new_length_mm": new_length,
        })
    return reconciliations


def normalize_measurement_geometry(
    *,
    piece_documents: list[dict[str, Any]],
    transformed_edges: dict[str, tuple[Point, ...]],
    transformed_landmarks_by_piece: dict[str, dict[str, Point]],
    edge_definitions: dict[str, Any],
    measurements_mm: dict[str, Any] | None,
    source_types_by_view: dict[str, str] | None = None,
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
        blockers = _geometry_application_blockers(
            measurements_mm, "shoulder_width", source_types_by_view
        )
        if blockers:
            skipped.append({
                "feature": "shoulder_width",
                "measurement_name": "shoulder_width",
                "status": "not_applied",
                "reason": " ".join(blockers),
            })
            shoulder_measurement = None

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
            body_piece = piece_by_name.get(piece_name)
            if body_piece is None:
                raise ValueError(f"Missing required pattern piece '{piece_name}'.")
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

            # Apply one identical displacement field to the panel boundary and
            # all named edges so sewing paths remain attached to the outline.
            for edge_document in body_piece["edges"]:
                edge_name = edge_document["name"]
                points = [
                    _warp_point(_point(item), anchors)
                    for item in edge_document["points"]
                ]
                _store_edge(body_piece, edge_name, points, transformed_edges)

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
                method="symmetric_shoulder_anchor_adjustment_with_shared_boundary_warp",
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
        blockers = _geometry_application_blockers(
            measurements_mm, "sleeve_length", source_types_by_view
        )
        if blockers:
            skipped.append({
                "feature": "sleeve_length",
                "measurement_name": "sleeve_length",
                "status": "not_applied",
                "reason": " ".join(blockers),
            })
            sleeve_measurement = None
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
                        "measurement_path_declared": True,
                        "review_note": (
                            "The declared measurement path is the straight-line "
                            "shoulder-to-cuff-centre chord. Review the result if the "
                            "tape-measure method used a different path."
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

    # Deform the existing preview boundary only when its source-view anchors
    # actually moved. This retains the original polygon topology.
    for piece_name in ("left_sleeve", "right_sleeve"):
        sleeve_piece = piece_by_name.get(piece_name)
        if sleeve_piece is not None:
            _deform_sleeve_outline(sleeve_piece, piece_name)

    synthetic_back_reconciliations = []
    # A procedural back is an estimate, not an independent photograph. Once
    # measured front adjustments are complete, reconcile its mating shoulder
    # and sleeve-underarm paths to the front without changing chest/body scale.
    # This prevents a valid front measurement adjustment from being rolled
    # back solely because the generic back template has unrelated seam lengths.
    geometry_measurements_requested = any(
        isinstance(item, dict) and item.get("apply_to_geometry") is True
        for item in (measurements_mm or {}).values()
    )
    if (
        geometry_measurements_requested
        and source_types_by_view
        and source_types_by_view.get("back") == "synthetic_estimated"
    ):
        synthetic_back_reconciliations = _reconcile_synthetic_back_seams(
            piece_by_name=piece_by_name,
            transformed_edges=transformed_edges,
            transformed_landmarks_by_piece=transformed_landmarks_by_piece,
        )

    return {
        "method": "measurement_constrained_local_geometry_v1",
        "preserved_observed_geometry": True,
        "maximum_automatic_adjustment_ratio": _MAX_NORMALIZATION_RATIO,
        "adjustments": adjustments,
        "synthetic_back_reconciliations": synthetic_back_reconciliations,
        "skipped_constraints": skipped,
        "inference_policy": {
            "existing_profile_inferred_edges_are_adjusted_at_their_anchors": True,
            "unmeasured_hidden_edge_shapes_remain_profile_construction_estimates": True,
            "missing_required_landmarks_are_not_fabricated": True,
            "missing_required_landmarks_block_reconstruction": True,
        },
        "notes": [
            "flat_chest_width and body_length are applied by per-view affine calibration before local geometry normalization.",
            "shoulder_width and sleeve_length remain validation-only unless apply_to_geometry is explicitly true.",
            "Image provenance controls confidence and review gates; it does not disable explicitly approved physical measurement constraints.",
            "sleeve_length additionally requires an explicit straight_line_shoulder_to_cuff_center_chord measurement_path.",
            "Original physical outlines, edge paths and landmarks are retained under observed_geometry.",
            "Adjustments above the automatic bound are flagged and left unchanged rather than forcing implausible geometry.",
        ],
    }


__all__ = ["normalize_measurement_geometry"]
