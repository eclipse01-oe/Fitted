"""Build four measurement-driven T-shirt pattern panels and sewing correspondences.

All pattern coordinates are millimetres. Missing construction measurements are
estimated from the normalized garment silhouette and reported as inferred.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import shutil

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def _measurement(items, name, default=None):
    item = next((x for x in items if x.get("name") == name), None)
    if item is None:
        return default, "inferred"
    value = float(item["value"])
    unit = item.get("unit", "mm")
    factor = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported unit {unit!r} for {name}.")
    return value * factor, item.get("source", "provided")


def _point(view, name, required=True):
    value = view.landmarks.get(name)
    if value is None:
        if required:
            raise ValueError(f"Normalized {view.view} landmarks are missing {name!r}.")
        return None
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{view.view}.{name} must be a finite 2D point.")
    return point


def _image_span_mm(view, x0, x1, pixels_per_mm, multiplier=1.0, fallback=280.0):
    mask = view.image_rgba[:, :, 3] > 0
    x = int(np.clip(round((x0 + x1) * 0.5), 0, mask.shape[1] - 1))
    rows = np.flatnonzero(mask[:, x])
    if len(rows) < 2:
        return fallback, "inferred_default"
    span = float(rows[-1] - rows[0] + 1) / max(pixels_per_mm, 1e-8) * multiplier
    return float(np.clip(span, 180.0, 420.0)), "normalized_image_silhouette"




def _mask_row_span_mm(view, y_px, pixels_per_mm):
    """Measure the garment silhouette width at one common horizontal row."""
    mask = view.image_rgba[:, :, 3] > 0
    target = int(np.clip(round(float(y_px)), 0, mask.shape[0] - 1))
    candidates = [target]
    for offset in range(1, 8):
        candidates.extend((target - offset, target + offset))
    for row in candidates:
        if 0 <= row < mask.shape[0]:
            xs = np.flatnonzero(mask[row])
            if len(xs) >= 2:
                return float(xs[-1] - xs[0] + 1) / max(pixels_per_mm, 1e-8)
    return None


def _mask_neckline_dimensions(view, pixels_per_mm, center_x_px):
    """Read the front neckline opening directly from the normalized alpha mask."""
    mask = view.image_rgba[:, :, 3] > 0
    center = int(np.clip(round(float(center_x_px)), 1, mask.shape[1] - 2))
    max_gap = 0
    for row in range(min(240, mask.shape[0])):
        left = np.flatnonzero(mask[row, :center])
        right = np.flatnonzero(mask[row, center + 1:]) + center + 1
        if len(left) and len(right):
            max_gap = max(max_gap, int(right[0] - left[-1] - 1))
    depth_px = None
    for row in range(min(300, mask.shape[0])):
        if mask[row, center]:
            depth_px = row
            break
    if max_gap < 40 or depth_px is None:
        return None, None
    scale = max(float(pixels_per_mm), 1e-8)
    return float(max_gap) / scale, float(depth_px) / scale


def _polyline_length(points):
    p = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _make_bodice(name, *, width_mm, length_mm, shoulder_width_mm,
                  neck_width_mm, neck_depth_mm, armhole_drop_mm,
                  waist_width_mm, hem_width_mm, front):
    nu = 25
    armhole_t = float(np.clip(armhole_drop_mm / length_mm, 0.12, 0.45))
    # Seventeen ordered armhole samples match each half of the sleeve cap.
    row_t = sorted(set(
        [float(x) for x in np.linspace(0.0, armhole_t, 17)]
        + [float(x) for x in np.linspace(armhole_t, 1.0, 17)]
        + [0.68]
    ))
    shoulder_half = shoulder_width_mm * 0.5
    chest_half = width_mm * 0.5
    waist_half = waist_width_mm * 0.5
    hem_half = hem_width_mm * 0.5
    neck_half = min(neck_width_mm * 0.5, shoulder_half * 0.48)
    armhole_t = min(row_t, key=lambda t: abs(t - armhole_drop_mm / length_mm))
    armhole_row = row_t.index(armhole_t)

    vertices = []
    for t in row_t:
        for column in range(nu):
            u = -1.0 + 2.0 * column / (nu - 1)
            x_at_shoulder = u * shoulder_half
            if abs(x_at_shoulder) < neck_half:
                curve = max(0.0, 1.0 - (x_at_shoulder / max(neck_half, 1e-6)) ** 2)
                top_y = neck_depth_mm * np.sqrt(curve)
            else:
                top_y = 0.0
            y = top_y + t * (length_mm - top_y)
            width_half = float(np.interp(
                y,
                [0.0, armhole_drop_mm, length_mm * 0.68, length_mm],
                [shoulder_half, chest_half, waist_half, hem_half],
            ))
            x = u * width_half
            vertices.append([x, y])

    faces = []
    for row in range(len(row_t) - 1):
        for col in range(nu - 1):
            a = row * nu + col
            b = a + 1
            c = (row + 1) * nu + col + 1
            d = (row + 1) * nu + col
            faces.extend([[a, b, c], [a, c, d]])

    left_edge = [r * nu for r in range(len(row_t))]
    right_edge = [r * nu + nu - 1 for r in range(len(row_t))]
    shoulder_left_end = int(round((1.0 - neck_half / shoulder_half) * 0.5 * (nu - 1)))
    shoulder_right_start = (nu - 1) - shoulder_left_end
    shoulder_left = list(range(shoulder_left_end, -1, -1))
    shoulder_right = list(range(shoulder_right_start, nu))
    return {
        "name": name,
        "vertices_mm": vertices,
        "faces": faces,
        "nu": nu,
        "rows": len(row_t),
        "row_t": row_t,
        "armhole_row": armhole_row,
        "armhole_left": left_edge[:armhole_row + 1],
        "armhole_right": right_edge[:armhole_row + 1],
        "side_left": left_edge[armhole_row:],
        "side_right": right_edge[armhole_row:],
        "shoulder_left": shoulder_left,
        "shoulder_right": shoulder_right,
        "measurements_mm": {
            "chest_flat_width": width_mm,
            "shoulder_width": shoulder_width_mm,
            "body_length": length_mm,
            "neck_width": neck_width_mm,
            "neck_depth": neck_depth_mm,
            "armhole_drop": armhole_drop_mm,
            "waist_flat_width": waist_width_mm,
            "hem_flat_width": hem_width_mm,
        },
    }


def _arc_length(points):
    return _polyline_length(points)


def _cap_half(half_width, height, exponent, side, samples=201):
    t = np.linspace(0.0, 1.0, samples)
    if side == "left":
        x = -half_width * (1.0 - t)
        y = height * (1.0 - np.power(t, exponent))
    else:
        x = half_width * t
        y = height * np.power(t, exponent)
    return np.column_stack((x, y))


def _solve_cap_exponent(half_width, height, target_length, side):
    minimum = float(np.hypot(half_width, height))
    maximum = float(half_width + height)
    target = float(np.clip(target_length, minimum + 1e-3, maximum - 1e-3))
    lo, hi = 1.0, 20.0
    for _ in range(60):
        mid = (lo + hi) * 0.5
        length = _arc_length(_cap_half(half_width, height, mid, side))
        if length < target:
            lo = mid
        else:
            hi = mid
    exponent = (lo + hi) * 0.5
    return _cap_half(half_width, height, exponent, side, samples=17), exponent


def _make_sleeve(name, front_armhole_length, back_armhole_length,
                 sleeve_length_mm, bicep_flat_width_mm, cuff_flat_width_mm):
    half_width = bicep_flat_width_mm * 0.5
    height = max(65.0, min(180.0, max(front_armhole_length, back_armhole_length) - half_width + 35.0))
    # Keep the cap's endpoints at the same underarm level and its centre at
    # one apex while independently matching front/back armhole seam lengths.
    while min(front_armhole_length, back_armhole_length) < np.hypot(half_width, height):
        height *= 0.82
        if height < 20:
            half_width *= 0.82
            height = 25.0
    while max(front_armhole_length, back_armhole_length) > half_width + height:
        height += 10.0
        if height > 260:
            raise ValueError("Sleeve cap cannot match the measured armhole seam lengths.")
    left_cap, left_exp = _solve_cap_exponent(
        half_width, height, front_armhole_length, "left"
    )
    right_cap, right_exp = _solve_cap_exponent(
        half_width, height, back_armhole_length, "right"
    )
    cap = np.vstack((left_cap, right_cap[1:]))
    nu = len(cap)
    nv = 20
    cuff_half = cuff_flat_width_mm * 0.5
    vertices = []
    for row in range(nv):
        v = row / (nv - 1)
        for col in range(nu):
            u = col / (nu - 1)
            top = cap[col]
            bottom = np.asarray([(2.0 * u - 1.0) * cuff_half, sleeve_length_mm])
            point = top * (1.0 - v) + bottom * v
            vertices.append(point.tolist())
    faces = []
    for row in range(nv - 1):
        for col in range(nu - 1):
            a = row * nu + col
            faces.extend([[a, a + 1, a + nu + 1], [a, a + nu + 1, a + nu]])
    return {
        "name": name,
        "vertices_mm": vertices,
        "faces": faces,
        "nu": nu,
        "rows": nv,
        "cap_edge": list(range(nu)),
        "underarm_left": [r * nu for r in range(nv)],
        "underarm_right": [r * nu + nu - 1 for r in range(nv)],
        "measurements_mm": {
            "sleeve_length": sleeve_length_mm,
            "bicep_flat_width_inferred": bicep_flat_width_mm,
            "cuff_flat_width_inferred": cuff_flat_width_mm,
            "front_cap_seam": _arc_length(left_cap),
            "back_cap_seam": _arc_length(right_cap),
            "front_cap_exponent": left_exp,
            "back_cap_exponent": right_exp,
            "cap_height": height,
        },
    }


def _resample_indices(indices, count, vertices):
    values = np.asarray(indices, dtype=np.int64)
    if len(values) == count:
        return values.tolist()
    points = np.asarray(vertices, dtype=np.float64)[values]
    lengths = np.concatenate(([0.0], np.cumsum(
        np.linalg.norm(np.diff(points, axis=0), axis=1)
    )))
    if lengths[-1] <= 1e-8:
        raise ValueError("Cannot resample a zero-length sewing boundary.")
    targets = np.linspace(0.0, lengths[-1], count)
    chosen = [int(values[int(np.argmin(np.abs(lengths - target)))]) for target in targets]
    return chosen


def _load_normalized_views(output_dir, checkpoint, normalized_cache_dir, input_path):
    cache = Path(normalized_cache_dir) if normalized_cache_dir else None
    if cache is not None:
        front_path = cache / "front-normalized.png"
        back_path = cache / "back-normalized.png"
        landmarks_path = cache / "normalized-landmarks.json"
        if front_path.is_file() and back_path.is_file() and landmarks_path.is_file():
            front_rgba = cv2.imread(str(front_path), cv2.IMREAD_UNCHANGED)
            back_rgba = cv2.imread(str(back_path), cv2.IMREAD_UNCHANGED)
            if (front_rgba is not None and back_rgba is not None
                    and front_rgba.ndim == 3 and back_rgba.ndim == 3
                    and front_rgba.shape[2] == 4 and back_rgba.shape[2] == 4):
                landmarks = json.loads(landmarks_path.read_text(encoding="utf-8"))
                front = SimpleNamespace(view="front", image_rgba=front_rgba,
                                        landmarks=landmarks["front"])
                back = SimpleNamespace(view="back", image_rgba=back_rgba,
                                       landmarks=landmarks["back"])
                shutil.copy2(front_path, output_dir / "front-normalized.png")
                shutil.copy2(back_path, output_dir / "back-normalized.png")
                (output_dir / "normalized-landmarks.json").write_text(
                    json.dumps(landmarks, indent=2) + "\n", encoding="utf-8"
                )
                return front, back, "reused_committed_normalization"
    # Fallback: regenerate normalization when no committed cache is available.
    from app.garment.utils.garmentiq_landmark_detector import GarmentIQLandmarkDetector
    from app.garment.utils.preprocess_garment_image import PreprocessGarmentImage
    detector = GarmentIQLandmarkDetector(model_path=checkpoint, device="cpu")
    preprocessor = PreprocessGarmentImage(
        detector, target_pixels_per_mm=1.0, cloth_category="upper"
    )
    garment = preprocessor.process(input_path)
    cv2.imwrite(str(output_dir / "front-normalized.png"),
                cv2.cvtColor(garment.front.image_rgba, cv2.COLOR_RGBA2BGRA))
    cv2.imwrite(str(output_dir / "back-normalized.png"),
                cv2.cvtColor(garment.back.image_rgba, cv2.COLOR_RGBA2BGRA))
    landmarks = {
        name: {key: [float(p[0]), float(p[1])] for key, p in view.landmarks.items()}
        for name, view in (("front", garment.front), ("back", garment.back))
    }
    (output_dir / "normalized-landmarks.json").write_text(
        json.dumps(landmarks, indent=2) + "\n", encoding="utf-8"
    )
    return garment.front, garment.back, "fresh_hrnet_preprocessing"


def _build_pattern(input_path, output_dir, checkpoint, normalized_cache_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    front, back, normalization_source = _load_normalized_views(
        output_dir, checkpoint, normalized_cache_dir, input_path
    )
    landmark_report = {
        "front": {key: [float(p[0]), float(p[1])] for key, p in front.landmarks.items()},
        "back": {key: [float(p[0]), float(p[1])] for key, p in back.landmarks.items()},
    }

    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    finished = data.get("measurements", {}).get("finished_garment", [])
    body = data.get("measurements", {}).get("body", [])
    chest_flat, chest_source = _measurement(finished, "flat_chest_width")
    if chest_flat is None:
        chest_circ, chest_source = _measurement(finished, "chest_circumference")
        if chest_circ is None:
            raise ValueError("A finished flat chest width or circumference is required.")
        chest_flat = chest_circ * 0.5
    shoulder_width, shoulder_source = _measurement(finished, "shoulder_width")
    body_length, length_source = _measurement(finished, "body_length")
    sleeve_length, sleeve_source = _measurement(finished, "sleeve_length")
    if None in (shoulder_width, body_length, sleeve_length):
        raise ValueError("Shoulder width, body length and sleeve length are required.")

    shoulder_l = _point(front, "shoulder_l")
    shoulder_r = _point(front, "shoulder_r")
    armpit_l = _point(front, "armpit_l")
    armpit_r = _point(front, "armpit_r")
    # The input profile explicitly defines the front armpit-to-armpit span as
    # the horizontal scale reference. Shoulder width is a pattern constraint,
    # never the image pixel-to-mm scale anchor.
    chest_pixel_span = float(np.linalg.norm(armpit_r - armpit_l))
    px_per_mm = chest_pixel_span / chest_flat
    if px_per_mm <= 0:
        raise ValueError("Front armpit span scale reference is degenerate.")

    collar_l = _point(front, "collar_l")
    collar_r = _point(front, "collar_r")
    landmark_neck_width = float(np.linalg.norm(collar_r - collar_l)) / px_per_mm
    shoulder_y = float((shoulder_l[1] + shoulder_r[1]) * 0.5)
    neck_center = _point(front, "collar_center_inner", required=False)
    landmark_neck_depth = (
        max(20.0, float(neck_center[1] - shoulder_y) / px_per_mm)
        if neck_center is not None else 65.0
    )
    mask_neck_width, mask_neck_depth = _mask_neckline_dimensions(
        front, px_per_mm, float((collar_l[0] + collar_r[0]) * 0.5)
    )
    neck_width = mask_neck_width if mask_neck_width is not None else landmark_neck_width
    neck_depth = mask_neck_depth if mask_neck_depth is not None else landmark_neck_depth
    neck_source = "normalized_front_alpha_neckline" if mask_neck_width is not None else "normalized_landmarks"
    back_neck_depth = max(12.0, neck_depth * 0.28)
    armhole_drop = float(np.mean([armpit_l[1], armpit_r[1]]) - shoulder_y) / px_per_mm
    armhole_drop = float(np.clip(armhole_drop, 120.0, 240.0))

    waist_points = [_point(front, n, required=False) for n in ("side_seam_l_mid", "side_seam_r_mid")]
    if all(p is not None for p in waist_points):
        # The two detected side-seam landmarks can sit at different heights.
        # Measure both silhouette edges at their shared mean Y instead of
        # subtracting their X coordinates as if they were horizontally aligned.
        waist_y = float(np.mean([p[1] for p in waist_points]))
        waist_span = _mask_row_span_mm(front, waist_y, px_per_mm)
        if waist_span is not None:
            waist_flat = waist_span
            waist_source = "normalized_silhouette_common_waist_row"
        else:
            waist_flat = float(abs(waist_points[1][0] - waist_points[0][0])) / px_per_mm
            waist_source = "normalized_landmark_x_fallback"
        waist_flat = float(np.clip(waist_flat, chest_flat * 0.78, chest_flat * 1.08))
    else:
        body_waist, _ = _measurement(body, "waist_circumference", 840.0)
        waist_flat = float(np.clip((body_waist + 100.0) * 0.5, chest_flat * 0.72, chest_flat * 1.08))
        waist_source = "body_measurement_plus_50mm_ease_each_half_inferred"

    hem_points = [_point(front, n, required=False) for n in ("hem_l_corner", "hem_r_corner")]
    if all(p is not None for p in hem_points):
        hem_flat = float(abs(hem_points[1][0] - hem_points[0][0])) / px_per_mm
        hem_flat = float(np.clip(hem_flat, chest_flat * 0.78, chest_flat * 1.08))
        hem_source = "normalized_image_landmarks"
    else:
        hem_flat, hem_source = chest_flat * 0.96, "inferred_ratio"

    sleeve_bicep, bicep_source = _image_span_mm(
        front, float(shoulder_l[0]), float(_point(front, "cuff_l_center")[0]),
        px_per_mm, multiplier=1.0, fallback=230.0
    )
    cuff_point = _point(front, "cuff_l_center")
    sleeve_cuff, cuff_source = _image_span_mm(
        front, float(cuff_point[0]) - 3, float(cuff_point[0]) + 3,
        px_per_mm, multiplier=1.0, fallback=190.0
    )
    sleeve_bicep = float(np.clip(sleeve_bicep, 200.0, 320.0))
    sleeve_cuff = float(np.clip(sleeve_cuff, 190.0, 280.0))

    front_pattern = _make_bodice(
        "front_bodice", width_mm=chest_flat, length_mm=body_length,
        shoulder_width_mm=shoulder_width, neck_width_mm=neck_width,
        neck_depth_mm=neck_depth, armhole_drop_mm=armhole_drop,
        waist_width_mm=waist_flat, hem_width_mm=hem_flat, front=True,
    )
    back_pattern = _make_bodice(
        "back_bodice", width_mm=chest_flat, length_mm=body_length,
        shoulder_width_mm=shoulder_width, neck_width_mm=neck_width,
        neck_depth_mm=back_neck_depth, armhole_drop_mm=armhole_drop,
        waist_width_mm=waist_flat, hem_width_mm=hem_flat, front=False,
    )
    nu = front_pattern["nu"]
    arm_row = front_pattern["armhole_row"]
    front_left_arm = [r * nu for r in range(arm_row + 1)]
    front_right_arm = [r * nu + nu - 1 for r in range(arm_row + 1)]
    back_left_arm = [r * nu for r in range(arm_row + 1)]
    back_right_arm = [r * nu + nu - 1 for r in range(arm_row + 1)]
    front_v = np.asarray(front_pattern["vertices_mm"], dtype=np.float64)
    back_v = np.asarray(back_pattern["vertices_mm"], dtype=np.float64)
    front_arm_len = _polyline_length(front_v[front_left_arm])
    back_arm_len = _polyline_length(back_v[back_right_arm])

    sleeve_left = _make_sleeve(
        "left_sleeve", front_arm_len, back_arm_len,
        sleeve_length, sleeve_bicep, sleeve_cuff,
    )
    sleeve_right = _make_sleeve(
        "right_sleeve", front_arm_len, back_arm_len,
        sleeve_length, sleeve_bicep, sleeve_cuff,
    )

    panels = [front_pattern, back_pattern, sleeve_left, sleeve_right]

    # Export exact pattern-vertex provenance for schema-declared landmarks.
    # This avoids projecting image landmarks into each panel's bounding box at
    # registration time, especially for sleeves whose local coordinates differ
    # from the full-shirt image coordinate system.
    for bodice in (front_pattern, back_pattern):
        nu = int(bodice["nu"])
        last_row = int(bodice["rows"]) - 1
        arm_row = int(bodice["armhole_row"])
        left_neck_join = int(bodice["shoulder_left"][0])
        right_neck_join = int(bodice["shoulder_right"][0])
        middle_row = min(last_row, max(arm_row, (arm_row + last_row) // 2))
        bodice["landmark_vertex_indices"] = {
            "shoulder_l": 0,
            "shoulder_r": nu - 1,
            "armpit_l": arm_row * nu,
            "armpit_r": arm_row * nu + nu - 1,
            "collar_l": left_neck_join,
            "collar_r": right_neck_join,
            "collar_center_inner": nu // 2,
            "side_seam_l_mid": middle_row * nu,
            "side_seam_r_mid": middle_row * nu + nu - 1,
            "hem_center": last_row * nu + nu // 2,
        }
    for sleeve in (sleeve_left, sleeve_right):
        nu = int(sleeve["nu"])
        last_row = int(sleeve["rows"]) - 1
        apex = nu // 2
        sleeve["landmark_vertex_indices"] = {
            "shoulder_l": apex,
            "shoulder_r": apex,
            "sleeve_l_inner_edge": 0,
            "sleeve_r_inner_edge": nu - 1,
            "sleeve_l_outer_edge_mid": apex,
            "sleeve_r_outer_edge_mid": apex,
            "cuff_l_center": last_row * nu + apex,
            "cuff_r_center": last_row * nu + apex,
        }

    panel_by_name = {panel["name"]: panel for panel in panels}
    offsets = {}
    cursor = 0
    for panel in panels:
        offsets[panel["name"]] = cursor
        cursor += len(panel["vertices_mm"])

    def global_ids(panel_name, ids):
        return [offsets[panel_name] + int(i) for i in ids]

    seams = []
    def add_seam(name, first_panel, first_ids, second_panel, second_ids):
        count = min(len(first_ids), len(second_ids))
        a = _resample_indices(first_ids, count, panel_by_name[first_panel]["vertices_mm"])
        b = _resample_indices(second_ids, count, panel_by_name[second_panel]["vertices_mm"])
        pairs = [[offsets[first_panel] + int(x), offsets[second_panel] + int(y)]
                 for x, y in zip(a, b)]
        seams.append({"name": name, "pairs": pairs})

    # Back is reflected into the same garment coordinate frame, so image-left
    # front boundaries pair with image-right back boundaries.
    add_seam("left_shoulder", "front_bodice", front_pattern["shoulder_left"],
             "back_bodice", back_pattern["shoulder_right"])
    add_seam("right_shoulder", "front_bodice", front_pattern["shoulder_right"],
             "back_bodice", back_pattern["shoulder_left"])
    add_seam("left_side", "front_bodice", front_pattern["side_left"],
             "back_bodice", back_pattern["side_right"])
    add_seam("right_side", "front_bodice", front_pattern["side_right"],
             "back_bodice", back_pattern["side_left"])

    arm_left = list(reversed(front_left_arm))
    arm_right = front_right_arm
    back_arm_left = list(reversed(back_right_arm))
    back_arm_right = back_left_arm
    cap_left = sleeve_left["cap_edge"][:len(sleeve_left["cap_edge"]) // 2 + 1]
    cap_right = sleeve_left["cap_edge"][len(sleeve_left["cap_edge"]) // 2:]
    add_seam("left_armhole_front", "front_bodice", arm_left,
             "left_sleeve", cap_left)
    add_seam("left_armhole_back", "back_bodice", back_arm_left,
             "left_sleeve", list(reversed(cap_right)))
    add_seam("right_armhole_front", "front_bodice", arm_right,
             "right_sleeve", cap_right)
    add_seam("right_armhole_back", "back_bodice", back_arm_right,
             "right_sleeve", list(reversed(cap_left)))

    for sleeve_name, sleeve in (("left_sleeve", sleeve_left), ("right_sleeve", sleeve_right)):
        add_seam(f"{sleeve_name}_underarm", sleeve_name, sleeve["underarm_left"],
                 sleeve_name, sleeve["underarm_right"])

    # Flatten panel-local vertex arrays into one index space.
    flat_vertices, flat_faces = [], []
    for panel in panels:
        offset = offsets[panel["name"]]
        flat_vertices.extend(panel["vertices_mm"])
        flat_faces.extend([[offset + int(i) for i in face] for face in panel["faces"]])

    body_chest, body_chest_source = _measurement(body, "chest_circumference", None)
    finished_chest = chest_flat * 2.0
    chest_ease = (finished_chest - body_chest) if body_chest is not None else None

    image_to_pattern = {}
    for view_name, view_data in (("front", front), ("back", back)):
        view_armpit_l = _point(view_data, "armpit_l")
        view_armpit_r = _point(view_data, "armpit_r")
        view_shoulder_l = _point(view_data, "shoulder_l")
        view_shoulder_r = _point(view_data, "shoulder_r")
        view_scale = float(np.linalg.norm(view_armpit_r - view_armpit_l)) / chest_flat
        if view_scale <= 0:
            raise ValueError(f"{view_name} image-to-pattern scale is degenerate.")
        image_to_pattern[view_name] = {
            "origin_px": [
                float((view_armpit_l[0] + view_armpit_r[0]) * 0.5),
                float((view_shoulder_l[1] + view_shoulder_r[1]) * 0.5),
            ],
            "pixels_per_mm": view_scale,
            "axis_convention": "pattern_x_right_pattern_y_down",
            "method": "measured_underarm_span_and_shoulder_baseline",
        }

    pattern_report = {
        "schema_version": 2,
        "units": "mm",
        "garment_id": data.get("garment_id"),
        "profile_name": data.get("profile_name"),
        "normalization_source": normalization_source,
        "normalized_landmarks": landmark_report,
        "image_to_pattern": image_to_pattern,
        "panel_count": 4,
        "panels": panels,
        "vertices_mm": flat_vertices,
        "faces": flat_faces,
        "seams": seams,
        "measurement_sources": {
            "flat_chest_width": chest_source,
            "shoulder_width": shoulder_source,
            "body_length": length_source,
            "sleeve_length": sleeve_source,
            "waist_width": waist_source,
            "hem_width": hem_source,
            "bicep_width": bicep_source,
            "cuff_width": cuff_source,
            "neckline": neck_source,
            "back_neck_depth": "synthetic_back_ratio",
            "body_chest_circumference": body_chest_source,
            "image_scale": "front_armpit_span_to_finished_flat_chest_width",
        },
        "derived_measurements_mm": {
            "flat_chest_width": chest_flat,
            "body_chest_circumference": body_chest,
            "finished_chest_circumference": finished_chest,
            "chest_ease": chest_ease,
            "image_pixels_per_mm": px_per_mm,
            "shoulder_width": shoulder_width,
            "body_length": body_length,
            "sleeve_length": sleeve_length,
            "neck_width": neck_width,
            "front_neck_depth": neck_depth,
            "back_neck_depth": back_neck_depth,
            "armhole_drop": armhole_drop,
            "waist_flat_width": waist_flat,
            "hem_flat_width": hem_flat,
            "sleeve_bicep_flat_width": sleeve_bicep,
            "sleeve_cuff_flat_width": sleeve_cuff,
            "front_armhole_seam_length": front_arm_len,
            "back_armhole_seam_length": back_arm_len,
        },
        "warnings": [
            "Sleeve bicep and cuff widths are inferred from the normalized front silhouette; compare with the profile baseline.",
            "Waist width is measured from both silhouette edges at a shared horizontal row, avoiding vertically mismatched landmark subtraction.",
            "Hem width is image-derived or estimated; verify against the physical garment.",
            "Body chest circumference may be an assumed sample value; finished chest ease is reported rather than silently applied.",
            "The back image is synthetic in the current input, so back neckline depth uses a conservative front-depth ratio.",
            "Front neckline width and depth are measured from the normalized alpha opening when available.",
            "Neckband, hem turn-up, cuff turn-up and seam allowances are not yet included.",
        ],
        "pattern_is_measurement_driven": True,
        "pattern_dimensions_preserved_by_simulation": False,
    }
    (output_dir / "four-panel-pattern.json").write_text(
        json.dumps(pattern_report, indent=2) + "\n", encoding="utf-8"
    )

    preview = np.full((1300, 1800, 3), 248, dtype=np.uint8)
    colours = [(80, 140, 230), (80, 190, 110), (210, 130, 70), (180, 90, 190)]
    placements = [(100, 100), (850, 100), (250, 850), (1050, 850)]
    for panel, colour, (ox, oy) in zip(panels, colours, placements):
        points = np.asarray(panel["vertices_mm"], dtype=np.float64)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        scale = min(550.0 / max(x1 - x0, 1), 650.0 / max(y1 - y0, 1))
        projected = np.rint((points - [x0, y0]) * scale + [ox, oy]).astype(np.int32)
        for face in panel["faces"]:
            cv2.polylines(preview, [projected[np.asarray(face)].reshape(-1, 1, 2)],
                          True, colour, 1, cv2.LINE_AA)
        cv2.putText(preview, panel["name"], (ox, oy - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.imwrite(str(output_dir / "four-panel-pattern-preview.png"), preview)
    return pattern_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=BACKEND / "app/models/garmentiq/hrnet.pth")
    parser.add_argument("--normalized-cache-dir", type=Path, default=BACKEND / "image/test/two-panel-sewing")
    parser.add_argument("--mannequin-obj", type=Path, required=True)
    parser.add_argument("--mannequin-metadata", type=Path, required=True)
    parser.add_argument("--blender-script", type=Path, required=True)
    args = parser.parse_args()
    report = _build_pattern(args.input, args.output_dir, args.checkpoint, args.normalized_cache_dir)
    command = [
        "blender", "--background", "--python", str(args.blender_script), "--",
        str(args.output_dir / "four-panel-pattern.json"),
        str(args.mannequin_obj), str(args.mannequin_metadata), str(args.output_dir),
    ]
    print("Running Blender cloth sewing and drape:", " ".join(command))
    subprocess.run(command, check=True)
    print(json.dumps({
        "pattern_panels": len(report["panels"]),
        "sewing_boundaries": len(report["seams"]),
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
