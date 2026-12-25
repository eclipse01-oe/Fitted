#!/usr/bin/env bash
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BACKEND_DIR"

UUID="${MANNEQUIN_UUID:-bfe753a7-b5a4-438f-8517-48309030677c}"
PATTERN_PATH="${MEASUREMENT_PATTERN_PATH:-image/test/measurement_pattern/mens_xl_oversized_drop_shoulder_tshirt_pattern.json}"
OUTPUT_BASE="${MEASUREMENT_GARMENT_OUTPUT_BASE:-image/garments/fitted/mens_xl_oversized_drop_shoulder_tshirt}"

if ! command -v blender >/dev/null 2>&1; then
    echo "Blender was not found on PATH." >&2
    exit 1
fi

if [[ ! -s "$PATTERN_PATH" ]]; then
    echo "Measurement pattern not found: $PATTERN_PATH" >&2
    echo "Run scripts/build_measurement_pattern.py first." >&2
    exit 1
fi

# A stale preview or mesh from a prior run must never satisfy validation.
rm -f -- "${OUTPUT_BASE}.obj" "${OUTPUT_BASE}.blend" "${OUTPUT_BASE}.png" "${OUTPUT_BASE}.assembly.json"
rm -f -- "${OUTPUT_BASE}_draped.obj" "${OUTPUT_BASE}_draped.blend" "${OUTPUT_BASE}_draped.png" "${OUTPUT_BASE}_draped.assembly.json"

echo "==> Exporting physical mannequin $UUID"
python -m app.mannequin.export_physical_mesh --uuid "$UUID"

echo "==> Building 3D garment from measurement profile"
FRAMES="${MEASUREMENT_SIMULATION_FRAMES:-24}"
GRAVITY_SCALE="${MEASUREMENT_GRAVITY_SCALE:-0.2}"
SIMULATION_ARGS=()
if [[ "${MEASUREMENT_SIMULATE:-0}" != "1" ]]; then
    SIMULATION_ARGS+=(--no-simulate)
fi
RENDER_ARGS=()
if [[ "${MEASUREMENT_RENDER_MANNEQUIN:-0}" == "1" ]]; then
    RENDER_ARGS+=(--render-mannequin)
fi

blender --background --python app/blender/assemble_mens_xl_shirt.py -- \
    --mannequin "image/blender/$UUID.obj" \
    --metadata "metadata/$UUID.json" \
    --pattern "$PATTERN_PATH" \
    --segments "models/hmr2/data/smpl_vert_seg.json" \
    --output "${OUTPUT_BASE}.obj" \
    --blend-output "${OUTPUT_BASE}.blend" \
    --report "${OUTPUT_BASE}.assembly.json" \
    --render "${OUTPUT_BASE}.png" \
    --frames "$FRAMES" \
    --gravity-scale "$GRAVITY_SCALE" \
    "${SIMULATION_ARGS[@]}" \
    "${RENDER_ARGS[@]}"


python - "$PATTERN_PATH" "$OUTPUT_BASE" <<'PY'
import json
import sys
from pathlib import Path

pattern_path = Path(sys.argv[1])
base = Path(sys.argv[2])
pattern = json.loads(pattern_path.read_text(encoding="utf-8"))
expected_profile = pattern["profile_name"]

report_path = Path(str(base) + ".assembly.json")
if not report_path.is_file():
    raise SystemExit(f"Missing assembly report: {report_path}")
report = json.loads(report_path.read_text(encoding="utf-8"))
if report.get("profile_name") != expected_profile:
    raise SystemExit(f"Profile mismatch in {report_path}")
if report.get("vertices", 0) < 100 or report.get("faces", 0) < 100:
    raise SystemExit(f"Garment mesh is unexpectedly small in {report_path}")
if len(report.get("seams", [])) != 10:
    raise SystemExit(f"Expected ten constructed seams in {report_path}")
worst_gap = max(
    (item["max_gap_mm"] for item in report["seams"]),
    default=0.0,
)
if worst_gap > report.get("seam_gap_tolerance_mm", 2.0):
    raise SystemExit(
        f"Seam gap {worst_gap:.2f} mm exceeds tolerance in {report_path}"
    )
if report.get("fit_status") != "height_matched_prototype":
    print(
        "WARNING: mannequin/profile height mismatch: "
        f"mannequin={report.get('mannequin_height_cm')} cm, "
        f"profile={report.get('pattern_body_height_cm')} cm. "
        "Do not interpret this output as a validated size-specific fit."
    )
for output_key in ("obj", "blend", "render"):
    output_path = Path(report["outputs"][output_key])
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise SystemExit(f"Missing {output_key} output: {output_path}")

from PIL import Image
import numpy as np

render_path = Path(report["outputs"]["render"])
pixels = np.asarray(Image.open(render_path).convert("RGB"), dtype=np.int16)
background = pixels[0, 0]
changed = np.max(np.abs(pixels - background), axis=2) > 18
changed_fraction = float(changed.mean())
unique_colors = int(len(np.unique(pixels.reshape(-1, 3), axis=0)))
if changed_fraction < 0.03 or unique_colors < 20:
    raise SystemExit(
        "Garment render appears blank or out of frame: "
        f"changed_pixels={changed_fraction:.1%}, unique_colors={unique_colors}."
    )
print(
    f"Render content check passed: {changed_fraction:.1%} non-background pixels, "
    f"{unique_colors} colors."
)
print(
    f"Validated {report_path.name}: {report['vertices']} vertices, "
    f"{report['faces']} faces, worst seam gap {worst_gap:.3f} mm."
)
PY

echo "Measurement-driven 3D garment outputs:"
printf '  %s\n' "${OUTPUT_BASE}.obj" "${OUTPUT_BASE}.blend" "${OUTPUT_BASE}.png"
echo "The saved .blend retains cloth and sewing springs. Automatic relaxation is disabled until this profile's body placement is reviewed."
