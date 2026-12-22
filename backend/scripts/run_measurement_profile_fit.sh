#!/usr/bin/env bash
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BACKEND_DIR"

UUID="${MANNEQUIN_UUID:-bfe753a7-b5a4-438f-8517-48309030677c}"
PATTERN_PATH="${MEASUREMENT_PATTERN_PATH:-image/test/measurement_pattern/mens_xl_oversized_drop_shoulder_tshirt_pattern.json}"
OUTPUT_BASE="${MEASUREMENT_GARMENT_OUTPUT_BASE:-image/garments/fitted/mens_xl_oversized_drop_shoulder_tshirt}"
FRAMES="${MEASUREMENT_GARMENT_FRAMES:-24}"

if ! command -v blender >/dev/null 2>&1; then
    echo "Blender was not found on PATH." >&2
    exit 1
fi

if [[ ! -s "$PATTERN_PATH" ]]; then
    echo "Measurement pattern not found: $PATTERN_PATH" >&2
    echo "Run scripts/build_measurement_pattern.py first." >&2
    exit 1
fi

echo "==> Exporting physical mannequin $UUID"
python -m app.mannequin.export_physical_mesh --uuid "$UUID"

echo "==> Building initial sewn 3D garment from measurement profile"
blender --background --python app/blender/assemble_mens_xl_shirt.py -- \
    --mannequin "image/blender/$UUID.obj" \
    --metadata "metadata/$UUID.json" \
    --pattern "$PATTERN_PATH" \
    --segments "models/hmr2/data/smpl_vert_seg.json" \
    --output "${OUTPUT_BASE}.obj" \
    --blend-output "${OUTPUT_BASE}.blend" \
    --report "${OUTPUT_BASE}.assembly.json" \
    --render "${OUTPUT_BASE}.png" \
    --no-simulate

echo "==> Running separate cloth sewing and relaxation"
blender --background --python app/blender/assemble_mens_xl_shirt.py -- \
    --mannequin "image/blender/$UUID.obj" \
    --metadata "metadata/$UUID.json" \
    --pattern "$PATTERN_PATH" \
    --segments "models/hmr2/data/smpl_vert_seg.json" \
    --output "${OUTPUT_BASE}_draped.obj" \
    --blend-output "${OUTPUT_BASE}_draped.blend" \
    --report "${OUTPUT_BASE}_draped.assembly.json" \
    --render "${OUTPUT_BASE}_draped.png" \
    --frames "$FRAMES"

python - "$PATTERN_PATH" "$OUTPUT_BASE" <<'PY'
import json
import sys
from pathlib import Path

pattern_path = Path(sys.argv[1])
base = Path(sys.argv[2])
pattern = json.loads(pattern_path.read_text(encoding="utf-8"))
expected_profile = pattern["profile_name"]

for suffix in (".assembly.json", "_draped.assembly.json"):
    report_path = Path(str(base) + suffix)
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
    for output_key in ("obj", "blend", "render"):
        output_path = Path(report["outputs"][output_key])
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise SystemExit(f"Missing {output_key} output: {output_path}")
    print(
        f"Validated {report_path.name}: {report['vertices']} vertices, "
        f"{report['faces']} faces, worst seam gap {worst_gap:.3f} mm."
    )
PY

echo "Measurement-driven 3D garment outputs:"
printf '  %s\n' "${OUTPUT_BASE}.obj" "${OUTPUT_BASE}.blend" "${OUTPUT_BASE}.png"
printf '  %s\n' "${OUTPUT_BASE}_draped.obj" "${OUTPUT_BASE}_draped.blend" "${OUTPUT_BASE}_draped.png"
