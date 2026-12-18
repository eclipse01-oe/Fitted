#!/usr/bin/env bash
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BACKEND_DIR"

UUID="${MANNEQUIN_UUID:-bfe753a7-b5a4-438f-8517-48309030677c}"
PATTERN_PATH="${PATTERN_PATH:-image/test/pattern_geometry/calibrated_pattern_geometry.json}"
GARMENT_OUTPUT="${GARMENT_OUTPUT:-image/garments/fitted/image_guided_garment.obj}"
BLEND_OUTPUT="${GARMENT_BLEND_OUTPUT:-image/garments/fitted/image_guided_garment.blend}"
REPORT_OUTPUT="${GARMENT_REPORT_OUTPUT:-image/garments/fitted/image_guided_garment_assembly.json}"
FRAMES="${GARMENT_SIMULATION_FRAMES:-24}"
GRAVITY_SCALE="${GARMENT_GRAVITY_SCALE:-0.2}"
SIMULATE=0

if [[ "${1:-}" == "--simulate" ]]; then
    SIMULATE=1
elif [[ "${1:-}" == "--no-simulate" || $# -eq 0 ]]; then
    SIMULATE=0
else
    echo "Usage: bash scripts/run_image_guided_garment.sh [--simulate|--no-simulate]" >&2
    exit 2
fi

if ! command -v blender >/dev/null 2>&1; then
    echo "Blender was not found on PATH. Run this inside the FITTED development container." >&2
    exit 1
fi
if [[ ! -s "$PATTERN_PATH" ]]; then
    echo "Image-guided pattern JSON was not found: $PATTERN_PATH" >&2
    exit 1
fi

echo "==> Exporting physical mannequin for $UUID"
python -m app.mannequin.export_physical_mesh --uuid "$UUID"

BLENDER_ARGS=(
    --background
    --python app/blender/assemble_image_guided_garment.py
    --
    --mannequin "image/blender/$UUID.obj"
    --metadata "metadata/$UUID.json"
    --pattern "$PATTERN_PATH"
    --segments "models/hmr2/data/smpl_vert_seg.json"
    --output "$GARMENT_OUTPUT"
    --blend-output "$BLEND_OUTPUT"
    --report-output "$REPORT_OUTPUT"
    --frames "$FRAMES"
    --gravity-scale "$GRAVITY_SCALE"
)

if [[ "$SIMULATE" -eq 0 ]]; then
    echo "==> Building the connected sewn garment without cloth relaxation"
    BLENDER_ARGS+=(--no-simulate)
else
    echo "==> Running experimental cloth relaxation on the connected garment ($FRAMES frames, gravity scale $GRAVITY_SCALE)"
fi

rm -f -- "$GARMENT_OUTPUT" "$BLEND_OUTPUT" "$REPORT_OUTPUT"
blender "${BLENDER_ARGS[@]}"

if [[ ! -s "$GARMENT_OUTPUT" ]]; then
    echo "Blender did not produce the expected garment OBJ: $GARMENT_OUTPUT" >&2
    exit 1
fi

VALIDATOR_ARGS=(
    --obj "$GARMENT_OUTPUT"
    --report "$REPORT_OUTPUT"
)
if [[ "$SIMULATE" -eq 1 ]]; then
    VALIDATOR_ARGS+=(--require-simulation)
fi

echo "==> Validating image-guided garment OBJ and assembly report"
python scripts/validate_image_guided_garment.py "${VALIDATOR_ARGS[@]}"

echo "==> Image-guided 3D garment build complete"
