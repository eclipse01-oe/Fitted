#!/usr/bin/env bash
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BACKEND_DIR"

UUID="${MANNEQUIN_UUID:-bfe753a7-b5a4-438f-8517-48309030677c}"
SIMULATE=0

if [[ "${1:-}" == "--simulate" ]]; then
    SIMULATE=1
elif [[ $# -gt 0 ]]; then
    echo "Usage: bash scripts/run_mens_xl_shirt_fit.sh [--simulate]" >&2
    exit 2
fi

GARMENT_OUTPUT="image/garments/fitted/mens_xl_shirt.obj"
if [[ "$SIMULATE" -eq 1 ]]; then
    GARMENT_OUTPUT="image/garments/fitted/mens_xl_shirt_draped.obj"
fi
BLEND_OUTPUT="${GARMENT_OUTPUT%.obj}.blend"

if ! command -v blender >/dev/null 2>&1; then
    echo "Blender was not found on PATH. Run this inside the FITTED development container." >&2
    exit 1
fi

echo "==> Running backend and Blender-script checks"
python -m unittest discover -s app/blender -p 'test_script_syntax.py'
python -m unittest app.mannequin.test_physical_mesh

echo "==> Exporting the physical mannequin for $UUID"
python -m app.mannequin.export_physical_mesh --uuid "$UUID"

BLENDER_ARGS=(
    --background
    --python app/blender/assemble_mens_xl_shirt.py
    --
    --mannequin "image/blender/$UUID.obj"
    --metadata "metadata/$UUID.json"
    --pattern "image/test/measurement_pattern/mens_xl_pattern_geometry.json"
    --segments "models/hmr2/data/smpl_vert_seg.json"
    --output "$GARMENT_OUTPUT"
)

if [[ "$SIMULATE" -eq 0 ]]; then
    echo "==> Building the initial sewn garment (simulation disabled)"
    BLENDER_ARGS+=(--no-simulate)
else
    echo "==> Running cloth sewing and relaxation simulation"
fi

# Remove previous outputs so a failed Blender run cannot accidentally pass
# validation using an OBJ or scene left over from an earlier run.
rm -f -- "$GARMENT_OUTPUT" "$BLEND_OUTPUT"

blender "${BLENDER_ARGS[@]}"

if [[ ! -s "$GARMENT_OUTPUT" ]]; then
    echo "Blender did not create the expected garment OBJ: $GARMENT_OUTPUT" >&2
    exit 1
fi

if [[ ! -s "$BLEND_OUTPUT" ]]; then
    echo "Blender did not create the expected Blender scene: $BLEND_OUTPUT" >&2
    exit 1
fi

echo "==> Validating the exported garment OBJ"
python scripts/validate_mens_xl_shirt_obj.py --obj "$GARMENT_OUTPUT"
