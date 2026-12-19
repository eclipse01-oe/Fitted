#!/usr/bin/env bash
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BACKEND_DIR"

UUID="${MANNEQUIN_UUID:-bfe753a7-b5a4-438f-8517-48309030677c}"
GARMENT_INPUT="${GARMENT_INPUT:-}"
PATTERN_PATH="${PATTERN_PATH:-}"
GARMENT_OUTPUT="${GARMENT_OUTPUT:-image/garments/fitted/image_guided_garment.obj}"
BLEND_OUTPUT="${GARMENT_BLEND_OUTPUT:-image/garments/fitted/image_guided_garment.blend}"
REPORT_OUTPUT="${GARMENT_REPORT_OUTPUT:-image/garments/fitted/image_guided_garment_assembly.json}"
FRAMES="${GARMENT_SIMULATION_FRAMES:-24}"
GRAVITY_SCALE="${GARMENT_GRAVITY_SCALE:-0.2}"
SIMULATE=1
CONFIRM_PATTERN_REVIEW=0

usage() {
    cat <<'USAGE'
Usage:
  bash scripts/run_image_guided_garment.sh [--input MANIFEST.json] [--confirm-pattern-review] [--no-simulate]

Modes:
  --input MANIFEST.json  Build the 2D pattern from the supplied front/back garment
                         images and measurements, then assemble and simulate it.
  (no --input)           Use PATTERN_PATH, or the checked-in calibrated test fixture.
  --confirm-pattern-review Confirm that the prebuilt 2D pattern was visually reviewed.
  --no-simulate           Build the placed, sewn garment without cloth relaxation.
                         Cloth sewing and draping simulation is enabled by default.

Environment:
  GARMENT_INPUT             Alternative to --input.
  GARMENT_PATTERN_OUTPUT    Generated 2D pattern JSON destination.
  GARMENT_DEBUG_OUTPUT_DIR  Image reconstruction debug-output directory.
  PATTERN_PATH              Prebuilt pattern path (only when --input is not used).
  GARMENT_SIMULATION_FRAMES Number of cloth simulation frames (default: 24).
  GARMENT_GRAVITY_SCALE     Gravity multiplier (default: 0.2).
USAGE
}

while (($#)); do
    case "$1" in
        --input)
            if [[ $# -lt 2 || -z "${2:-}" ]]; then
                echo "Error: --input requires a manifest JSON path." >&2
                usage >&2
                exit 2
            fi
            GARMENT_INPUT="$2"
            shift 2
            ;;
        --simulate)
            SIMULATE=1
            shift
            ;;
        --no-simulate)
            SIMULATE=0
            shift
            ;;
        --confirm-pattern-review)
            CONFIRM_PATTERN_REVIEW=1
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -n "$GARMENT_INPUT" && "$CONFIRM_PATTERN_REVIEW" -eq 1 ]]; then
    echo "Do not approve a pattern in the same run that generates it." >&2
    echo "Generate it first, inspect the JSON/debug images, then rerun with PATTERN_PATH and --confirm-pattern-review." >&2
    exit 2
fi

if [[ -n "$GARMENT_INPUT" ]]; then
    if [[ -n "$PATTERN_PATH" ]]; then
        echo "Error: --input/GARMENT_INPUT cannot be combined with PATTERN_PATH." >&2
        echo "The manifest must be the source of the pattern in input mode." >&2
        exit 2
    fi
    if [[ ! -s "$GARMENT_INPUT" ]]; then
        echo "Garment input manifest was not found or is empty: $GARMENT_INPUT" >&2
        exit 1
    fi

    INPUT_NAME="$(basename "${GARMENT_INPUT%.*}")"
    GENERATED_PATTERN_PATH="${GARMENT_PATTERN_OUTPUT:-image/test/garment_reconstruction/${INPUT_NAME}-pattern.json}"
    DEBUG_OUTPUT_DIR="${GARMENT_DEBUG_OUTPUT_DIR:-image/test/garment_reconstruction/${INPUT_NAME}-debug}"
    mkdir -p "$(dirname "$GENERATED_PATTERN_PATH")"

    echo "==> Building the physical 2D pattern from garment input: $GARMENT_INPUT"
    echo "    Image-view provenance and finished-garment measurements are validated before Blender assembly."
    python scripts/build_garment_pattern.py \
        --input "$GARMENT_INPUT" \
        --output "$GENERATED_PATTERN_PATH" \
        --debug-output-dir "$DEBUG_OUTPUT_DIR"
    PATTERN_PATH="$GENERATED_PATTERN_PATH"
else
    PATTERN_PATH="${PATTERN_PATH:-image/test/pattern_geometry/calibrated_pattern_geometry.json}"
    echo "==> Using prebuilt pattern geometry: $PATTERN_PATH"
fi

if [[ ! -s "$PATTERN_PATH" ]]; then
    echo "Image-guided pattern JSON was not found or is empty: $PATTERN_PATH" >&2
    exit 1
fi

if [[ "$CONFIRM_PATTERN_REVIEW" -ne 1 ]]; then
    echo "3D fitting is blocked until the generated/prebuilt 2D pattern has been visually reviewed." >&2
    echo "Inspect the pattern JSON and debug images, then rerun with --confirm-pattern-review." >&2
    echo "For a generated pattern, set PATTERN_PATH to the saved pattern JSON and omit --input on the review-confirmed run." >&2
    exit 2
fi

if ! command -v blender >/dev/null 2>&1; then
    echo "Blender was not found on PATH. Run this inside the FITTED development container." >&2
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
    --confirm-pattern-review
)

if [[ "$SIMULATE" -eq 0 ]]; then
    echo "==> Building the placed, sewn garment without cloth relaxation"
    BLENDER_ARGS+=(--no-simulate)
else
    echo "==> Running Blender cloth sewing and draping simulation ($FRAMES frames, gravity scale $GRAVITY_SCALE)"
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
