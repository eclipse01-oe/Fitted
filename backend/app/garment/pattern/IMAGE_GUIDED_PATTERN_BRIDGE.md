# Calibrated image-guided pattern export

The image reconstruction pipeline can now export the four reconstructed shirt
panels as a physically scaled 2D pattern document. The bridge does not guess a
physical scale from image dimensions or resize ratios.

## Required physical references

Supply at least two independent, known landmark-to-landmark distances for
**each** photograph. The measurements must belong to the exact garment shown
in the front and back images. Do not copy a size-chart value into this file
unless the photographed garment is known to be that size.

Each photograph must use references in different directions, not two horizontal
spans. This helps detect vertical-versus-horizontal image distortion. Measure the
straight distance between the exact landmark pair on the physical garment.

Example structure (replace the values with measurements taken from your
garment):

```json
{
  "references": [
    {
      "view": "front",
      "start_landmark": "shoulder_l",
      "end_landmark": "shoulder_r",
      "physical_length": 0,
      "unit": "cm",
      "label": "Front shoulder span"
    },
    {
      "view": "front",
      "start_landmark": "collar_center_inner",
      "end_landmark": "hem_center",
      "physical_length": 0,
      "unit": "cm",
      "label": "Front centre-neckline-to-hem span"
    },
    {
      "view": "back",
      "start_landmark": "shoulder_l",
      "end_landmark": "shoulder_r",
      "physical_length": 0,
      "unit": "cm",
      "label": "Back shoulder span"
    },
    {
      "view": "back",
      "start_landmark": "collar_center_inner",
      "end_landmark": "hem_center",
      "physical_length": 0,
      "unit": "cm",
      "label": "Back centre-neckline-to-hem span"
    }
  ]
}
```

The zero values above are placeholders and will be rejected. A view is
calibrated only when it has at least two usable references and their derived
pixels-per-millimetre scales agree within the configured 5% tolerance.

Supported units are `mm`, `cm`, `m`, and `in`. Landmark names must match
the configured `short_sleeve_shirt` profile.

## Run the export

From `backend/`:

```bash
python scripts/build_image_guided_pattern.py \
  --front images/reference/your-shirt-front.jpg \
  --back images/reference/your-shirt-back.jpg \
  --references references/your-shirt-scale-references.json \
  --output image/test/pattern_geometry/calibrated_pattern_geometry.json
```

The GarmentIQ checkpoint is expected at
`models/garmentiq/hrnet.pth`. Override it with `--model` when it is stored
elsewhere. Inference runs on CPU by default; `--device cuda` can be used when
CUDA is available. Optional cutout, mask, boundary, and landmark diagnostics
can be saved with `--debug-output-dir`.

## Inspect the physical 2D pattern in Blender

The calibrated JSON is compatible with the existing flat pattern importer:

```bash
blender --background \
  --python app/blender/import_pattern_geometry.py -- \
  --pattern image/test/pattern_geometry/calibrated_pattern_geometry.json \
  --output image/test/pattern_geometry/calibrated_pattern_layout.blend
```

Unlike the pixel preview, this layout uses the calibrated millimetre scale.
The importer arranges the four pieces for inspection; it does not place them
onto the 3D mannequin.

## Sewing checks and current boundary

The export reports physical lengths for every configured sewing-edge pair.
A pair passes when its relative length difference is within the configured
15% default tolerance. The document records each result and sets
`sewing_validation.sewing_ready` only when all pairs pass. This is a seam-length
compatibility result, not proof that 3D placement or cloth simulation is ready.

Inferred armholes, sleeve-cap curves, and any inferred neckline sections remain
listed in `inferred_edges`. A passing length check does not prove that an
inferred curve has the correct shape; visual review is still required.

This closes the calibrated **image-to-2D-pattern export** step. It does not yet
connect image-derived panel boundaries to the 3D mannequin assembler. The
existing `assemble_mens_xl_shirt.py` consumes the separate simulated XL
measurement-pattern schema and must not be given this image-guided document.
The next stage is a generalized 3D placement/sewing path for these four
independently reconstructed panels.
