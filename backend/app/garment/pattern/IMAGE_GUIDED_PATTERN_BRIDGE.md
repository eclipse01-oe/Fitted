# Image-guided 2D pattern export

The image-guided bridge is the active front/back photo reconstruction path.
The versioned input contract and unified builder are documented in
`docs/GARMENT_RECONSTRUCTION.md`. The Printstar worn-product-photo fixture
remains diagnostic-only.

The image-guided bridge reconstructs four shirt panels from front/back views,
then maps their image geometry into millimetres using a per-view 2D affine
calibration. Sleeve views are registered only after both views have been
calibrated: a six-landmark rigid transform supplies rotation and translation,
without adding another scale or shear. The back sleeve therefore retains its
own calibrated physical dimensions when placed in the shared front-view frame.

The closed sleeve outline may average front/back paths to obtain a constructible
boundary. Named sewing edges remain independently reconstructed from their
source views, so local front/back differences remain visible to seam validation.

## Why calibration is affine

Worn product photographs do not necessarily preserve one uniform pixel scale
in every direction. Shoulder width can be foreshortened by body curvature and
camera perspective while vertical body length has a different projection.
Comparing horizontal and vertical pixels-per-millimetre values as though they
must agree can reject a useful image pair.

Each view requires at least one horizontal and one vertical physical reference.
The script maps those two measured image vectors to the corresponding physical
pattern axes. Declare the axis explicitly in the JSON:

```json
{
  "references": [
    {
      "view": "front",
      "start_landmark": "shoulder_l",
      "end_landmark": "shoulder_r",
      "physical_length": 50.0,
      "unit": "cm",
      "physical_axis": "horizontal",
      "label": "Shoulder span"
    },
    {
      "view": "front",
      "start_landmark": "collar_center_outer",
      "end_landmark": "hem_center",
      "physical_length": 74.0,
      "unit": "cm",
      "physical_axis": "vertical",
      "label": "Body length"
    }
  ]
}
```

The same two kinds of measurements are required for the back view. If the axis
is omitted, the script infers it from the dominant image-vector direction.
Physical values must describe the exact garment in the photographs and must
correspond to the selected endpoints.

## What the status means

- `affine_estimated`: one horizontal and one vertical reference define the
  transform. This enables metric pattern export, but does not independently
  verify the measurements or image geometry.
- `calibrated`: at least two consistent references on each physical axis
  independently support the fitted transform.
- `provisional` or `uncalibrated`: one or both axes are missing, repeated
  same-axis references disagree, or reference directions are too close to
  parallel. Export is blocked.

The default 5% tolerance applies only to repeated references on the same
physical axis. Horizontal and vertical scales are allowed to differ. With only
two references per view (one per axis), do not interpret affine_estimated as
ground-truth garment calibration.

## Run the export

From backend:

```bash
python scripts/build_image_guided_pattern.py \
  --front images/reference/your-shirt-front.jpg \
  --back images/reference/your-shirt-back.jpg \
  --references references/your-shirt-scale-references.json \
  --output image/test/pattern_geometry/calibrated_pattern_geometry.json
```

Optional diagnostics can be saved with
`--debug-output-dir image/test/garment_debug`. The GarmentIQ checkpoint
defaults to models/garmentiq/hrnet.pth. CPU is the default inference device.

## Inspect the flat pattern in Blender

```bash
blender --background \
  --python app/blender/import_pattern_geometry.py -- \
  --pattern image/test/pattern_geometry/calibrated_pattern_geometry.json \
  --output image/test/pattern_geometry/calibrated_pattern_layout.blend
```

The importer treats coordinates as millimetres and retains physical_scale.status
in Blender metadata. An affine_estimated document remains an estimate, not an
independently validated physical pattern.

## Sewing checks and limitations

The export reports physical lengths for every configured sewing-edge pair.
It retains the numerical comparison as `diagnostic_status` (within tolerance
or mismatch), while `status` describes whether the comparison is admissible
as evidence. Cross-view comparisons are provisional unless both inputs are
verified `flat_lay` photographs and each view has independently validated
physical calibration. A provisional comparison still reports its two lengths
and numerical difference, but it is not promoted to a physical pass or failure.
Same-view comparisons are not automatically independent evidence. When both
mating edges are generated from the same construction-inference rule using the
same endpoint pair in reverse order, the report labels them
`shared_inference` and keeps them provisional: their matching lengths are
equal by construction, not proof of a correct seam shape. Other same-view
observed geometry can still be compared within one image coordinate system.

Measurement checks from catalog or synthetic inputs are also provisional.
Sleeve length is compared using a straight shoulder-to-cuff-centre chord and
remains provisional until the manifest declares that the supplied sleeve
measurement uses the same path. The export never changes the source geometry
to force these diagnostics to pass.

Length compatibility alone never sets sewing readiness to true. It does not
prove that an inferred curve has the correct shape or that 3D placement or
cloth simulation is ready. Inferred edges remain identified and visual review
is required.

The current image-guided document is a 2D pattern representation. It is not
yet an input to the separate simulated men's XL assembler, and it does not
place or sew the pieces onto the mannequin.
