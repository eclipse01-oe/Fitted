# FITTED garment reconstruction

## Purpose and scope

The current implementation reconstructs a supported garment from labelled front/back flat-lay photographs plus physical dimensions. Tape measurements of the exact photographed garment are preferred. Manufacturer specifications and size-chart values are accepted for reproducible reference tests, but remain explicitly marked estimates unless the pictured specimen's size is confirmed. Images describe visible shape and construction; dimensions establish physical scale and constrain the resulting geometry. Garment-specific construction profiles define topology and permit limited inference where information is hidden.

The first supported profile is **short_sleeve_shirt**. This implementation is not a universal arbitrary-garment reconstruction system. Other garment families need their own profile, required measurements, landmark maps, panel topology and inference rules.

## Input contract

The versioned developer contract is in:

- **schemas/garment-reconstruction-input-v1.schema.json**
- Example: **references/short-sleeve-shirt-input.example.json**
- Runtime validator/normalizer: **app/garment/pattern/garment_input.py**

Any frontend or backend integration can produce this JSON contract. The current workflow does not require a React component or proprietary capture SDK. A future React component, framework-independent JavaScript capture core and developer SDK can all emit the same manifest. Developers with their own capture stack may bypass FITTED's future capture UI, but must still provide equivalent capture metadata and valid image assets.

### Measurements remain separate

The manifest has three independent measurement groups:

| Group | Meaning | Role |
| --- | --- | --- |
| body | Measurements taken from the person/mannequin | Preserved for later mannequin fitting; not substituted for garment measurements |
| finished_garment | Measurements taken from the exact finished garment in the photos | Required for 2D physical calibration and dimensional checks |
| pattern | Measurements taken from known flat pattern pieces | Optional independent constraints/reference data |

All dimensions are converted to millimetres. Original value, unit, source,
optional confidence and optional measurement metadata are retained. Flat-chest
width and body length establish physical scale. Shoulder width and sleeve length
remain validation-only by default; set `apply_to_geometry: true` only when the
measurement is intended to reshape the pattern. Local adjustments also require
paired verified flat-lay views. Sleeve-length adjustment additionally requires
`measurement_path: "straight_line_shoulder_to_cuff_center_chord"`.
Original observed geometry is retained separately from normalized geometry.

For short_sleeve_shirt, the minimum physical scale inputs are:
- flat_chest_width (pit-to-pit width with the garment laid flat);
- body_length (high-point shoulder to hem).

Each front and back view uses a horizontal underarm-width reference and a vertical high-point-shoulder-to-hem reference. Shoulder width and sleeve length are optional local geometry constraints, disabled unless explicitly enabled on the individual measurement. Armhole, sleeve-opening and side-seam measurements remain validation inputs until profile-specific correction rules are defined. Each scale reference points to a measurement in finished_garment; the value is not duplicated in the reference object. Manufacturer specifications and size-chart values are accepted for reference fixtures, but a warning is recorded unless the dimensions came from a tape measurement of the exact pictured garment. One reference per axis yields affine_estimated, not independently validated scale.

Body measurements may be absent during 2D pattern reconstruction, but the pipeline warns that they are required before a mannequin-fitting stage. Pattern measurements remain separate from finished-garment measurements and are retained as metadata; they are not yet wired to profile-specific pattern-piece constraints.

## Image capture requirements

Both front and back images must:
1. show the same garment, laid naturally and fully flat;
2. be captured from directly above, with the camera approximately perpendicular to the garment plane;
3. show the complete garment with no overlapping pieces or occlusion;
4. avoid stretching, tension, significant folds and curled edges;
5. have a contrasting, uncluttered background and sufficient even lighting;
6. be at least 640 × 640 pixels and decode as a valid image.

The capture declarations are explicit attestations. Basic file decoding and resolution can be checked automatically, but generic image metrics cannot reliably prove that fabric is unstretched, that the camera is perpendicular or that hidden areas are truly flat. Those checks need capture guidance and, where necessary, visual review.

The current workflow does not require a fixed camera-to-garment distance. Fixed distance alone does not guarantee physical scale: lens, zoom, camera intrinsics, perspective and the garment plane also matter. Direct measurements of the same garment anchor the current reconstruction workflow. A later capture protocol can add a known-size marker in the garment plane and record camera/lens metadata; this is more defensible than relying on distance alone. Human/mannequin capture is a separate protocol because a body is not a flat plane.

## Normalization and validation

The reconstruction and normalization pipeline:
- validates the schema version and supported garment profile;
- validates the front/back image files and capture declarations;
- converts mm, cm, m and in to millimetres while retaining each measurement's source and confidence;
- calibrates each view from its measured underarm width and high-point-shoulder-to-hem length;
- treats shoulder width and sleeve length as validation-only unless explicitly opted into geometry changes;
- requires verified front/back flat-lay views and a declared supported path before local corrections;
- rolls back the complete local correction transaction if any mating-seam length relationship materially worsens;
- keeps the original physical outline, edge paths and landmarks under `observed_geometry`;
- reports the observed dimension, target, applied adjustment and post-adjustment difference separately;
- flags non-tape estimates, non-flat-lay sources and corrections beyond the 35% automatic bound for review.

Flat-chest width and body length are applied as per-view physical scale references. The
body-length reference is the derived high-point-shoulder centre to hem span, ensuring
that calibration and validation use the same definition.

Missing required information is a blocker. Invalid images, unsupported profiles,
missing required measurements, and invalid or missing scale references stop the
pattern build. The input contract also accepts explicitly labelled
`catalog_product_image` and `synthetic_estimated` sources for diagnostic
fixtures; these are not treated as verified flat-lay observations. Their
cross-view seam and measurement comparisons remain provisional, and they cannot
be used to approve a physically verified pattern. Such sources are not eligible
for local measurement-driven geometry changes. Measurements remain diagnostic
by default, while original observed geometry and all unapplied or rolled-back
constraints remain available for review.

Run input validation:

    python scripts/validate_garment_input.py \
      --input references/my-shirt-input.json \
      --output image/test/garment_reconstruction/normalized-input.json

Build the garment pattern:

    python scripts/build_garment_pattern.py \
      --input references/my-shirt-input.json \
      --output image/test/garment_reconstruction/my-shirt-pattern.json \
      --debug-output-dir image/test/garment_reconstruction/debug

Run both commands from backend/. The default landmark model remains models/garmentiq/hrnet.pth.

### Manifest-driven 3D assembly

The Blender runner can now build from the same manifest instead of silently using the checked-in test geometry:

```bash
bash scripts/run_image_guided_garment.sh \
  --input references/my-shirt-input.json
```

Cloth sewing and draping simulation is enabled by default. Use `--no-simulate` only when inspecting the placed sewing geometry without cloth relaxation. The default simulation uses 24 frames and a gravity multiplier of 0.2; both can be overridden with `GARMENT_SIMULATION_FRAMES` and `GARMENT_GRAVITY_SCALE`. These are initial runner settings, not a claim that every fabric or garment has been physically calibrated.

3D fitting is deliberately gated by a separate human review step. First generate the pattern without `--confirm-pattern-review`, then inspect the saved pattern JSON and debug images. For a generated pattern, rerun with `PATTERN_PATH` set to that saved JSON (omit `--input`) and add `--confirm-pattern-review`. The confirmation is an operator acknowledgement; it does not change failed measurement checks, inferred-edge provenance or the pattern readiness fields. Direct Blender invocation also requires `--confirm-pattern-review`.

With `--input`, the runner first executes `scripts/build_garment_pattern.py`, then passes that generated physical-pattern JSON to `assemble_image_guided_garment.py`. Input validation and 2D pattern generation happen before mannequin export or removal of existing 3D output files. A missing image, invalid capture declaration, incomplete measurement reference, or missing GarmentIQ model stops the run; it does not fall back to the calibrated test fixture.

Without `--input`, the runner retains its existing test behavior and uses `PATTERN_PATH` or `image/test/pattern_geometry/calibrated_pattern_geometry.json`. That fixture is for regression/Blender validation only; it is not a reconstruction of the garment in `my-shirt-input.json`.

The current `my-shirt-input.json` is a diagnostic fixture, not a physically verified paired input. Its front path points to the catalog-style image `../image/shirt.jpeg`, and its back view is a procedurally generated synthetic proxy rather than a photograph. It is useful for exercising the reconstruction pipeline, but its cross-view seam differences and non-flat-lay measurement comparisons are provisional. Do not approve its pattern for 3D fitting as though both views came from the same measured garment. For a physical reconstruction, replace these sources with front and back flat-lay photographs of the exact measured shirt. Do not substitute the worn Printstar images or unrelated example-shirt images.

## Reconstruction, hidden geometry and provenance

The supported garment profile defines which pattern pieces and sewing relationships exist. The image supplies observed silhouette/landmark paths. The construction rules may infer constrained hidden geometry (for example a standard armhole curve or a shallow back neckline) when enough endpoints and garment context are available.

Front/back sleeve registration applies each view's own physical calibration first, then uses a six-landmark rigid transform (rotation and translation only) to place both observations in a shared coordinate frame. Registration does not add a second scale or shear. The closed sleeve outline may average paths where needed for construction, but named sewing edges retain their independent source-view geometry. Any remaining differences are preserved for physical seam-length checks and review.

Inference is intentionally limited:
- it may fill a standard, profile-defined geometric gap;
- it must not invent a design-specific feature that cannot be observed or constrained;
- inferred paths remain marked as inferred;
- observed paths retain their source view and declared geometry source;
- detector endpoint confidence is not presented as a calibrated probability that the entire curve is correct;
- inferred curves are explicitly unscored until a validated edge-confidence model exists.

This allows additional geometry to be represented without pretending it was directly measured.

## Readiness is staged

The exported JSON distinguishes several independent checks:

1. **Input readiness:** whether required files, flat-lay attestations, measurements and scale references are present and valid.
2. **Physical scale:** shoulder width and underarm flat-chest width provide independent horizontal references, while body length provides the vertical reference. The horizontal scales must agree within tolerance. The current workflow reports `affine_estimated` because the vertical axis has not yet been independently validated. Independent calibration requires at least two consistent references on each axis.
3. **Measurement normalization and validation:** flat chest width and body length establish each view's physical scale (body length is anchored at the derived high-point-shoulder centre). Shoulder width and sleeve length are validation-only by default. Explicit local adjustments require `apply_to_geometry: true` and paired flat-lay views; sleeve length also requires a declared supported measurement path. A seam-safety guard rolls back local changes that push an acceptable mating seam outside the configured 15% tolerance, or materially worsen a seam already outside tolerance. Each check reports the original observed dimension and the diagnostic comparison.
4. **Seam length compatibility:** reports both a numerical diagnostic and an evidence status. Cross-view comparisons are provisional unless both views are verified flat-lay photographs and both physical scales are independently calibrated. Provisional comparisons retain their lengths and numerical differences but are not reported as physical passes or failures. Mating edges generated by the same construction-inference rule from the same endpoint pair in reverse order are also provisional (`shared_inference`): identical lengths are guaranteed by construction, not independent proof of seam shape. This check is necessary, not sufficient.
5. **Sewing readiness:** always not_verified in this image-guided reconstruction workflow. Length agreement does not prove seam curvature, seam allowance, fabric behavior, piece orientation or a completed sewn 3D assembly.
6. **3D fitting:** blocked until a person reviews and signs off the 2D outlines and seam paths. The current workflow does not claim that its inferred panels are ready to sew onto a mannequin.

A human review is required whenever geometry is inferred or normalized, scale is not independently validated, a measurement adjustment is skipped or rolled back, a measurement path is ambiguous, or seam lengths mismatch. The flat-lay image pair does not reveal every hidden construction seam (notably the armhole stitch curve beneath a set-in sleeve); those paths remain inferred until directly observed or independently constrained.

## Current test fixture limitation

The Printstar 00095-CVE fixture uses worn product photos and remains diagnostic-only. A better paired flat-lay reference is the Next Level Apparel NL3600 crew-neck T-shirt. Its size-XL manufacturer chart publishes 24 in flat chest width and 31 in back body length. The exact size photographed in the catalogue images is not stated, so these are reference scale values rather than ground truth for that image pair. See images/reference/next_level_nl3600_reference.md. The versioned input example and scripts/build_garment_pattern.py are the standard reconstruction entry point.

## Future capture interface / SDK

Future work, not part of the current supported workflow:
- guided web/mobile capture with on-screen framing and perpendicular-camera hints;
- a framework-independent capture core with React and other framework adapters;
- a developer SDK and explicit external-capture bypass;
- known-size reference marker detection in the same plane as the garment;
- camera/lens metadata and capture-distance guidance;
- a separate human/mannequin capture protocol;
- more garment profiles and validated confidence estimation.

The stable integration point is the versioned JSON manifest and image asset contract, not a particular frontend framework.


## Preparing the input images

Image paths are resolved relative to the directory containing the manifest file. For example, when the manifest is saved as `references/my-shirt-input.json`, `../image/shirt.jpeg` resolves to `backend/image/shirt.jpeg`, while `./back-flat-lay.jpg` resolves to `backend/references/back-flat-lay.jpg`.

Both images must show the exact same garment, laid flat, from directly above. A catalog/product image or a model-worn photo is not a substitute for a qualifying flat-lay view in this workflow. Absolute paths are accepted for local development, but repository-relative paths are preferred for reproducibility. Both paths must point to different, valid image files.



## Preparing the paired reference images

Download the flat-lay test images:

```bash
python scripts/fetch_reference_garment.py
```

Then validate and build the example input:

```bash
python scripts/validate_garment_input.py \
  --input references/short-sleeve-shirt-input.example.json \
  --output image/test/garment_reconstruction/normalized-input.json

python scripts/build_garment_pattern.py \
  --input references/short-sleeve-shirt-input.example.json \
  --output image/test/garment_reconstruction/nl3600-pattern.json \
  --debug-output-dir image/test/garment_reconstruction/debug
```

The example manifest uses manufacturer size-XL chart dimensions as a repeatable test
reference. It does not claim that the product photograph depicts size XL. For your own
garment, replace the two image paths and supply tape measurements from that exact
shirt. Additional measurements remain optional validation data.
