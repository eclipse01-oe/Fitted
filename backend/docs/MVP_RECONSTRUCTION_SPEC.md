# FITTED MVP reconstruction specification

## Purpose and scope

The MVP reconstructs a supported garment from two flat-lay 2D photographs of the exact same physical garment plus direct physical measurements of that garment. Images describe visible shape and construction; measurements establish physical scale and constrain the resulting geometry. Garment-specific construction profiles define topology and permit limited inference where information is hidden.

The first supported profile is **short_sleeve_shirt**. This implementation is not a universal arbitrary-garment reconstruction system. Other garment families need their own profile, required measurements, landmark maps, panel topology and inference rules.

## Input contract

The versioned developer contract is in:

- **schemas/fitted-mvp-input-v1.schema.json**
- Example: **references/mvp-short-sleeve-shirt-input.example.json**
- Runtime validator/normalizer: **app/garment/pattern/mvp_input.py**

Any frontend or backend integration can produce this JSON contract. The MVP does not require a React component or proprietary capture SDK. A future React component, framework-independent JavaScript capture core and developer SDK can all emit the same manifest. Developers with their own capture stack may bypass FITTED's future capture UI, but must still provide equivalent capture metadata and valid image assets.

### Measurements remain separate

The manifest has three independent measurement groups:

| Group | Meaning | MVP role |
| --- | --- | --- |
| body | Measurements taken from the person/mannequin | Preserved for later mannequin fitting; not substituted for garment measurements |
| finished_garment | Measurements taken from the exact finished garment in the photos | Required for 2D physical calibration and dimensional checks |
| pattern | Measurements taken from known flat pattern pieces | Optional independent constraints/reference data |

All dimensions are converted to millimetres. Original value, unit, source and optional confidence are retained. The normalizer does not resize, average or silently change physical measurements to make the geometry fit.

For short_sleeve_shirt, the MVP requires direct tape measurements of:
- flat_chest_width (pit-to-pit width with the garment laid flat);
- body_length;
- shoulder_width;
- sleeve_length.

Each front and back view requires three scale references: horizontal shoulder width, horizontal underarm flat-chest width, and vertical body length. The two independent horizontal spans must agree on the same pixel-to-millimetre scale within the calibration tolerance. Each reference points to a measurement in finished_garment; the value is not duplicated in the reference object. A size-chart value or an estimated size is not accepted as the physical scale source because it may not describe the photographed garment/size. With this input set, the horizontal axis is cross-checked but the vertical axis still has one reference, so the current affine status remains affine_estimated rather than independently calibrated.

Body measurements may be absent during 2D pattern reconstruction, but the pipeline warns that they are required before a mannequin-fitting stage. Pattern measurements are optional and retained separately as metadata; this MVP does not yet use user-supplied pattern-piece dimensions as direct fitting constraints.

## Image capture requirements

Both front and back images must:
1. show the same garment, laid naturally and fully flat;
2. be captured from directly above, with the camera approximately perpendicular to the garment plane;
3. show the complete garment with no overlapping pieces or occlusion;
4. avoid stretching, tension, significant folds and curled edges;
5. have a contrasting, uncluttered background and sufficient even lighting;
6. be at least 640 × 640 pixels and decode as a valid image.

The capture declarations are explicit attestations. Basic file decoding and resolution can be checked automatically, but generic image metrics cannot reliably prove that fabric is unstretched, that the camera is perpendicular or that hidden areas are truly flat. Those checks need capture guidance and, where necessary, visual review.

The MVP does not require a fixed camera-to-garment distance. Fixed distance alone does not guarantee physical scale: lens, zoom, camera intrinsics, perspective and the garment plane also matter. Direct measurements of the same garment anchor the current MVP. A later capture protocol can add a known-size marker in the garment plane and record camera/lens metadata; this is more defensible than relying on distance alone. Human/mannequin capture is a separate protocol because a body is not a flat plane.

## Normalization and validation

The common normalization layer:
- validates the schema version and supported garment profile;
- validates the front/back image files and capture declarations;
- checks the required finished-garment measurements and their source;
- converts mm, cm, m and in to millimetres;
- canonicalizes a small set of unambiguous measurement aliases;
- checks that each image view has two independent horizontal references (shoulder width and underarm flat-chest width) plus a vertical body-length reference;
- preserves the body, finished-garment and pattern groups independently;
- returns a single normalized document and a readiness report.

Missing required information is a blocker. Invalid images, unsupported profiles, missing measurements, non-flat-lay sources, and invalid or missing scale references stop the MVP build. The normalizer never fabricates a missing value. It does not distort geometry to hide measurement mismatches.

Run validation only:

    python scripts/validate_mvp_input.py \
      --input references/my-shirt-mvp-input.json \
      --output image/test/mvp/normalized-input.json

Build the MVP pattern:

    python scripts/build_mvp_pattern.py \
      --input references/my-shirt-mvp-input.json \
      --output image/test/mvp/my-shirt-pattern.json \
      --debug-output-dir image/test/mvp/debug

Run both commands from backend/. The default landmark model remains models/garmentiq/hrnet.pth.

## Reconstruction, hidden geometry and provenance

The supported garment profile defines which pattern pieces and sewing relationships exist. The image supplies observed silhouette/landmark paths. The construction rules may infer constrained hidden geometry (for example a standard armhole curve or a shallow back neckline) when enough endpoints and garment context are available.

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
2. **Physical scale:** the MVP uses shoulder width and underarm flat-chest width as repeated horizontal references, plus one vertical body-length reference per view. Their horizontal scales must agree within tolerance. The vertical axis is not independently validated, so the MVP reports affine_estimated. calibrated requires at least two consistent references on each axis.
3. **Measurement validation:** compares image-derived dimensions with finished-garment measurements. Flat chest width uses the detected underarm span; sleeve length uses the shoulder-to-cuff straight-line chord. These are profile-level approximations and a mismatch requires review, not automatic geometry distortion.
4. **Seam length compatibility:** compares paired sewing-edge lengths within the configured tolerance. This is necessary, not sufficient.
5. **Sewing readiness:** always not_verified in this image-guided MVP. Length agreement does not prove seam curvature, seam allowance, fabric behavior, piece orientation or a completed sewn 3D assembly.
6. **3D fitting:** blocked until a person reviews and signs off the 2D outlines and seam paths. The MVP does not claim that its inferred panels are ready to sew onto a mannequin.

A human review is required whenever geometry is inferred, scale is not independently validated, a measurement check fails or seam lengths mismatch.

## Current test fixture limitation

The Printstar 00095-CVE fixture in images/reference/ uses worn product photos and a size-L chart. The actual size worn in those photos is not confirmed. It remains useful for exercising landmark detection, affine transforms, geometry export and Blender visualization, but it is not a valid flat-lay MVP input and its chart values must not be treated as measurements of the photographed shirt. The legacy scripts/build_image_guided_pattern.py command is retained for diagnostics; scripts/build_mvp_pattern.py is the MVP entry point.

## Future capture interface / SDK

Future work, not part of the MVP completion gate:
- guided web/mobile capture with on-screen framing and perpendicular-camera hints;
- a framework-independent capture core with React and other framework adapters;
- a developer SDK and explicit external-capture bypass;
- known-size reference marker detection in the same plane as the garment;
- camera/lens metadata and capture-distance guidance;
- a separate human/mannequin capture protocol;
- more garment profiles and validated confidence estimation.

The stable integration point is the versioned JSON manifest and image asset contract, not a particular frontend framework.
