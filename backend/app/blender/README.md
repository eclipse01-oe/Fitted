# FITTED Blender handoff

The image reconstruction stage produces four 2D panel outlines and their
named sewing-edge paths. `pattern_geometry.json` is the interchange file
between the regular Python application and Blender.

## Physical mannequin OBJ

The mannequin OBJ written by the body-measurement service is a physical mesh
in metres, not the camera-space mesh used by the HMR2 image renderer. Its
coordinate convention is:

- X: mannequin left/right;
- Y: vertical, with the head at maximum Y and feet at minimum Y;
- Z: front/back;
- origin: the original HMR2 model origin is retained;
- units: metres.

Camera translation is deliberately excluded from this OBJ. The rendered
mannequin PNG still uses the original HMR2 camera translation and render path.

To convert an existing metadata record without rerunning HMR2 inference, run
this from the `backend` directory:

```bash
python -m app.mannequin.export_physical_mesh --uuid bfe753a7-b5a4-438f-8517-48309030677c
```

The command reads `metadata/<uuid>.json` and writes
`image/blender/<uuid>.obj`. It prints the exported vertex/face counts,
bounds, and dimensions for verification.

The Blender drape script uses the same Y-up convention. Its gravity direction
is negative Y (toward the feet), and its default shoulder pin group is taken
from maximum Y. Its OBJ import/export operators support both Blender 3.x and
Blender 4.x.

## 1. Generate the pattern handoff

From the `backend` directory:

```bash
python3 -m app.garment.pattern.test_panel_geometry_reconstruction
python3 -m app.garment.pattern.test_pattern_geometry_export
python3 -m app.garment.test
```

The garment smoke test writes:

- `image/test/pattern_geometry/pattern_piece_outlines.png` — image-space visual review.
- `image/test/pattern_geometry/pattern_geometry.json` — four outlines,
  named edges, inferred-edge flags, and all ten sewing relationships.

The Blender importer then creates:

- `image/test/pattern_geometry/pattern_layout.blend` — scene with triangulated
  panels, color-coded seam/inferred edge guides, and a top-down camera.
- `image/test/pattern_geometry/pattern_layout.png` — optional rendered preview
  when the Blender command includes `--render`.

The JSON remains in image pixels until physical references calibrate both
photographs. It must not be treated as a measured sewing pattern.

## 2. Create the Blender layout scene

Run this with Blender's own Python interpreter from the `backend` directory.
The importer supports Blender 3.4's legacy OBJ importer and EEVEE engine, as
well as the newer Blender 4.x OBJ importer and EEVEE Next engine.

```bash
blender --background --python app/blender/import_pattern_geometry.py -- \
  --pattern image/test/pattern_geometry/pattern_geometry.json \
  --output image/test/pattern_geometry/pattern_layout.blend \
  --render image/test/pattern_geometry/pattern_layout.png
```

To include the saved HMR2 mannequin as a separate wireframe reference:

```bash
blender --background --python app/blender/import_pattern_geometry.py -- \
  --pattern image/test/pattern_geometry/pattern_geometry.json \
  --mannequin image/blender/c455b809-4f00-4b50-9403-faf6419262fa.obj \
  --output image/test/pattern_geometry/pattern_layout.blend
```

The scene contains:

- one triangulated mesh object per pattern piece;
- sleeve meshes rotated in the Blender layout so their cap is at the top and
  cuff is below it; this is a rigid preview transform only, and the JSON
  coordinates and sewing-edge lengths are unchanged;
- named edge guide curves transformed together with their panel, including
  inferred curves;
- distinct unlit panel and edge-guide colors for reliable headless previews;
- the source seam topology in scene metadata;
- an optional mannequin reference, placed beside the flat pattern layout.

Each panel object records its `layout_rotation_degrees` and
`layout_only_transform` custom properties for later inspection.

For uncalibrated pixel JSON, the default `1 px = 1 mm` is only a display
convention that makes the panels easy to inspect. It does not establish real
garment dimensions.

## 3. Import with measured scale

When real measurements are available, pass a known scale for each source
view:

```bash
blender --background --python app/blender/import_pattern_geometry.py -- \
  --pattern image/test/pattern_geometry/pattern_geometry.json \
  --front-mm-per-pixel <measured-front-scale> \
  --back-mm-per-pixel <measured-back-scale> \
  --mannequin image/blender/<mannequin-id>.obj \
  --output image/test/pattern_geometry/pattern_layout.blend
```

Manual scale overrides are marked `manual_scale_unverified` in each
piece's custom properties. Prefer generating millimetre JSON through
`save_pattern_geometry_document(..., calibration=...)` with a
`CoordinateCalibrationReport` whose front and back estimates both have
`calibrated` status.

## Scope of the two Blender handoffs

`import_pattern_geometry.py` remains a flat 2D pattern-layout preview. It
does not sew panels or place them on a mannequin.

For the measurement-driven men's XL prototype, use
`assemble_mens_xl_shirt.py`. It creates the initial 3D panel placement,
connects the sewing edges, and can run the cloth relaxation. The separate
`fit_grment.py` script remains a relaxation stage for a garment OBJ that has
already been fitted and placed in 3D by another process.

## Assemble and drape the measurement-driven XL T-shirt

The measurement-driven XL pattern is now connected to a Blender assembly
script. It builds front and back bodices plus left/right sleeve surfaces,
places the bodices against the physical mannequin, matches the sleeve caps to
the armholes, and creates Blender cloth sewing springs for the shoulder,
side, armhole, and sleeve-underarm seams.

From the `backend` directory, use the one-command runner. Its default
mode runs the Python tests, regenerates the physical mannequin OBJ from the
saved metadata, and builds the initial sewn garment scene without running
cloth simulation:

```bash
bash scripts/run_mens_xl_shirt_fit.sh
```

The Blender terminal output reports each initial seam gap. The runner saves
the stable, initially sewn 3D garment to
`image/garments/fitted/mens_xl_shirt.obj` and its editable Blender scene to
`image/garments/fitted/mens_xl_shirt.blend`. This is the recommended handoff:
the front/back panels and sleeves are placed on the body, their sewing edges
are coincident, and the OBJ retains the pattern's placed dimensions. The
`.blend` scene retains the cloth modifier and sewing springs for further
experimentation.

The cloth solver can be tested separately:

```bash
bash scripts/run_mens_xl_shirt_fit.sh --simulate
```

This writes a separate experimental result to
`image/garments/fitted/mens_xl_shirt_draped.obj` and
`mens_xl_shirt_draped.blend`; it does not overwrite the stable sewn OBJ.
The solver's relaxation can change the garment dimensions, so compare this
version visually and numerically before adopting it as the final fit. Gravity
is disabled by default for this gentle collision/sewing pass; a non-zero
`--gravity-scale` can be supplied directly to
`assemble_mens_xl_shirt.py` when testing a deliberate drape.

To use another mannequin metadata record, set its UUID:

```bash
MANNEQUIN_UUID=<metadata-uuid> bash scripts/run_mens_xl_shirt_fit.sh
```

The script keeps the pattern's millimetre dimensions and converts the assembled
surface to metres. The mannequin uses Y as vertical, with the head at maximum
Y. Shoulder seams are pinned during relaxation. Gravity, when enabled, points
toward negative Y (from shoulders toward the hem).

The current XL profile is explicitly a simulated baseline, not a commercially
validated size chart or a physically calibrated source garment. The resulting
3D fit is therefore a prototype fit for checking construction, placement,
sewing, collision, and visual drape—not a claim of production sizing accuracy.

## Measurement-driven XL T-shirt pattern

The measurement-driven pattern generator produces physical coordinates in the
unit declared by its profile. Export it through the same JSON schema used by
the Blender importer:

From the `backend` directory:

```bash
python - <<'PY'
from app.garment.pattern.mens_xl_tshirt_pattern import (
    load_mens_xl_regular_fit_tshirt_pattern,
)
from app.garment.pattern.pattern_geometry_export import (
    save_garment_pattern_document,
)

pattern = load_mens_xl_regular_fit_tshirt_pattern()
output = save_garment_pattern_document(
    pattern,
    "image/test/measurement_pattern/mens_xl_pattern_geometry.json",
)
print(f"Blender handoff saved to: {output}")
PY
```

Create the flat Blender layout and rendered preview:

```bash
blender --background --python app/blender/import_pattern_geometry.py -- \
  --pattern image/test/measurement_pattern/mens_xl_pattern_geometry.json \
  --output image/test/measurement_pattern/mens_xl_pattern_layout.blend \
  --render image/test/measurement_pattern/mens_xl_pattern_layout.png
```

The exported mesh outlines use the cutting boundaries. Named edge guides retain
the stitch lines and sewing relationships. Sleeve cap and cuff roles allow the
existing importer to rotate the sleeve for a readable flat layout.

The XL profile is a simulated baseline. Its centimetre coordinates are
converted to millimetres for Blender, but the export is marked
`pattern_unit_conversion`, not physically calibrated. The scene produced by
`import_pattern_geometry.py` remains a flat inspection layout; use
`assemble_mens_xl_shirt.py` for the physical mannequin placement, sewing, and
cloth-relaxation prototype.


## Assemble the image-guided garment

The image-guided builder produces four fabric panels in millimetres:
front bodice, back bodice, left sleeve and right sleeve. The pattern document
defines ten sewing relationships between their named boundary paths.

Use the image-guided assembler for this JSON; do not use the separate XL
measurement-profile assembler. It projects the named sewing paths onto the
closed panel outlines, places the bodices and sleeves against the HMR2 mannequin,
and aligns all ten pairs of seam vertices. The four panels remain separate,
manifold surface components, with coincident seam boundaries and Blender sewing
springs retained in the editable scene.

From the `backend` directory, build the stable four-panel garment without
running cloth relaxation:

```bash
PATTERN_PATH=image/test/garment_reconstruction/nl3600-pattern.json \
  bash scripts/run_image_guided_garment.sh
```

The default pattern path is the committed calibrated geometry fixture. The runner
exports the physical mannequin from its saved HMR2 metadata, checks all ten
sewing-edge lengths, places each panel, creates the sewing constraints, and
validates the four-panel OBJ.

Outputs:

- `image/garments/fitted/image_guided_garment.obj`
- `image/garments/fitted/image_guided_garment.blend`
- `image/garments/fitted/image_guided_garment_assembly.json`

The OBJ contains four separate fabric-panel surfaces. Their paired seam
boundaries are coincident within the 2 mm placement tolerance; the editable
Blender scene retains the sewing springs for further experimentation. This is
an assembled panel preview, not a physically relaxed cloth drape.

To run the experimental cloth relaxation explicitly:

```bash
PATTERN_PATH=image/test/garment_reconstruction/nl3600-pattern.json \
  bash scripts/run_image_guided_garment.sh --simulate
```

The previous cloth simulation settings caused implausible deformation, so this
step is deliberately excluded from the validated default path. Inspect the
result's dimensions and seam gaps before relying on it.

The physical scale remains `affine_estimated` when chart values are used
instead of tape measurements from the exact photographed shirt. Inferred
armhole/sleeve-cap curves remain construction estimates; the output is not a
claim of manufacturing readiness.


## Assemble the oversized measurement-profile T-shirt in 3D

The oversized validation profile uses the same four-panel Blender assembly
path as the regular XL baseline, but its measured shoulder slope and sleeve
length are now read from the pattern document. The assembler is no longer
locked to the regular-fit profile identifier.

After generating the 2D handoff, run:

```bash
bash scripts/run_measurement_profile_fit.sh
```

This creates an initial sewn OBJ/Blend/PNG under
`image/garments/fitted/mens_xl_oversized_drop_shoulder_tshirt*`. The runner
checks all ten constructed sewing relationships against a 2 mm initial
seam-gap tolerance and saves an assembly report alongside the scene. The
editable `.blend` retains the cloth modifier and sewing springs, but automatic
relaxation is deliberately not run for this profile: its first experimental
simulation expanded badly and needs separate collision/placement work.

The profile remains a synthetic validation fixture. The currently available
HMR2 test mannequin is 160 cm, while this profile declares a 180 cm body, so
the assembly report marks the result as a height-mismatched prototype. Use it
to inspect measurement transfer and panel sewing, not as a validated
size-specific fit or manufacturing-ready garment.
