# FITTED — three-stage architecture

## Stage 1: Mannequin generation

The existing HMR2, physical mesh and measurement implementation remains in `app/mannequin/`. Its output contract is a physical OBJ plus metadata JSON containing mesh vertices/faces, anatomical joints, reference height and identity. `pipeline/mannequin/artifact.py` validates that pair before downstream use.

## Stage 2: Clothing generation

The existing measurement-driven builder remains the source of truth in `scripts/run_four_panel_cloth.py`; the adapter in `pipeline/clothing/` invokes it without reading mannequin geometry. It produces the four-panel pattern JSON with panel meshes, measurements and named seam pairs. Pattern corrections belong here, not in fitting.

## Stage 3: Fitting and assembly

The fitting boundary in `pipeline/fitting/` consumes the two artifacts. It owns coordinate conversion, landmark-to-surface registration, regional body profiles, panel placement, sewing, simulation and fit validation. It must not silently alter the Stage 2 source pattern dimensions.

## Run from backend/

```sh
PYTHONPATH=. python3 -m pipeline.run \\
  --input references/my-shirt-input.json \\
  --output-dir image/test/four-panel-cloth \\
  --normalized-cache-dir image/test/two-panel-sewing \\
  --mannequin-obj image/blender/bfe753a7-b5a4-438f-8517-48309030677c.obj \\
  --mannequin-metadata metadata/bfe753a7-b5a4-438f-8517-48309030677c.json
```

The old script entry point is retained for compatibility. This first refactor establishes boundaries and a validated artifact contract; Blender's internal fitting algorithm is intentionally not declared complete by this organizational change.
