"""Stage 2 adapter. Pattern construction is the single source of truth."""
from pathlib import Path

def build_four_panel_garment(input_path, output_dir, checkpoint, normalized_cache_dir):
    # Existing builder owns all garment-specific measurements, landmarks, panels and seams.
    from scripts.run_four_panel_cloth import _build_pattern
    return _build_pattern(Path(input_path), Path(output_dir), Path(checkpoint), Path(normalized_cache_dir))
