"""Stage 3 boundary: consume immutable Stage 1 and Stage 2 artifacts."""
import subprocess
from pathlib import Path
from pipeline.mannequin import load_mannequin_artifact

def fit_four_panel_garment(pattern_path, mannequin_obj, mannequin_metadata, blender_script, output_dir, blender="blender"):
    pattern_path, blender_script, output_dir = Path(pattern_path), Path(blender_script), Path(output_dir)
    mannequin = load_mannequin_artifact(mannequin_obj, mannequin_metadata)
    if not pattern_path.is_file(): raise FileNotFoundError(f"Stage 2 artifact missing: {pattern_path}")
    command = [blender, "--background", "--python", str(blender_script), "--", str(pattern_path),
               str(mannequin["obj_path"]), str(mannequin["metadata_path"]), str(output_dir)]
    print("Stage 3 — fitting and assembly:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
