"""Stage 3 boundary: consume immutable Stage 1 and Stage 2 artifacts."""
import json
import subprocess
from pathlib import Path
from pipeline.mannequin import load_mannequin_artifact


def fit_four_panel_garment(
    pattern_path, mannequin_obj, mannequin_metadata, blender_script,
    output_dir, blender="blender", positioned_panels_path=None,
):
    pattern_path = Path(pattern_path)
    blender_script = Path(blender_script)
    output_dir = Path(output_dir)
    mannequin = load_mannequin_artifact(mannequin_obj, mannequin_metadata)

    if not pattern_path.is_file():
        raise FileNotFoundError(f"Stage 2 artifact missing: {pattern_path}")
    if not blender_script.is_file():
        raise FileNotFoundError(f"Blender fitting script missing: {blender_script}")

    positioned_panels_path = Path(positioned_panels_path) if positioned_panels_path else None
    if positioned_panels_path is not None:
        if not positioned_panels_path.is_file():
            raise FileNotFoundError(f"Schema-positioned panel artifact missing: {positioned_panels_path}")
        positioned = json.loads(positioned_panels_path.read_text(encoding="utf-8"))
        if positioned.get("status") != "positioned":
            raise RuntimeError("Refusing Blender fitting because schema-positioned panels are incomplete.")
    report_path = output_dir / "four-panel-drape-report.json"
    if report_path.exists():
        report_path.unlink()

    command = [
        blender, "--background", "--python", str(blender_script), "--",
        str(pattern_path.resolve()),
        str(mannequin["obj_path"]),
        str(mannequin["metadata_path"]),
        str(output_dir.resolve()),
    ]
    if positioned_panels_path is not None:
        command.append(str(positioned_panels_path.resolve()))
    print("Stage 3 — fitting and assembly:", " ".join(command), flush=True)
    subprocess.run(command, check=True)

    # Blender can return exit code 0 even when a background Python script
    # raises an exception. The report is the authoritative completion signal.
    if not report_path.is_file():
        raise RuntimeError(
            "Blender did not produce four-panel-drape-report.json. "
            "The fitting script failed before completing validation."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "passed":
        raise RuntimeError(
            "Blender produced a failed garment validation report: "
            f"{json.dumps(report.get('welded_topology', {}), sort_keys=True)}"
        )
    print(
        "Stage 3 validation passed:",
        f"seam_gap_max_m={report.get('seam_gap_max_m')}",
        f"edge_strain_p95={report.get('edge_strain_p95')}",
        f"max_penetration_m={report.get('max_penetration_m')}",
        flush=True,
    )
