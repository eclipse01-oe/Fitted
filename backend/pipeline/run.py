"""Three-stage FITTED runner: mannequin contract -> clothing -> fitting."""
import argparse, json
from pathlib import Path
from pipeline.mannequin import load_mannequin_artifact
from pipeline.clothing import build_four_panel_garment
from pipeline.fitting import fit_four_panel_garment
from pipeline.fitting.registration import build_correspondence_report, place_pattern_panels_in_mannequin_plane
from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.garment_config.garment_mapping_schema import get_mapping_profile
BACKEND = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description="Run the three-stage FITTED pipeline.")
    p.add_argument("--input",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,default=BACKEND/"app/models/garmentiq/hrnet.pth")
    p.add_argument("--normalized-cache-dir",type=Path,default=BACKEND/"image/test/two-panel-sewing")
    p.add_argument("--mannequin-obj",type=Path,required=True); p.add_argument("--mannequin-metadata",type=Path,required=True)
    p.add_argument("--blender-script",type=Path,default=BACKEND/"scripts/blender_four_panel_drape.py")
    p.add_argument("--blender",default="blender"); a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    m=load_mannequin_artifact(a.mannequin_obj,a.mannequin_metadata)
    print(json.dumps({"stage":1,"name":"mannequin generation","status":"artifact_valid","uuid":m["uuid"],
      "vertices":len(m["vertices"]),"faces":len(m["faces"]),"height_cm":m["height_cm"]},indent=2),flush=True)
    g=build_four_panel_garment(a.input,a.output_dir,a.checkpoint,a.normalized_cache_dir)
    print(json.dumps({"stage":2,"name":"clothing generation","status":"generated",
      "panels":[x["name"] for x in g["panels"]],"seams":len(g["seams"])},indent=2),flush=True)

    profile_name = g.get("profile_name")
    positioned_artifact_path = None
    if profile_name:
        garment_profile = get_garment_profile(profile_name)
        if garment_profile.mapping_profile_name:
            mapping_profile = get_mapping_profile(garment_profile.mapping_profile_name)
            correspondence = build_correspondence_report(
                mapping_profile, g, g.get("normalized_landmarks", {}),
                {"vertices_m": m["physical_vertices_m"], "joints": m["joints"]},
                scale_m_per_model_unit=m["scale_m_per_model_unit"],
            )
            correspondence_path = a.output_dir / "garment-mannequin-correspondence.json"
            correspondence_path.write_text(json.dumps(correspondence, indent=2) + "\n", encoding="utf-8")
            positioned = place_pattern_panels_in_mannequin_plane(g, correspondence)
            positioned_path = a.output_dir / "garment-positioned-panels.json"
            positioned_path.write_text(json.dumps(positioned, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"stage": 2.5, "name": "semantic landmark registration",
                "status": correspondence["status"],
                "resolved": correspondence["resolved_count"],
                "required_errors": correspondence["required_error_count"],
                "panel_placements": correspondence["panel_placements"],
                "positioned_panels_status": positioned["status"],
                "position_method": positioned.get("position_method"),
                "panel_diagnostics": positioned.get("panel_diagnostics")}, indent=2), flush=True)
            if positioned["status"] != "positioned":
                raise RuntimeError("Schema-driven panel positioning is incomplete; refusing to fall back to legacy Blender placement.")
            positioned_artifact_path = positioned_path
    if not profile_name or not positioned_artifact_path:
        raise RuntimeError(f"Garment profile {profile_name!r} has no connected mannequin mapping profile; refusing legacy placement.")

    fit_four_panel_garment(a.output_dir/"four-panel-pattern.json",a.mannequin_obj,a.mannequin_metadata,
                           a.blender_script,a.output_dir,a.blender,positioned_panels_path=positioned_artifact_path)
if __name__=="__main__": main()
