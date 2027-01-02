"""Three-stage FITTED runner: mannequin contract -> clothing -> fitting."""
import argparse, json
from pathlib import Path
from pipeline.mannequin import load_mannequin_artifact
from pipeline.clothing import build_four_panel_garment
from pipeline.fitting import fit_four_panel_garment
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
    fit_four_panel_garment(a.output_dir/"four-panel-pattern.json",a.mannequin_obj,a.mannequin_metadata,
                           a.blender_script,a.output_dir,a.blender)
if __name__=="__main__": main()
