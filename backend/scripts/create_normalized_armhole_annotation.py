#!/usr/bin/env python3
"""Create a browser tool for tracing front armholes on normalized shirt images."""
from __future__ import annotations
import argparse, base64, json
from pathlib import Path
from app.garment.garment_config.garment_profiles import get_garment_profile

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND / "image/test/normalized-two-view-v2"
PROFILE = "short_sleeve_shirt"
HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FITTED armhole tracing</title>
<style>body{font:16px system-ui;background:#f2f3f5;color:#17202a;margin:0}main{max-width:1100px;margin:auto;padding:20px}h1{font-size:24px}.hint{background:#fff8df;padding:12px;border-left:4px solid #d69e27;line-height:1.45}.bar{display:flex;gap:10px;align-items:center;margin:14px 0;flex-wrap:wrap}button{padding:10px 15px;border:0;border-radius:7px;background:#34495e;color:white;font-weight:600}button.primary{background:#176b51}button.clear{background:#8a3e3e}button:disabled{opacity:.4}#wrap{background:#20252b;padding:10px;display:flex;justify-content:center;border-radius:8px}canvas{max-width:100%;height:auto;background:white;touch-action:none;cursor:crosshair}#status{min-height:24px;font-weight:600}</style></head><body><main>
<h1>FITTED — normalized armhole annotation</h1>
<p class="hint">Trace the seam where the sleeve joins the bodice. Start at the green shoulder marker and finish at the red armpit marker. Do not trace the outer sleeve silhouette or sleeve underarm seam. The back is synthetic, so the pipeline will derive its armhole curves from these two front traces.</p>
<div class="bar"><b id="step"></b><span id="progress"></span></div><div id="wrap"><canvas id="c"></canvas></div>
<div class="bar"><button id="back">Back</button><button id="clear" class="clear">Clear trace</button><button id="next" class="primary">Accept &amp; next</button><button id="download" class="primary" hidden>Download JSON</button></div><div id="status"></div></main>
<script>
const D=__PAYLOAD__,tasks=D.tasks,c=document.getElementById('c'),ctx=c.getContext('2d'),status=document.getElementById('status'),step=document.getElementById('step'),progress=document.getElementById('progress');
const imgs={},done={};let i=0,points=[],drawing=false;
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
function point(e){const r=c.getBoundingClientRect();return[(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]}
function line(p,color,w){if(p.length<2)return;ctx.beginPath();ctx.moveTo(...p[0]);for(let k=1;k<p.length;k++)ctx.lineTo(...p[k]);ctx.strokeStyle=color;ctx.lineWidth=w;ctx.lineCap='round';ctx.lineJoin='round';ctx.stroke()}
function marker(p,color,label){ctx.beginPath();ctx.arc(...p,8,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke();ctx.font='bold 17px system-ui';ctx.fillStyle='white';ctx.fillText(label,p[0]+12,p[1]-10)}
function render(){const t=tasks[i],im=imgs[t.view];c.width=im.naturalWidth;c.height=im.naturalHeight;ctx.drawImage(im,0,0);line(points,'#ffcf33',Math.max(3,c.width/260));marker(t.start,'#168a55',t.start_landmark);marker(t.end,'#d63e3e',t.end_landmark);step.textContent=t.label;progress.textContent='Curve '+(i+1)+' of '+tasks.length;document.getElementById('back').disabled=i===0;document.getElementById('next').hidden=i===tasks.length-1;document.getElementById('download').hidden=i!==tasks.length-1}
function accept(){const t=tasks[i];if(points.length<4)throw Error('Draw a curved path with intermediate points.');let p=points.slice();if(dist(p[0],t.end)<dist(p[0],t.start))p.reverse();if(dist(p[0],t.start)>32||dist(p.at(-1),t.end)>32)throw Error('Start at the green shoulder marker and finish at the red armpit marker.');p=[t.start,...p.slice(1,-1),t.end];if(p.length<3)throw Error('Trace needs intermediate points.');return p}
function load(){points=done[tasks[i].seam_name]?.slice()||[];status.textContent='Trace from shoulder to armpit.';render()}
c.addEventListener('pointerdown',e=>{e.preventDefault();points=[point(e)];drawing=true;c.setPointerCapture(e.pointerId);render()});
c.addEventListener('pointermove',e=>{if(!drawing)return;const p=point(e);if(!points.length||dist(points.at(-1),p)>1.5){points.push(p);render()}});
c.addEventListener('pointerup',()=>drawing=false);c.addEventListener('pointercancel',()=>drawing=false);
document.getElementById('clear').onclick=()=>{points=[];delete done[tasks[i].seam_name];render()};
document.getElementById('back').onclick=()=>{if(i>0){i--;load()}};
document.getElementById('next').onclick=()=>{try{done[tasks[i].seam_name]=accept();i++;load()}catch(e){status.textContent=e.message}};
document.getElementById('download').onclick=()=>{try{done[tasks[i].seam_name]=accept();const annotations={};for(const t of tasks){if(!done[t.seam_name])throw Error('Complete every curve first.');annotations[t.seam_name]={view:t.view,start_landmark:t.start_landmark,end_landmark:t.end_landmark,points:done[t.seam_name]}}const payload={schema_version:1,profile_name:D.profile_name,source_images:D.source_images,annotations},blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='armhole_annotations.json';a.click();URL.revokeObjectURL(url);status.textContent='Downloaded armhole_annotations.json.'}catch(e){status.textContent=e.message}};
Promise.all(Object.entries(D.images).map(([v,src])=>new Promise((ok,no)=>{const im=new Image();im.onload=()=>{imgs[v]=im;ok()};im.onerror=no;im.src=src}))).then(load).catch(()=>status.textContent='Could not load normalized images.');
</script></body></html>""".replace("__PAYLOAD__", "")

def data_url(path: Path) -> str:
    if not path.is_file(): raise FileNotFoundError(path)
    mime = "image/png" if path.suffix.lower()==".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

def build(pattern: Path, front: Path, back: Path, output: Path) -> None:
    doc=json.loads(pattern.read_text(encoding="utf-8"))
    piece=next((p for p in doc["pieces"] if p["name"]=="front_panel"),None)
    if piece is None: raise ValueError("Missing front_panel in normalized landmark document.")
    landmarks=piece.get("detected_landmarks",{})
    construction=get_garment_profile(PROFILE).construction
    edges={e.name:e for e in construction.edges}
    tasks=[]
    for seam in construction.seams:
        if seam.seam_type!="armhole": continue
        a,b=edges[seam.edge_a],edges[seam.edge_b]
        if a.source_view!="front" or b.source_view!="front": continue
        if len(a.landmark_path)!=2: raise ValueError(f"Invalid armhole edge: {a.name}")
        start_name,end_name=a.landmark_path
        start=landmarks[start_name]["image_point"];end=landmarks[end_name]["image_point"]
        tasks.append({"seam_name":seam.name,"view":"front","label":seam.name.replace("_"," ").title(),"start_landmark":start_name,"end_landmark":end_name,"start":start,"end":end})
    if len(tasks)!=2: raise ValueError(f"Expected two front armholes, found {len(tasks)}.")
    payload={"profile_name":PROFILE,"source_images":{"front":str(front),"back":str(back),"back_source_type":"synthetic_estimated"},"images":{"front":data_url(front)},"tasks":tasks}
    page=HTML.replace("__PAYLOAD__",json.dumps(payload,separators=(",",":")))
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(page,encoding="utf-8")
    print(json.dumps({"status":"generated","output":str(output),"tasks":[t["seam_name"] for t in tasks]},indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pattern",type=Path,default=ROOT/"pattern/two-panel-pattern.json")
    p.add_argument("--front",type=Path,default=ROOT/"normalized-images/front-1px-per-mm.png")
    p.add_argument("--back",type=Path,default=ROOT/"normalized-images/back-1px-per-mm.png")
    p.add_argument("--output",type=Path,default=ROOT/"four-piece/armhole-annotation-tool.html")
    a=p.parse_args();build(a.pattern,a.front,a.back,a.output)

if __name__=="__main__": main()
