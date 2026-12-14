"""Generate a browser-based tool for tracing armhole seams on source images.

Run from the backend directory:
    python3 -m app.garment.pattern.annotate_armholes

The script serves a browser page and saves the traced front/back armhole paths
directly to an annotation JSON file in processed-image pixel coordinates.
"""

from __future__ import annotations

import argparse
import base64
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2

from app.config.settings import root_path
from app.garment.garment_config.garment_profiles import get_garment_profile
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from .image_guided_reconstruction import ImageGuidedGarmentReconstructor


MODEL_PATH = root_path / "models" / "garmentiq" / "hrnet.pth"
DEFAULT_FRONT_IMAGE = root_path / "images" / "reference" / "printstar_00095_cve_front.jpg"
DEFAULT_BACK_IMAGE = root_path / "images" / "reference" / "printstar_00095_cve_back.jpg"
DEFAULT_HTML_OUTPUT = root_path / "image" / "test" / "armhole_annotation_tool.html"


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FITTED — Armhole seam annotation</title>
<style>
  :root { color-scheme: light; font-family: system-ui, sans-serif; }
  body { margin: 0; background: #f2f3f5; color: #17202a; }
  main { max-width: 1040px; margin: 0 auto; padding: 22px; }
  h1 { margin: 0 0 8px; font-size: 25px; }
  p { line-height: 1.45; }
  .hint { padding: 12px 14px; background: #fff8df; border-left: 4px solid #d69e27; }
  .toolbar { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin:14px 0; }
  button { border:0; border-radius:7px; padding:10px 15px; background:#34495e; color:white; cursor:pointer; font-weight:600; }
  button.primary { background:#176b51; }
  button.clear { background:#8a3e3e; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  #status { min-height:24px; font-weight:600; }
  #canvas-wrap { background:#20252b; padding:10px; display:flex; justify-content:center; border-radius:8px; }
  canvas { display:block; max-width:100%; height:auto; background:white; touch-action:none; cursor:crosshair; }
  .small { color:#56616d; font-size:13px; }
  .step { font-weight:700; }
</style>
</head>
<body>
<main>
  <h1>FITTED — Armhole seam annotation</h1>
  <p class="hint">
    Trace the seam where the sleeve joins the bodice. Start at the green
    <b>shoulder</b> marker and finish at the red <b>armpit</b> marker.
    Do not trace the outer sleeve silhouette or the underarm seam.
    The endpoints are snapped to the detected landmarks when you accept.
  </p>
  <div class="toolbar">
    <span id="step" class="step"></span>
    <span id="progress"></span>
  </div>
  <div id="canvas-wrap"><canvas id="canvas"></canvas></div>
  <div class="toolbar">
    <button id="back">Back</button>
    <button id="clear" class="clear">Clear trace</button>
    <button id="next" class="primary">Accept curve &amp; next</button>
    <button id="download" class="primary" hidden>Save annotations</button>
  </div>
  <div id="status"></div>
  <p class="small">
    Draw one continuous stroke with the mouse or touchpad. Use Clear trace to
    redraw. You can go Back to review earlier curves before downloading.
  </p>
</main>
<script>
const DATA = __PAYLOAD__;
const tasks = DATA.tasks;
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusNode = document.getElementById("status");
const stepNode = document.getElementById("step");
const progressNode = document.getElementById("progress");
const backButton = document.getElementById("back");
const clearButton = document.getElementById("clear");
const nextButton = document.getElementById("next");
const downloadButton = document.getElementById("download");
const loadedImages = {};
const completed = {};
let index = 0;
let trace = [];
let drawing = false;

function distance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}
function currentTask() { return tasks[index]; }
function eventPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return [
    (event.clientX - rect.left) * canvas.width / rect.width,
    (event.clientY - rect.top) * canvas.height / rect.height
  ];
}
function drawPath(points, color, width) {
  if (!points || points.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.stroke();
}
function drawMarker(point, color, label) {
  ctx.beginPath();
  ctx.arc(point[0], point[1], 8, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "white";
  ctx.stroke();
  ctx.font = "bold 17px system-ui";
  ctx.lineWidth = 4;
  ctx.strokeStyle = "rgba(0,0,0,.65)";
  ctx.strokeText(label, point[0] + 12, point[1] - 10);
  ctx.fillStyle = "white";
  ctx.fillText(label, point[0] + 12, point[1] - 10);
}
function render() {
  const task = currentTask();
  const img = loadedImages[task.view];
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
  drawPath(trace, "#ffcf33", Math.max(3, canvas.width / 260));
  drawMarker(task.start, "#168a55", task.start_landmark);
  drawMarker(task.end, "#d63e3e", task.end_landmark);
  stepNode.textContent = task.label;
  progressNode.textContent = "Curve " + (index + 1) + " of " + tasks.length;
  backButton.disabled = index === 0;
  nextButton.hidden = index === tasks.length - 1;
  downloadButton.hidden = index !== tasks.length - 1;
}
function simplify(points, epsilon) {
  if (points.length <= 2) return points;
  const first = points[0], last = points[points.length - 1];
  const dx = last[0] - first[0], dy = last[1] - first[1];
  const denom = Math.hypot(dx, dy) || 1;
  let maxDistance = 0, maxIndex = 0;
  for (let i = 1; i < points.length - 1; i++) {
    const d = Math.abs(dy * points[i][0] - dx * points[i][1] +
      last[0] * first[1] - last[1] * first[0]) / denom;
    if (d > maxDistance) { maxDistance = d; maxIndex = i; }
  }
  if (maxDistance <= epsilon) return [first, last];
  const left = simplify(points.slice(0, maxIndex + 1), epsilon);
  const right = simplify(points.slice(maxIndex), epsilon);
  return left.slice(0, -1).concat(right);
}
function acceptedPoints() {
  const task = currentTask();
  if (trace.length < 4) throw new Error("Draw a continuous curve with a few intermediate points.");
  let raw = trace.slice();
  if (distance(raw[0], task.end) < distance(raw[0], task.start)) raw.reverse();
  const startError = distance(raw[0], task.start);
  const endError = distance(raw[raw.length - 1], task.end);
  if (startError > 32 || endError > 32) {
    throw new Error("Start close to the green shoulder marker and finish close to the red armpit marker.");
  }
  const interior = raw.slice(1, -1).filter(p =>
    distance(p, task.start) > 5 && distance(p, task.end) > 5
  );
  const simplified = simplify([task.start, ...interior, task.end], 1.25);
  if (simplified.length < 3) throw new Error("The trace is too straight or too short. Please trace the curve again.");
  return simplified;
}
function loadTask() {
  const task = currentTask();
  trace = completed[task.seam_name] ? completed[task.seam_name].points.slice() : [];
  statusNode.textContent = completed[task.seam_name] ? "Saved in this page. You can redraw it or continue." : "Trace from shoulder to armpit.";
  render();
}
canvas.addEventListener("pointerdown", event => {
  event.preventDefault();
  trace = [eventPoint(event)];
  drawing = true;
  canvas.setPointerCapture(event.pointerId);
  render();
});
canvas.addEventListener("pointermove", event => {
  if (!drawing) return;
  const point = eventPoint(event);
  if (!trace.length || distance(trace[trace.length - 1], point) >= 1.5) {
    trace.push(point);
    render();
  }
});
canvas.addEventListener("pointerup", event => {
  if (drawing) {
    const point = eventPoint(event);
    if (!trace.length || distance(trace[trace.length - 1], point) >= 1.5) trace.push(point);
  }
  drawing = false;
  render();
});
canvas.addEventListener("pointercancel", () => { drawing = false; });
clearButton.addEventListener("click", () => {
  trace = [];
  delete completed[currentTask().seam_name];
  statusNode.textContent = "Trace cleared.";
  render();
});
backButton.addEventListener("click", () => {
  if (index > 0) { index--; loadTask(); }
});
nextButton.addEventListener("click", () => {
  try {
    const task = currentTask();
    completed[task.seam_name] = { points: acceptedPoints() };
    index++;
    loadTask();
  } catch (error) {
    statusNode.textContent = error.message;
  }
});
downloadButton.addEventListener("click", async () => {
  try {
    const task = currentTask();
    completed[task.seam_name] = { points: acceptedPoints() };
    const missing = tasks.filter(item => !completed[item.seam_name]);
    if (missing.length) throw new Error("Complete all four armhole curves before downloading.");
    const annotations = {};
    for (const item of tasks) {
      annotations[item.seam_name] = {
        view: item.view,
        start_landmark: item.start_landmark,
        end_landmark: item.end_landmark,
        points: completed[item.seam_name].points
      };
    }
    const payload = {
      schema_version: 1,
      profile_name: DATA.profile_name,
      source_images: DATA.source_images,
      annotations
    };
    const response = await fetch("/annotations", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    if (!response.ok) throw new Error(await response.text());
    const result = await response.json();
    statusNode.textContent = "Saved annotations to " + result.saved_to + ". You can now close this page.";
  } catch (error) {
    statusNode.textContent = error.message;
  }
});
Promise.all(Object.entries(DATA.images).map(([view, src]) => new Promise((resolve, reject) => {
  const img = new Image();
  img.onload = () => { loadedImages[view] = img; resolve(); };
  img.onerror = reject;
  img.src = src;
}))).then(loadTask).catch(() => {
  statusNode.textContent = "Could not load the embedded source images.";
});
</script>
</body>
</html>
"""


def _read_image_as_data_url(path: Path, shape: tuple[int, int]) -> tuple[str, int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read source image: {path}")
    height, width = shape
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Could not encode source image for annotation: {path}")
    image_base64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{image_base64}", width, height


def build_annotation_page(
    *,
    front_image: Path,
    back_image: Path,
    html_output: Path,
    profile_name: str,
) -> Path:
    """Run landmark detection and generate the interactive tracing page."""
    landmark_service = GarmentLandmarkService(MODEL_PATH)
    instance = CreateGarment(landmark_service=landmark_service).create(
        front_image=front_image,
        back_image=back_image,
        profile_name=profile_name,
    )
    reconstruction = ImageGuidedGarmentReconstructor().reconstruct(instance)
    construction = instance.profile.construction
    if construction is None:
        raise ValueError(f"Profile '{profile_name}' has no pattern construction.")

    edge_map = {edge.name: edge for edge in construction.edges}
    armhole_seams = [
        seam for seam in construction.seams
        if seam.seam_type == "armhole"
    ]
    if not armhole_seams:
        raise ValueError(f"Profile '{profile_name}' defines no armhole sewing seams.")

    image_data: dict[str, str] = {}
    for view, source_path in (("front", front_image), ("back", back_image)):
        data_url, _, _ = _read_image_as_data_url(
            source_path,
            reconstruction.views[view].processed_shape,
        )
        image_data[view] = data_url

    tasks: list[dict[str, Any]] = []
    for seam in armhole_seams:
        edge = edge_map[seam.edge_a]
        geometry = reconstruction.views[edge.source_view]
        start_landmark, end_landmark = edge.landmark_path
        landmarks = geometry.geometry_landmarks
        start = landmarks.get(start_landmark)
        end = landmarks.get(end_landmark)
        if start is None or end is None:
            raise ValueError(
                f"Cannot annotate '{seam.name}': endpoint landmark(s) are missing."
            )
        side = "left" if seam.name.startswith("left_") else "right"
        tasks.append({
            "seam_name": seam.name,
            "view": edge.source_view,
            "side": side,
            "label": f"{edge.source_view.title()} view — {side.title()} armhole",
            "start_landmark": start_landmark,
            "end_landmark": end_landmark,
            "start": list(start),
            "end": list(end),
        })

    payload = {
        "profile_name": profile_name,
        "source_images": {
            "front": front_image.name,
            "back": back_image.name,
        },
        "images": image_data,
        "tasks": tasks,
    }
    html = _HTML.replace(
        "__PAYLOAD__",
        json.dumps(payload, separators=(",", ":")),
    )
    html_output.parent.mkdir(parents=True, exist_ok=True)
    html_output.write_text(html, encoding="utf-8")
    return html_output


def serve_annotation_page(
    html_path: Path,
    *,
    profile_name: str,
    expected_seam_names: set[str],
    host: str = "0.0.0.0",
    port: int = 8765,
) -> None:
    """Serve the tracing page and save its JSON POST directly into image/test."""
    annotation_path = html_path.parent / "armhole_annotations.json"

    class AnnotationRequestHandler(SimpleHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/annotations":
                self.send_error(404, "Unknown annotation endpoint")
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 10_000_000:
                self.send_error(413, "Annotation payload size is invalid")
                return

            try:
                payload = json.loads(self.rfile.read(content_length))
                if not isinstance(payload, dict):
                    raise ValueError("The annotation payload must be an object.")
                if payload.get("schema_version") != 1:
                    raise ValueError("Unsupported annotation schema version.")
                if payload.get("profile_name") != profile_name:
                    raise ValueError("Annotation profile does not match the active profile.")
                annotations = payload.get("annotations")
                if not isinstance(annotations, dict):
                    raise ValueError("The payload requires an annotations object.")
                if set(annotations) != expected_seam_names:
                    raise ValueError("All expected armhole seams must be annotated.")
                annotation_path.write_text(
                    json.dumps(payload, indent=2),
                    encoding="utf-8",
                )
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                message = str(exc).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(message)))
                self.end_headers()
                self.wfile.write(message)
                return

            response = json.dumps({"saved_to": str(annotation_path)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    handler = partial(
        AnnotationRequestHandler,
        directory=str(html_path.parent),
    )
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Open http://localhost:{port}/{html_path.name} in your browser.")
    print(f"Annotations will be saved directly to: {annotation_path}")
    print("Press Ctrl+C here after the annotations have been saved.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\nArmhole annotation server stopped.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a browser page for tracing the four shirt armhole seams."
    )
    parser.add_argument("--front", type=Path, default=DEFAULT_FRONT_IMAGE)
    parser.add_argument("--back", type=Path, default=DEFAULT_BACK_IMAGE)
    parser.add_argument("--profile", default="short_sleeve_shirt")
    parser.add_argument("--output", type=Path, default=DEFAULT_HTML_OUTPUT)
    args = parser.parse_args()

    html_path = build_annotation_page(
        front_image=args.front.expanduser().resolve(),
        back_image=args.back.expanduser().resolve(),
        html_output=args.output.expanduser().resolve(),
        profile_name=args.profile,
    )
    print("Armhole annotation page created:", html_path)
    construction = get_garment_profile(args.profile).construction
    if construction is None:
        raise ValueError(f"Profile '{args.profile}' has no pattern construction.")
    expected_seams = {
        seam.name for seam in construction.seams if seam.seam_type == "armhole"
    }
    serve_annotation_page(
        html_path,
        profile_name=args.profile,
        expected_seam_names=expected_seams,
    )


if __name__ == "__main__":
    main()
