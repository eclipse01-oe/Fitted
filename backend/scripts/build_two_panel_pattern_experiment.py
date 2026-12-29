"""Build a JSON report and SVG preview for the isolated two-panel experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.garment.pattern.two_panel_cut_on_sleeve import (
    build_two_panel_cut_on_sleeve_tshirt_pattern,
    validate_two_panel_pattern,
)
from app.garment.pattern.mens_xl_tshirt_pattern import load_mens_xl_measurement_profile
from app.garment.pattern.two_panel_landmark_mapping import apply_garmentiq_landmarks


def _edge_json(edge):
    return {
        "name": edge.name,
        "start": list(edge.start),
        "end": list(edge.end),
        "curve_type": edge.curve_type,
        "control_points": [list(point) for point in edge.control_points],
    }


def write_svg(pattern, path: Path) -> None:
    width, height, scale, gap = 1500, 1050, 9.0, 100.0
    pieces = list(pattern.pieces)
    all_x = [point[0] for piece in pieces for edge in piece.boundary
             for point in (edge.start, *edge.control_points, edge.end)]
    all_y = [point[1] for piece in pieces for edge in piece.boundary
             for point in (edge.start, *edge.control_points, edge.end)]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    panel_width = (max_x - min_x) * scale
    panel_height = (max_y - min_y) * scale
    total_width = panel_width * 2 + gap + 160
    total_height = panel_height + 180
    offset_y = 90 - min_y * scale

    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width:.0f}" '
        f'height="{total_height:.0f}" viewBox="0 0 {total_width:.0f} {total_height:.0f}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#20242a}.edge{fill:none;stroke:#245b91;stroke-width:2.2}.opening{stroke:#d17a25;stroke-dasharray:7 5}.seam{stroke:#245b91}</style>',
    ]
    for index, piece in enumerate(pieces):
        x_offset = 70 + index * (panel_width + gap)
        chunks.append(
            f'<text x="{x_offset + panel_width/2:.1f}" y="42" text-anchor="middle" '
            f'font-size="25" font-weight="bold">{piece.name.replace("_", " ").title()}</text>'
        )
        for edge in piece.boundary:
            start = (x_offset + (edge.start[0] - min_x) * scale,
                     offset_y + edge.start[1] * scale)
            end = (x_offset + (edge.end[0] - min_x) * scale,
                   offset_y + edge.end[1] * scale)
            d = f"M {start[0]:.2f},{start[1]:.2f}"
            if edge.curve_type == "quadratic_bezier":
                p = edge.control_points[0]
                d += f" Q {x_offset + (p[0]-min_x)*scale:.2f},{offset_y+p[1]*scale:.2f} {end[0]:.2f},{end[1]:.2f}"
            else:
                for p in edge.control_points:
                    d += f" L {x_offset + (p[0]-min_x)*scale:.2f},{offset_y+p[1]*scale:.2f}"
                d += f" L {end[0]:.2f},{end[1]:.2f}"
            opening = edge.name in {"neckline", "hem"} or "cuff_opening" in edge.name
            chunks.append(f'<path class="edge {"opening" if opening else "seam"}" d="{d}"/>')
        chunks.append(
            f'<text x="{x_offset + panel_width/2:.1f}" y="{total_height-25:.1f}" '
            f'text-anchor="middle" font-size="16">Stitch line · dimensions in cm</text>'
        )
    chunks.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks), encoding="utf-8")



def write_svg_document(document: dict, path: Path) -> None:
    """Render the landmark-derived panel edges, not the discarded baseline."""
    pieces = document["pieces"]
    all_points = [
        point
        for piece in pieces
        for edge in piece["edges"]
        for point in (edge["start"], *edge.get("control_points", []), edge["end"])
    ]
    min_x = min(point[0] for point in all_points)
    max_x = max(point[0] for point in all_points)
    min_y = min(point[1] for point in all_points)
    max_y = max(point[1] for point in all_points)
    scale, gap = 9.0, 100.0
    panel_width = (max_x - min_x) * scale
    panel_height = (max_y - min_y) * scale
    total_width = panel_width * 2 + gap + 140
    total_height = panel_height + 150
    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width:.0f}" height="{total_height:.0f}" viewBox="0 0 {total_width:.0f} {total_height:.0f}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#20242a}.edge{fill:none;stroke:#245b91;stroke-width:2.2}.opening{stroke:#d17a25;stroke-dasharray:7 5}</style>',
    ]
    for index, piece in enumerate(pieces):
        x_offset = 70 + index * (panel_width + gap)
        chunks.append(
            f'<text x="{x_offset + panel_width/2:.1f}" y="32" text-anchor="middle" font-size="22" font-weight="bold">{piece["name"].replace("_", " ").title()}</text>'
        )
        for edge in piece["edges"]:
            chain = [edge["start"], *edge.get("control_points", []), edge["end"]]
            d = f"M {x_offset + (chain[0][0]-min_x)*scale:.2f},{50 + (chain[0][1]-min_y)*scale:.2f}"
            for point in chain[1:]:
                d += f" L {x_offset + (point[0]-min_x)*scale:.2f},{50 + (point[1]-min_y)*scale:.2f}"
            opening = edge["name"] in {"neckline", "hem"} or "cuff_opening" in edge["name"]
            chunks.append(f'<path class="edge {"opening" if opening else ""}" d="{d}"/>')
    chunks.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--landmark-summary", type=Path,
        default=Path("image/test/garment_reconstruction/diagnostics/my-shirt-input-hrnet-summary.json"),
    )
    args = parser.parse_args()

    profile = (
        json.loads(args.profile.read_text(encoding="utf-8"))
        if args.profile
        else load_mens_xl_measurement_profile()
    )
    pattern = build_two_panel_cut_on_sleeve_tshirt_pattern(profile)
    validation = validate_two_panel_pattern(pattern)
    if not args.landmark_summary.is_file():
        raise FileNotFoundError(f"GarmentIQ landmark summary not found: {args.landmark_summary}")
    landmark_summary = json.loads(args.landmark_summary.read_text(encoding="utf-8"))
    document = {
        "schema_version": 1,
        "construction": "experimental_cut_on_sleeve",
        "profile_name": pattern.profile_name,
        "unit": pattern.unit,
        "piece_count": len(pattern.pieces),
        "pieces": [
            {
                "name": piece.name,
                "cut_quantity": piece.cut_quantity,
                "edges": [_edge_json(edge) for edge in piece.boundary],
                "landmarks": {name: list(point) for name, point in piece.landmarks.items()},
                "cut_boundary": [list(point) for point in piece.cut_boundary],
            }
            for piece in pattern.pieces
        ],
        "seams": [
            {
                "name": seam.name,
                "edge_a": {"piece": seam.edge_a.piece_name, "name": seam.edge_a.edge_name},
                "edge_b": {"piece": seam.edge_b.piece_name, "name": seam.edge_b.edge_name},
                "reverse_b": seam.reverse_b,
            }
            for seam in pattern.seams
        ],
        "openings": [
            {"name": opening.name, "piece": opening.edge.piece_name, "edge": opening.edge.edge_name}
            for opening in pattern.openings
        ],
        "validation": validation,
        "blender_assembly_status": "not_yet_implemented",
    }
    document = apply_garmentiq_landmarks(document, landmark_summary, profile)
    document["garmentiq_landmark_summary"] = str(args.landmark_summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "two-panel-pattern.json").write_text(
        json.dumps(document, indent=2), encoding="utf-8"
    )
    write_svg_document(document, args.output_dir / "two-panel-pattern.svg")
    print(json.dumps({
        "status": validation["status"],
        "pieces": validation["piece_count"],
        "seams": validation["seam_count"],
        "landmark_mapping": document["landmark_mapping"],
        "landmark_sewing_edge_validation": document["landmark_sewing_edge_validation"],
        "report": str(args.output_dir / "two-panel-pattern.json"),
        "preview": str(args.output_dir / "two-panel-pattern.svg"),
    }, indent=2))


if __name__ == "__main__":
    main()
