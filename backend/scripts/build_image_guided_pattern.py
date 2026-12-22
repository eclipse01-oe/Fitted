"""Create a calibrated 2D pattern document from front/back garment photos.

Example:
    python scripts/build_image_guided_pattern.py \
        --front images/reference/front.jpg \
        --back images/reference/back.jpg \
        --references references/garment_scale_references.json \
        --output image/test/pattern_geometry/calibrated_pattern_geometry.json

The reference JSON must provide at least two independent physical spans per
view. A span is the known physical distance between the named detected
landmarks in that specific photograph.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.config.settings import root_path
from app.garment.landmark.landmark_service import GarmentLandmarkService
from app.garment.main import CreateGarment
from app.garment.pattern.coordinate_calibration import ViewScaleReference
from app.garment.pattern.image_guided_pattern_bridge import (
    ImageGuidedPatternBridge,
)
from app.garment.pattern.image_guided_reconstruction import (
    ImageGuidedGarmentReconstructor,
)
from app.garment.pattern.reconstruction_types import ObservedFeaturePath


DEFAULT_MODEL = root_path / "models" / "garmentiq" / "hrnet.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct four shirt panels from front/back images and export "
            "a physically calibrated millimetre pattern document."
        )
    )
    parser.add_argument("--front", required=True, type=Path, help="Front-view garment photograph.")
    parser.add_argument("--back", required=True, type=Path, help="Back-view photograph of the same garment.")
    parser.add_argument(
        "--references",
        required=True,
        type=Path,
        help="JSON file containing at least two physical landmark spans per view.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output calibrated pattern JSON path.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"GarmentIQ HRNet checkpoint (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu or cuda.")
    parser.add_argument(
        "--max-width",
        type=int,
        default=1000,
        help="Resize wider input images to this width before inference (default: 1000).",
    )
    parser.add_argument(
        "--debug-output-dir",
        type=Path,
        help="Optional directory for cutouts, masks, boundaries, and landmark visualizations.",
    )
    parser.add_argument(
        "--feature-paths",
        type=Path,
        help=(
            "Optional JSON object with front/back arrays of traced internal "
            "seam paths. Points use original-image pixels."
        ),
    )
    parser.add_argument(
        "--calibration-tolerance",
        type=float,
        default=0.05,
        help="Maximum spread among repeated references on the same axis (default: 0.05).",
    )
    parser.add_argument(
        "--seam-length-tolerance",
        type=float,
        default=0.15,
        help="Maximum relative sewing-edge length mismatch (default: 0.15).",
    )
    return parser.parse_args()


def load_references(path: Path) -> tuple[ViewScaleReference, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Scale-reference JSON not found: {path}")

    document = json.loads(path.read_text(encoding="utf-8"))
    raw_references = (
        document.get("references")
        if isinstance(document, dict)
        else None
    )
    if not isinstance(raw_references, list):
        raise ValueError(
            "Scale-reference JSON must contain a 'references' array."
        )

    references = []
    for index, item in enumerate(raw_references):
        if not isinstance(item, dict):
            raise TypeError(f"Reference #{index + 1} must be a JSON object.")
        try:
            references.append(
                ViewScaleReference(
                    view=item["view"],
                    start_landmark=item["start_landmark"],
                    end_landmark=item["end_landmark"],
                    physical_length=float(item["physical_length"]),
                    unit=item["unit"],
                    label=item["label"],
                    physical_axis=item.get("physical_axis"),
                    physical_direction=int(item.get("physical_direction", 1)),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid scale reference #{index + 1}: {exc}"
            ) from exc

    if not references:
        raise ValueError("At least one scale reference is required per view.")
    return tuple(references)


def load_feature_paths(path: Path | None) -> dict[str, tuple[ObservedFeaturePath, ...]]:
    """Load explicitly traced armhole paths in original-image pixel coordinates."""
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Feature-path JSON not found: {path}")

    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) - {"front", "back"}:
        raise ValueError("Feature-path JSON must be an object with front/back arrays.")

    result: dict[str, tuple[ObservedFeaturePath, ...]] = {}
    for view in ("front", "back"):
        raw_paths = document.get(view, [])
        if not isinstance(raw_paths, list):
            raise ValueError(f"Feature-path entry '{view}' must be an array.")
        parsed = []
        for index, item in enumerate(raw_paths):
            if not isinstance(item, dict):
                raise ValueError(f"{view}[{index}] must be an object.")
            try:
                parsed.append(ObservedFeaturePath(
                    name=item["name"],
                    points=tuple(
                        (float(point[0]), float(point[1]))
                        for point in item["points"]
                    ),
                    source=item.get("source", "manual_trace"),
                    confidence=item.get("confidence"),
                ))
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"Invalid feature path {view}[{index}]: {exc}") from exc
        if parsed:
            result[view] = tuple(parsed)
    return result


def save_document(document: dict[str, Any], output_path: Path) -> Path:
    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def main() -> None:
    args = parse_args()
    front_path = args.front.expanduser().resolve()
    back_path = args.back.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    references = load_references(args.references.expanduser().resolve())
    feature_paths = load_feature_paths(
        args.feature_paths.expanduser().resolve() if args.feature_paths else None
    )

    for label, path in (
        ("Front image", front_path),
        ("Back image", back_path),
        ("GarmentIQ model", model_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    if args.max_width <= 0:
        raise ValueError("--max-width must be positive.")

    landmark_service = GarmentLandmarkService(
        model_path=model_path,
        device=args.device,
    )
    creator = CreateGarment(
        landmark_service=landmark_service,
        output_dir=args.debug_output_dir,
        max_width=args.max_width,
    )
    garment = creator.create(
        front_image=front_path,
        back_image=back_path,
        profile_name="short_sleeve_shirt",
    )
    reconstruction = ImageGuidedGarmentReconstructor().reconstruct(
        garment,
        feature_paths_by_view=feature_paths,
    )

    construction = garment.profile.construction
    if construction is None:
        raise ValueError(
            f"Profile '{garment.profile.name}' has no physical pattern construction."
        )

    bridge = ImageGuidedPatternBridge(
        calibration_tolerance=args.calibration_tolerance,
        seam_length_tolerance=args.seam_length_tolerance,
    )
    document = bridge.build_document(
        reconstruction,
        construction,
        references,
    )
    output_path = save_document(document, args.output)

    physical_scale = document["physical_scale"]
    sewing = document["sewing_validation"]
    print("IMAGE-GUIDED PHYSICAL PATTERN")
    print("Garment ID:", garment.id)
    print("Profile:", garment.profile.name)
    print("Output:", output_path)
    print("Scale calibration:", physical_scale["status"])
    print(
        "Front directional scales:",
        f"horizontal={physical_scale['front_horizontal_pixels_per_mm']:.6f} px/mm;",
        f"vertical={physical_scale['front_vertical_pixels_per_mm']:.6f} px/mm",
    )
    print(
        "Back directional scales:",
        f"horizontal={physical_scale['back_horizontal_pixels_per_mm']:.6f} px/mm;",
        f"vertical={physical_scale['back_vertical_pixels_per_mm']:.6f} px/mm",
    )
    print("Independent scale validation:", physical_scale["independently_validated"])
    print("Pattern pieces:", len(document["pieces"]))
    print("Inferred edges:", document["inferred_edge_count"])
    print(
        "Sewing compatibility:",
        "PASS" if sewing["all_seams_compatible"] else "REVIEW REQUIRED",
    )
    for check in sewing["checks"]:
        print(
            f"  {check['name']}: {check['status']} "
            f"({check['length_a_mm']:.1f} mm / "
            f"{check['length_b_mm']:.1f} mm; "
            f"difference={check['relative_difference']:.1%})"
        )
    print(
        "Sewing edge lengths compatible:",
        sewing["length_compatibility_passed"],
    )
    print("Sewing readiness: NOT VERIFIED")
    if document["requires_visual_review"]:
        print(
            "Visual review is required: inferred curves and/or seam "
            "length mismatches remain."
        )


if __name__ == "__main__":
    main()
