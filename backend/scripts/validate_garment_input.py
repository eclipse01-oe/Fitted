"""Validate and normalize a FITTED image-guided garment input manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.garment.pattern.garment_input import (
    GarmentInputValidationError,
    normalize_garment_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and normalize a versioned FITTED garment input manifest."
    )
    parser.add_argument("--input", required=True, type=Path, help="garment input manifest JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the normalized input metadata JSON.",
    )
    args = parser.parse_args()

    try:
        normalized = normalize_garment_manifest(args.input)
    except GarmentInputValidationError as exc:
        print(str(exc))
        raise SystemExit(2) from exc

    document = normalized.to_document()
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
        print("Normalized input:", output)

    print("GARMENT INPUT VALIDATION")
    print("Garment:", normalized.garment_id)
    print("Profile:", normalized.profile_name)
    print("Images:", ", ".join(
        f"{view}={data['width_px']}x{data['height_px']}"
        for view, data in normalized.images.items()
    ))
    print("Measurement groups:", ", ".join(
        f"{group}={len(values)}"
        for group, values in normalized.measurements.items()
    ))
    print("Scale references:", len(normalized.scale_references))
    print("Status:", document["validation"]["status"].upper())
    print("Can reconstruct:", document["validation"]["can_reconstruct"])
    completeness = document["validation"]["measurement_completeness"]
    for stage, label in (
        ("two_dimensional_reconstruction", "2D reconstruction"),
        ("mannequin_fitting", "Mannequin fitting"),
    ):
        stage_report = completeness[stage]
        print(f"{label} measurement-ready:", stage_report["measurements_ready"])
        if stage_report["missing_required"]:
            print(
                f"{label} missing required measurements:",
                ", ".join(stage_report["missing_required"]),
            )
        if stage_report["missing_recommended"]:
            print(
                f"{label} missing recommended measurements:",
                ", ".join(stage_report["missing_recommended"]),
            )
    for item in completeness["conditional"]:
        print(
            "CONDITIONAL:",
            ", ".join(item["measurements"]),
            "-", item["condition"],
        )
    for warning in normalized.warnings:
        print("WARNING:", warning)


if __name__ == "__main__":
    main()
