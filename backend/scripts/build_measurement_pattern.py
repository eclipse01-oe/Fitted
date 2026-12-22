"""Generate a Blender-ready 2D T-shirt pattern from a measurement profile.

This is a measurement-driven 2D pattern generator. It does not use a mannequin,
run cloth simulation, or claim that synthetic validation measurements describe
a physical garment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.garment.pattern.mens_xl_tshirt_pattern import (
    build_measurement_driven_short_sleeve_tshirt_pattern,
    load_mens_xl_measurement_profile,
)
from app.garment.pattern.pattern_geometry_export import build_garment_pattern_document


DEFAULT_PROFILE = (
    BACKEND_ROOT
    / "app"
    / "garment"
    / "garment_config"
    / "measurement_profiles"
    / "mens_xl_oversized_drop_shoulder_tshirt.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a Blender-ready 2D pattern from declared T-shirt measurements."
    )
    parser.add_argument("--measurements", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument(
        "--output",
        type=Path,
        default=BACKEND_ROOT
        / "image"
        / "test"
        / "measurement_pattern"
        / "mens_xl_oversized_drop_shoulder_tshirt_pattern.json",
    )
    args = parser.parse_args()

    profile_path = args.measurements.expanduser().resolve()
    if not profile_path.is_file():
        raise FileNotFoundError(f"Measurement profile not found: {profile_path}")

    profile = load_mens_xl_measurement_profile(profile_path)
    pattern = build_measurement_driven_short_sleeve_tshirt_pattern(profile)
    document = build_garment_pattern_document(pattern)
    document["measurement_basis"] = profile["profile"].get("measurement_basis")
    document["measurements"] = {
        "unit": profile["profile"]["unit"],
        "body": profile["body_measurements"],
        "finished_garment": profile["finished_garment_measurements"],
        "pattern": profile["pattern_measurements"],
    }
    document["notes"] = profile.get("notes", [])

    destination = args.output.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)

    print("MEASUREMENT-DRIVEN 2D GARMENT PATTERN")
    print("Profile:", pattern.profile_name)
    print("Measurement basis:", profile["profile"].get("measurement_basis"))
    print("Units:", document["units"])
    print("Pieces:", len(document["pieces"]))
    print("Sewing seams:", len(document["seams"]))
    print("Output:", destination)


if __name__ == "__main__":
    main()
