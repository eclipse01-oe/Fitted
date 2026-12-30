"""CLI entry point for creating mannequin-scaled garment measurement JSON.

Run from the backend directory:
python3 -m app.garment.utils.scale_garment_input \
  --input references/my-shirt-input.json \
  --human-height-cm 160 \
  --mannequin-height-cm 160 \
  --output references/my-shirt-mannequin-scaled.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.garment.utils.scale_garment_to_mannequin import build_mannequin_scaled_measurements


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Garment input JSON.")
    parser.add_argument("--human-height-cm", type=float, required=True,
                        help="Height of the human represented by the original measurements.")
    parser.add_argument("--mannequin-height-cm", type=float, required=True,
                        help="Physical height of the target mannequin.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination JSON path; source input is never overwritten.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Garment input not found: {args.input}")

    source = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or not isinstance(source.get("measurements"), dict):
        raise ValueError("Input JSON must contain a measurements object.")

    measurement_sets = build_mannequin_scaled_measurements(
        measurements=source["measurements"],
        human_reference_height_cm=args.human_height_cm,
        mannequin_height_cm=args.mannequin_height_cm,
    )
    output = {
        "schema_version": 1,
        "garment_id": source.get("garment_id"),
        "profile_name": source.get("profile_name"),
        "source_input": str(args.input),
        "measurement_sets": measurement_sets,
        "scale_references": source.get("scale_references", []),
        "garment_spec": source.get("garment_spec", {}),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved mannequin-scaled measurements: {args.output}")
    print(f"Uniform scale factor: {measurement_sets['scaling']['scale_factor']:.8f}")
    print(f"Original measurements preserved: {measurement_sets['scaling']['preserves_original']}")


if __name__ == "__main__":
    main()
