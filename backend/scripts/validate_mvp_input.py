"""Validate and normalize a FITTED MVP flat-lay input manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.garment.pattern.mvp_input import (
    MVPInputValidationError,
    normalize_mvp_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and normalize a versioned FITTED MVP input manifest."
    )
    parser.add_argument("--input", required=True, type=Path, help="MVP input manifest JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the normalized input metadata JSON.",
    )
    args = parser.parse_args()

    try:
        normalized = normalize_mvp_manifest(args.input)
    except MVPInputValidationError as exc:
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

    print("MVP INPUT VALIDATION")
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
    print("Status: READY")
    for warning in normalized.warnings:
        print("WARNING:", warning)


if __name__ == "__main__":
    main()
