"""Run the real GarmentIQ HRNet adapter on a shirt image and save diagnostics.

Run from the backend directory:
    python3 scripts/run_hrnet_landmark_smoke.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.garment.utils.garmentiq_landmark_detector import GarmentIQLandmarkDetector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("image/shirt.jpeg"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("image/test/hrnet-smoke"),
    )
    parser.add_argument("--profile", default="short_sleeve_shirt")
    parser.add_argument("--view", choices=("front", "back"), default="front")
    args = parser.parse_args()

    image_path = args.image.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input garment image not found: {image_path}")

    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    detector = GarmentIQLandmarkDetector()
    landmarks = detector(rgb, view=args.view, profile_name=args.profile)

    overlay = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    for name, (x, y) in landmarks.items():
        point = (int(round(x)), int(round(y)))
        cv2.circle(overlay, point, 7, (40, 220, 70), -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, point, 10, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.putText(
            overlay,
            name,
            (point[0] + 9, point[1] - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 20, 20),
            3,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            name,
            (point[0] + 9, point[1] - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = output_dir / f"hrnet-{args.view}-landmarks.png"
    metadata_path = output_dir / f"hrnet-{args.view}-landmarks.json"
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"Could not write landmark overlay: {overlay_path}")

    metadata = {
        "profile_name": args.profile,
        "view": args.view,
        "source_image": str(image_path),
        "source_size": [int(rgb.shape[1]), int(rgb.shape[0])],
        "model_path": str(detector.model_path),
        "device": detector.device,
        "landmarks": {
            name: [float(point[0]), float(point[1])]
            for name, point in landmarks.items()
        },
        "raw_garmentiq_scores": detector.last_confidences,
        "raw_model_coordinate_count": int(len(detector.last_raw_coordinates)),
        "raw_model_scores": detector.last_raw_confidences.reshape(-1).tolist(),
        "unmapped_model_keypoint_ids": list(detector.last_unmapped_keypoint_ids),
        "fitted_mapping_status": detector.last_mapping_status,
        "mapping_warning": "FITTED side correspondence remains candidate; verify front/back left-right orientation visually.",
        "overlay": overlay_path.name,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
