"""Download the paired flat-lay reference photos for the NL3600 shirt test."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_DIR / "images" / "reference"
REFERENCE_IMAGES = {
    "front": (
        "https://www.theclothingspace.com/cdn/shop/files/41010_f_fm.jpg?v=1777714845&width=900",
        "next_level_nl3600_front.jpg",
    ),
    "back": (
        "https://www.theclothingspace.com/cdn/shop/files/41010_b_fm.jpg?v=1777714847&width=900",
        "next_level_nl3600_back.jpg",
    ),
}


def download_image(url: str, destination: Path, *, force: bool) -> None:
    if destination.is_file() and not force:
        with Image.open(destination) as image:
            image.verify()
        print(f"Using existing image: {destination}")
        return

    request = Request(
        url,
        headers={
            "User-Agent": "FITTED garment reconstruction research/1.0",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )
    with urlopen(request, timeout=45) as response:
        content_type = response.headers.get("Content-Type", "")
        image_bytes = response.read()

    if not content_type.lower().startswith("image/"):
        raise ValueError(
            f"Expected an image from {url}, received Content-Type {content_type!r}."
        )

    with Image.open(BytesIO(image_bytes)) as image:
        image.verify()

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(image_bytes)
    temporary.replace(destination)
    with Image.open(destination) as image:
        print(
            f"Downloaded {destination.name}: {image.width}x{image.height} "
            f"({image.format})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the matched front/back flat-lay NL3600 reference images."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing local images.",
    )
    args = parser.parse_args()

    for view, (url, filename) in REFERENCE_IMAGES.items():
        try:
            download_image(url, OUTPUT_DIR / filename, force=args.force)
        except Exception as exc:
            raise RuntimeError(
                f"Could not prepare the {view} reference image: {exc}"
            ) from exc

    print("Reference images are ready.")
    print(
        "Reminder: the XL chart values are a documented test reference; the "
        "photographed sample size is not confirmed."
    )


if __name__ == "__main__":
    main()
