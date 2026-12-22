"""Opt-in: make front shoulder and side seams the same length as the back ones.

This changes geometry observed in the front image, so it only runs when asked:
    python -m app.garment.pattern.seam_match PATTERN.json
"""
from __future__ import annotations

import json
import sys
from math import dist
from pathlib import Path
from typing import Any

TOLERANCE_MM = 1.0


def _length(points: list) -> float:
    return sum(dist(a, b) for a, b in zip(points, points[1:]))


def _point_at(points: list, target: float) -> list[float]:
    """Point at an arc length along a path, extending the last segment if needed."""
    walked = 0.0
    for index, (a, b) in enumerate(zip(points, points[1:])):
        step = dist(a, b)
        if walked + step >= target or index == len(points) - 2:
            t = (target - walked) / max(step, 1e-9)
            return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        walked += step
    raise ValueError("A seam needs at least two points.")


def _move_end(piece: dict[str, Any], end: list, delta: list, radius: float) -> None:
    """Move one corner, fading the change out over the surrounding outline."""
    paths = [piece["outline"], *(edge["points"] for edge in piece["edges"])]
    origin = list(end)
    for path in paths:
        for point in path:
            weight = max(0.0, 1.0 - dist(point, origin) / radius)
            point[0] += delta[0] * weight
            point[1] += delta[1] * weight


def match_seam_lengths(document: dict[str, Any]) -> dict[str, Any]:
    pieces = {piece["name"]: piece for piece in document["pieces"]}
    front, back = pieces["front_bodice"], pieces["back_bodice"]
    for piece in (front, back):
        piece["outline"] = [list(map(float, p)) for p in piece["outline"]]
        for edge in piece["edges"]:
            edge["points"] = [list(map(float, p)) for p in edge["points"]]
    edges = {e["name"]: e for piece in (front, back) for e in piece["edges"]}
    for side in ("left", "right"):
        for part, radius in (("shoulder", 120.0), ("side", 300.0)):
            seam = edges[f"front_{side}_{part}"]["points"]
            target = _length(edges[f"back_{side}_{part}"]["points"])
            for _ in range(20):
                if abs(_length(seam) - target) <= TOLERANCE_MM:
                    break
                # The moving end is the shoulder tip, or the hem corner.
                pick = (lambda p: abs(p[0])) if part == "shoulder" else (lambda p: p[1])
                if pick(seam[0]) > pick(seam[-1]):
                    seam.reverse()
                new_end = _point_at(seam, target)
                delta = [new_end[0] - seam[-1][0], new_end[1] - seam[-1][1]]
                _move_end(front, seam[-1], delta, radius)
            else:
                raise ValueError(f"Could not match the {side} {part} seam lengths.")
    return document


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = match_seam_lengths(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
