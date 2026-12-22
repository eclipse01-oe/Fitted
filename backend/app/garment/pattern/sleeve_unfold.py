"""Unfold image-guided half sleeves into full flat sleeve pieces.

A flat-lay view shows a sleeve folded along its top. The front observations
and the back observations are each one half of the cut piece. This joins the
halves on opposite sides of a straight fold line (shoulder to outer cuff).
Each half is moved rigidly, so its sewing-edge lengths are preserved.
"""
from __future__ import annotations

import json
import sys
from math import atan2, cos, dist, pi, sin
from pathlib import Path
from typing import Any

SLEEVES = ("left_sleeve", "right_sleeve")


def _starting_near(path: list, point) -> list:
    return path if dist(path[0], point) <= dist(path[-1], point) else path[::-1]


def _midpoint(a, b) -> list[float]:
    return [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]


def unfold_sleeve(piece: dict[str, Any]) -> None:
    if piece.get("unfolded"):
        return
    name = piece["name"]
    edges = {edge["name"]: edge for edge in piece["edges"]}

    def half(view: str):
        cap, underarm, cuff = (
            [list(map(float, p)) for p in edges[f"{name}_{view}_{part}"]["points"]]
            for part in ("cap", "underarm", "cuff")
        )
        # Orient: cap armpit->apex, underarm armpit->cuff, cuff inner->outer.
        if min(dist(cap[0], p) for p in (underarm[0], underarm[-1])) > min(
            dist(cap[-1], p) for p in (underarm[0], underarm[-1])
        ):
            cap.reverse()
        underarm = _starting_near(underarm, cap[0])
        cuff = _starting_near(cuff, underarm[-1])
        return cap, underarm, cuff

    front, back = half("front"), half("back")
    apex, outer = front[0][-1], front[2][-1]
    fold = atan2(outer[1] - apex[1], outer[0] - apex[0])
    back_apex, back_outer = back[0][-1], back[2][-1]
    back_fold = atan2(back_outer[1] - back_apex[1], back_outer[0] - back_apex[0])

    def mirror(p):
        # Express p relative to the back fold line, flip it, re-attach it.
        dx, dy = p[0] - back_apex[0], p[1] - back_apex[1]
        along = dx * cos(back_fold) + dy * sin(back_fold)
        across = -dx * sin(back_fold) + dy * cos(back_fold)
        return [
            apex[0] + along * cos(fold) + across * sin(fold),
            apex[1] + along * sin(fold) - across * cos(fold),
        ]

    back = tuple([mirror(p) for p in path] for path in back)

    # Close the four junctions exactly.
    back[0][-1] = list(apex)
    front[2][-1] = back[2][-1] = _midpoint(front[2][-1], back[2][-1])
    for cap, underarm, cuff in (front, back):
        cap[0] = underarm[0] = _midpoint(cap[0], underarm[0])
        underarm[-1] = cuff[0] = _midpoint(underarm[-1], cuff[0])

    # Turn the whole piece so the fold runs straight down (+y). The sleeve
    # mapping reads x as distance around the arm and y as distance along it.
    spin = pi / 2.0 - fold
    for path in (*front, *back):
        for index, (x, y) in enumerate(path):
            dx, dy = x - apex[0], y - apex[1]
            path[index] = [
                apex[0] + dx * cos(spin) - dy * sin(spin),
                apex[1] + dx * sin(spin) + dy * cos(spin),
            ]

    for view, (cap, underarm, cuff) in (("front", front), ("back", back)):
        edges[f"{name}_{view}_cap"]["points"] = cap
        edges[f"{name}_{view}_underarm"]["points"] = underarm
        edges[f"{name}_{view}_cuff"]["points"] = cuff
        guide = edges.get(f"{name}_{view}_outline")
        if guide is not None:
            guide["points"] = [list(front[0][-1]), list(front[2][-1])]

    piece["outline"] = (
        front[0]                    # front cap: armpit -> apex
        + back[0][::-1][1:]         # back cap: apex -> armpit
        + back[1][1:]               # back underarm: armpit -> cuff
        + back[2][1:]               # back cuff half: inner -> fold
        + front[2][::-1][1:]        # front cuff half: fold -> inner
        + front[1][::-1][1:-1]      # front underarm: cuff -> armpit
    )
    piece["unfolded"] = True


def unfold_sleeves(document: dict[str, Any]) -> dict[str, Any]:
    for piece in document.get("pieces", []):
        if piece.get("name") in SLEEVES:
            unfold_sleeve(piece)
    return document


if __name__ == "__main__":
    target = Path(sys.argv[1])
    result = unfold_sleeves(json.loads(target.read_text(encoding="utf-8")))
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
