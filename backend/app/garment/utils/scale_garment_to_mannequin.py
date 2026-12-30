"""Uniformly scale garment measurements into mannequin height space.

This stage stays separate from image preprocessing. Image normalization uses
original garment measurements; this module creates a derived dataset for 3D.
Original values are never modified.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping

_UNIT_TO_CM = {"mm": 0.1, "cm": 1.0, "m": 100.0, "in": 2.54}


@dataclass(frozen=True)
class MannequinScale:
    human_reference_height_cm: float
    mannequin_height_cm: float
    factor: float

    @classmethod
    def from_heights(cls, human_reference_height_cm: float, mannequin_height_cm: float) -> "MannequinScale":
        human = _positive_finite(human_reference_height_cm, "human_reference_height_cm")
        mannequin = _positive_finite(mannequin_height_cm, "mannequin_height_cm")
        return cls(human, mannequin, mannequin / human)


def _positive_finite(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number.") from exc
    if not isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return result


def scale_measurement_groups(measurements: Mapping[str, Any], scale: MannequinScale) -> dict[str, Any]:
    """Return a scaled copy of measurement groups, retaining original units."""
    if not isinstance(measurements, Mapping):
        raise ValueError("measurements must be a mapping of measurement groups.")
    result = deepcopy(dict(measurements))
    for group_name, entries in result.items():
        if not isinstance(entries, list):
            raise ValueError(f"Measurement group {group_name!r} must be a list.")
        scaled_entries = []
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Measurement {group_name}[{index}] must be an object.")
            item = deepcopy(dict(entry))
            if "value" not in item or "unit" not in item:
                raise ValueError(f"Measurement {group_name}[{index}] requires value and unit.")
            unit = str(item["unit"]).lower()
            if unit not in _UNIT_TO_CM:
                raise ValueError(f"Unsupported measurement unit {item['unit']!r} at {group_name}[{index}].")
            value = _positive_finite(item["value"], f"{group_name}[{index}].value")
            item["value"] = value * scale.factor
            scaled_entries.append(item)
        result[group_name] = scaled_entries
    return result


def build_mannequin_scaled_measurements(
    measurements: Mapping[str, Any],
    human_reference_height_cm: float,
    mannequin_height_cm: float,
) -> dict[str, Any]:
    """Build traceable original and mannequin-scaled measurement datasets."""
    scale = MannequinScale.from_heights(human_reference_height_cm, mannequin_height_cm)
    original = deepcopy(dict(measurements))
    return {
        "original": original,
        "mannequin_scaled": scale_measurement_groups(original, scale),
        "scaling": {
            "method": "uniform_height_ratio",
            "formula": "mannequin_height_cm / human_reference_height_cm",
            "human_reference_height_cm": scale.human_reference_height_cm,
            "mannequin_height_cm": scale.mannequin_height_cm,
            "scale_factor": scale.factor,
            "preserves_original": True,
        },
    }
