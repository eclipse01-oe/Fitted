"""Pure validation for model checkpoint state-dictionary compatibility."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def validate_checkpoint_state_dict(
    expected_state: Mapping[str, Any],
    checkpoint_state: Mapping[str, Any],
) -> None:
    """Reject missing, unexpected, or shape-incompatible model tensors."""
    if not isinstance(expected_state, Mapping) or not isinstance(checkpoint_state, Mapping):
        raise TypeError("Expected model and checkpoint state dictionaries.")

    expected_keys = set(expected_state)
    checkpoint_keys = set(checkpoint_state)
    missing = sorted(expected_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - expected_keys)
    shape_mismatches = []
    for key in sorted(expected_keys & checkpoint_keys):
        try:
            expected_shape = tuple(expected_state[key].shape)
            checkpoint_shape = tuple(checkpoint_state[key].shape)
        except AttributeError as exc:
            raise TypeError(
                f"Checkpoint entry {key!r} does not expose a tensor shape."
            ) from exc
        if expected_shape != checkpoint_shape:
            shape_mismatches.append((key, expected_shape, checkpoint_shape))

    if missing or unexpected or shape_mismatches:
        details = []
        if missing:
            details.append(f"missing keys: {missing[:8]}")
        if unexpected:
            details.append(f"unexpected keys: {unexpected[:8]}")
        if shape_mismatches:
            details.append("shape mismatches: " + repr(shape_mismatches[:8]))
        raise RuntimeError(
            "HRNet checkpoint is not fully compatible with the expected model: "
            + "; ".join(details)
        )
