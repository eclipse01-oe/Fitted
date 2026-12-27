"""Tests for strict checkpoint state-dictionary compatibility."""

import unittest

from app.garment.landmark.checkpoint_validation import validate_checkpoint_state_dict


class ShapeTensor:
    def __init__(self, *shape):
        self.shape = shape


class CheckpointValidationTests(unittest.TestCase):
    def test_accepts_an_exact_state_dictionary(self):
        expected = {
            "layer.weight": ShapeTensor(3, 2),
            "layer.bias": ShapeTensor(3),
        }
        supplied = {
            "layer.weight": ShapeTensor(3, 2),
            "layer.bias": ShapeTensor(3),
        }
        self.assertIsNone(validate_checkpoint_state_dict(expected, supplied))

    def test_rejects_missing_and_unexpected_keys(self):
        expected = {"layer.weight": ShapeTensor(3, 2)}
        supplied = {"other.weight": ShapeTensor(3, 2)}
        with self.assertRaisesRegex(RuntimeError, "missing keys"):
            validate_checkpoint_state_dict(expected, supplied)

    def test_rejects_shape_mismatches(self):
        expected = {"layer.weight": ShapeTensor(3, 2)}
        supplied = {"layer.weight": ShapeTensor(3, 4)}
        with self.assertRaisesRegex(RuntimeError, "shape mismatches"):
            validate_checkpoint_state_dict(expected, supplied)

    def test_rejects_entries_without_tensor_shapes(self):
        expected = {"layer.weight": ShapeTensor(3, 2)}
        supplied = {"layer.weight": object()}
        with self.assertRaisesRegex(TypeError, "does not expose a tensor shape"):
            validate_checkpoint_state_dict(expected, supplied)


if __name__ == "__main__":
    unittest.main()
