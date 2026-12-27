"""Strict HRNet checkpoint-loading tests."""

import tempfile
import unittest
from pathlib import Path

import torch

from app.garment.landmark.landmark_service import load_checkpoint_strict


class StrictCheckpointLoadingTests(unittest.TestCase):
    def test_loads_an_exact_state_dictionary(self):
        source = torch.nn.Sequential(torch.nn.Linear(2, 3))
        target = torch.nn.Sequential(torch.nn.Linear(2, 3))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "hrnet-test.pth"
            torch.save(source.state_dict(), checkpoint)
            loaded = load_checkpoint_strict(target, checkpoint, "cpu")

        self.assertFalse(loaded.training)
        for name, tensor in source.state_dict().items():
            self.assertTrue(torch.equal(tensor, loaded.state_dict()[name]))

    def test_rejects_partial_or_shape_incompatible_checkpoint(self):
        source = torch.nn.Sequential(torch.nn.Linear(4, 3))
        target = torch.nn.Sequential(torch.nn.Linear(2, 3))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "incompatible.pth"
            torch.save(source.state_dict(), checkpoint)
            with self.assertRaisesRegex(RuntimeError, "not fully compatible"):
                load_checkpoint_strict(target, checkpoint, "cpu")

    def test_rejects_non_state_dictionary_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "wrapped.pth"
            torch.save({"state_dict": {"weight": torch.ones(1)}}, checkpoint)
            with self.assertRaisesRegex(TypeError, "flat state dictionary"):
                load_checkpoint_strict(torch.nn.Linear(1, 1), checkpoint, "cpu")


if __name__ == "__main__":
    unittest.main()
