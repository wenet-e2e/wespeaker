import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class AverageModelTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "avg_model.pt"
        for epoch in (1, 2, 10, 11):
            weights = {"weight": torch.tensor([float(epoch)])}
            torch.save({"model": weights} if epoch == 10 else weights,
                       self.root / f"model_{epoch}.pt")

    def average(self, *options):
        repo = Path(__file__).resolve().parents[1]
        script = repo / "wespeaker/bin/average_model.py"
        args = [str(script), "--src_path", str(self.root),
                "--dst_model", str(self.dest)]
        with patch.object(sys, "argv", args + list(options)):
            runpy.run_path(str(script), run_name="__main__")
        return torch.load(self.dest, map_location="cpu")["weight"].item()

    def test_filter_before_selecting_last_epochs(self):
        value = self.average("--min_epoch", "2", "--max_epoch", "10",
                             "--num", "2")
        self.assertEqual(value, 6.0)

    def test_unrelated_outputs_are_not_epoch_checkpoints(self):
        (self.root / "model_backup.pt").touch()
        self.assertEqual(self.average("--num", "2"), 10.5)

    def test_insufficient_epochs_leave_destination_untouched(self):
        self.dest.write_bytes(b"previous run")
        with self.assertRaises(ValueError):
            self.average("--min_epoch", "10", "--num", "3")
        self.assertEqual(self.dest.read_bytes(), b"previous run")
