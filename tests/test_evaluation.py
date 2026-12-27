import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from lib.models.voxelpose import load_models
from tools.evaluate import count_hits, score


def pair():
    pred = np.zeros((10, 15, 5), dtype=np.float32)
    pred[:, :, 3] = -1
    truth = np.zeros((2, 15, 3), dtype=np.float32)
    truth[1, :, 0] = 1000.0
    return pred, truth


class EvaluationTests(unittest.TestCase):
    def test_duplicate_and_exact_threshold(self):
        pred, truth = pair()
        # Both proposals are closest to person 0. The higher score wins,
        # even though the lower-scoring pose has smaller distances.
        pred[:2, :, 3] = 0
        pred[0, :, 4] = 0.7
        pred[1, :, 4] = 0.9
        pred[1, :, 0] = 50.0
        pred[1, 0, 0] = 51.0
        self.assertEqual(count_hits(pred, truth), 14)

    def test_all_uses_global_counts_and_keeps_misses(self):
        pred, truth = pair()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "gt.npz", X=truth[None], Y=np.stack([truth, truth]))
            np.savez(root / "X.npz", frame=[0], pred=pred[None])
            pred[:2, :, :3] = truth
            pred[:2, :, 3] = 0
            pred[:2, :, 4] = 0.9
            np.savez(root / "Y.npz", frame=[0, 5], pred=np.stack([pred, pred]))
            rows = score(root, root / "gt.npz", {"X": [0], "Y": [0, 5]})
            self.assertEqual(rows[0], ("X", 1, 0, 30, "0.00"))
            self.assertEqual(rows[-1], ("All", 3, 60, 90, "66.67"))
            with self.assertRaisesRegex(ValueError, "Frame mismatch"):
                score(root, root / "gt.npz", {"X": [0], "Y": [0, 10]})

    def test_reference_table_arithmetic(self):
        with Path("results/chi3d.csv").open() as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(len(table), 9)
        self.assertEqual(table[-1]["action"], "All")
        for row in table:
            self.assertEqual(int(row["frames"]) * 30, int(row["total"]))
            self.assertEqual(
                row["pck50_pct"], f"{100 * int(row['correct']) / int(row['total']):.2f}"
            )
        for column in ["frames", "total", "correct"]:
            self.assertEqual(
                sum(int(x[column]) for x in table[:-1]), int(table[-1][column])
            )

    def test_models(self):
        for path in Path("weights").glob("*.safetensors"):
            with safe_open(path, framework="pt", device="cpu") as f:
                self.assertFalse(f.metadata())
                self.assertTrue(all(k.endswith((".weight", ".bias")) for k in f.keys()))
        backbone, model = load_models("weights", "cpu")
        with torch.inference_mode():
            self.assertEqual(
                tuple(backbone(torch.zeros(1, 3, 512, 512)).shape), (1, 15, 128, 128)
            )
            cube = torch.zeros(1, 15, 16, 16, 16)
            self.assertEqual(tuple(model.root_net(cube).shape), (1, 1, 16, 16, 16))
            self.assertEqual(tuple(model.pose_net(cube).shape), tuple(cube.shape))
