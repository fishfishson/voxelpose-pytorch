"""Compute per-action and overall CHI3D PCK at 50 mm from saved predictions."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from lib.chi3d import read_split
from lib.models.voxelpose import THRESHOLD


def match(pred, truth):
    """Assign each proposal to its nearest person, retaining the highest score."""
    candidates = np.flatnonzero(pred[:, 0, 3] >= 0)
    pairs = {}
    for i in sorted(candidates, key=lambda i: -pred[i, 0, 4]):
        distances = np.linalg.norm(truth - pred[i, None, :, :3], axis=-1)
        person = int(distances.mean(axis=1).argmin())
        pairs.setdefault(person, (i, distances[person]))
    return pairs


def count_hits(pred, truth):
    return sum(int((dist <= 50).sum()) for _, dist in match(pred, truth).values())


def score(predictions, reference, frames):
    hits = Counter()
    counts = Counter()
    with np.load(reference, allow_pickle=False) as truth:
        if set(truth.files) != set(frames):
            raise ValueError("Reference sequences do not match camera metadata")
        for name, ids in sorted(frames.items()):
            with np.load(predictions / f"{name}.npz", allow_pickle=False) as f:
                pred = f["pred"]
                if not np.array_equal(f["frame"], ids):
                    raise ValueError(f"Frame mismatch in {name}")
            gt = truth[name]
            if (
                gt.shape != (len(ids), 2, 15, 3)
                or pred.shape != (len(ids), 10, 15, 5)
                or not np.isfinite(gt).all()
                or not np.isfinite(pred).all()
                or not np.array_equal(
                    pred[:, :, 0, 3] >= 0, pred[:, :, 0, 4] > THRESHOLD
                )
            ):
                raise ValueError(f"Invalid coordinates or proposal flags in {name}")
            action = name.split()[0]
            hits[action] += sum(count_hits(p, t) for p, t in zip(pred, gt, strict=True))
            counts[action] += len(ids)
    # Count every reference joint, including all joints of missed people.
    hits["All"] = sum(hits.values())
    counts["All"] = sum(counts.values())
    return [
        (
            a,
            counts[a],
            hits[a],
            counts[a] * 30,
            f"{100 * hits[a] / (counts[a] * 30):.2f}",
        )
        for a in [*sorted(set(counts) - {"All"}), "All"]
    ]


def evaluate(data, output):
    _, frames = read_split(data)
    rows = score(output / "predictions", data / "reference.npz", frames)
    with (output / "chi3d.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["action", "frames", "correct", "total", "pck50_pct"])
        w.writerows(rows)
    for name, _, hits, n, pct in rows:
        print(f"{name:14s} {hits:6d}/{n:<6d} {pct:>6}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    evaluate(**vars(parser.parse_args()))
