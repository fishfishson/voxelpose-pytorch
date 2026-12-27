"""Predict 3D poses for the entire s03 split or a single sequence."""

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from lib.chi3d import clips, heatmaps, read_split
from lib.models.voxelpose import Reconstruction, load_models


@torch.inference_mode()
def infer(archive, data, output, weights, device, sequence=None):
    cv2.setNumThreads(1)
    cameras, frames = read_split(data)
    if sequence is not None:
        if sequence not in frames:
            raise ValueError(f"Unknown sequence {sequence!r}")
        frames = {sequence: frames[sequence]}
    backbone, model = load_models(weights, device)
    dest = output / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for i, (name, views) in enumerate(clips(archive, cameras, frames), 1):
        engine = Reconstruction(model, cameras[name])
        pred = (
            torch.stack([engine.predict(h) for h in heatmaps(backbone, views)])
            .cpu()
            .numpy()
        )
        if pred.shape != (len(frames[name]), 10, 15, 5) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid output for {name}")
        path = dest / f"{name}.npz"
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, pred=pred, frame=frames[name])
        tmp.replace(path)
        count += len(pred)
        if i == 1 or i % 10 == 0 or i == len(frames):
            print(f"{i}/{len(frames)} clips, {count} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--sequence", help="Optional sequence name, e.g. 'Hug 1'")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    infer(**vars(args))


if __name__ == "__main__":
    main()
