"""Read four synchronized camera views from CHI3D."""

import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .models.voxelpose import AFFINE, IMAGE_SIZE, INPUT_SIZE


def read_split(root):
    meta = json.loads((Path(root) / "inputs.json").read_text())
    cameras = meta["cameras"]
    frames = {k: list(range(0, n, 5)) for k, n in meta["n_frames"].items()}
    if (
        len(frames) != 126
        or cameras.keys() != frames.keys()
        or sum(map(len, frames.values())) != 5095
    ):
        raise ValueError("Expected 126 s03 clips with 5,095 synchronized frames")
    for name, ids in frames.items():
        if not name.replace(" ", "").isalnum() or len(cameras[name]) != 4 or not ids:
            raise ValueError(f"Invalid clip {name!r}")
    return cameras, frames


def decode(video, ids):
    stream = io.BytesIO(video)
    cap = cv2.VideoCapture(stream, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 50) > 0.1:
            raise ValueError("Expected a 50 fps CHI3D video")
        frames = np.empty((len(ids), INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        previous = -1
        for i, frame_id in enumerate(ids):
            for _ in range(frame_id - previous):
                if not cap.grab():
                    raise ValueError(f"Missing frame {frame_id}")
            previous = frame_id
            ok, frame = cap.retrieve()
            if not ok or frame.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
                raise ValueError(f"Invalid frame {frame_id}")
            image = cv2.warpAffine(
                frame, AFFINE, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR
            )
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=frames[i])
        return frames
    finally:
        cap.release()


def clips(archive_path, cameras, frames):
    wanted = {(cam, seq) for seq in frames for cam in cameras[seq]}
    videos = {}
    with tarfile.open(archive_path, "r|gz", bufsize=2**20) as archive:
        for entry in archive:
            parts = Path(entry.name).parts
            if (
                not entry.isfile()
                or len(parts) < 4
                or parts[-4:-2] != ("s03", "videos")
            ):
                continue
            key = (parts[-2], Path(parts[-1]).stem)
            if key in wanted and parts[-1].endswith(".mp4"):
                wanted.remove(key)
                videos[key] = archive.extractfile(entry).read()
            if not wanted:
                break
    if wanted:
        raise FileNotFoundError(f"Missing video {next(iter(wanted))}")
    names = sorted(frames)
    with ThreadPoolExecutor(4) as pool:

        def submit(seq):
            return [
                pool.submit(decode, videos.pop((c, seq)), frames[seq])
                for c in sorted(cameras[seq])
            ]

        pending = submit(names[0])
        for i, seq in enumerate(names, 1):
            views = [job.result() for job in pending]
            if i < len(names):
                pending = submit(names[i])
            yield seq, views


def heatmaps(backbone, views):
    device = next(backbone.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    for frame in zip(*views, strict=True):
        x = (
            torch.from_numpy(np.stack(frame)).to(device).permute(0, 3, 1, 2).float()
            / 255.0
        )
        yield backbone((x - mean) / std)
