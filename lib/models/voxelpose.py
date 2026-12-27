# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""Volumetric center proposals and joint regression for CHI3D."""

from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

from .pose_resnet import PoseResNet
from .v2v_net import V2VNet

WORLD_SIZE = (4000.0, 4000.0, 2000.0)
WORLD_CENTER = (0.0, 0.0, 1000.0)
WORLD_BINS = (80, 80, 20)
POSE_BINS = (64, 64, 64)
IMAGE_SIZE = 900
INPUT_SIZE = 512
HEATMAP_SIZE = 128
AFFINE = np.array(
    [[INPUT_SIZE / IMAGE_SIZE, 0, 0], [0, INPUT_SIZE / IMAGE_SIZE, 0]], dtype=np.float64
)
THRESHOLD = 0.3


def grid(size, center, bins, device):
    axes = [
        torch.linspace(-s / 2, s / 2, n, device=device) + c
        for s, c, n in zip(size, center, bins, strict=True)
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def camera(record, device):
    """Read a CHI3D world-to-camera rotation and camera center in meters."""
    ext = record["extrinsics"]
    intr = record["intrinsics_w_distortion"]

    def tensor(x, *shape):
        return torch.as_tensor(x, dtype=torch.float32, device=device).reshape(*shape)

    return (
        tensor(ext["R"], 3, 3),
        tensor(np.asarray(ext["T"]) * 1000, 3, 1),
        tensor(intr["f"], 2, 1),
        tensor(intr["c"], 2, 1),
        tensor(intr["k"], 3, 1),
        tensor(intr["p"], 2, 1),
    )


def project(x, R, T, f, c, k, p):
    xcam = R @ (x.T - T)
    y = xcam[:2] / (xcam[2] + 1e-5)
    r2 = torch.sum(y**2, 0, keepdim=True)
    terms = torch.cat([r2, r2**2, r2**3], 0)
    radial = 1 + torch.einsum("ij,ij->j", k.repeat(1, len(x)), terms)
    tan = p[0] * y[1] + p[1] * y[0]
    y = y * (radial + 2 * tan) + torch.outer(p.flip(0).flatten(), r2.flatten())
    return (f * y + c).T


def proposals(cube):
    """Return up to ten world-space peaks and their confidence scores."""
    keep = (F.max_pool3d(cube, 3, stride=1, padding=1) == cube).float()
    scores, idx = (keep * cube).flatten().topk(10)
    _, ny, nz = WORLD_BINS
    ijk = torch.stack([idx // (ny * nz), idx % (ny * nz) // nz, idx % nz], dim=1)
    size, center, bins = [
        cube.new_tensor(x) for x in (WORLD_SIZE, WORLD_CENTER, WORLD_BINS)
    ]
    xyz = ijk.float() / (bins - 1) * size + center - size / 2
    return xyz, scores


class VoxelPose(nn.Module):
    def __init__(self):
        super().__init__()
        self.root_net = V2VNet(15, 1)
        self.pose_net = V2VNet(15, 15)


def load_models(weights, device):
    """Load the two FP32 inference networks from tensor-only files."""

    def load(ctor, name):
        with torch.device("meta"):
            model = ctor()
        tensors = load_file(str(Path(weights) / f"{name}.safetensors"), device="cpu")
        model.load_state_dict(tensors, strict=True, assign=True)
        return model.to(device).eval().requires_grad_(False)

    return load(PoseResNet, "resnet50"), load(VoxelPose, "voxelpose")


class Reconstruction:
    """Cache the global voxel projections for one calibrated camera rig."""

    def __init__(self, model, rig):
        self.model = model
        device = next(model.parameters()).device
        if len(rig) != 4:
            raise ValueError("Expected four calibrated cameras")
        self.cameras = [camera(rig[k], device) for k in sorted(rig)]
        self.affine = torch.as_tensor(AFFINE, dtype=torch.float32, device=device)
        self.hm_max = self.affine.new_full((2,), HEATMAP_SIZE - 1)
        self.offsets = grid((2000.0,) * 3, (0.0,) * 3, POSE_BINS, device)
        self.world = self.projections(
            grid(WORLD_SIZE, WORLD_CENTER, WORLD_BINS, device)
        )

    def projections(self, points):
        samples, masks = [], []
        for cam in self.cameras:
            xy = project(points, *cam)
            masks.append(((xy >= 0) & (xy < IMAGE_SIZE)).all(dim=1))
            xy1 = torch.cat(
                [xy.clamp(-1.0, IMAGE_SIZE), xy.new_ones((len(xy), 1))], dim=1
            )
            uv = (self.affine @ xy1.T).T * HEATMAP_SIZE / INPUT_SIZE
            samples.append((uv / self.hm_max * 2 - 1).clamp(-1.1, 1.1))
        valid = torch.stack(masks, dim=-1).float()
        return torch.stack(samples).unsqueeze(1), valid, valid.sum(-1) + 1e-6

    @staticmethod
    def volume(maps, projection, bins):
        sample, valid, count = projection
        values = F.grid_sample(maps, sample, align_corners=True)
        values = values.permute(1, 2, 3, 0).contiguous()
        volume = (values * valid).sum(-1) / count
        return volume.nan_to_num_().clamp_(0, 1).view(1, maps.shape[1], *bins)

    @torch.inference_mode()
    def predict(self, maps):
        """Return [10,15,5] entries with XYZ (mm), validity (0 or -1) and score."""
        if maps.shape != (4, 15, HEATMAP_SIZE, HEATMAP_SIZE):
            raise ValueError("Expected four 15-channel heatmaps")
        cube = self.volume(maps, self.world, WORLD_BINS)
        centers, scores = proposals(self.model.root_net(cube).squeeze(1))
        pred = maps.new_zeros((len(centers), 15, 5))
        valid = scores > THRESHOLD
        pred[:, :, 3] = (valid.float() - 1)[:, None]
        pred[:, :, 4] = scores[:, None]
        for i, accepted in enumerate(valid.tolist()):
            if accepted:
                points = self.offsets + centers[i]
                cube = self.volume(maps, self.projections(points), POSE_BINS)
                logits = self.model.pose_net(cube).reshape(1, 15, -1, 1)
                prob = torch.softmax(100.0 * logits, dim=2)
                pred[i, :, :3] = (prob * points[None, None]).sum(2)[0]
        return pred
