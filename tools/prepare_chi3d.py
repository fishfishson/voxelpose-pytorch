"""Build the four-camera s03 evaluation inputs from locally supplied assets."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import smplx
import torch


# Retain the native neck and pelvis rows from BODY25.
JOINT_ORDER = [1, 0, 8, 5, 6, 7, 12, 13, 14, 2, 3, 4, 9, 10, 11]
BODY_SHA256 = "78143563f20850c704dd6762210f45b4688439be19f5301f5c7f21dcd7cdaace"
TRANSFER_SHA256 = "0fc821a9e79ec3e76d6a9796b96d5bef8cd67055e18497bbe370d8aed9e07e06"
NEUTRAL_SHA256 = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"


def verify(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(
            f"Check the version of {path.name}. SHA-256 was {digest}, expected {expected}"
        )


def regressor(body25, transfer):
    verify(body25, BODY_SHA256)
    verify(transfer, TRANSFER_SHA256)
    body = torch.from_numpy(np.load(body25, allow_pickle=False)).double()
    mapping = (
        torch.load(transfer, map_location="cpu", weights_only=True).double().coalesce()
    )
    if body.shape != (25, 6890) or mapping.shape != (6890, 10475):
        raise ValueError("Expected BODY25 on SMPL and the SMPL-X to SMPL vertex map")
    combined = torch.sparse.mm(mapping.t().coalesce(), body.T.contiguous()).T
    return combined.clamp_min(0).float()[JOINT_ORDER]


def joints(params, model, matrix):
    count = len(params["transl"][0])
    if len(params["transl"]) != 2 or len(params["transl"][1]) != count:
        raise ValueError("Expected two synchronized subjects")
    values = {
        k: torch.as_tensor(v, dtype=torch.float32)[:, ::5].flatten(0, 1)
        for k, v in params.items()
    }
    pieces = []
    for i in range(0, len(values["transl"]), 24):
        vertices = model(**{k: v[i : i + 24] for k, v in values.items()}).vertices
        pieces.append((matrix @ vertices) * 1000)
    poses = torch.cat(pieces).reshape(2, -1, 15, 3).transpose(0, 1).contiguous().numpy()
    if poses.shape != ((count + 4) // 5, 2, 15, 3) or not np.isfinite(poses).all():
        raise ValueError("Invalid joint coordinates")
    return count, poses


@torch.inference_mode()
def prepare(archive, models, body25, transfer, data):
    torch.set_num_threads(2)
    verify(models / "smplx" / "SMPLX_NEUTRAL.npz", NEUTRAL_SHA256)
    matrix = regressor(body25, transfer)
    model = smplx.build_layer(
        str(models),
        model_type="smplx",
        ext="npz",
        gender="neutral",
        use_face_contour=False,
    )
    cameras = defaultdict(dict)
    counts = {}
    truth = {}
    with tarfile.open(archive, "r|gz", bufsize=2**20) as tar:
        for member in tar:
            parts = Path(member.name).parts
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            name = Path(member.name).stem
            if parts[-3:-1] == ("s03", "smplx"):
                if name in truth:
                    raise ValueError(f"Duplicate clip {name}")
                counts[name], truth[name] = joints(
                    json.load(tar.extractfile(member)), model, matrix
                )
            elif parts[-4:-2] == ("s03", "camera_parameters"):
                cameras[name][parts[-2]] = json.load(tar.extractfile(member))
            if (
                len(truth) == 126
                and len(cameras) == 126
                and all(len(v) == 4 for v in cameras.values())
            ):
                break
    if (
        len(truth) != 126
        or set(truth) != set(cameras)
        or any(len(v) != 4 for v in cameras.values())
        or sum(len(v) for v in truth.values()) != 5095
    ):
        raise ValueError("Incomplete s03 split")
    data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data / "reference.npz", **{k: truth[k] for k in sorted(truth)})
    (data / "inputs.json").write_text(
        json.dumps(dict(n_frames=counts, cameras=cameras), sort_keys=True)
    )
    print("Prepared 126 clips, 5,095 frames, 10,190 people.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--models", type=Path, required=True, help="Parent of smplx/SMPLX_NEUTRAL.npz"
    )
    parser.add_argument(
        "--body25", type=Path, required=True, help="EasyMocap SMPL BODY25 .npy file"
    )
    parser.add_argument(
        "--transfer",
        type=Path,
        required=True,
        help="SMPL-X to SMPL sparse vertex matrix",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Destination for reference poses and cameras",
    )
    prepare(**vars(parser.parse_args()))
