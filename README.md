# VoxelPose on CHI3D

Inference code, model weights and an evaluation script for the single-star
VoxelPose baseline in [CloseMoCap, Table 1](https://arxiv.org/html/2401.16173v1#S5.T1).

The paper reported **82.40%**. This independent reproduction obtains **83.71%**
on CHI3D s03. The original weights and complete evaluation records were
unavailable. The reproduction uses a separate ResNet-50 front end, an adapted
synthetic heatmap implementation and the joint convention described below.
The results here describe the released models and do not verify the historical score.

## Results

3D PCK at 50 mm, in percent. The [machine-readable results](results/chi3d.csv)
include the integer numerator and denominator for each action.

| Method | Grab | Handshake | Hit | HoldingHands | Hug | Kick | Posing | Push | All |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VoxelPose\* (reproduction) | 84.03 | 87.90 | 86.75 | 90.35 | 66.01 | 84.86 | 78.54 | 87.17 | **83.71** |

The overall score is 127,956 correct joints out of 152,850. All eight action
counts are pooled before rounding. Small floating-point differences between
devices or library versions may change individual decisions near 50 mm.

## Setup

Use Python 3.10 and FFmpeg-enabled OpenCV on Linux. A CUDA GPU is recommended.
Run these commands from the repository root. For CUDA 12.8, install the PyTorch
wheel before the other dependencies.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Download both inference models from [v1.0.0](https://github.com/fishfishson/voxelpose-pytorch/releases/tag/v1.0.0).
They contain only FP32 weight and bias tensors.

```bash
url=https://github.com/fishfishson/voxelpose-pytorch/releases/download/v1.0.0
curl -fL "$url/resnet50.safetensors" -o weights/resnet50.safetensors
curl -fL "$url/voxelpose.safetensors" -o weights/voxelpose.safetensors
sha256sum -c weights/SHA256SUMS
python -m unittest discover -s tests
```

## Prepare CHI3D

Obtain the following resources from their providers and follow their terms of use.

- [CHI3D](https://ci3d.imar.ro/) archive containing the s03 videos, calibrated
  cameras and SMPL-X parameters. Keep the tar.gz intact.
- [SMPL-X](https://smpl-x.is.tue.mpg.de/) neutral model. The directory supplied to
  `--models` must contain `smplx/SMPLX_NEUTRAL.npz`.
- [EasyMocap BODY25 regressor for SMPL](https://github.com/zju3dv/EasyMocap/blob/master/data/smplx/J_regressor_body25.npy).
- [SMPL-X to SMPL vertex mapping](https://github.com/zju3dv/GVHMR/blob/main/hmr4d/utils/body_model/smplx2smpl_sparse.pt).

Set the following paths to the local files. The preparation script verifies
the model and mapping hashes and creates `inputs.json` and `reference.npz`.
It reads only s03 for this evaluation.

```bash
export CHI3D_ARCHIVE=/path/to/chi3d.tar.gz
python -m tools.prepare_chi3d \
  --archive "$CHI3D_ARCHIVE" \
  --models /path/to/models \
  --body25 /path/to/J_regressor_body25.npy \
  --transfer /path/to/smplx2smpl_sparse.pt \
  --data data/s03
```

## Inference and evaluation

```bash
python -m tools.inference --archive "$CHI3D_ARCHIVE" --data data/s03 --output output --device cuda
python -m tools.evaluate --data data/s03 --output output
```

For one sequence, add `--sequence "Hug 1"` to the inference command and use
a separate output directory. Evaluation requires all 126 clips. The prediction
files in `output/predictions/` store the original frame indices and arrays of
shape `[frames, 10, 15, 5]`. The last axis holds world XYZ in millimeters,
a validity flag (0 for valid, −1 otherwise) and the proposal score.
The evaluator writes `output/chi3d.csv`.

## Evaluation protocol

- Use the four synchronized views of s03, sampling frame 0 and every fifth
  frame thereafter. This gives 5,095 time steps across 126 clips.
- Convert posed SMPL-X vertices to SMPL topology, apply the BODY25 regressor,
  then select zero-based rows `1, 0, 8, 5, 6, 7, 12, 13, 14, 2, 3, 4, 9, 10, 11`.
  This retains the regressed neck and pelvis. Coordinates remain in the world frame.
- Predict 15 heatmaps from each RGB view. Use camera calibration and the
  predicted person centers to recover 3D joints. Inference does not use reference poses.
- Keep proposals with a score above 0.3. Match each to the reference person
  with the smallest mean joint distance. For duplicates keep the highest score.
- Count joints at distance ≤ 50 mm. Each missed person contributes 15 misses.
  The denominator is 5,095 × 2 people × 15 joints.

## References

- [VoxelPose](https://github.com/microsoft/voxelpose-pytorch), Tu, Wang and Zeng, ECCV 2020.
- [Reconstructing Close Human Interactions from Multiple Views](https://doi.org/10.1145/3618336),
  Shuai et al., ACM Transactions on Graphics, 2023.

Source code is distributed under the [MIT license](LICENSE).
