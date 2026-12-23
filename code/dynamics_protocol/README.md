# DEVIL Dynamics Evaluation and Four-Level Split

This folder provides a single-GPU pipeline that:

1. computes the seven video-dynamics measurements defined by DEVIL;
2. applies the released human-alignment regression checkpoint without changing its learned coefficients or feature order;
3. produces the three clipped granularity scores and their equal-weight mean; and
4. partitions the successful test samples into four deterministic, nearly equal-size dynamics levels.

The implementation is inference-only. It contains no author identity, user name, machine-specific absolute path, API key, video filename, or private dataset path in its public outputs.

## Files

```text
dynamics_protocol/
|-- evaluate_and_split.py
|-- requirements.txt
`-- README.md
```

The script can be run from this archive while `--repo_root` points to a local copy of the official DEVIL implementation. The required source components and checkpoints are resolved relative to the specified repository root.
## Scientific fidelity to DEVIL

The scoring stage follows the multi-granularity design of the published DEVIL protocol:

| Granularity | Field | Measurement |
|---|---|---|
| Inter-frame | `Dofs` | Mean RAFT optical-flow magnitude between consecutive frames |
| Inter-frame | `Dsd` | Mean structural change, `1 - SSIM`, between consecutive frames |
| Inter-frame | `Dpd` | Mean unnormalized 64-bit perceptual-hash Hamming distance |
| Inter-segment | `Dpa` | DINOv2 patch-level aperiodicity using multi-lag temporal autocorrelation |
| Inter-segment | `Dga` | One minus mean off-diagonal ViCLIP segment-feature cosine similarity |
| Video-level | `Dte` | FFmpeg-based conditional temporal-entropy estimate |
| Video-level | `Dtsd` | Mean cosine distance of normalized DINO frame features from the video mean |

The released checkpoint contains three fitted linear regressors. Their coefficients and intercepts are loaded directly; this package does not replace them with hand-written weights:

```text
Df = clip(Linear_inter_frame([Dofs, Dsd, Dpd]), 0, 1)
Ds = clip(Linear_inter_segment([Dpa, Dga]), 0, 1)
Dv = clip(Linear_video_level([Dtsd, Dte]), 0, 1)
Overall_dynamics_score = (Df + Ds + Dv) / 3
```

The video-level input order is `[Dtsd, Dte]`, matching the released checkpoint's training columns `[info_dino, temporal_entropy]`. The input order of the video-level regressor follows the released checkpoint configuration.

Each granularity prediction is clipped independently to `[0, 1]` before the three values are averaged with equal weight. Larger values indicate stronger perceived dynamics.

## Four-level test-set partition

The four-level split is the rank-based stratification procedure used for the dynamics-stratified evaluation in the paper. It does not modify DEVIL's metric definitions or learned weights.

Only rows with a successful, finite `Overall_dynamics_score` are eligible. Eligible samples are stably sorted by:

1. `Overall_dynamics_score` in ascending order; and
2. anonymous `sample_id` as the deterministic tie-breaker.

The sorted indices are divided into four contiguous, nearly equal-size groups using `numpy.array_split`:

| Level | Interpretation |
|---|---|
| `I` | Lowest dynamics |
| `II` | Low-to-medium dynamics |
| `III` | Medium-to-high dynamics |
| `IV` | Highest dynamics |

Group sizes differ by at most one when the number of successful samples is not divisible by four. Failed samples remain in `dynamics_metrics.csv` with empty `dynamics_rank` and `level` fields and are not placed in a split file. To prevent path disclosure through exception messages, the public `error` field records only the exception class.

This rank-based policy avoids dataset-specific hand-tuned thresholds and makes the four groups reproducible for any fixed test set. The resulting levels are quartiles of this test set, not the five prompt-dynamics labels used by the original DEVIL benchmark.

## Required repository code and weights

Place the script as shown above and retain the following files at these relative locations:

| Component | Default location relative to the DEVIL repository root | Purpose |
|---|---|---|
| RAFT source | `third_party/RAFT/` | Optical-flow architecture and inference code |
| RAFT checkpoint | `model_weights/raft-things.pth` | `Dofs` |
| DINOv2 checkpoint | `model_weights/dinov2_vitl14_pretrain.pth` | `Dpa` |
| DINO checkpoint | `models/vit_small_patch16_224.dino/pytorch_model.bin` | `Dtsd` |
| ViCLIP checkpoint | `model_weights/ViClip-InternVid-10M-FLT.pth` | `Dga` |
| OpenCLIP checkpoint | `model_weights/open_clip_model.safetensors` | Local visual backbone required by the ViCLIP loader |
| DEVIL regression checkpoint | `model_weights/linear_regress_model.pth` | Learned human-alignment coefficients and intercepts |

The official DEVIL repository provides the current download instructions and links under its **Model Weights** section. The default weight directory must not be included in a public repository unless redistribution is permitted by the corresponding licenses. If weights are distributed separately, preserve the filenames and relative locations above.

All default locations can be overridden:

```text
--raft_repo
--raft_ckpt
--dinov2_weights
--dino_weights
--viclip_ckpt
--openclip_ckpt
--linear_regress
```

The script validates required files and model-key compatibility. It intentionally does not fall back to alternative flow, feature, hash, or entropy implementations when a required dependency is missing.

## Environment

A CUDA-capable GPU, `ffmpeg`, and `ffprobe` are required. The pinned Python environment is recorded in `dynamics_protocol/requirements.txt`. Create it with:

```bash
conda create -n lorca-dynamics python=3.10 -y
conda activate lorca-dynamics
pip install -r dynamics_protocol/requirements.txt
```

The requirements file records the tested PyTorch, torchvision, OpenCV, timm, NumPy, pandas, scikit-image, scikit-learn, Pillow, ImageHash, and ViCLIP support packages. The local DEVIL checkout must still contain its RAFT and ViCLIP source modules and the checkpoints listed above. The regression checkpoint is loaded with the pinned scikit-learn version in this environment.

## Input preparation

Two input modes are supported.

### Text manifest

Prepare a UTF-8 text file containing one video path per line. Blank lines and lines beginning with `#` are ignored. Relative paths are resolved against the manifest directory. The manifest order defines the anonymous sample IDs and must remain unchanged when `--resume` is used.

```text
./videos/video_0001.mp4
./videos/video_0002.mp4
```

Keep any private absolute-path manifest outside the repository.

### Video directory

Pass a directory with `--video_dir`. Supported video files are discovered recursively and sorted by path before anonymous IDs are assigned.

## Usage

From the DEVIL repository root:

```bash
python dynamics_protocol/evaluate_and_split.py \
  --repo_root /path/to/DEVIL \
  --video_txt /path/to/test_videos.txt \
  --output_dir /path/to/anonymous_results \
  --gpu 0
```

Or use directory discovery:

```bash
python dynamics_protocol/evaluate_and_split.py \
  --repo_root /path/to/DEVIL \
  --video_dir /path/to/test_videos \
  --output_dir /path/to/anonymous_results \
  --gpu 0
```

Useful reproducibility options:

```text
--seed 42
--target_fps 24
--resize_short 336
--segment_ratio 0.25
--viclip_frames 8
--checkpoint_every 50
--resume
--fail_fast
--max_videos N
```

`--max_videos` is intended only for a local smoke test. At least four successful samples are required to create the four levels.

## Anonymous outputs

```text
anonymous_results/
├── dynamics_metrics.csv
├── split_summary.csv
└── splits/
    ├── level_I.txt
    ├── level_II.txt
    ├── level_III.txt
    └── level_IV.txt
```

`dynamics_metrics.csv` contains:

```text
sample_id,
Dofs,Dsd,Dpd,Dpa,Dga,Dte,Dtsd,
Df,Ds,Dv,Overall_dynamics_score,
dynamics_rank,level,error
```

Public sample IDs have the form `sample_000001`, `sample_000002`, and so on. The prefix can be changed with `--id_prefix`. Video filenames and source paths are deliberately omitted from all result files. The four split files contain only anonymous sample IDs. `split_summary.csv` reports each level's count and score range.

## Reproducibility and audit notes

- The default random seed is `42`, and deterministic cuDNN behavior is enabled.
- Videos above the target FPS are uniformly subsampled; lower-FPS videos are not duplicated.
- Frames are resized while preserving aspect ratio.
- RAFT receives RGB values in `[0, 255]`, consistent with its released forward implementation.
- Perceptual-hash distance is the unnormalized Hamming count expected by the learned regressor.
- The DINOv2 aperiodicity calculation uses multiple temporal lags beginning at `floor(N/8)`.
- ViCLIP global aperiodicity excludes self-similarity terms.
- The FFmpeg temporal-entropy implementation follows the released encoding procedure.
- Intermediate CSV writes are atomic. `--resume` requires the same input set, order, and ID prefix.
- The script prints the loaded regression coefficients at startup so users can audit the checkpoint actually used.

No full-test-set evaluation result is bundled in this folder. Reproducing the paper-level stratification requires the complete 1,000-clip test set and a local copy of the official DEVIL implementation and checkpoints.
