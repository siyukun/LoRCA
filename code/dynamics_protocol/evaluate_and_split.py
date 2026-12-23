#!/usr/bin/env python3
"""Compute DEVIL dynamics scores and create an anonymous four-level split.

This is a single-machine, inference-only implementation of the dynamics branch
from "Evaluation of Text-to-Video Generation Models: A Dynamics Perspective"
(NeurIPS 2024).

The script computes seven raw scores at three temporal granularities and then
uses the released human-aligned DEVIL linear regressors:

    inter-frame:   Dofs, Dsd, Dpd -> Df
    inter-segment: Dpa, Dga       -> Ds
    video-level:   Dtsd, Dte      -> Dv
    overall:       (Df + Ds + Dv) / 3

After all videos are scored, valid samples are stably sorted by the overall
score and partitioned into four nearly equal-size groups:

    Level I (lowest dynamics) -> Level IV (highest dynamics)

This quartile split is a downstream dataset-organization step. It does not
change the DEVIL measurements, learned regression coefficients, clipping, or
the equal weighting of the three temporal granularities.

The implementation intentionally fails when a required model cannot be loaded;
it never silently substitutes a different optical-flow or feature extractor.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import imagehash
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
OUTPUT_COLUMNS = [
    "sample_id",
    "Dofs",
    "Dsd",
    "Dpd",
    "Dpa",
    "Dga",
    "Dte",
    "Dtsd",
    "Df",
    "Ds",
    "Dv",
    "Overall_dynamics_score",
    "dynamics_rank",
    "level",
    "error",
]
LEVEL_NAMES = ("I", "II", "III", "IV")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-GPU DEVIL dynamics evaluation for a video collection."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--video_txt",
        type=Path,
        help="Text file with one video path per line (blank lines and # comments are ignored).",
    )
    source.add_argument(
        "--video_dir",
        type=Path,
        help="Directory searched recursively for supported video files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory for anonymous metrics and four split files.",
    )
    parser.add_argument(
        "--id_prefix",
        type=str,
        default="sample",
        help="Public sample-ID prefix (default: sample).",
    )
    parser.add_argument(
        "--repo_root",
        type=Path,
        required=True,
        help="Root directory of the local official DEVIL implementation.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target_fps",
        type=float,
        default=24.0,
        help="Maximum decoding FPS. Lower-FPS videos are not frame-duplicated.",
    )
    parser.add_argument(
        "--resize_short",
        type=int,
        default=336,
        help="Resize the decoded frame's short side before metric computation; 0 disables it.",
    )
    parser.add_argument("--segment_ratio", type=float, default=0.25)
    parser.add_argument("--viclip_frames", type=int, default=8)
    parser.add_argument("--temporal_sigma", type=float, default=5.0)
    parser.add_argument("--model_batch_size", type=int, default=16)
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=50,
        help="Rewrite the output CSV every N newly processed videos; 0 writes only at the end.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep sample IDs already present in dynamics_metrics.csv and skip them. "
        "The input list and order must be unchanged.",
    )
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        help="Stop on the first invalid video instead of recording the error and continuing.",
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=0,
        help="Process only the first N inputs (0 means all); useful for a smoke test.",
    )

    parser.add_argument("--raft_repo", type=Path, default=None)
    parser.add_argument("--raft_ckpt", type=Path, default=None)
    parser.add_argument(
        "--dinov2_name", type=str, default="vit_large_patch14_dinov2"
    )
    parser.add_argument("--dinov2_weights", type=Path, default=None)
    parser.add_argument(
        "--dino_name", type=str, default="vit_small_patch16_224.dino"
    )
    parser.add_argument("--dino_weights", type=Path, default=None)
    parser.add_argument("--viclip_ckpt", type=Path, default=None)
    parser.add_argument("--linear_regress", type=Path, default=None)
    parser.add_argument("--openclip_ckpt", type=Path, default=None)
    args = parser.parse_args()

    root = args.repo_root.expanduser().resolve()
    args.repo_root = root
    args.raft_repo = resolve_path(args.raft_repo, root / "third_party" / "RAFT")
    args.raft_ckpt = resolve_path(
        args.raft_ckpt, root / "model_weights" / "raft-things.pth"
    )
    args.dinov2_weights = resolve_path(
        args.dinov2_weights,
        root / "model_weights" / "dinov2_vitl14_pretrain.pth",
    )
    args.dino_weights = resolve_path(
        args.dino_weights,
        root / "models" / "vit_small_patch16_224.dino" / "pytorch_model.bin",
    )
    args.viclip_ckpt = resolve_path(
        args.viclip_ckpt,
        root / "model_weights" / "ViClip-InternVid-10M-FLT.pth",
    )
    args.linear_regress = resolve_path(
        args.linear_regress,
        root / "model_weights" / "linear_regress_model.pth",
    )
    args.openclip_ckpt = resolve_path(
        args.openclip_ckpt,
        root / "model_weights" / "open_clip_model.safetensors",
    )
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.video_txt is not None:
        args.video_txt = args.video_txt.expanduser().resolve()
    if args.video_dir is not None:
        args.video_dir = args.video_dir.expanduser().resolve()

    if not args.id_prefix or any(
        not (character.isalnum() or character in "_-") for character in args.id_prefix
    ):
        parser.error("--id_prefix may contain only letters, numbers, '_' and '-'.")
    if not 0.0 < args.segment_ratio <= 1.0:
        parser.error("--segment_ratio must be in (0, 1].")
    if args.viclip_frames < 1 or args.model_batch_size < 1:
        parser.error("--viclip_frames and --model_batch_size must be positive.")
    return args


def resolve_path(value: Path | None, default: Path) -> Path:
    return (value if value is not None else default).expanduser().resolve()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_video_paths(video_txt: Path | None, video_dir: Path | None) -> list[Path]:
    if video_txt is not None:
        if not video_txt.is_file():
            raise FileNotFoundError(f"Video list not found: {video_txt}")
        paths: list[Path] = []
        for raw_line in video_txt.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line).expanduser()
            if not path.is_absolute():
                path = video_txt.parent / path
            paths.append(path.resolve())
        return paths

    assert video_dir is not None
    if not video_dir.is_dir():
        raise NotADirectoryError(f"Video directory not found: {video_dir}")
    return sorted(
        path.resolve()
        for path in video_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and not path.name.startswith("._")
    )


def read_video(
    path: Path, target_fps: float, resize_short: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Decode sampled BGR and grayscale frames.

    Sampling matches the historical experimental preprocessing: videos above
    target_fps are uniformly subsampled; lower-FPS videos retain all frames.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count < 2:
        cap.release()
        raise RuntimeError(f"Video contains fewer than two frames: {path}")

    if target_fps > 0.0 and fps > target_fps:
        step = fps / target_fps
        indices = {
            min(max(0, int(round(i * step))), frame_count - 1)
            for i in range(int(math.ceil(frame_count / step)))
        }
    else:
        indices = set(range(frame_count))

    frames_bgr: list[np.ndarray] = []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index in indices:
            if resize_short > 0:
                height, width = frame.shape[:2]
                short = min(height, width)
                if short != resize_short:
                    scale = resize_short / float(short)
                    new_size = (
                        max(1, int(round(width * scale))),
                        max(1, int(round(height * scale))),
                    )
                    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                    frame = cv2.resize(frame, new_size, interpolation=interpolation)
            frames_bgr.append(frame)
        frame_index += 1
    cap.release()

    if len(frames_bgr) < 2:
        raise RuntimeError(f"Fewer than two frames remained after sampling: {path}")
    frames_gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames_bgr]
    return frames_bgr, frames_gray


def _unwrap_state_dict(state: Any) -> dict[str, torch.Tensor]:
    if isinstance(state, dict):
        for key in ("state_dict", "model", "teacher", "student"):
            candidate = state.get(key)
            if isinstance(candidate, dict) and candidate:
                state = candidate
                break
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state dict, received {type(state)!r}")
    return dict(state)


def _candidate_state_dicts(
    state: dict[str, torch.Tensor],
) -> Iterable[dict[str, torch.Tensor]]:
    yield state
    for prefix in ("module.", "backbone.", "model.", "teacher."):
        if any(key.startswith(prefix) for key in state):
            yield {
                (key[len(prefix) :] if key.startswith(prefix) else key): value
                for key, value in state.items()
            }
    # timm's features_only wrapper nests the backbone under ``model.`` even
    # when a regular backbone checkpoint stores unprefixed keys.
    yield {f"model.{key}": value for key, value in state.items()}


def load_best_matching_state(
    model: torch.nn.Module,
    checkpoint_path: Path,
    label: str,
    minimum_match_ratio: float = 0.80,
) -> None:
    """Load the checkpoint mapping with the highest model-key overlap."""
    require_file(checkpoint_path, label)
    state = _unwrap_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model_keys = set(model.state_dict())
    candidates = list(_candidate_state_dicts(state))
    best = max(candidates, key=lambda item: len(model_keys.intersection(item)))
    matched = len(model_keys.intersection(best))
    ratio = matched / max(1, len(model_keys))
    if ratio < minimum_match_ratio:
        raise RuntimeError(
            f"{label} matched only {matched}/{len(model_keys)} model keys ({ratio:.1%})."
        )
    incompatible = model.load_state_dict(best, strict=False)
    print(
        f"[model] {label}: matched {matched}/{len(model_keys)} keys; "
        f"missing={len(incompatible.missing_keys)}, "
        f"unexpected={len(incompatible.unexpected_keys)}"
    )


class RAFTOpticalFlow:
    def __init__(self, repo: Path, checkpoint: Path, device: torch.device):
        if not repo.is_dir():
            raise NotADirectoryError(f"RAFT repository not found: {repo}")
        # The upstream RAFT source imports sibling modules as top-level names
        # (for example, ``from update import ...``), so ``core`` itself must be
        # on sys.path rather than only its parent repository.
        core_string = str(repo / "core")
        if core_string not in sys.path:
            sys.path.insert(0, core_string)
        from raft import RAFT  # type: ignore
        from utils.utils import InputPadder  # type: ignore

        namespace = argparse.Namespace(
            small=False, mixed_precision=False, alternate_corr=False
        )
        self.model = RAFT(namespace)
        load_best_matching_state(
            self.model, checkpoint, "RAFT checkpoint", minimum_match_ratio=0.99
        )
        self.model.to(device).eval()
        self.device = device
        self.InputPadder = InputPadder

    @torch.inference_mode()
    def mean_flow_magnitude(self, first_bgr: np.ndarray, second_bgr: np.ndarray) -> float:
        # The original RAFT forward method performs image/255 internally, so
        # inputs here must remain in [0, 255].
        first = torch.from_numpy(
            cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB).copy()
        ).permute(2, 0, 1).float()[None]
        second = torch.from_numpy(
            cv2.cvtColor(second_bgr, cv2.COLOR_BGR2RGB).copy()
        ).permute(2, 0, 1).float()[None]
        first = first.to(self.device)
        second = second.to(self.device)
        padder = self.InputPadder(first.shape)
        first_pad, second_pad = padder.pad(first, second)
        _, flow_up = self.model(first_pad, second_pad, iters=20, test_mode=True)
        flow_up = padder.unpad(flow_up)
        magnitude = torch.linalg.vector_norm(flow_up[0], dim=0).mean()
        return float(magnitude.item())


def inter_frame_scores(
    frames_bgr: Sequence[np.ndarray],
    frames_gray: Sequence[np.ndarray],
    raft: RAFTOpticalFlow,
) -> dict[str, float]:
    flow_values: list[float] = []
    ssim_distances: list[float] = []
    phash_distances: list[float] = []
    previous_hash = imagehash.phash(
        Image.fromarray(cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2RGB))
    )
    for index in range(1, len(frames_bgr)):
        flow_values.append(
            raft.mean_flow_magnitude(frames_bgr[index - 1], frames_bgr[index])
        )
        similarity = structural_similarity(
            frames_gray[index - 1], frames_gray[index], data_range=255
        )
        ssim_distances.append(1.0 - float(similarity))
        current_hash = imagehash.phash(
            Image.fromarray(cv2.cvtColor(frames_bgr[index], cv2.COLOR_BGR2RGB))
        )
        # imagehash subtraction is the unnormalized Hamming distance in [0, 64].
        phash_distances.append(float(current_hash - previous_hash))
        previous_hash = current_hash
    return {
        "Dofs": float(np.mean(flow_values)),
        "Dsd": float(np.mean(ssim_distances)),
        "Dpd": float(np.mean(phash_distances)),
    }


class TimmExtractorBase:
    def __init__(self, model: torch.nn.Module, device: torch.device):
        import timm
        from timm.data import create_transform

        self.model = model.to(device).eval()
        self.device = device
        config = timm.data.resolve_model_data_config(self.model)
        self.transform = create_transform(**config, is_training=False)

    def frame_tensor(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(Image.fromarray(rgb))
        if tensor.ndim != 3:
            raise RuntimeError(f"Unexpected transformed frame shape: {tensor.shape}")
        return tensor


class DINOv2PatchExtractor(TimmExtractorBase):
    def __init__(
        self, model_name: str, checkpoint: Path, device: torch.device, batch_size: int
    ):
        import timm

        model = timm.create_model(model_name, pretrained=False, features_only=True)
        load_best_matching_state(model, checkpoint, "DINOv2 checkpoint")
        super().__init__(model, device)
        self.batch_size = batch_size
        self.output_channels = self.model.feature_info.channels()[-1]

    @torch.inference_mode()
    def feature_maps(self, frames_bgr: Sequence[np.ndarray]) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        for start in range(0, len(frames_bgr), self.batch_size):
            batch = torch.stack(
                [self.frame_tensor(frame) for frame in frames_bgr[start : start + self.batch_size]]
            ).to(self.device)
            feature_map = self.model(batch)[-1]
            if feature_map.ndim != 4:
                raise RuntimeError(f"Unexpected DINOv2 feature shape: {feature_map.shape}")
            if feature_map.shape[1] != self.output_channels:
                if feature_map.shape[-1] == self.output_channels:
                    feature_map = feature_map.permute(0, 3, 1, 2)
                else:
                    raise RuntimeError(
                        f"Cannot locate the DINOv2 channel dimension: {feature_map.shape}"
                    )
            outputs.append(feature_map.float().cpu())
        return torch.cat(outputs, dim=0)


def patch_aperiodicity(feature_maps: torch.Tensor) -> float:
    """DEVIL patch-level aperiodicity using multi-lag feature ACF.

    This follows the released reference implementation: cosine similarities
    are averaged over temporal lags k=floor(N/8),...,N-1 and spatial patches.
    """
    if feature_maps.shape[0] < 2:
        return 0.0
    features = F.normalize(feature_maps, p=2, dim=1)
    frame_count = features.shape[0]
    minimum_lag = max(1, frame_count // 8)
    lag_similarities: list[torch.Tensor] = []
    for lag in range(minimum_lag, frame_count):
        similarity = (features[:-lag] * features[lag:]).sum(dim=1).mean()
        lag_similarities.append(similarity)
    mean_similarity = torch.stack(lag_similarities).mean()
    return float(torch.clamp(1.0 - mean_similarity, min=0.0).item())


class DINOSemanticExtractor(TimmExtractorBase):
    def __init__(
        self, model_name: str, checkpoint: Path, device: torch.device, batch_size: int
    ):
        import timm

        model = timm.create_model(model_name, pretrained=False, num_classes=0)
        load_best_matching_state(model, checkpoint, "DINO checkpoint", 0.95)
        super().__init__(model, device)
        self.batch_size = batch_size

    @torch.inference_mode()
    def global_features(self, frames_bgr: Sequence[np.ndarray]) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        for start in range(0, len(frames_bgr), self.batch_size):
            batch = torch.stack(
                [self.frame_tensor(frame) for frame in frames_bgr[start : start + self.batch_size]]
            ).to(self.device)
            features = self.model(batch)
            if isinstance(features, dict):
                features = next(iter(features.values()))
            if features.ndim == 3:
                features = features[:, 0]
            if features.ndim != 2:
                raise RuntimeError(f"Unexpected DINO feature shape: {features.shape}")
            outputs.append(features.float().cpu())
        return torch.cat(outputs, dim=0)


def temporal_semantic_dynamics(features: torch.Tensor) -> float:
    """Mean cosine distance from each normalized DINO feature to the video mean.

    This is the ``info_dino`` implementation used to fit the released DEVIL
    video-level regressor and is the reference-code counterpart of Eq. (11).
    """
    features = F.normalize(features, p=2, dim=-1)
    mean_feature = features.mean(dim=0, keepdim=True)
    distances = 1.0 - F.cosine_similarity(features, mean_feature, dim=-1)
    return float(distances.mean().item())


class ViCLIPExtractor:
    def __init__(
        self, checkpoint: Path, device: torch.device, target_frames: int = 8
    ):
        import importlib
        from torchvision import transforms

        helper = importlib.import_module("viclip")
        bundle = helper.get_viclip("l", str(checkpoint))
        self.model = bundle["viclip"].to(device).eval()
        self.get_video_feature = helper.get_vid_feat
        self.device = device
        self.target_frames = target_frames
        self.use_fp16 = device.type == "cuda"
        if self.use_fp16:
            self.model.half()
        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.mean = torch.tensor(
            [0.48145466, 0.4578275, 0.40821073], device=device, dtype=dtype
        ).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(
            [0.26862954, 0.26130258, 0.27577711], device=device, dtype=dtype
        ).view(1, 1, 3, 1, 1)
        self.resize = transforms.Resize(256)
        self.center_crop = transforms.CenterCrop(224)
        self.to_tensor = transforms.ToTensor()

    def frame_tensor(self, bgr: np.ndarray) -> torch.Tensor:
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return self.to_tensor(self.center_crop(self.resize(image)))

    def segment_tensor(self, frames: Sequence[np.ndarray]) -> torch.Tensor:
        tensor = torch.stack([self.frame_tensor(frame) for frame in frames])
        current = tensor.shape[0]
        if current > self.target_frames:
            indices = torch.linspace(0, current - 1, self.target_frames).long()
            tensor = tensor.index_select(0, indices)
        elif current < self.target_frames:
            tensor = torch.cat(
                [
                    tensor,
                    tensor[-1:].expand(self.target_frames - current, -1, -1, -1),
                ],
                dim=0,
            )
        return tensor

    @torch.inference_mode()
    def encode(self, segments: Sequence[Sequence[np.ndarray]]) -> torch.Tensor:
        batch = torch.stack([self.segment_tensor(segment) for segment in segments])
        batch = batch.to(self.device)
        if self.use_fp16:
            batch = batch.half()
        batch = (batch - self.mean.to(batch.dtype)) / self.std.to(batch.dtype)
        if self.use_fp16:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                features = self.get_video_feature(batch, self.model)
        else:
            features = self.get_video_feature(batch, self.model)
        if features.ndim == 3:
            features = features.mean(dim=1)
        return F.normalize(features.float(), p=2, dim=-1)


def split_segments(
    frames_bgr: Sequence[np.ndarray], ratio: float
) -> list[Sequence[np.ndarray]]:
    segment_length = max(1, int(round(len(frames_bgr) * ratio)))
    return [
        frames_bgr[start : min(start + segment_length, len(frames_bgr))]
        for start in range(0, len(frames_bgr), segment_length)
    ]


def global_aperiodicity(
    frames_bgr: Sequence[np.ndarray], viclip: ViCLIPExtractor, ratio: float
) -> float:
    segments = split_segments(frames_bgr, ratio)
    if len(segments) < 2:
        return 0.0
    features = viclip.encode(segments)
    similarity = features @ features.T
    # Equation (9) excludes self-similarity terms.
    off_diagonal = ~torch.eye(
        similarity.shape[0], dtype=torch.bool, device=similarity.device
    )
    mean_similarity = similarity[off_diagonal].mean()
    return float(torch.clamp(1.0 - mean_similarity, min=0.0).item())


X264_PARAMETERS = (
    "no-psy=1:aq-mode=1:aq-strength=1.0:rc-lookahead=40:bframes=3:"
    "me=umh:subme=9:partitions=all:ref=5:b-adapt=2:direct=auto:trellis=2:seed=1"
)


def run_command(arguments: Sequence[str]) -> None:
    result = subprocess.run(
        list(arguments),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        command = " ".join(arguments[:8])
        raise RuntimeError(
            f"External command failed ({result.returncode}): {command}\n"
            f"{result.stderr[-2000:]}"
        )


def ffprobe_frame_count(video_path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(video_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    try:
        count = int(result.stdout.strip())
    except ValueError as error:
        raise RuntimeError(
            f"ffprobe could not determine frame count for {video_path}: {result.stderr}"
        ) from error
    if count < 2:
        raise RuntimeError(f"ffprobe found fewer than two frames in {video_path}")
    return count


def temporal_entropy_ffmpeg(video_path: Path, sigma: float) -> float:
    """Estimate H(f1,...,fN | f1) with the released DEVIL FFmpeg procedure."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg and ffprobe must be available on PATH.")
    frame_count = ffprobe_frame_count(video_path)
    common_encode = [
        "-c:v",
        "libx264",
        "-g",
        str(frame_count),
        "-x264-params",
        X264_PARAMETERS,
        "-threads",
        "1",
    ]
    with tempfile.TemporaryDirectory(prefix="devil_entropy_") as temporary:
        temp = Path(temporary)
        downscaled = temp / "downscaled.mp4"
        filtered = temp / "filtered.mp4"
        encoded = temp / "spatial_temporal.mp4"
        key_pattern = temp / "key_%03d.png"
        key_video = temp / "key_sequence.mp4"
        first_png = temp / "first_frame.png"
        first_video = temp / "first_frame.mp4"

        run_command(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                "scale=128:128",
                *common_encode,
                str(downscaled),
            ]
        )
        run_command(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(downscaled),
                "-vf",
                f"gblur=sigma={sigma}",
                *common_encode,
                str(filtered),
            ]
        )
        run_command(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(filtered),
                *common_encode,
                str(encoded),
            ]
        )
        run_command(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(encoded),
                "-vf",
                "select=eq(pict_type\\,I)",
                "-vsync",
                "vfr",
                str(key_pattern),
            ]
        )
        key_frames = sorted(temp.glob("key_*.png"))
        if not key_frames:
            raise RuntimeError(f"No I-frame was extracted from {video_path}")
        run_command(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "25",
                "-i",
                str(key_pattern),
                "-c:v",
                "libx264",
                "-x264-params",
                X264_PARAMETERS,
                "-threads",
                "1",
                str(key_video),
            ]
        )
        individual_key_size = 0
        for index, image_path in enumerate(key_frames):
            image_video = temp / f"key_{index:03d}.mp4"
            run_command(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(image_path),
                    "-frames:v",
                    "1",
                    "-c:v",
                    "libx264",
                    "-x264-params",
                    X264_PARAMETERS,
                    "-threads",
                    "1",
                    str(image_video),
                ]
            )
            individual_key_size += image_video.stat().st_size
        run_command(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(encoded),
                "-frames:v",
                "1",
                str(first_png),
            ]
        )
        run_command(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(first_png),
                "-frames:v",
                "1",
                "-c:v",
                "libx264",
                "-x264-params",
                X264_PARAMETERS,
                "-threads",
                "1",
                str(first_video),
            ]
        )
        score = (
            encoded.stat().st_size
            + key_video.stat().st_size
            - individual_key_size
            - first_video.stat().st_size
        )
        return float(score)


class HumanAlignedRegressors:
    """Three linear heads released with DEVIL and their clipped mean."""

    def __init__(self, checkpoint: Path):
        require_file(checkpoint, "DEVIL linear-regression checkpoint")
        from sklearn.linear_model import LinearRegression
        from torch.serialization import add_safe_globals

        add_safe_globals([LinearRegression])
        models = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(models, dict):
            raise TypeError("The DEVIL regressor checkpoint must contain a dictionary.")
        missing = {"inter_frame", "inter_segment", "video_level"} - set(models)
        if missing:
            raise KeyError(f"Regressor checkpoint is missing keys: {sorted(missing)}")
        self.inter_frame = models["inter_frame"]
        self.inter_segment = models["inter_segment"]
        self.video_level = models["video_level"]
        print(
            "[model] regressor coefficients:\n"
            f"  inter_frame={self.inter_frame.coef_}\n"
            f"  inter_segment={self.inter_segment.coef_}\n"
            f"  video_level={self.video_level.coef_}"
        )

    def predict(self, scores: dict[str, float]) -> tuple[float, float, float, float]:
        inter_frame = np.array(
            [[scores["Dofs"], scores["Dsd"], scores["Dpd"]]], dtype=np.float64
        )
        inter_segment = np.array(
            [[scores["Dpa"], scores["Dga"]]], dtype=np.float64
        )
        # The released checkpoint was fit through the official code with the
        # column order [info_dino, temporal_entropy] = [Dtsd, Dte].
        video_level = np.array(
            [[scores["Dtsd"], scores["Dte"]]], dtype=np.float64
        )
        df = float(np.clip(self.inter_frame.predict(inter_frame)[0], 0.0, 1.0))
        ds = float(np.clip(self.inter_segment.predict(inter_segment)[0], 0.0, 1.0))
        dv = float(np.clip(self.video_level.predict(video_level)[0], 0.0, 1.0))
        overall = (df + ds + dv) / 3.0
        return df, ds, dv, overall


def process_video(
    video_path: Path,
    sample_id: str,
    args: argparse.Namespace,
    raft: RAFTOpticalFlow,
    dinov2: DINOv2PatchExtractor,
    dino: DINOSemanticExtractor,
    viclip: ViCLIPExtractor,
    regressors: HumanAlignedRegressors,
) -> dict[str, Any]:
    frames_bgr, frames_gray = read_video(
        video_path, target_fps=args.target_fps, resize_short=args.resize_short
    )
    scores: dict[str, float] = {}
    scores.update(inter_frame_scores(frames_bgr, frames_gray, raft))
    scores["Dpa"] = patch_aperiodicity(dinov2.feature_maps(frames_bgr))
    scores["Dga"] = global_aperiodicity(
        frames_bgr, viclip, ratio=args.segment_ratio
    )
    scores["Dte"] = temporal_entropy_ffmpeg(
        video_path, sigma=args.temporal_sigma
    )
    scores["Dtsd"] = temporal_semantic_dynamics(
        dino.global_features(frames_bgr)
    )
    df, ds, dv, overall = regressors.predict(scores)
    return {
        "sample_id": sample_id,
        **scores,
        "Df": df,
        "Ds": ds,
        "Dv": dv,
        "Overall_dynamics_score": overall,
        "error": "",
    }


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    for column in OUTPUT_COLUMNS:
        if column not in dataframe:
            dataframe[column] = ""
    temporary = path.with_name(path.name + ".tmp")
    dataframe[OUTPUT_COLUMNS].to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def assign_four_levels(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign deterministic, nearly equal-size dynamics quartiles.

    Failed rows remain in the metrics CSV with empty rank and level fields.
    Ties are resolved by public sample ID so the split is reproducible.
    """
    result = [dict(row) for row in rows]
    for row in result:
        row["dynamics_rank"] = ""
        row["level"] = ""

    valid = []
    for row in result:
        if str(row.get("error", "")):
            continue
        try:
            score = float(row["Overall_dynamics_score"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(score):
            valid.append(row)

    if len(valid) < 4:
        raise RuntimeError(
            f"At least four successful samples are required; found {len(valid)}."
        )
    valid.sort(
        key=lambda row: (float(row["Overall_dynamics_score"]), str(row["sample_id"]))
    )
    for rank, row in enumerate(valid, start=1):
        row["dynamics_rank"] = rank

    index_groups = np.array_split(np.arange(len(valid)), 4)
    for level, indices in zip(LEVEL_NAMES, index_groups):
        for index in indices.tolist():
            valid[index]["level"] = level
    return result


def write_release_outputs(rows: Sequence[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_dir / "dynamics_metrics.csv")
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for level in LEVEL_NAMES:
        members = sorted(
            (row for row in rows if row.get("level") == level),
            key=lambda row: int(row["dynamics_rank"]),
        )
        text = "".join(f'{row["sample_id"]}\n' for row in members)
        destination = split_dir / f"level_{level}.txt"
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, destination)
        scores = [float(row["Overall_dynamics_score"]) for row in members]
        summaries.append(
            {
                "level": level,
                "count": len(members),
                "min_score": min(scores),
                "max_score": max(scores),
            }
        )
    pd.DataFrame(summaries).to_csv(
        output_dir / "split_summary.csv", index=False, encoding="utf-8-sig"
    )


def main() -> int:
    args = parse_args()
    set_reproducibility(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This implementation requires a CUDA GPU.")
    if args.gpu < 0 or args.gpu >= torch.cuda.device_count():
        raise ValueError(
            f"--gpu {args.gpu} is invalid; found {torch.cuda.device_count()} CUDA devices."
        )
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    print(f"[device] {device}: {torch.cuda.get_device_name(args.gpu)}")

    root_string = str(args.repo_root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)
    require_file(args.openclip_ckpt, "OpenCLIP checkpoint")
    require_file(args.viclip_ckpt, "ViCLIP checkpoint")
    os.environ["LOCAL_OPENCLIP"] = str(args.openclip_ckpt)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    videos = load_video_paths(args.video_txt, args.video_dir)
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    if not videos:
        raise RuntimeError("No input videos were found.")
    print(f"[input] {len(videos)} video(s)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "dynamics_metrics.csv"

    rows: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if args.resume and metrics_path.is_file():
        existing = pd.read_csv(metrics_path, encoding="utf-8-sig", keep_default_na=False)
        rows = existing.to_dict(orient="records")
        if "sample_id" in existing:
            completed_ids = set(existing["sample_id"].astype(str))
        print(f"[resume] retained {len(rows)} existing row(s)")

    raft = RAFTOpticalFlow(args.raft_repo, args.raft_ckpt, device)
    dinov2 = DINOv2PatchExtractor(
        args.dinov2_name, args.dinov2_weights, device, args.model_batch_size
    )
    dino = DINOSemanticExtractor(
        args.dino_name, args.dino_weights, device, args.model_batch_size
    )
    viclip = ViCLIPExtractor(args.viclip_ckpt, device, args.viclip_frames)
    regressors = HumanAlignedRegressors(args.linear_regress)

    processed_since_write = 0
    for index, video_path in enumerate(tqdm(videos, desc="DEVIL dynamics"), start=1):
        sample_id = f"{args.id_prefix}_{index:06d}"
        if sample_id in completed_ids:
            continue
        try:
            row = process_video(
                video_path, sample_id, args, raft, dinov2, dino, viclip, regressors
            )
        except Exception as error:
            if args.fail_fast:
                raise
            row = {
                "sample_id": sample_id,
                "error": type(error).__name__,
            }
            tqdm.write(f"[error] {sample_id}: {row['error']}")
        rows.append(row)
        completed_ids.add(sample_id)
        processed_since_write += 1
        if args.checkpoint_every > 0 and processed_since_write >= args.checkpoint_every:
            write_csv(rows, metrics_path)
            processed_since_write = 0

    rows = assign_four_levels(rows)
    write_release_outputs(rows, args.output_dir)
    successful = sum(not str(row.get("error", "")) for row in rows)
    print(f"[done] saved {len(rows)} row(s), {successful} successful: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
