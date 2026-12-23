#!/usr/bin/env python3
"""Evaluate the non-SRCE metrics used for LoRCA video colorization.

The script combines the original evaluation entry points into one interface.
It supports frame-level reconstruction and structure metrics, RAFT-based
temporal consistency, and dataset-level FID/FVD:

    PSNR, SSIM, LPIPS, MSCE, SA, TC_raft, FID, and FVD_I3D.

Expected input layout::

    clips_root/
      sample_id/
        gt.mp4
        pred.mp4
        sketch.mp4

SA additionally requires a reconstructed-sketch video under::

    sketch_pred_root/
      sample_id/
        pred.mp4

The script writes per-clip values and a dataset summary as CSV files. Model
weights and third-party source trees are supplied separately by the user.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity as structural_similarity
from tqdm import tqdm


SUPPORTED_FRAME_COUNTS = (14, 17)
PER_CLIP_METRICS = ("psnr", "ssim", "lpips", "msce", "sa", "tc_raft")
DATASET_METRICS = ("fid", "fvd")
ALL_METRICS = PER_CLIP_METRICS + DATASET_METRICS

OUTPUT_NAMES = {
    "psnr": "PSNR",
    "ssim": "SSIM",
    "lpips": "LPIPS",
    "msce": "MSCE",
    "sa": "SA",
    "tc_raft": "TC_raft",
    "fid": "FID",
    "fvd": "FVD_I3D",
}

DIRECTIONS = {
    "PSNR": "higher",
    "SSIM": "higher",
    "LPIPS": "lower",
    "MSCE": "lower",
    "SA": "lower",
    "TC_raft": "lower",
    "FID": "lower",
    "FVD_I3D": "lower",
}


def normalize_metrics(requested: Sequence[str]) -> tuple[str, ...]:
    """Normalize the metric selection while preserving the public order."""
    values = [value.lower() for value in requested]
    if "all" in values:
        if len(values) != 1:
            raise ValueError("Use either --metrics all or an explicit metric list.")
        return ALL_METRICS
    requested_set = set(values)
    return tuple(metric for metric in ALL_METRICS if metric in requested_set)


def select_prefix(video: np.ndarray, num_frames: int) -> np.ndarray:
    """Select Frames 1 through ``num_frames`` from a decoded video."""
    source_frames = int(video.shape[0])
    if source_frames < num_frames:
        raise RuntimeError(
            f"Video has {source_frames} decoded frames; {num_frames} are required."
        )
    return video[:num_frames]


def load_video_rgb_float(
    path: Path,
    resize_hw: tuple[int, int],
    num_frames: int,
) -> np.ndarray:
    """Decode, resize, convert to RGB ``[0, 1]``, and select a frame prefix."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    height, width = resize_hw
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frame_bgr = cv2.resize(
                frame_bgr,
                (width, height),
                interpolation=cv2.INTER_AREA,
            )
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb.astype(np.float32) / 255.0)
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from: {path}")
    return select_prefix(np.stack(frames, axis=0), num_frames)


def load_video_bgr_uint8(
    path: Path,
    resize_hw: tuple[int, int],
    num_frames: int,
) -> list[np.ndarray]:
    """Decode and select Frames 1 through ``num_frames`` for FID/FVD."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    height, width = resize_hw
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frames.append(
                cv2.resize(
                    frame_bgr,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )
            )
    finally:
        capture.release()

    if len(frames) < num_frames:
        raise RuntimeError(
            f"Video {path} has {len(frames)} decoded frames; "
            f"{num_frames} are required."
        )
    return frames[:num_frames]


def compute_psnr(gt: np.ndarray, pred: np.ndarray) -> float:
    """Average finite frame-wise PSNR values in RGB space.

    A frame that is exactly identical to its reference has infinite PSNR. Such
    frames are kept as non-finite per-frame values but excluded from the finite
    clip mean so one exact copy cannot turn the complete dataset mean into
    infinity. A clip containing only exact-copy frames returns NaN and is
    excluded, with the reduced valid count recorded in the summary.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.asarray(
            [
                peak_signal_noise_ratio(gt[index], pred[index], data_range=1.0)
                for index in range(min(len(gt), len(pred)))
            ],
            dtype=np.float64,
        )
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else float("nan")


def compute_ssim(gt: np.ndarray, pred: np.ndarray) -> float:
    """Average frame-wise RGB SSIM."""
    values = [
        structural_similarity(
            gt[index],
            pred[index],
            channel_axis=2,
            data_range=1.0,
        )
        for index in range(min(len(gt), len(pred)))
    ]
    return float(np.mean(values))


def load_lpips_model(network: str, device: Any) -> Any:
    """Create the requested LPIPS network lazily."""
    try:
        import lpips
    except ImportError as exc:
        raise ImportError(
            "LPIPS evaluation requires the 'lpips' package."
        ) from exc
    model = lpips.LPIPS(net=network).to(device)
    model.eval()
    return model


def compute_lpips(
    gt: np.ndarray,
    pred: np.ndarray,
    model: Any,
    batch_size: int,
) -> float:
    """Average LPIPS over aligned frames."""
    import torch

    device = next(model.parameters()).device
    num_frames = min(len(gt), len(pred))
    values: list[float] = []
    for start in range(0, num_frames, batch_size):
        stop = min(start + batch_size, num_frames)
        gt_batch = torch.from_numpy(np.ascontiguousarray(gt[start:stop]))
        pred_batch = torch.from_numpy(np.ascontiguousarray(pred[start:stop]))
        gt_batch = gt_batch.permute(0, 3, 1, 2).to(device) * 2.0 - 1.0
        pred_batch = pred_batch.permute(0, 3, 1, 2).to(device) * 2.0 - 1.0
        with torch.inference_mode():
            distance = model(gt_batch, pred_batch)
        values.extend(float(value) for value in distance.reshape(-1).cpu().tolist())
    return float(np.mean(values))


def compute_msce(gt: np.ndarray, pred: np.ndarray) -> float:
    """Mean squared RGB-vector error in the 8-bit color space."""
    num_frames = min(len(gt), len(pred))
    difference = (
        np.clip(gt[:num_frames], 0.0, 1.0)
        - np.clip(pred[:num_frames], 0.0, 1.0)
    ) * 255.0
    squared_color_distance = np.sum(difference.astype(np.float32) ** 2, axis=-1)
    return float(np.mean(squared_color_distance))


def binarize_line(frame: np.ndarray, threshold: int) -> np.ndarray:
    """Return a binary line mask in which one denotes a dark sketch stroke."""
    frame_uint8 = np.rint(np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
    if frame_uint8.ndim == 3:
        gray = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2GRAY)
    else:
        gray = frame_uint8
    return (gray < threshold).astype(np.uint8)


def compute_sa(
    sketch: np.ndarray,
    sketch_prediction: np.ndarray,
    threshold: int,
) -> float:
    """Compute binary sketch RMSE (SA)."""
    num_frames = min(len(sketch), len(sketch_prediction))
    sa_values: list[float] = []
    for index in range(num_frames):
        reference_line = binarize_line(sketch[index], threshold).astype(np.float32)
        predicted_line = binarize_line(
            sketch_prediction[index], threshold
        ).astype(np.float32)

        sa_values.append(
            float(np.sqrt(np.mean((reference_line - predicted_line) ** 2)))
        )
    return float(np.mean(sa_values))


def resolve_device(requested: str) -> Any:
    """Validate and return a torch device without silently changing hardware."""
    import torch

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {requested}")
    return device


def load_raft(
    raft_root: Path,
    checkpoint: Path,
    device: Any,
) -> tuple[Any, Any]:
    """Load the official RAFT implementation and normalize checkpoint keys."""
    import torch

    raft_root = raft_root.resolve()
    core_dir = raft_root / "core"
    for source_dir in (core_dir, raft_root):
        source = str(source_dir)
        if source not in sys.path:
            sys.path.insert(0, source)

    try:
        from raft import RAFT
        from utils.utils import InputPadder
    except ImportError as exc:
        raise ImportError(
            f"Cannot import RAFT from the supplied source directory: {raft_root}"
        ) from exc

    model_args = argparse.Namespace(
        small=False,
        mixed_precision=False,
        alternate_corr=False,
    )
    model = RAFT(model_args)
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model" in state:
        state = state["model"]
    if not isinstance(state, dict):
        raise TypeError("The RAFT checkpoint does not contain a state dictionary.")

    normalized_state = {}
    for key, value in state.items():
        normalized_key = key[7:] if key.startswith("module.") else key
        normalized_state[normalized_key] = value
    model.load_state_dict(normalized_state, strict=True)
    model.to(device)
    model.eval()
    return model, InputPadder


def warp_with_flow(
    image: np.ndarray,
    flow: np.ndarray,
    device: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-warp an RGB source image and return its valid sampling mask.

    ``flow`` is defined at target-frame coordinates and points from the target
    frame to the source frame. Pixels whose source coordinates fall outside the
    image are excluded from the temporal error instead of using padded values.
    """
    import torch
    import torch.nn.functional as torch_functional

    height, width, _ = image.shape
    if height < 2 or width < 2:
        raise ValueError("RAFT warping requires height and width of at least two.")

    image_tensor = (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )
    flow_tensor = torch.from_numpy(np.ascontiguousarray(flow)).to(device)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=flow_tensor.dtype),
        torch.arange(width, device=device, dtype=flow_tensor.dtype),
        indexing="ij",
    )
    source_x = xx + flow_tensor[..., 0]
    source_y = yy + flow_tensor[..., 1]
    valid = (
        (source_x >= 0.0)
        & (source_x <= width - 1)
        & (source_y >= 0.0)
        & (source_y <= height - 1)
    )
    sample_x = 2.0 * (source_x / (width - 1)) - 1.0
    sample_y = 2.0 * (source_y / (height - 1)) - 1.0
    grid = torch.stack((sample_x, sample_y), dim=-1).unsqueeze(0)
    warped = torch_functional.grid_sample(
        image_tensor,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    warped_numpy = np.clip(
        warped.squeeze(0).permute(1, 2, 0).detach().cpu().numpy(),
        0.0,
        1.0,
    )
    return warped_numpy, valid.detach().cpu().numpy()


def compute_tc_raft(
    gt: np.ndarray,
    pred: np.ndarray,
    raft_model: Any,
    input_padder: Any,
    device: Any,
    iterations: int,
) -> float:
    """Compute the RAFT-normalized temporal consistency error ratio.

    Official RAFT normalizes its input from ``[0, 255]`` internally. Backward
    flow is therefore estimated from frame ``t+1`` to frame ``t`` using RGB
    values in that range, then used to sample frame ``t`` at frame-``t+1``
    coordinates. Only valid sampling coordinates contribute to either error.
    """
    import torch

    num_frames = min(len(gt), len(pred))
    if num_frames < 2:
        return 0.0

    epsilon = 1e-8
    values: list[float] = []
    for index in range(num_frames - 1):
        target = (
            torch.from_numpy(np.ascontiguousarray(gt[index + 1]))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
            * 255.0
        )
        source = (
            torch.from_numpy(np.ascontiguousarray(gt[index]))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
            * 255.0
        )
        padder = input_padder(target.shape)
        target_padded, source_padded = padder.pad(target, source)
        with torch.inference_mode():
            _, flow_up = raft_model(
                target_padded,
                source_padded,
                iters=iterations,
                test_mode=True,
            )
        flow = padder.unpad(flow_up)[0].permute(1, 2, 0).cpu().numpy()

        warped_gt, valid = warp_with_flow(gt[index], flow, device)
        warped_pred, predicted_valid = warp_with_flow(pred[index], flow, device)
        if not np.array_equal(valid, predicted_valid):
            raise RuntimeError("GT and prediction warps produced different valid masks.")
        if not valid.any():
            raise RuntimeError("RAFT flow produced no valid backward-warp pixels.")

        prediction_error = np.linalg.norm(
            (warped_pred - pred[index + 1])[valid].reshape(-1), ord=2
        )
        reference_error = np.linalg.norm(
            (warped_gt - gt[index + 1])[valid].reshape(-1), ord=2
        )
        prediction_scale = (
            np.linalg.norm(pred[index + 1][valid].reshape(-1), ord=2) + epsilon
        )
        reference_scale = (
            np.linalg.norm(gt[index + 1][valid].reshape(-1), ord=2) + epsilon
        )
        normalized_prediction_error = prediction_error / prediction_scale
        normalized_reference_error = reference_error / reference_scale
        values.append(
            float(normalized_prediction_error / max(normalized_reference_error, epsilon))
        )
    return float(np.mean(values))


def find_named_video(directory: Path, name: str) -> Path | None:
    """Find ``name.mp4`` or, when unambiguous, the only MP4 in a directory."""
    if not directory.is_dir():
        return None
    candidates = sorted(
        path for path in directory.iterdir() if path.suffix.lower() == ".mp4"
    )
    for candidate in candidates:
        if candidate.stem.lower() == name.lower():
            return candidate
    return candidates[0] if len(candidates) == 1 else None


def discover_clip_dirs(clips_root: Path, limit: int) -> list[Path]:
    """Return sorted sample directories from the evaluation root."""
    if not clips_root.is_dir():
        raise FileNotFoundError(f"Clips root does not exist: {clips_root}")
    clip_dirs = sorted(path for path in clips_root.iterdir() if path.is_dir())
    if limit > 0:
        clip_dirs = clip_dirs[:limit]
    if not clip_dirs:
        raise RuntimeError(f"No sample directories found under: {clips_root}")
    return clip_dirs


def write_rows(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    """Write a deterministic UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_per_clip(
    clip_dirs: Sequence[Path],
    selected_metrics: Sequence[str],
    sketch_pred_root: Path | None,
    resize_hw: tuple[int, int],
    num_frames: int,
    lpips_model: Any | None,
    lpips_batch_size: int,
    line_threshold: int,
    raft_model: Any | None,
    input_padder: Any | None,
    device: Any,
    raft_iterations: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Compute the selected sample-level metrics."""
    requires_sketch = "sa" in selected_metrics
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []

    for clip_dir in tqdm(clip_dirs, desc="Per-clip metrics"):
        clip_id = clip_dir.name
        try:
            gt_path = find_named_video(clip_dir, "gt")
            pred_path = find_named_video(clip_dir, "pred")
            if gt_path is None or pred_path is None:
                raise FileNotFoundError("Missing gt.mp4 or pred.mp4.")

            gt = load_video_rgb_float(gt_path, resize_hw, num_frames)
            pred = load_video_rgb_float(pred_path, resize_hw, num_frames)
            row: dict[str, Any] = {"clip_id": clip_id}

            if "psnr" in selected_metrics:
                row[OUTPUT_NAMES["psnr"]] = compute_psnr(gt, pred)
            if "ssim" in selected_metrics:
                row[OUTPUT_NAMES["ssim"]] = compute_ssim(gt, pred)
            if "lpips" in selected_metrics:
                if lpips_model is None:
                    raise RuntimeError("LPIPS model was not initialized.")
                row[OUTPUT_NAMES["lpips"]] = compute_lpips(
                    gt, pred, lpips_model, lpips_batch_size
                )
            if "msce" in selected_metrics:
                row[OUTPUT_NAMES["msce"]] = compute_msce(gt, pred)

            if requires_sketch:
                if sketch_pred_root is None:
                    raise ValueError("--sketch-pred-root is required for SA.")
                sketch_path = find_named_video(clip_dir, "sketch")
                sketch_pred_path = find_named_video(
                    sketch_pred_root / clip_id, "pred"
                )
                if sketch_path is None or sketch_pred_path is None:
                    raise FileNotFoundError(
                        "Missing sketch.mp4 or reconstructed sketch pred.mp4."
                    )
                sketch = load_video_rgb_float(
                    sketch_path, resize_hw, num_frames
                )
                sketch_prediction = load_video_rgb_float(
                    sketch_pred_path, resize_hw, num_frames
                )
                sa_value = compute_sa(
                    sketch, sketch_prediction, line_threshold
                )
                row[OUTPUT_NAMES["sa"]] = sa_value

            if "tc_raft" in selected_metrics:
                if raft_model is None or input_padder is None:
                    raise RuntimeError("RAFT model was not initialized.")
                row[OUTPUT_NAMES["tc_raft"]] = compute_tc_raft(
                    gt,
                    pred,
                    raft_model,
                    input_padder,
                    device,
                    raft_iterations,
                )
            rows.append(row)
        except Exception as exc:
            failed.append(
                {
                    "clip_id": clip_id,
                    "stage": "per_clip",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
    return rows, failed


def save_frame(path: Path, frame: np.ndarray) -> None:
    """Save one frame and fail if the image encoder reports an error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Failed to write temporary evaluation frame: {path}")


def prepare_distribution_frames(
    clip_dirs: Sequence[Path],
    temporary_root: Path,
    resize_hw: tuple[int, int],
    num_frames: int,
    need_fid: bool,
    need_fvd: bool,
) -> tuple[dict[str, Path], int, list[dict[str, str]]]:
    """Prepare paired frame folders for FID and FVD."""
    directories = {
        "fid_real": temporary_root / "fid_frames" / "real",
        "fid_fake": temporary_root / "fid_frames" / "fake",
        "fvd_real": temporary_root / "fvd_frames" / "real",
        "fvd_fake": temporary_root / "fvd_frames" / "fake",
    }
    failures: list[dict[str, str]] = []
    valid_pairs = 0

    for clip_dir in tqdm(clip_dirs, desc="Preparing FID/FVD frames"):
        clip_id = clip_dir.name
        try:
            gt_path = find_named_video(clip_dir, "gt")
            pred_path = find_named_video(clip_dir, "pred")
            if gt_path is None or pred_path is None:
                raise FileNotFoundError("Missing gt.mp4 or pred.mp4.")
            gt_frames = load_video_bgr_uint8(gt_path, resize_hw, num_frames)
            pred_frames = load_video_bgr_uint8(pred_path, resize_hw, num_frames)
            if len(gt_frames) != len(pred_frames):
                raise RuntimeError("GT and prediction frame counts differ after sampling.")

            for frame_index, (gt_frame, pred_frame) in enumerate(
                zip(gt_frames, pred_frames)
            ):
                if need_fid:
                    save_frame(
                        directories["fid_real"]
                        / f"{clip_id}_gt_{frame_index:06d}.png",
                        gt_frame,
                    )
                    save_frame(
                        directories["fid_fake"]
                        / f"{clip_id}_pred_{frame_index:06d}.png",
                        pred_frame,
                    )
                if need_fvd:
                    save_frame(
                        directories["fvd_real"]
                        / clip_id
                        / f"{frame_index:06d}.png",
                        gt_frame,
                    )
                    save_frame(
                        directories["fvd_fake"]
                        / clip_id
                        / f"{frame_index:06d}.png",
                        pred_frame,
                    )
            if need_fvd:
                # cd-fvd 0.1.1 drops image folders whose length is exactly the
                # requested sequence length. Add one loader-only guard frame;
                # pin_fvd_prefix() removes it before feature extraction, so the
                # evaluated video remains the strict Frame-1 prefix.
                save_frame(
                    directories["fvd_real"]
                    / clip_id
                    / f"{num_frames:06d}.png",
                    gt_frames[-1],
                )
                save_frame(
                    directories["fvd_fake"]
                    / clip_id
                    / f"{num_frames:06d}.png",
                    pred_frames[-1],
                )
            valid_pairs += 1
        except Exception as exc:
            failures.append(
                {
                    "clip_id": clip_id,
                    "stage": "fid_fvd_preparation",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    if valid_pairs == 0:
        raise RuntimeError("No valid GT/prediction pairs were prepared for FID/FVD.")
    return directories, valid_pairs, failures


def compute_fid(
    real_frames: Path,
    fake_frames: Path,
    device: str,
    batch_size: int,
) -> float:
    """Compute Inception-V3 FID with the pytorch-fid implementation."""
    try:
        from pytorch_fid import fid_score
    except ImportError as exc:
        raise ImportError(
            "FID evaluation requires the 'pytorch-fid' package."
        ) from exc
    value = fid_score.calculate_fid_given_paths(
        [str(real_frames), str(fake_frames)],
        batch_size=batch_size,
        device=device,
        dims=2048,
    )
    return float(value)


def pin_fvd_prefix(loader: Any, sequence_length: int) -> None:
    """Restrict a cd-fvd frame dataset to a deterministic Frame-1 prefix."""
    dataset = getattr(loader, "dataset", None)
    frame_lists = getattr(dataset, "data_all", None)
    if frame_lists is None:
        raise RuntimeError(
            "The installed cd-fvd dataset layout is unsupported; "
            "cannot guarantee Frame-1 prefix selection."
        )
    if any(len(frames) < sequence_length for frames in frame_lists):
        raise RuntimeError(
            f"FVD requires at least {sequence_length} prepared frames per clip."
        )
    dataset.data_all = [frames[:sequence_length] for frames in frame_lists]


def compute_fvd(
    real_frames: Path,
    fake_frames: Path,
    device: str,
    checkpoint: Path | None,
    sequence_length: int,
    target_videos: int,
    minimum_videos_for_subsample: int,
    valid_pairs: int,
) -> float:
    """Compute I3D FVD with cd-fvd in image-folder mode."""
    try:
        from PIL import Image

        if not hasattr(Image, "ANTIALIAS"):
            resampling = getattr(Image, "Resampling", Image)
            setattr(Image, "ANTIALIAS", resampling.LANCZOS)
    except ImportError as exc:
        raise ImportError("FVD evaluation requires the 'Pillow' package.") from exc
    try:
        from cdfvd import fvd as cdfvd_fvd
    except ImportError as exc:
        raise ImportError("FVD evaluation requires the 'cd-fvd' package.") from exc

    if (
        target_videos > 0
        and valid_pairs >= target_videos
        and valid_pairs >= minimum_videos_for_subsample
    ):
        fake_selection: int | str = target_videos
    else:
        fake_selection = "full"

    evaluator = cdfvd_fvd.cdfvd(
        "i3d",
        ckpt_path=str(checkpoint) if checkpoint is not None else None,
        device=device,
        n_fake=fake_selection,
    )
    real_dataset = evaluator.load_videos(
        str(real_frames),
        data_type="image_folder",
        resolution=256,
        sequence_length=sequence_length,
    )
    fake_dataset = evaluator.load_videos(
        str(fake_frames),
        data_type="image_folder",
        resolution=256,
        sequence_length=sequence_length,
    )
    pin_fvd_prefix(real_dataset, sequence_length)
    pin_fvd_prefix(fake_dataset, sequence_length)
    evaluator.compute_real_stats(real_dataset)
    evaluator.compute_fake_stats(fake_dataset)
    return float(evaluator.compute_fvd_from_stats())


def summarize_per_clip(
    rows: Sequence[dict[str, Any]],
    selected_metrics: Sequence[str],
) -> list[dict[str, Any]]:
    """Create finite dataset means and sample standard deviations."""
    summary: list[dict[str, Any]] = []
    for metric in selected_metrics:
        output_name = OUTPUT_NAMES[metric]
        values = np.asarray(
            [float(row[output_name]) for row in rows], dtype=np.float64
        )
        finite = values[np.isfinite(values)]
        summary.append(
            {
                "metric": output_name,
                "value": float(np.mean(finite)) if finite.size else float("nan"),
                "std": float(np.std(finite, ddof=1)) if finite.size > 1 else "",
                "count": int(finite.size),
                "scope": "mean_over_clips",
                "direction": DIRECTIONS[output_name],
            }
        )
    return summary


def set_random_seed(seed: int, include_torch: bool) -> None:
    """Set random seeds used by optional evaluation backends."""
    np.random.seed(seed)
    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate LoRCA's non-SRCE video metrics."
    )
    parser.add_argument(
        "--clips-root",
        type=Path,
        required=True,
        help="Directory containing sample folders with gt.mp4 and pred.mp4.",
    )
    parser.add_argument(
        "--sketch-pred-root",
        type=Path,
        default=None,
        help="Reconstructed-sketch root required by SA.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=("all",) + ALL_METRICS,
        default=["all"],
        help="Metrics to compute (default: all).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("metric_results"))
    parser.add_argument("--resize-height", type=int, default=480)
    parser.add_argument("--resize-width", type=int, default=720)
    parser.add_argument(
        "--num-frames",
        type=int,
        choices=SUPPORTED_FRAME_COUNTS,
        default=17,
        help=(
            "Evaluate Frames 1-14 or 1-17 inclusive; Frame 1 (array index 0) "
            "is included (default: 17)."
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lpips-network", choices=("alex", "vgg", "squeeze"), default="alex")
    parser.add_argument("--lpips-batch-size", type=int, default=8)
    parser.add_argument("--line-threshold", type=int, default=200)

    parser.add_argument("--raft-root", type=Path, default=None)
    parser.add_argument("--raft-checkpoint", type=Path, default=None)
    parser.add_argument("--raft-iterations", type=int, default=20)

    parser.add_argument("--fid-batch-size", type=int, default=32)
    parser.add_argument("--fvd-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--fvd-sequence-length",
        type=int,
        default=None,
        help=(
            "I3D sequence length; defaults to --num-frames so the complete "
            "14- or 17-frame prefix is evaluated."
        ),
    )
    parser.add_argument("--fvd-target-videos", type=int, default=2048)
    parser.add_argument("--fvd-min-videos-for-subsample", type=int, default=64)
    parser.add_argument(
        "--temporary-root",
        type=Path,
        default=None,
        help="Parent directory for a fresh FID/FVD frame cache.",
    )
    parser.add_argument(
        "--keep-temporary",
        action="store_true",
        help="Keep the freshly created FID/FVD frame cache.",
    )
    return parser


def validate_args(args: argparse.Namespace, metrics: Sequence[str]) -> None:
    if args.resize_height <= 0 or args.resize_width <= 0:
        raise ValueError("Resize height and width must be positive.")
    if args.lpips_batch_size <= 0 or args.fid_batch_size <= 0:
        raise ValueError("LPIPS and FID batch sizes must be positive.")
    if not 0 <= args.line_threshold <= 255:
        raise ValueError("Line threshold must be in [0, 255].")
    if args.raft_iterations <= 0:
        raise ValueError("RAFT iterations must be positive.")
    if "sa" in metrics and args.sketch_pred_root is None:
        raise ValueError("--sketch-pred-root is required for SA.")
    if "tc_raft" in metrics:
        if args.raft_root is None or args.raft_checkpoint is None:
            raise ValueError(
                "--raft-root and --raft-checkpoint are required for TC_raft."
            )
    if args.fvd_sequence_length is None:
        args.fvd_sequence_length = args.num_frames
    if "fvd" in metrics and not (
        1 <= args.fvd_sequence_length <= args.num_frames
    ):
        raise ValueError(
            "FVD sequence length must be positive and no larger than num_frames."
        )


def main() -> None:
    args = build_parser().parse_args()
    metrics = normalize_metrics(args.metrics)
    validate_args(args, metrics)
    needs_torch = bool({"lpips", "tc_raft", "fid", "fvd"}.intersection(metrics))
    device = resolve_device(args.device) if needs_torch else args.device
    set_random_seed(args.seed, include_torch=needs_torch)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clip_dirs = discover_clip_dirs(args.clips_root.resolve(), args.limit)
    resize_hw = (args.resize_height, args.resize_width)

    lpips_model = None
    if "lpips" in metrics:
        lpips_model = load_lpips_model(args.lpips_network, device)

    raft_model = None
    input_padder = None
    if "tc_raft" in metrics:
        raft_model, input_padder = load_raft(
            args.raft_root,
            args.raft_checkpoint,
            device,
        )

    summary_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, str]] = []
    per_clip_selected = tuple(
        metric for metric in PER_CLIP_METRICS if metric in metrics
    )
    if per_clip_selected:
        per_clip_rows, failures = evaluate_per_clip(
            clip_dirs=clip_dirs,
            selected_metrics=per_clip_selected,
            sketch_pred_root=args.sketch_pred_root,
            resize_hw=resize_hw,
            num_frames=args.num_frames,
            lpips_model=lpips_model,
            lpips_batch_size=args.lpips_batch_size,
            line_threshold=args.line_threshold,
            raft_model=raft_model,
            input_padder=input_padder,
            device=device,
            raft_iterations=args.raft_iterations,
        )
        failure_rows.extend(failures)
        if not per_clip_rows:
            raise RuntimeError("All clips failed during per-clip evaluation.")
        per_clip_fields = ["clip_id"] + [
            OUTPUT_NAMES[metric] for metric in per_clip_selected
        ]
        write_rows(
            args.output_dir / "per_clip_metrics.csv",
            per_clip_rows,
            per_clip_fields,
        )
        summary_rows.extend(summarize_per_clip(per_clip_rows, per_clip_selected))

    distribution_selected = tuple(
        metric for metric in DATASET_METRICS if metric in metrics
    )
    temporary_run: Path | None = None
    if distribution_selected:
        temporary_parent = args.temporary_root or (
            args.output_dir / "temporary_frames"
        )
        temporary_parent.mkdir(parents=True, exist_ok=True)
        temporary_run = Path(
            tempfile.mkdtemp(prefix="lorca_metrics_", dir=temporary_parent)
        )
        try:
            directories, valid_pairs, failures = prepare_distribution_frames(
                clip_dirs=clip_dirs,
                temporary_root=temporary_run,
                resize_hw=resize_hw,
                num_frames=args.num_frames,
                need_fid="fid" in distribution_selected,
                need_fvd="fvd" in distribution_selected,
            )
            failure_rows.extend(failures)

            if "fid" in distribution_selected:
                fid_value = compute_fid(
                    directories["fid_real"],
                    directories["fid_fake"],
                    str(device),
                    args.fid_batch_size,
                )
                summary_rows.append(
                    {
                        "metric": OUTPUT_NAMES["fid"],
                        "value": fid_value,
                        "std": "",
                        "count": valid_pairs * args.num_frames,
                        "scope": "dataset_frames",
                        "direction": DIRECTIONS[OUTPUT_NAMES["fid"]],
                    }
                )

            if "fvd" in distribution_selected:
                fvd_value = compute_fvd(
                    directories["fvd_real"],
                    directories["fvd_fake"],
                    str(device),
                    args.fvd_checkpoint,
                    args.fvd_sequence_length,
                    args.fvd_target_videos,
                    args.fvd_min_videos_for_subsample,
                    valid_pairs,
                )
                summary_rows.append(
                    {
                        "metric": OUTPUT_NAMES["fvd"],
                        "value": fvd_value,
                        "std": "",
                        "count": valid_pairs,
                        "scope": "dataset_videos",
                        "direction": DIRECTIONS[OUTPUT_NAMES["fvd"]],
                    }
                )
        finally:
            if temporary_run is not None and not args.keep_temporary:
                shutil.rmtree(temporary_run)

    write_rows(
        args.output_dir / "evaluation_summary.csv",
        summary_rows,
        ("metric", "value", "std", "count", "scope", "direction"),
    )
    if failure_rows:
        write_rows(
            args.output_dir / "failed_clips.csv",
            failure_rows,
            ("clip_id", "stage", "error_type", "error"),
        )

    print(f"Evaluated {len(clip_dirs)} clip directories.")
    print(
        f"Frame protocol: Frames 1-{args.num_frames} inclusive "
        f"at {resize_hw[1]} x {resize_hw[0]} (Frame 1 is array index 0)."
    )
    if "fvd" in metrics:
        print(
            f"FVD protocol: Frames 1-{args.fvd_sequence_length} inclusive "
            "from each prepared clip."
        )
    print(f"Summary: {args.output_dir / 'evaluation_summary.csv'}")


if __name__ == "__main__":
    main()
