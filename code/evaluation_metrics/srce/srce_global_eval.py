"""Sketch-Region Color Error (SRCE) evaluation.

The implementation follows the metric definition in the paper:

    SRCE = (1 / T) * sum_t [
               (1 / |R_t|) * sum_{M_{t,r} in R_t} [
                   (1 / |M_{t,r}|) * sum_{p in M_{t,r}}
                       DeltaE00(pred_t(p), gt_t(p))
               ]
           ]

Each valid sketch-connected region is averaged equally within a frame. Lower
is better.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    cv2.setNumThreads(1)
except Exception:
    pass

EVAL_WS = os.path.join(BASE_DIR, "test_evaluation", "eval_workspace")
RESULTS_DIR = os.path.join(BASE_DIR, "test_results")
METRIC_NAME = "SRCE"
SUPPORTED_FRAME_COUNTS = (14, 17)


@dataclass(frozen=True)
class RegionInfo:
    """Mask and bookkeeping information for one sketch-connected region."""

    t: int
    region: int
    mask: np.ndarray
    area: float


def read_video_rgb(path: str) -> List[np.ndarray]:
    """Decode a video into uint8 RGB frames."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frames: List[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from: {path}")
    return frames


def resize_to(frame_rgb: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Resize an RGB frame to ``(height, width)`` when required."""
    height, width = target_hw
    if frame_rgb.shape[:2] == (height, width):
        return frame_rgb
    return cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_LINEAR)


def rgb_to_lab(frame_rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image to CIE Lab using the standard D65 illuminant."""
    rgb = np.asarray(frame_rgb, dtype=np.float32)
    if rgb.max(initial=0.0) > 1.0:
        rgb = rgb / 255.0
    return rgb2lab(np.clip(rgb, 0.0, 1.0))


def delta_e_map_ciede2000(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Return the per-pixel CIEDE2000 color difference."""
    return deltaE_ciede2000(lab_a, lab_b)


@dataclass(frozen=True)
class SRCEConfig:
    """Configuration for sketch-connected region extraction.

    SRCE itself does not use thresholds on color error, coverage terms, or
    motion/detail weights. The parameters below only control how sketch regions
    are extracted from the line-art frames.
    """

    line_thresh: int = 200
    min_area_ratio: float = 0.0002
    max_area_ratio: float = 0.20
    line_dilate: int = 0
    close_iter: int = 1
    erode_iter: int = 1
    connectivity: int = 4
    border_margin: int = 4
    border_background_min_area_ratio: float = 0.02


def extract_srce_regions_from_sketch(
    sketch_rgb: np.ndarray,
    cfg: SRCEConfig,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Extract SRCE regions from one line-art frame.

    Lines are kept thin, small gaps are closed, invalid component sizes are
    removed, and large background components connected to any of the four
    image boundaries are discarded using the same rule on every side. Region
    masks are then eroded to reduce ambiguity at antialiased boundaries.
    """
    h, w = sketch_rgb.shape[:2]
    gray = cv2.cvtColor(sketch_rgb, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((3, 3), np.uint8)

    line = (gray < cfg.line_thresh).astype(np.uint8)
    if cfg.line_dilate > 0:
        line = cv2.dilate(line, kernel, iterations=cfg.line_dilate)
    if cfg.close_iter > 0:
        line = cv2.morphologyEx(line, cv2.MORPH_CLOSE, kernel, iterations=cfg.close_iter)

    fill = (1 - line).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        fill, connectivity=cfg.connectivity
    )

    min_area = max(8, int(h * w * cfg.min_area_ratio))
    max_area = int(h * w * cfg.max_area_ratio)
    border_background_min_area = int(h * w * cfg.border_background_min_area_ratio)

    regions: List[np.ndarray] = []
    areas: List[float] = []

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        mask = (labels == label_id).astype(np.uint8)
        border_width = max(1, min(cfg.border_margin, h, w))
        touches_any_border = (
            bool(mask[:border_width, :].any())
            or bool(mask[-border_width:, :].any())
            or bool(mask[:, :border_width].any())
            or bool(mask[:, -border_width:].any())
        )
        if touches_any_border and area >= border_background_min_area:
            continue

        if cfg.erode_iter > 0:
            mask = cv2.erode(mask, kernel, iterations=cfg.erode_iter)

        area_after_erode = int(mask.sum())
        if area_after_erode < min_area:
            continue

        regions.append(mask.astype(bool))
        areas.append(float(area_after_erode))

    return regions, np.asarray(areas, dtype=np.float32)


def precompute_srce_region_info(
    sketch_frames: Sequence[np.ndarray],
    target_hw: Tuple[int, int],
    cfg: SRCEConfig,
) -> List[List[RegionInfo]]:
    """Precompute SRCE masks from sketch frames.

    Region masks are derived only from the sketch. All methods evaluated on the
    same clip share these masks.
    """
    resized_sketch = [resize_to(f, target_hw) for f in sketch_frames]
    all_frame_regions: List[List[RegionInfo]] = []

    for t, sketch in enumerate(resized_sketch):
        regions, areas = extract_srce_regions_from_sketch(sketch, cfg)
        frame_regions: List[RegionInfo] = []
        for r_idx, (mask, area) in enumerate(zip(regions, areas)):
            frame_regions.append(
                RegionInfo(
                    t=t,
                    region=r_idx,
                    mask=mask,
                    area=float(area),
                )
            )
        all_frame_regions.append(frame_regions)

    return all_frame_regions


def safe_method_name(name: str) -> str:
    return name.replace("-", "_").replace(" ", "_")


def get_paired_clips(eval_ws: str, method_a: str, method_b: str) -> List[Tuple[str, str, str, str, str]]:
    """Return paired clips with gt.mp4, sketch.mp4, and pred.mp4 for both methods."""
    clips_dir = os.path.join(eval_ws, method_a, "test_clips")
    if not os.path.isdir(clips_dir):
        raise FileNotFoundError(f"Cannot find clips directory: {clips_dir}")

    paired: List[Tuple[str, str, str, str, str]] = []
    for name in sorted(os.listdir(clips_dir)):
        clip_a = os.path.join(eval_ws, method_a, "test_clips", name)
        clip_b = os.path.join(eval_ws, method_b, "test_clips", name)
        if not os.path.isdir(clip_a) or not os.path.isdir(clip_b):
            continue

        gt_path = os.path.join(clip_a, "gt.mp4")
        sketch_path = os.path.join(clip_a, "sketch.mp4")
        pred_a = os.path.join(clip_a, "pred.mp4")
        pred_b = os.path.join(clip_b, "pred.mp4")
        if all(os.path.exists(p) for p in [gt_path, sketch_path, pred_a, pred_b]):
            paired.append((name, gt_path, sketch_path, pred_a, pred_b))
    return paired


def region_mean_delta_e(pred_lab: np.ndarray, gt_lab: np.ndarray, mask: np.ndarray) -> float:
    """Mean CIEDE2000 color difference inside one sketch-connected region."""
    if mask is None or not mask.any():
        return float("nan")

    delta = delta_e_map_ciede2000(pred_lab[mask], gt_lab[mask])
    delta = np.asarray(delta, dtype=np.float32).reshape(-1)
    if delta.size == 0:
        return float("nan")
    return float(np.mean(delta))


def compute_srce_from_frames(
    pred_frames: Sequence[np.ndarray],
    gt_frames: Sequence[np.ndarray],
    all_frame_regions: Sequence[Sequence[RegionInfo]],
) -> Dict[str, float]:
    """Compute video-level SRCE.

    This follows the paper definition:
      1. compute DeltaE00 for each pixel in each sketch region;
      2. average over pixels inside each region;
      3. average region errors equally within each frame;
      4. average frame-level errors over the video.
    """
    t_count = min(len(pred_frames), len(gt_frames), len(all_frame_regions))
    if t_count <= 0:
        raise RuntimeError("No overlapping frames among prediction, GT, and sketch regions.")

    target_hw = gt_frames[0].shape[:2]
    gt_labs = [rgb_to_lab(resize_to(gt_frames[t], target_hw)) for t in range(t_count)]
    pred_labs = [rgb_to_lab(resize_to(pred_frames[t], target_hw)) for t in range(t_count)]

    frame_errors: List[float] = []
    region_errors_all: List[float] = []
    valid_region_count = 0

    for t in range(t_count):
        region_errors: List[float] = []
        for reg in all_frame_regions[t]:
            mean_delta_e = region_mean_delta_e(pred_labs[t], gt_labs[t], reg.mask)
            if not math.isfinite(mean_delta_e):
                continue
            region_errors.append(mean_delta_e)
            region_errors_all.append(mean_delta_e)
            valid_region_count += 1

        # In normal line-art frames this should not happen after region extraction.
        # If it happens, skip that frame instead of injecting NaN into the video score.
        if region_errors:
            frame_errors.append(float(np.mean(region_errors)))

    if not frame_errors:
        raise RuntimeError("No valid sketch-connected regions were extracted.")

    srce = float(np.mean(frame_errors))
    return {
        METRIC_NAME: srce,
        "frame_mean": srce,
        "region_mean_unweighted": float(np.mean(region_errors_all)) if region_errors_all else float("nan"),
        "region_std_unweighted": float(np.std(np.asarray(region_errors_all, dtype=np.float64), ddof=1))
        if len(region_errors_all) > 1
        else float("nan"),
        "frames_total": float(t_count),
        "frames_evaluated": float(len(frame_errors)),
        "regions": float(valid_region_count),
    }


def compute_pair_for_clip(
    clip_name: str,
    gt_path: str,
    sketch_path: str,
    pred_a_path: str,
    pred_b_path: str,
    method_a: str,
    method_b: str,
    cfg: SRCEConfig,
    num_frames: int,
) -> Dict[str, float | str]:
    gt_frames = read_video_rgb(gt_path)
    sketch_frames = read_video_rgb(sketch_path)
    pred_a_frames = read_video_rgb(pred_a_path)
    pred_b_frames = read_video_rgb(pred_b_path)

    streams = {
        "ground truth": gt_frames,
        "sketch": sketch_frames,
        f"prediction ({method_a})": pred_a_frames,
        f"prediction ({method_b})": pred_b_frames,
    }
    too_short = {name: len(frames) for name, frames in streams.items() if len(frames) < num_frames}
    if too_short:
        details = ", ".join(f"{name}={count}" for name, count in too_short.items())
        raise RuntimeError(f"Requested {num_frames} frames, but shorter streams were found: {details}")

    # The 14-frame and 17-frame protocols both use a prefix of the same clip.
    gt_frames = gt_frames[:num_frames]
    sketch_frames = sketch_frames[:num_frames]
    pred_a_frames = pred_a_frames[:num_frames]
    pred_b_frames = pred_b_frames[:num_frames]

    target_hw = gt_frames[0].shape[:2]
    regions = precompute_srce_region_info(sketch_frames, target_hw, cfg)

    a = compute_srce_from_frames(pred_a_frames, gt_frames, regions)
    b = compute_srce_from_frames(pred_b_frames, gt_frames, regions)

    row: Dict[str, float | str] = {"clip_id": clip_name}
    for method, summary in [(method_a, a), (method_b, b)]:
        safe = safe_method_name(method)
        for key, value in summary.items():
            row[f"{safe}_{key}"] = value

    av = float(a[METRIC_NAME])
    bv = float(b[METRIC_NAME])
    row["gap_a_minus_b"] = av - bv
    # Relative reduction of MethodB with respect to the MethodA baseline.
    row["relative_gap_pct"] = (av - bv) / av * 100.0 if av else float("nan")
    return row


def _worker(args):
    try:
        return "ok", compute_pair_for_clip(*args)
    except Exception as exc:
        return "fail", {"clip_id": args[0], "error": str(exc)}


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def summarize_rows(rows: Sequence[Dict[str, float | str]], method_a: str, method_b: str) -> Dict[str, float]:
    safe_a = safe_method_name(method_a)
    safe_b = safe_method_name(method_b)
    a_key = f"{safe_a}_{METRIC_NAME}"
    b_key = f"{safe_b}_{METRIC_NAME}"

    a_vals = [float(r[a_key]) for r in rows]
    b_vals = [float(r[b_key]) for r in rows]
    gaps = [float(r["gap_a_minus_b"]) for r in rows]

    mean_a = finite_mean(a_vals)
    mean_b = finite_mean(b_vals)
    mean_gap = finite_mean(gaps)
    std_gap = float(np.std(np.asarray(gaps, dtype=np.float64), ddof=1)) if len(gaps) > 1 else float("nan")

    return {
        "clips": float(len(rows)),
        f"{safe_a}_{METRIC_NAME}": mean_a,
        f"{safe_b}_{METRIC_NAME}": mean_b,
        "gap_a_minus_b": mean_gap,
        # Ratio of aggregate means, matching the paper's reported relative reduction.
        "relative_gap_pct": mean_gap / mean_a * 100.0 if mean_a else float("nan"),
        "a_worse_ratio": finite_mean(1.0 if g > 0 else 0.0 for g in gaps),
        "paired_gap_std": std_gap,
        "paired_gap_stderr": std_gap / math.sqrt(len(gaps)) if len(gaps) > 1 else float("nan"),
    }


def write_csv(path: str, rows: Sequence[Dict[str, float | str]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    path: str,
    cfg: SRCEConfig,
    summary: Dict[str, float],
    failed: int,
    num_frames: int,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = [
        f"{METRIC_NAME} paired summary",
        "=" * 48,
        f"Successful clips: {int(summary['clips'])}",
        f"Failed clips: {failed}",
        (
            f"Frame protocol: Frames 1-{num_frames} inclusive "
            "(Frame 1 is array index 0)"
        ),
        "",
    ]
    for key, value in summary.items():
        if key != "clips":
            lines.append(f"{key}: {value:.6f}")
    lines.extend(["", "Region extraction config:"])
    for key, value in asdict(cfg).items():
        lines.append(f"  {key}: {value}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_full(args: argparse.Namespace) -> None:
    cfg = SRCEConfig(
        line_thresh=args.line_thresh,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        line_dilate=args.line_dilate,
        close_iter=args.close_iter,
        erode_iter=args.erode_iter,
        connectivity=args.connectivity,
        border_margin=args.border_margin,
        border_background_min_area_ratio=args.border_background_min_area_ratio,
    )

    clips = get_paired_clips(args.eval_ws, args.method_a, args.method_b)
    if args.limit > 0:
        clips = clips[: args.limit]

    tasks = [
        (n, gt, sk, pa, pb, args.method_a, args.method_b, cfg, args.num_frames)
        for n, gt, sk, pa, pb in clips
    ]
    rows: List[Dict[str, float | str]] = []
    failed: List[Dict[str, float | str]] = []
    start = time.time()

    print(
        f"Running SRCE, clips={len(tasks)}, frames={args.num_frames}, workers={args.workers}",
        flush=True,
    )
    with Pool(processes=args.workers) as pool:
        for idx, (status, payload) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), start=1):
            if status == "ok":
                rows.append(payload)
            else:
                failed.append(payload)
            if idx % args.progress_every == 0 or idx == len(tasks):
                print(
                    f"  {idx}/{len(tasks)} done, ok={len(rows)}, fail={len(failed)}, "
                    f"elapsed={time.time() - start:.1f}s",
                    flush=True,
                )

    rows.sort(key=lambda r: str(r["clip_id"]))
    failed.sort(key=lambda r: str(r["clip_id"]))

    csv_path = os.path.join(args.results_dir, "srce_paired.csv")
    failed_path = os.path.join(args.results_dir, "srce_failed.csv")
    summary_path = os.path.join(args.results_dir, "srce_summary.txt")

    write_csv(csv_path, rows)
    write_csv(failed_path, failed)

    if not rows:
        raise RuntimeError("All clips failed. Please check paths, video files, and region extraction settings.")

    summary = summarize_rows(rows, args.method_a, args.method_b)
    write_summary(summary_path, cfg, summary, len(failed), args.num_frames)

    safe_a = safe_method_name(args.method_a)
    safe_b = safe_method_name(args.method_b)
    print(f"Finished in {time.time() - start:.1f}s", flush=True)
    print(f"Per-clip paired CSV: {csv_path}", flush=True)
    print(f"Failed CSV: {failed_path}", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    print(
        f"{args.method_a}={summary[f'{safe_a}_{METRIC_NAME}']:.4f}, "
        f"{args.method_b}={summary[f'{safe_b}_{METRIC_NAME}']:.4f}, "
        f"gap={summary['gap_a_minus_b']:.4f}, "
        f"rel={summary['relative_gap_pct']:.2f}%, "
        f"a_worse={summary['a_worse_ratio']:.3f}",
        flush=True,
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Sketch-Region Color Error (SRCE).")
    parser.add_argument("--method-a", default="AnimeColor")
    parser.add_argument("--method-b", default="LoRCA")
    parser.add_argument("--eval-ws", default=EVAL_WS)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument(
        "--num-frames",
        type=int,
        choices=SUPPORTED_FRAME_COUNTS,
        default=14,
        help=(
            "Evaluate Frames 1-14 or 1-17 inclusive; Frame 1 (array index 0) "
            "is included (default: 14)."
        ),
    )

    # Region extraction parameters.
    parser.add_argument("--line-thresh", type=int, default=200)
    parser.add_argument("--min-area-ratio", type=float, default=0.0002)
    parser.add_argument("--max-area-ratio", type=float, default=0.20)
    parser.add_argument("--line-dilate", type=int, default=0)
    parser.add_argument("--close-iter", type=int, default=1)
    parser.add_argument("--erode-iter", type=int, default=1)
    parser.add_argument("--connectivity", type=int, default=4, choices=[4, 8])
    parser.add_argument("--border-margin", type=int, default=4)
    parser.add_argument("--border-background-min-area-ratio", type=float, default=0.02)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    run_full(args)


if __name__ == "__main__":
    main()
