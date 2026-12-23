#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from common import load_config, stable_int


def resize_center_crop(frame, width: int, height: int):
    h, w = frame.shape[:2]
    scale = max(width / w, height / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    x0 = max(0, (new_w - width) // 2)
    y0 = max(0, (new_h - height) // 2)
    return resized[y0 : y0 + height, x0 : x0 + width]


def extract_one(row: pd.Series, config: dict, output_root: Path) -> dict:
    video_path = Path(row[config["video_path_column"]])
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if source_fps <= 0 or math.isnan(source_fps):
        source_fps = float(row.get(config["fps_column"], 30.0))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    scene_start = max(0, int(round(float(row[config["scene_start_column"]]) * source_fps)))
    scene_end = min(total_frames - 1, int(round(float(row[config["scene_end_column"]]) * source_fps)))
    frame_count = int(config["frame_count"])
    available = scene_end - scene_start + 1
    if available < frame_count:
        cap.release()
        raise ValueError(f"Scene has only {available} frames: {row['sample_id']}")

    max_offset = available - frame_count
    offset = stable_int(config["seed"], row["sample_id"], modulo=max_offset + 1) if max_offset else 0
    start_frame = scene_start + offset

    sample_dir = output_root / row["split"] / row["sample_id"]
    sample_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = sample_dir / "rgb.mp4"
    ref_path = sample_dir / "reference.png"
    metadata_path = sample_dir / "metadata.json"

    width = int(config["target_width"])
    height = int(config["target_height"])
    writer = cv2.VideoWriter(
        str(rgb_path), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create {rgb_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    for index in range(frame_count):
        ok, frame = cap.read()
        if not ok:
            break
        processed = resize_center_crop(frame, width, height)
        if index == 0:
            cv2.imwrite(str(ref_path), processed)
        writer.write(processed)
        written += 1

    writer.release()
    cap.release()
    if written != frame_count:
        raise RuntimeError(f"Expected {frame_count} frames, wrote {written}: {row['sample_id']}")

    metadata = {
        "sample_id": row["sample_id"],
        "split": row["split"],
        "source_video_id": str(row[config["source_id_column"]]),
        "scene_id": str(row[config["scene_id_column"]]),
        "window_start_frame": start_frame,
        "frame_count": frame_count,
        "fps": source_fps,
        "width": width,
        "height": height,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        **row.to_dict(),
        "window_start_frame": start_frame,
        "rgb_path": str(rgb_path),
        "reference_path": str(ref_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract deterministic 17-frame LoRCA clips")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--output-manifest", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = pd.read_csv(args.manifest)
    output_root = Path(args.output_root)
    rows = []
    failures = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Extracting clips"):
        try:
            rows.append(extract_one(row, config, output_root))
        except Exception as exc:  # record failures, then fail the run visibly
            failures.append({"sample_id": row.get("sample_id"), "error": str(exc)})

    if failures:
        failure_path = Path(args.output_manifest).with_suffix(".failures.json")
        failure_path.write_text(json.dumps(failures, indent=2), encoding="utf-8")
        raise RuntimeError(f"{len(failures)} clips failed; see {failure_path}")

    output = Path(args.output_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
