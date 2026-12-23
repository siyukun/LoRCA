#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common import load_config


def xdog(gray: np.ndarray, sigma: float, k: float, gamma: float, epsilon: float, phi: float) -> np.ndarray:
    gray_f = gray.astype(np.float32) / 255.0
    blur_small = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    blur_large = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma * k, sigmaY=sigma * k)
    dog = blur_small - gamma * blur_large
    response = np.where(dog >= epsilon, 1.0, 1.0 + np.tanh(phi * (dog - epsilon)))
    return np.clip(response * 255.0, 0, 255).astype(np.uint8)


def process_video(rgb_path: Path, sketch_path: Path, config: dict) -> None:
    cap = cv2.VideoCapture(str(rgb_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {rgb_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(sketch_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height), True
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create {sketch_path}")

    params = config["xdog"]
    expected = int(config["frame_count"])
    written = 0
    while written < expected:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sketch = xdog(
            gray,
            float(params["sigma"]),
            float(params["k"]),
            float(params["gamma"]),
            float(params["epsilon"]),
            float(params["phi"]),
        )
        threshold = int(params.get("binarize_threshold", 0))
        if threshold > 0:
            _, sketch = cv2.threshold(sketch, threshold, 255, cv2.THRESH_BINARY)
        writer.write(cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR))
        written += 1

    writer.release()
    cap.release()
    if written != expected:
        raise RuntimeError(f"Expected {expected} sketch frames, wrote {written}: {rgb_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XDoG sketch videos")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-manifest", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = pd.read_csv(args.manifest)
    sketch_paths = []
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Generating sketches"):
        rgb_path = Path(row["rgb_path"])
        sketch_path = rgb_path.with_name("sketch.mp4")
        process_video(rgb_path, sketch_path, config)
        sketch_paths.append(str(sketch_path))

    manifest["sketch_path"] = sketch_paths
    output = Path(args.output_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
