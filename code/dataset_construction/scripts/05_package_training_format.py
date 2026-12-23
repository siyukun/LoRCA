#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def link_or_copy(source: Path, target: Path, copy: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    if copy:
        shutil.copy2(source, target)
    else:
        os.symlink(source.resolve(), target)


def write_lines(path: Path, values: list[str]) -> None:
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Package LoRCA data into aligned training lists")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of creating symlinks")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    required = ["sample_id", "split", "rgb_path", "reference_path", "sketch_path", "caption"]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for split, split_df in manifest.groupby("split", sort=False):
        root = Path(args.output_root) / split
        video_names: list[str] = []
        image_names: list[str] = []
        sketch_names: list[str] = []
        prompts: list[str] = []

        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Packaging {split}"):
            sample_id = str(row["sample_id"])
            video_name = f"{sample_id}.mp4"
            reference_name = f"{sample_id}.png"
            sketch_name = f"{sample_id}.mp4"
            link_or_copy(Path(row["rgb_path"]), root / "videos" / video_name, args.copy)
            link_or_copy(Path(row["reference_path"]), root / "images" / reference_name, args.copy)
            link_or_copy(Path(row["sketch_path"]), root / "sketches" / sketch_name, args.copy)
            video_names.append(video_name)
            # The i2v-control loader expects two image-list entries per sample.
            # LoRCA uses only the first entry, so repeat the first-frame reference
            # as a compatibility placeholder instead of creating an unused image.
            image_names.extend([reference_name, reference_name])
            sketch_names.append(sketch_name)
            prompts.append(str(row["caption"]).replace("\n", " "))

        root.mkdir(parents=True, exist_ok=True)
        write_lines(root / "videos.txt", video_names)
        write_lines(root / "images.txt", image_names)
        write_lines(root / "sketches.txt", sketch_names)
        write_lines(root / "prompts.txt", prompts)
        split_df.to_csv(root / "manifest_internal.csv", index=False)


if __name__ == "__main__":
    main()
