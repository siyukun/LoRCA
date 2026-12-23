#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import anonymous_id, load_config, stable_int


def read_metadata(paths: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() == ".parquet":
            frames.append(pd.read_parquet(path))
        elif path.suffix.lower() == ".csv":
            frames.append(pd.read_csv(path))
        else:
            raise ValueError(f"Unsupported metadata format: {path}")
    if not frames:
        raise ValueError("No metadata files were supplied")
    return pd.concat(frames, ignore_index=True)


def normalize_columns(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    source_col = config["source_id_column"]
    scene_col = config["scene_id_column"]

    if source_col not in df.columns or scene_col not in df.columns:
        if "identifier" not in df.columns:
            raise ValueError(
                f"Metadata must contain '{source_col}' and '{scene_col}', or an 'identifier' column"
            )
        parts = df["identifier"].astype(str).str.split(":", n=1, expand=True)
        if parts.shape[1] != 2:
            raise ValueError("Expected identifier values in '<source>:<scene>' form")
        df = df.copy()
        df[source_col] = parts[0]
        df[scene_col] = parts[1]

    required = [
        source_col,
        scene_col,
        config["video_path_column"],
        config["scene_start_column"],
        config["scene_end_column"],
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")

    df = df.dropna(subset=required).copy()
    df[source_col] = df[source_col].astype(str)
    df[scene_col] = df[scene_col].astype(str)
    return df


def assign_groups(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    source_col = config["source_id_column"]
    train_target = int(config["train_clip_count"])
    test_target = int(config["test_clip_count"])
    seed = int(config["seed"])

    grouped = list(df.groupby(source_col, sort=False))
    grouped.sort(key=lambda item: stable_int(seed, item[0]))

    test_parts: list[pd.DataFrame] = []
    train_parts: list[pd.DataFrame] = []
    test_count = 0
    train_count = 0

    for _, group in tqdm(grouped, desc="Assigning source groups"):
        ordered = group.sort_values(config["scene_id_column"]).copy()
        if test_count < test_target:
            take = min(len(ordered), test_target - test_count)
            test_parts.append(ordered.iloc[:take])
            test_count += take
            if take < len(ordered):
                # Keep source-level isolation: discard the unused scenes from this source.
                continue
        elif train_count < train_target:
            take = min(len(ordered), train_target - train_count)
            train_parts.append(ordered.iloc[:take])
            train_count += take
        if test_count >= test_target and train_count >= train_target:
            break

    if test_count < test_target or train_count < train_target:
        raise RuntimeError(
            f"Insufficient candidates: selected train={train_count}, test={test_count}"
        )

    test_df = pd.concat(test_parts, ignore_index=True)
    train_df = pd.concat(train_parts, ignore_index=True)
    test_df["split"] = "test"
    train_df["split"] = "train"

    result = pd.concat([train_df, test_df], ignore_index=True)
    result["sample_id"] = [
        anonymous_id(f"{row[source_col]}:{row[config['scene_id_column']]}", "clip")
        for _, row in result.iterrows()
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Create source-video-disjoint LoRCA manifests")
    parser.add_argument("--metadata", nargs="+", required=True, help="CSV or parquet metadata")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    metadata = normalize_columns(read_metadata(args.metadata), config)
    manifest = assign_groups(metadata, config)

    source_col = config["source_id_column"]
    overlap = set(manifest.loc[manifest.split == "train", source_col]) & set(
        manifest.loc[manifest.split == "test", source_col]
    )
    if overlap:
        raise RuntimeError(f"Source-level leakage detected: {len(overlap)} overlapping IDs")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False)
    print(manifest.groupby("split").size().to_string())
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
