#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from common import load_config, sha256_file, write_json


def sampled_video_phashes(path: str | Path) -> list[str]:
    import imagehash
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sorted(set([0, max(0, total // 2), max(0, total - 1)]))
    hashes: list[str] = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hashes.append(str(imagehash.phash(Image.fromarray(rgb))))
    cap.release()
    if not hashes:
        raise RuntimeError(f"No frames available for perceptual hashing: {path}")
    return hashes


def min_sequence_distance(left: list[str], right: list[str]) -> int:
    import imagehash
    return min(imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b) for a in left for b in right)


def hash_bands(hex_hash: str, bands: int = 5) -> list[tuple[int, int]]:
    """Return LSH bands for a 64-bit perceptual hash.

    Five bands guarantee that hashes within Hamming distance <= 4 share at least
    one unchanged band, so candidate generation remains exact for the default
    threshold without comparing all 160k x 1k clip pairs.
    """
    value = int(hex_hash, 16)
    widths = [13, 13, 13, 13, 12]
    result = []
    shift = 64
    for index, width in enumerate(widths[:bands]):
        shift -= width
        mask = (1 << width) - 1
        result.append((index, (value >> shift) & mask))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit train/test source and content overlap")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--skip-phash", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = pd.read_csv(args.manifest)
    source_col = config["source_id_column"]
    required = ["sample_id", "split", source_col, "rgb_path"]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    train = manifest[manifest["split"] == "train"].copy()
    test = manifest[manifest["split"] == "test"].copy()
    source_overlap = sorted(set(train[source_col].astype(str)) & set(test[source_col].astype(str)))

    hashes = {}
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Computing SHA-256"):
        hashes[str(row["sample_id"])] = sha256_file(row["rgb_path"])
    train_by_sha = {hashes[str(row.sample_id)]: str(row.sample_id) for row in train.itertuples()}
    exact_pairs = []
    for row in test.itertuples():
        digest = hashes[str(row.sample_id)]
        if digest in train_by_sha:
            exact_pairs.append({"train": train_by_sha[digest], "test": str(row.sample_id), "sha256": digest})

    phash_pairs = []
    if not args.skip_phash:
        threshold = int(config.get("phash_threshold", 4))
        train_phashes = {}
        for row in tqdm(train.itertuples(), total=len(train), desc="Train pHash"):
            train_phashes[str(row.sample_id)] = sampled_video_phashes(row.rgb_path)
        test_phashes = {}
        for row in tqdm(test.itertuples(), total=len(test), desc="Test pHash"):
            test_phashes[str(row.sample_id)] = sampled_video_phashes(row.rgb_path)

        # Build a banded index over the train hashes. With five bands, every
        # 64-bit pHash pair within Hamming distance <= 4 shares at least one band.
        band_index: dict[tuple[int, int], set[str]] = {}
        for train_id, sequence in train_phashes.items():
            for hex_hash in sequence:
                for band in hash_bands(hex_hash):
                    band_index.setdefault(band, set()).add(train_id)

        for test_id, test_hashes in tqdm(test_phashes.items(), desc="Cross-split pHash audit"):
            candidates: set[str] = set()
            for hex_hash in test_hashes:
                for band in hash_bands(hex_hash):
                    candidates.update(band_index.get(band, set()))
            for train_id in candidates:
                distance = min_sequence_distance(test_hashes, train_phashes[train_id])
                if distance <= threshold:
                    phash_pairs.append({"train": train_id, "test": test_id, "distance": distance})

    report = {
        "train_clips": int(len(train)),
        "test_clips": int(len(test)),
        "source_overlap_count": len(source_overlap),
        "source_overlap": source_overlap,
        "exact_sha256_overlap_count": len(exact_pairs),
        "exact_sha256_overlap": exact_pairs,
        "phash_threshold": None if args.skip_phash else int(config.get("phash_threshold", 4)),
        "possible_phash_overlap_count": len(phash_pairs),
        "possible_phash_overlap": phash_pairs,
        "status": "pass" if not source_overlap and not exact_pairs else "fail",
        "note": "Perceptual-hash matches are candidates for manual review, not automatic proof of duplication.",
    }
    write_json(args.report, report)
    print(json.dumps({k: report[k] for k in ["status", "source_overlap_count", "exact_sha256_overlap_count", "possible_phash_overlap_count"]}, indent=2))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
