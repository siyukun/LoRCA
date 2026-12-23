#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-configs/lorca_dataset.yaml}
METADATA=${METADATA:-"/path/to/sakuga_metadata.parquet"}
WORKSPACE=${WORKSPACE:-"/path/to/lorca_workspace"}
PLLaVA_COMMAND=${PLLaVA_COMMAND:-"python /path/to/pllava_infer.py --video {video} --output {output} --prompt {prompt}"}

python scripts/01_build_source_split.py \
  --metadata "$METADATA" \
  --config "$CONFIG" \
  --output "$WORKSPACE/manifests/split_manifest.csv"

python scripts/02_extract_fixed_clips.py \
  --manifest "$WORKSPACE/manifests/split_manifest.csv" \
  --config "$CONFIG" \
  --output-root "$WORKSPACE/processed" \
  --output-manifest "$WORKSPACE/manifests/rgb_manifest.csv"

python scripts/03_extract_xdog_sketches.py \
  --manifest "$WORKSPACE/manifests/rgb_manifest.csv" \
  --config "$CONFIG" \
  --output-manifest "$WORKSPACE/manifests/sketch_manifest.csv"

python scripts/04_run_pllava_captioning.py \
  --manifest "$WORKSPACE/manifests/sketch_manifest.csv" \
  --command-template "$PLLaVA_COMMAND" \
  --output-manifest "$WORKSPACE/manifests/final_manifest.csv"

python scripts/05_package_training_format.py \
  --manifest "$WORKSPACE/manifests/final_manifest.csv" \
  --output-root "$WORKSPACE/final"

python scripts/06_verify_split_integrity.py \
  --manifest "$WORKSPACE/manifests/final_manifest.csv" \
  --config "$CONFIG" \
  --report "$WORKSPACE/manifests/split_verification_report.json"
