# LoRCA dataset construction

This folder documents and implements the data-preparation pipeline used for LoRCA: metadata-driven scene splitting, fixed-length clip extraction, reference-frame generation, sketch generation, captioning, and conversion to aligned training lists. The scripts implement the paper's 17-frame, XDoG, PLLaVA, and source-disjoint split protocol.

## 1. Source data and release boundary

Obtain Sakuga-42M through the official academic-access procedure. Keep the downloaded videos and source metadata outside the public repository. The source repository presents the dataset under CC BY-NC-SA 4.0, while its preparation code has its own software license. The underlying animation footage may remain protected by third-party copyright; this package does not grant redistribution rights.

The full corpus, complete manifests, and internal split audits are excluded from this release. See the [data terms](../DATA_LICENSE.md).

## 2. Pipeline summary

1. **Build source-disjoint manifests.** Group candidates by source video and construct 160,000 training clips and 1,000 test clips with no source-video overlap.
2. **Extract fixed clips.** Use the metadata scene boundaries, deterministically choose one 17-frame window, resize with aspect-ratio-preserving center crop, and save the first frame as the color reference.
3. **Generate sketches.** Apply XDoG to every RGB frame and save a 17-frame sketch video.
4. **Generate captions.** Run a PLLaVA inference entry point once per RGB clip and save one concise description.
5. **Package training files.** Create aligned `videos`, `images`, `sketches`, and text-list files in the format consumed by LoRCA's `i2v-control` loader.
6. **Verify split integrity.** Check source IDs, SHA-256 overlap, and sampled-frame perceptual hashes across train and test.

## 3. Expected source metadata

The scripts accept CSV or parquet metadata. Either provide explicit columns:

- `source_video_id`
- `scene_id`
- `video_path`
- `scene_start_time`
- `scene_end_time`
- `fps` (recommended)

or provide an `identifier` column in `<source>:<scene>` form together with the path and scene-time columns. Modify `configs/lorca_dataset.yaml` when your column names differ.

## 4. Environment

```bash
conda create -n lorca_preprocess python=3.10 -y
conda activate lorca_preprocess
pip install -r requirements-preprocess.txt
```

FFmpeg must also be installed and available on `PATH` for any external video conversion you add around this pipeline.

## 5. Directory layout

A recommended private workspace is:

```text
lorca_workspace/
|-- raw/
|   |-- metadata/
|   `-- videos/
|-- manifests/
|   |-- split_manifest.csv
|   |-- rgb_manifest.csv
|   |-- sketch_manifest.csv
|   |-- final_manifest.csv
|   `-- split_verification_report.json
|-- processed/
|   |-- train/<sample_id>/
|   |   |-- rgb.mp4
|   |   |-- reference.png
|   |   |-- sketch.mp4
|   |   `-- metadata.json
|   `-- test/<sample_id>/...
`-- final/
    |-- train/
    |   |-- videos/
    |   |-- images/
    |   |-- sketches/
    |   |-- videos.txt
    |   |-- images.txt
    |   |-- sketches.txt
    |   `-- prompts.txt
    `-- test/...
```

Do not commit `raw/`, `processed/`, or internal manifests containing source paths.

## 6. Commands

### 6.1 Construct source-level train/test manifests

```bash
python scripts/01_build_source_split.py \
  --metadata /data/sakuga/parquet/*.parquet \
  --config configs/lorca_dataset.yaml \
  --output /data/lorca_workspace/manifests/split_manifest.csv
```

The deterministic seed is 42. The script assigns complete source groups to one split and discards unused scenes rather than allowing a source to cross split boundaries.

### 6.2 Extract 17-frame RGB clips and first-frame references

```bash
python scripts/02_extract_fixed_clips.py \
  --manifest /data/lorca_workspace/manifests/split_manifest.csv \
  --config configs/lorca_dataset.yaml \
  --output-root /data/lorca_workspace/processed \
  --output-manifest /data/lorca_workspace/manifests/rgb_manifest.csv
```

The reference image is copied from Frame 1 (array index 0). Frame 1 remains in the 17-frame RGB clip and in the corresponding 17-frame sketch clip; creating the reference image does not remove it from either video sequence.

`scene_start_time` and `scene_end_time` are converted to source-frame indices by rounding `time * fps`; the resulting end index is treated as inclusive.

### 6.3 Generate XDoG sketches

```bash
python scripts/03_extract_xdog_sketches.py \
  --manifest /data/lorca_workspace/manifests/rgb_manifest.csv \
  --config configs/lorca_dataset.yaml \
  --output-manifest /data/lorca_workspace/manifests/sketch_manifest.csv
```

The XDoG parameters are centralized in the YAML file so that the paper, code, and released configuration remain consistent.

### 6.4 Run PLLaVA captioning

The package deliberately calls an existing PLLaVA inference entry point rather than embedding third-party model code. The external command must write JSON of the form `{"caption": "..."}`.

```bash
python scripts/04_run_pllava_captioning.py \
  --manifest /data/lorca_workspace/manifests/sketch_manifest.csv \
  --command-template 'python /path/to/pllava_infer.py --video {video} --output {output} --prompt {prompt}' \
  --output-manifest /data/lorca_workspace/manifests/final_manifest.csv
```

### 6.5 Package aligned training lists

```bash
python scripts/05_package_training_format.py \
  --manifest /data/lorca_workspace/manifests/final_manifest.csv \
  --output-root /data/lorca_workspace/final
```

Use `--copy` when symlinks are unsuitable.

The packaged output matches `datasets/train/`. The `i2v-control` loader expects two lines per item in `images.txt`, while LoRCA reads only the first line of each pair. Because this pipeline extracts only the required first-frame color reference, the packager writes that same filename twice; the second entry is an unused compatibility placeholder.

The packager creates the aligned list-based training layout. The inference file `datasets/test/test.json` is prepared separately from held-out test rows using the schema documented in `../README.md`.

### 6.6 Verify leakage and near duplicates

```bash
python scripts/06_verify_split_integrity.py \
  --manifest /data/lorca_workspace/manifests/final_manifest.csv \
  --config configs/lorca_dataset.yaml \
  --report /data/lorca_workspace/manifests/split_verification_report.json
```

A nonzero source-ID or exact SHA-256 overlap causes a failing exit code. Perceptual-hash matches are recorded for manual review because visual similarity alone is not proof of duplication.

## 7. One-command wrapper

Edit the environment variables at the top of `run_dataset_construction.sh`, then run:

```bash
bash run_dataset_construction.sh
```
