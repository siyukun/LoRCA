# Complementary Evaluation Metrics

`evaluate_other_metrics.py` implements the seven complementary metrics reported alongside Sketch-Region Color Error (SRCE) in the paper.

## Metrics

| Paper metric | Description | Direction |
|---|---|---|
| PSNR | Reconstruction fidelity | Higher |
| SSIM | Reconstruction fidelity | Higher |
| LPIPS | Perceptual similarity | Lower |
| SA | Sketch alignment | Lower |
| TC | Temporal consistency | Lower |
| FID | Image-level distribution quality | Lower |
| FVD | Video-level distribution quality | Lower |

Together with SRCE, these form the eight paper metrics: `SRCE↓`, `PSNR↑`, `SSIM↑`, `LPIPS↓`, `SA↓`, `TC↓`, `FID↓`, and `FVD↓`.

## Evaluation protocol

Frames are resized to 720 x 480. The common protocol evaluates Frames 1-14, while the full-length protocol evaluates Frames 1-17. Frame 1 corresponds to array index 0. Clips shorter than the selected protocol are not padded or temporally resampled.

PSNR, SSIM, LPIPS, SA, and TC are first evaluated per clip and then averaged over the test set. FID is evaluated over all selected frames, and FVD is evaluated over the selected video clips.
