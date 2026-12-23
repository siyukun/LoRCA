# Evaluation Metrics

This directory contains the quantitative evaluation code released with LoRCA. The two evaluator families are kept in parallel directories because they use different inputs and aggregation protocols:

```text
evaluation_metrics/
|-- README.md
|-- requirements.txt
|-- srce/
|   |-- README.md
|   `-- srce_global_eval.py
`-- other_metrics/
    |-- README.md
    `-- evaluate_other_metrics.py
```

## Evaluators

| Directory | Metrics | Output scope |
|---|---|---|
| `srce/` | Sketch-Region Color Error (SRCE) | Per clip and paired-method summary |
| `other_metrics/` | PSNR, SSIM, LPIPS, Sketch Alignment (SA), Temporal Consistency (TC), FID, and FVD | Per clip and dataset summary |

Together, the two directories cover the eight metrics reported in the paper: `SRCE`, `PSNR`, `SSIM`, `LPIPS`, `SA`, `TC`, `FID`, and `FVD`. The evaluators support the common 14-frame protocol used in the main comparison and the 17-frame protocol used for full-length evaluation. Frame 1 corresponds to array index 0 and participates in every metric.

## Environment

Create a dedicated evaluation environment with:

```bash
conda create -n lorca-eval python=3.10 -y
conda activate lorca-eval
pip install -r evaluation_metrics/requirements.txt
```

The recorded evaluation environment used Python 3.10 with the PyTorch 2.3.0 and torchvision 0.18.0 CUDA 11.8 builds. Install the platform-appropriate build of those two packages when the default package index does not provide the required CUDA variant.

TC additionally requires a local RAFT source tree and checkpoint. FID and FVD use the model-loading behavior of `pytorch-fid` and `cd-fvd`; model files must be locally available or retrievable in the execution environment. No model weights are bundled in this archive.

See the README inside each subdirectory for the metric overview and evaluation protocol.
