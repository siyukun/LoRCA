# Sketch-Region Color Error

`srce_global_eval.py` implements Sketch-Region Color Error (SRCE) as a paired comparison between two methods. Region masks are extracted only from the input sketch and are shared by both evaluated predictions.

For frame `t`, SRCE first averages CIEDE2000 over the pixels of each retained sketch region, then averages all regions equally. The video score is the mean of the valid frame scores. Lower is better.

## Region extraction

The default procedure is:

1. threshold the grayscale sketch at `200` to obtain dark strokes;
2. apply one 3 x 3 morphological closing iteration;
3. label connected non-stroke components with 4-connectivity;
4. remove components smaller than `0.0002` or larger than `0.20` of the frame;
5. apply the same external-background rule to all four sides: remove a
   component when it intersects the 4-pixel border band and covers at least
   `0.02` of the frame;
6. erode each retained region once with a 3 x 3 kernel; and
7. compute the pixel, region, and frame averages described above.

No side or corner receives a special directional rule. All extraction parameters are available as command-line arguments and are recorded in the summary output.

## Input layout

```text
eval_workspace/
|-- MethodA/test_clips/sample_id/
|   |-- gt.mp4
|   |-- sketch.mp4
|   `-- pred.mp4
`-- MethodB/test_clips/sample_id/
    `-- pred.mp4
```

The evaluator reads ground truth and sketch videos from MethodA and matches samples by directory name. Every required stream must contain at least the requested number of frames.

Frame 1 participates in SRCE and corresponds to array index 0 in the implementation. `--num-frames 14` evaluates Frames 1-14 inclusive; `--num-frames 17` evaluates Frames 1-17 inclusive. No initial frame is skipped.

## Usage

Evaluate the first 14 frames:

```bash
python evaluation_metrics/srce/srce_global_eval.py \
  --method-a MethodA \
  --method-b MethodB \
  --eval-ws /path/to/eval_workspace \
  --results-dir /path/to/srce_14_results \
  --num-frames 14 \
  --workers 4
```

Evaluate all 17 frames:

```bash
python evaluation_metrics/srce/srce_global_eval.py \
  --method-a MethodA \
  --method-b MethodB \
  --eval-ws /path/to/eval_workspace \
  --results-dir /path/to/srce_17_results \
  --num-frames 17 \
  --workers 4
```

## Outputs

- `srce_paired.csv`: per-clip metrics for both methods and their paired gap;
- `srce_failed.csv`: clips that could not be evaluated; and
- `srce_summary.txt`: aggregate values, frame protocol, and extraction config.

SRCE is lower-is-better. A positive `gap_a_minus_b` means MethodA has a larger color error than MethodB.

The reported `relative_gap_pct` is the relative reduction of MethodB with respect to the MethodA baseline, i.e., `(SRCE_A - SRCE_B) / SRCE_A * 100`.

For the paper's full test-set results, verify that `srce_summary.txt` reports `Successful clips: 1000` and `Failed clips: 0`; otherwise the aggregate is not the claimed full-set score.
