#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"
cd "$PROJECT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export RESULT_OUTPUT_DIR="${RESULT_OUTPUT_DIR:-results/inference/sample_160000}"

MODEL_DIR="src/train_logs/CogVideoX-2b"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-outputs/train_lorca_160k}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-160000}"
TEST_JSON="datasets/test/test.json"
DATASET_CONFIG="src/examples/training/control/cogvideox/i2v-control/training_dataset.json"
LOG_DIR="logs"
mkdir -p "$RESULT_OUTPUT_DIR" "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/inference_lorca_$(date +%Y%m%d_%H%M%S).log") 2>&1

echo "[LoRCA] GPU=$CUDA_VISIBLE_DEVICES checkpoint=$CHECKPOINT_STEP result=$RESULT_OUTPUT_DIR"

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  --rdzv_backend=c10d --rdzv_endpoint=localhost:29610 src/run.py \
  --parallel_backend ptd --pp_degree 1 --dp_degree 1 --dp_shards 1 --cp_degree 1 --tp_degree 1 \
  --model_name cogvideox --pretrained_model_name_or_path "$MODEL_DIR" --image_pipeline \
  --control_type custom --rank 128 --lora_alpha 128 \
  --target_modules '.*blocks.*(to_q|to_k|to_v|to_out.0|ff.net.0.proj|ff.net.2)' \
  --frame_conditioning_type full --frame_conditioning_index 0 --lambda_sketch 1.0 \
  --dataset_config "$DATASET_CONFIG" --dataset_shuffle_buffer_size 16 --dataloader_num_workers 0 \
  --flow_weighting_scheme logit_normal --training_type control-lora --seed 42 \
  --batch_size 1 --train_steps 160000 --gradient_accumulation_steps 1 --gradient_checkpointing \
  --checkpointing_limit 1 --enable_slicing --enable_tiling \
  --optimizer adamw --lr 2e-5 --lr_scheduler constant_with_warmup --lr_warmup_steps 1000 \
  --lr_num_cycles 1 --beta1 0.9 --beta2 0.99 --weight_decay 1e-4 --epsilon 1e-8 --max_grad_norm 1.0 \
  --validation_dataset_file "$TEST_JSON" --resume_from_checkpoint "$CHECKPOINT_STEP" \
  --enable_model_cpu_offload --force_every_validation_to_be_bfloat16 \
  --guidance_scale "${GUIDANCE_SCALE:-6.0}" --controlnet_conditioning_scale "${CONTROLNET_SCALE:-1.0}" \
  --allow_tf32 --tracker_name lorca-inference --output_dir "$CHECKPOINT_ROOT"

echo "[LoRCA] inference complete: $RESULT_OUTPUT_DIR"
