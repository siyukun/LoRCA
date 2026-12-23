#!/usr/bin/env bash
set -euo pipefail

# LoRCA paper configuration
# -------------------------------------------------------------------------
# Backbone ID: zai-org/CogVideoX-2b (previous alias: THUDM/CogVideoX-2b)
# Backbone revision: 1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01
# Architecture: CogVideoX-2B, 30 Main DiT blocks
# Reference injection: 0, 4, 8, 12, 17, 21, 25, 29
# RSCW injection / LSPL supervision: 6, 14, 22, 28
# Four stages x 40,000 steps = 160,000 total steps
# Stage II-IV: independent 1,000-step linear LR warm-up
# AdamW, lr=1e-5, LoRA rank/alpha=128/128, seed=42, four GPUs
# alpha(LSPL cosine) and lambda_LSPL start at 1.0 and are adaptively
# balanced from synchronized EMA loss scales during Stages III-IV.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"
cd "$PROJECT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
if [[ ${#GPU_IDS[@]} -ne 4 ]]; then
  echo "LoRCA paper training requires exactly four GPUs; got: $CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
NUM_GPUS=4

export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ENABLE_MONITORING=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

MODEL_DIR="src/train_logs/CogVideoX-2b"
DATASET_CONFIG="src/examples/training/control/cogvideox/i2v-control/training_dataset.json"
OUTPUT_DIR="outputs/train_lorca_160k"
LOG_DIR="logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/train_lorca_$(date +%Y%m%d_%H%M%S).log") 2>&1

run_stage() {
  local stage="$1"
  local stage_name="$2"
  local stage_start="$3"
  local total_steps="$4"
  local warmup_steps="$5"
  local port="$6"

  echo "=================================================================="
  echo "[LoRCA] Stage ${stage}: ${stage_name}"
  echo "[LoRCA] Global interval: $((stage_start + 1))-${total_steps}"
  echo "[LoRCA] Stage LR warm-up: ${warmup_steps} steps"
  echo "=================================================================="

  torchrun --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" \
    --rdzv_backend=c10d --rdzv_endpoint="localhost:${port}" src/train.py \
    --parallel_backend ptd --pp_degree 1 --dp_degree 4 --dp_shards 1 --cp_degree 1 --tp_degree 1 \
    --model_name cogvideox --pretrained_model_name_or_path "$MODEL_DIR" --image_pipeline \
    --control_type custom --rank 128 --lora_alpha 128 \
    --target_modules '.*blocks.*(to_q|to_k|to_v|to_out.0|ff.net.0.proj|ff.net.2)' \
    --frame_conditioning_type full --frame_conditioning_index 0 \
    --training_stage "$stage" --stage_start_step "$stage_start" --stage_warmup_steps "$warmup_steps" \
    --lambda_sketch 1.0 --lspl_cosine_weight 1.0 --adaptive_lspl_weighting \
    --adaptive_loss_ema_decay 0.99 --adaptive_loss_weight_min 0.1 --adaptive_loss_weight_max 10.0 \
    --dataset_config "$DATASET_CONFIG" --dataset_shuffle_buffer_size 100 \
    --enable_precomputation --precomputation_items 200 --dataloader_num_workers 0 \
    --flow_weighting_scheme logit_normal --training_type control-lora --seed 42 \
    --batch_size 1 --train_steps "$total_steps" --gradient_accumulation_steps 1 \
    --gradient_checkpointing --checkpointing_steps 200 --checkpointing_limit 20 \
    --enable_slicing --enable_tiling --loss_clamp_max -1 --resume_from_checkpoint latest \
    --optimizer adamw --lr 1e-5 --lr_scheduler constant --lr_warmup_steps 0 \
    --lr_num_cycles 1 --beta1 0.9 --beta2 0.99 --weight_decay 1e-4 --epsilon 1e-8 --max_grad_norm 1.0 \
    --disable_validation --tracker_name "lorca-stage-${stage}" --output_dir "$OUTPUT_DIR" \
    --init_timeout 600 --nccl_timeout 600 --report_to wandb
}

# Stage I: Reference-guided generation. RSCW and LSPL are disabled.
run_stage 1 "reference-guided generation"             0  40000    0 29601

# Stage II: Enable RSCW; LSPL remains disabled.
run_stage 2 "reference-to-sketch color transport" 40000  80000 1000 29602

# Stage III: Freeze RSCW; enable four-depth LSPL.
run_stage 3 "latent sketch preservation"          80000 120000 1000 29603

# Stage IV: Unfreeze all trainable modules for joint refinement.
run_stage 4 "joint refinement"                   120000 160000 1000 29604

echo "[LoRCA] four-stage training complete: $OUTPUT_DIR"
