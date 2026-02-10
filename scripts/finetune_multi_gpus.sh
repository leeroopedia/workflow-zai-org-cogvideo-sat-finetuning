#!/bin/bash
# CogVideoX SAT Finetuning - Multi-GPU Launch Script
#
# Usage:
#   bash scripts/finetune_multi_gpus.sh
#
# Customize:
#   NUM_GPUS=4 bash scripts/finetune_multi_gpus.sh
#   MODEL_CONFIG=config/cogvideox_5b_lora.yaml NUM_GPUS=8 bash scripts/finetune_multi_gpus.sh

set -euo pipefail

echo "RUN on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"

NUM_GPUS="${NUM_GPUS:-8}"
MODEL_CONFIG="${MODEL_CONFIG:-config/cogvideox_2b_lora.yaml}"
TRAIN_CONFIG="${TRAIN_CONFIG:-config/sft.yaml}"
SEED="${SEED:-$RANDOM}"

run_cmd="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc_per_node=$NUM_GPUS scripts/train.py --base $MODEL_CONFIG $TRAIN_CONFIG --seed $SEED"

echo "Command: ${run_cmd}"
eval ${run_cmd}

echo "DONE on $(hostname)"
