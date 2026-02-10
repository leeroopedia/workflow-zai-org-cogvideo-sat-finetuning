#!/bin/bash
# CogVideoX SAT Finetuning - Single GPU Launch Script
#
# Usage:
#   bash scripts/finetune_single_gpu.sh
#
# Customize by editing the config YAML files or overriding via environment:
#   MODEL_CONFIG=config/cogvideox_5b_lora.yaml bash scripts/finetune_single_gpu.sh

set -euo pipefail

echo "RUN on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"

MODEL_CONFIG="${MODEL_CONFIG:-config/cogvideox_2b_lora.yaml}"
TRAIN_CONFIG="${TRAIN_CONFIG:-config/sft.yaml}"
SEED="${SEED:-$RANDOM}"

environs="WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1"

run_cmd="$environs python scripts/train.py --base $MODEL_CONFIG $TRAIN_CONFIG --seed $SEED"

echo "Command: ${run_cmd}"
eval ${run_cmd}

echo "DONE on $(hostname)"
