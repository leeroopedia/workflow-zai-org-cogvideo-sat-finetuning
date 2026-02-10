#!/usr/bin/env python3
"""CogVideoX SAT Finetuning - Training Entry Point.

Launches finetuning of CogVideoX models using the SAT framework.
Supports LoRA and full SFT training with DeepSpeed distributed training.

Usage:
    # Single GPU:
    WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1 \\
        python scripts/train.py --base config/cogvideox_2b_lora.yaml config/sft.yaml

    # Multi-GPU (8 GPUs):
    torchrun --standalone --nproc_per_node=8 \\
        scripts/train.py --base config/cogvideox_2b_lora.yaml config/sft.yaml

    # With custom seed:
    python scripts/train.py --base config/cogvideox_2b_lora.yaml config/sft.yaml --seed 42
"""

import argparse
import os
import sys
from functools import partial

import torch
import torch.distributed
import yaml

# Add the SAT source directory to path for SAT module imports
# When running within the CogVideo SAT directory structure
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sgm.util import get_obj_from_str

# These imports come from the SAT framework's local modules
from diffusion_video import SATVideoDiffusionEngine
from arguments import get_args
from sat.training.deepspeed_training import training_main

from src.training.trainer import forward_step, forward_step_eval


def main():
    # Handle OpenMPI environment variables
    if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
        os.environ["LOCAL_RANK"] = os.environ["OMPI_COMM_WORLD_LOCAL_RANK"]
        os.environ["WORLD_SIZE"] = os.environ["OMPI_COMM_WORLD_SIZE"]
        os.environ["RANK"] = os.environ["OMPI_COMM_WORLD_RANK"]

    py_parser = argparse.ArgumentParser(add_help=False)
    known, args_list = py_parser.parse_known_args()
    args = get_args(args_list)
    args = argparse.Namespace(**vars(args), **vars(known))

    # Create dataset from config
    data_class = get_obj_from_str(args.data_config["target"])
    create_dataset_function = partial(
        data_class.create_dataset_function, **args.data_config["params"]
    )

    # Load and attach raw config for logging
    configs = []
    for config in args.base:
        with open(config, "r") as f:
            base_config = yaml.safe_load(f)
        configs.append(base_config)
    args.log_config = configs

    # Launch training
    training_main(
        args,
        model_cls=SATVideoDiffusionEngine,
        forward_step_function=partial(forward_step, data_class=data_class),
        forward_step_eval=partial(
            forward_step_eval,
            data_class=data_class,
            only_log_video_latents=args.only_log_video_latents,
        ),
        create_dataset_function=create_dataset_function,
    )


if __name__ == "__main__":
    main()
