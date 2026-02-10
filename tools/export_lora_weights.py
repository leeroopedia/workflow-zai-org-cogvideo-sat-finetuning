#!/usr/bin/env python3
"""Export LoRA weights from a SAT checkpoint to HuggingFace Diffusers format.

Extracts LoRA adapter matrices from a finetuned SAT checkpoint and saves them
as `pytorch_lora_weights.safetensors` compatible with Diffusers LoRA loading.

Usage:
    python tools/export_lora_weights.py \\
        --sat_pt_path checkpoints/model.pt \\
        --lora_save_directory output/lora_weights/

The exported weights can then be loaded in Diffusers:
    pipe.load_lora_weights("output/lora_weights/", weight_name="pytorch_lora_weights.safetensors")
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import torch
from diffusers.loaders.lora_base import LoraBaseMixin

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Mapping from SAT LoRA key names to Diffusers LoRA key names
LORA_KEYS_RENAME = {
    "attention.query_key_value.matrix_A.0": "attn1.to_q.lora_A.weight",
    "attention.query_key_value.matrix_A.1": "attn1.to_k.lora_A.weight",
    "attention.query_key_value.matrix_A.2": "attn1.to_v.lora_A.weight",
    "attention.query_key_value.matrix_B.0": "attn1.to_q.lora_B.weight",
    "attention.query_key_value.matrix_B.1": "attn1.to_k.lora_B.weight",
    "attention.query_key_value.matrix_B.2": "attn1.to_v.lora_B.weight",
    "attention.dense.matrix_A.0": "attn1.to_out.0.lora_A.weight",
    "attention.dense.matrix_B.0": "attn1.to_out.0.lora_B.weight",
}

PREFIX_KEY = "model.diffusion_model."
SAT_UNIT_KEY = "layers"
LORA_PREFIX_KEY = "transformer_blocks"


def get_state_dict(saved_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Extract state dict from a checkpoint, handling nested wrappers."""
    state_dict = saved_dict
    if "model" in saved_dict.keys():
        state_dict = state_dict["model"]
    if "module" in saved_dict.keys():
        state_dict = state_dict["module"]
    if "state_dict" in saved_dict.keys():
        state_dict = state_dict["state_dict"]
    return state_dict


def export_lora_weight(ckpt_path: str, lora_save_directory: str) -> None:
    """Export LoRA weights from SAT checkpoint to Diffusers format.

    Args:
        ckpt_path: Path to the SAT checkpoint file (.pt).
        lora_save_directory: Output directory for the LoRA weights.

    Raises:
        ValueError: If the extracted LoRA parameters count doesn't match expected (240).
    """
    logger.info(f"Loading checkpoint from {ckpt_path}")
    merge_original_state_dict = get_state_dict(
        torch.load(ckpt_path, map_location="cpu", mmap=True)
    )

    lora_state_dict = {}
    for key in list(merge_original_state_dict.keys()):
        new_key = key[len(PREFIX_KEY):]
        for special_key, lora_keys in LORA_KEYS_RENAME.items():
            if new_key.endswith(special_key):
                new_key = new_key.replace(special_key, lora_keys)
                new_key = new_key.replace(SAT_UNIT_KEY, LORA_PREFIX_KEY)
                lora_state_dict[new_key] = merge_original_state_dict[key]

    # Validate: 30 layers x 8 matrices = 240 LoRA parameters for 2B model
    if len(lora_state_dict) != 240:
        raise ValueError(
            f"Expected 240 LoRA parameters, got {len(lora_state_dict)}. "
            f"Check that the checkpoint is a LoRA-finetuned model."
        )

    logger.info(f"Extracted {len(lora_state_dict)} LoRA parameters")
    logger.info(f"Saving to {lora_save_directory}")

    Path(lora_save_directory).mkdir(parents=True, exist_ok=True)
    LoraBaseMixin.write_lora_layers(
        state_dict=lora_state_dict,
        save_directory=lora_save_directory,
        is_main_process=True,
        weight_name=None,
        save_function=None,
        safe_serialization=True,
    )

    logger.info("LoRA weights exported successfully")


def main():
    parser = argparse.ArgumentParser(
        description="Export SAT LoRA weights to HuggingFace Diffusers format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sat_pt_path",
        type=str,
        required=True,
        help="Path to the SAT checkpoint (.pt file)",
    )
    parser.add_argument(
        "--lora_save_directory",
        type=str,
        required=True,
        help="Output directory for Diffusers-compatible LoRA weights",
    )
    args = parser.parse_args()

    export_lora_weight(args.sat_pt_path, args.lora_save_directory)


if __name__ == "__main__":
    main()
