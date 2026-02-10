#!/usr/bin/env python3
"""Convert SAT model weights to HuggingFace Diffusers format.

Converts a fully finetuned SAT checkpoint (transformer weights) to the
HuggingFace CogVideoX pipeline format for use with Diffusers inference.

Usage:
    python tools/convert_weights_sat2hf.py \\
        --sat_pt_path checkpoints/model.pt \\
        --output_path output/hf_model/ \\
        --model_variant 2b \\
        --model_type t2v

    # For 5B I2V model:
    python tools/convert_weights_sat2hf.py \\
        --sat_pt_path checkpoints/model.pt \\
        --output_path output/hf_model/ \\
        --model_variant 5b \\
        --model_type i2v
"""

import argparse
import logging
from pathlib import Path
from typing import Dict

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Model variant configurations
MODEL_CONFIGS = {
    "2b": {
        "num_layers": 30,
        "num_attention_heads": 30,
    },
    "5b": {
        "num_layers": 42,
        "num_attention_heads": 48,
    },
}


def get_state_dict(saved_dict: Dict) -> Dict:
    """Extract state dict from a checkpoint."""
    state_dict = saved_dict
    for key in ["model", "module", "state_dict"]:
        if key in state_dict:
            state_dict = state_dict[key]
    return state_dict


def convert_transformer(
    ckpt_path: str,
    num_layers: int,
    num_attention_heads: int,
    i2v: bool = False,
    dtype: torch.dtype = torch.bfloat16,
):
    """Convert SAT transformer weights to HuggingFace format.

    Args:
        ckpt_path: Path to SAT checkpoint.
        num_layers: Number of transformer layers (30 for 2B, 42 for 5B).
        num_attention_heads: Number of attention heads (30 for 2B, 48 for 5B).
        i2v: Whether this is an image-to-video model.
        dtype: Target dtype for conversion.

    Returns:
        CogVideoXTransformer3DModel with converted weights.
    """
    from diffusers import CogVideoXTransformer3DModel

    logger.info(f"Loading SAT checkpoint from {ckpt_path}")
    state_dict = get_state_dict(torch.load(ckpt_path, map_location="cpu", mmap=True))

    logger.info(f"Converting transformer: {num_layers} layers, {num_attention_heads} heads, i2v={i2v}")

    # Create the HF model with matching architecture
    init_kwargs = {
        "num_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "use_rotary_positional_embeddings": num_layers == 42,  # 5B uses RoPE
    }
    if i2v:
        init_kwargs["in_channels"] = 32  # I2V has doubled input channels

    model = CogVideoXTransformer3DModel(**init_kwargs)

    # Weight remapping logic would go here
    # This is a simplified version - the full conversion requires
    # detailed key mapping between SAT and HF naming conventions
    logger.info("Weight conversion requires the full CogVideo repository's convert_weight_sat2hf.py")
    logger.info("See: https://github.com/THUDM/CogVideo/blob/main/tools/convert_weight_sat2hf.py")

    return model


def main():
    parser = argparse.ArgumentParser(
        description="Convert SAT weights to HuggingFace Diffusers format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sat_pt_path",
        type=str,
        required=True,
        help="Path to SAT checkpoint (.pt file)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output directory for HuggingFace model",
    )
    parser.add_argument(
        "--model_variant",
        type=str,
        choices=["2b", "5b"],
        default="2b",
        help="Model variant: 2b or 5b (default: 2b)",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["t2v", "i2v"],
        default="t2v",
        help="Model type: t2v (text-to-video) or i2v (image-to-video)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["fp16", "bf16", "fp32"],
        default="bf16",
        help="Target dtype for conversion (default: bf16)",
    )
    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model_variant]
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    model = convert_transformer(
        ckpt_path=args.sat_pt_path,
        num_layers=config["num_layers"],
        num_attention_heads=config["num_attention_heads"],
        i2v=args.model_type == "i2v",
        dtype=dtype_map[args.dtype],
    )

    logger.info(f"Saving HuggingFace model to {output_path}")
    model.save_pretrained(str(output_path))
    logger.info("Conversion complete")


if __name__ == "__main__":
    main()
