# CogVideoX SAT Finetuning

> Fine-tune CogVideoX video generation models using the SwissArmyTransformer (SAT) framework with LoRA or full SFT.

## Overview

### What is this?

This workflow fine-tunes CogVideoX text-to-video and image-to-video models using the original SAT (SwissArmyTransformer) framework. It takes a pretrained CogVideoX model and a collection of video clips with text captions, then trains the model to generate videos matching your specific visual style or domain.

### Why use this?

Training a video generation model from scratch requires massive compute and data. Fine-tuning adapts a pretrained CogVideoX model to your domain using just a handful of example videos. With LoRA (Low-Rank Adaptation), you can fine-tune using a single GPU while only modifying a small fraction of the model's parameters, making the process accessible for custom video generation tasks.

### When to use this?

Choose the SAT finetuning workflow when you need:

- Fine-grained control over the CogVideoX model architecture during training
- SAT-specific features like context parallelism for temporal dimension splitting
- Compatibility with the SAT model weight format
- The original research training pipeline rather than the Diffusers adaptation

**Example use cases:**
- Training a model to generate videos in a specific art style (anime, watercolor, etc.)
- Adapting CogVideoX to a particular domain (product demos, nature footage, UI animations)
- Creating a personalized video generator that captures a specific character or scene style

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (minimum 24GB VRAM for LoRA, 80GB for full SFT)
- CUDA toolkit compatible with PyTorch and DeepSpeed
- Pretrained CogVideoX SAT weights ([download guide](https://github.com/THUDM/CogVideo/tree/main/sat))

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-zai-org-cogvideo-sat-finetuning.git
cd workflow-zai-org-cogvideo-sat-finetuning
pip install -r requirements.txt
```

### Prepare Your Data

Organize training videos and captions:

```
data/
  videos/
    video1.mp4
    video2.mp4
  labels/
    video1.txt
    video2.txt
```

Each `.txt` file should contain a single line describing the corresponding video.

### Basic Usage

```bash
# Single GPU LoRA finetuning
bash scripts/finetune_single_gpu.sh

# Multi-GPU finetuning (8 GPUs)
bash scripts/finetune_multi_gpus.sh
```

Or run directly:

```bash
WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1 \
    python scripts/train.py \
    --base config/cogvideox_2b_lora.yaml config/sft.yaml \
    --seed 42
```

---

## Project Structure

```
workflow-zai-org-cogvideo-sat-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── cogvideox_2b_lora.yaml    # Model architecture + LoRA config
│   └── sft.yaml                   # Training hyperparameters + DeepSpeed
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── video_dataset.py       # SFTDataset and VideoDataset classes
│   │   └── transforms.py          # Video resize, crop, and padding
│   ├── models/
│   │   ├── __init__.py
│   │   └── diffusion_engine.py    # SATVideoDiffusionEngine model
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py             # Forward steps, evaluation, video logging
│   └── utils/
│       ├── __init__.py
│       └── helpers.py             # Device, parameter counting, validation
├── scripts/
│   ├── train.py                   # Main training entry point
│   ├── finetune_single_gpu.sh     # Single GPU launch script
│   └── finetune_multi_gpus.sh     # Multi-GPU launch script
└── tools/
    ├── export_lora_weights.py     # Export LoRA weights to Diffusers format
    └── convert_weights_sat2hf.py  # Convert full weights to HuggingFace format
```

**Why this structure?** This is an ML training workflow, so it follows standard conventions: `config/` for experiment configs, `src/` for the library code split by responsibility (data, models, training, utils), `scripts/` for runnable entry points, and `tools/` for post-training utilities. This separation makes it easy to modify any part independently.

---

## Configuration

Training requires two YAML config files:

### Model Config (`config/cogvideox_2b_lora.yaml`)

Defines the model architecture, VAE, text encoder, and LoRA settings.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.scale_factor` | VAE scaling factor | `1.15258426` |
| `network_config.params.num_layers` | Transformer layers | `30` (2B) / `42` (5B) |
| `network_config.params.num_attention_heads` | Attention heads | `30` (2B) / `48` (5B) |
| `lora_config.params.r` | LoRA rank | `128` |
| `conditioner_config.params.emb_models[0].params.model_dir` | T5-XXL weights path | `"t5-v1_1-xxl"` |
| `first_stage_config.params.ckpt_path` | 3D VAE weights path | `"cogvideox-2b-sat/vae/3d-vae.pt"` |

### Training Config (`config/sft.yaml`)

Defines training hyperparameters, data pipeline, and DeepSpeed settings.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `args.load` | Path to pretrained SAT weights | (required) |
| `args.train_iters` | Total training iterations | `1000` |
| `args.save` | Checkpoint output directory | `ckpts` |
| `args.save_interval` | Checkpoint frequency | `500` |
| `args.eval_interval` | Evaluation frequency | `100` |
| `data.params.video_size` | Target [height, width] | `[480, 720]` |
| `data.params.fps` | Target FPS | `8` |
| `data.params.max_num_frames` | Max frames per clip (must be 4k+1) | `49` |
| `deepspeed.optimizer.params.lr` | Learning rate | `1e-5` (SFT) / `1e-3`-`5e-4` (LoRA) |
| `deepspeed.bf16.enabled` | BF16 precision | `True` (5B) / `False` (2B) |
| `deepspeed.fp16.enabled` | FP16 precision | `False` (5B) / `True` (2B) |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Download Pretrained Weights

Download the CogVideoX SAT weights from the [official repository](https://github.com/THUDM/CogVideo/tree/main/sat):

- Transformer weights (2B or 5B variant)
- 3D VAE weights
- T5-XXL text encoder weights

#### 2. Update Configuration

Edit `config/sft.yaml`:

```yaml
args:
  load: "/path/to/cogvideox-2b-sat/transformer"  # Your weights path
  train_data: ["/path/to/your/data"]
  valid_data: ["/path/to/your/data"]
```

Edit `config/cogvideox_2b_lora.yaml`:

```yaml
conditioner_config:
  params:
    emb_models:
      - params:
          model_dir: "/path/to/t5-v1_1-xxl"

first_stage_config:
  params:
    ckpt_path: "/path/to/cogvideox-2b-sat/vae/3d-vae.pt"
```

#### 3. Run Training

```bash
# Single GPU
bash scripts/finetune_single_gpu.sh

# 8 GPUs with torchrun
bash scripts/finetune_multi_gpus.sh

# Custom GPU count
NUM_GPUS=4 bash scripts/finetune_multi_gpus.sh
```

#### 4. Monitor Training

Enable Weights & Biases logging by adding `--wandb` to the training command or configuring it in the YAML.

Checkpoints are saved to the directory specified by `args.save` (default: `ckpts/`).

#### 5. Export Weights

After training, export weights for inference:

```bash
# Export LoRA weights for Diffusers
python tools/export_lora_weights.py \
    --sat_pt_path ckpts/1000/mp_rank_00_model_states.pt \
    --lora_save_directory output/lora_weights/

# Convert full SFT weights to HuggingFace format
python tools/convert_weights_sat2hf.py \
    --sat_pt_path ckpts/1000/mp_rank_00_model_states.pt \
    --output_path output/hf_model/ \
    --model_variant 2b
```

### Advanced Options

**LoRA vs Full SFT:**

| | LoRA | Full SFT |
|---|---|---|
| VRAM | ~24GB | ~80GB |
| Speed | Faster | Slower |
| Quality | Good for style transfer | Better for large domain shifts |
| Learning rate | 1e-3 to 5e-4 | 1e-5 |
| Iterations | 1000+ | 500+ |

**Precision settings:**
- CogVideoX-2B: Use FP16 (`bf16.enabled: False`, `fp16.enabled: True`)
- CogVideoX-5B: Use BF16 (`bf16.enabled: True`, `fp16.enabled: False`)

**DeepSpeed ZeRO stages:**
- Stage 2 (default): Recommended for most setups
- Stage 3: For larger models that don't fit in GPU memory

---

## References

- [CogVideo Repository](https://github.com/THUDM/CogVideo) - Original CogVideoX implementation
- [SAT Fine-tuning Guide](https://github.com/THUDM/CogVideo/tree/main/sat) - Official SAT training documentation
- [SwissArmyTransformer](https://github.com/THUDM/SwissArmyTransformer) - SAT framework
- [CogVideoX Paper](https://arxiv.org/abs/2408.06072) - CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer

---

## License

This project follows the licensing terms of the original [CogVideo repository](https://github.com/THUDM/CogVideo).
