"""SATVideoDiffusionEngine - Core diffusion model for CogVideoX SAT finetuning.

This module implements the main model class that orchestrates the entire
diffusion training pipeline, including the DiffusionTransformer backbone,
3D VAE, T5 text encoder, and SGM diffusion components.
"""

import gc
import math
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from omegaconf import ListConfig
from sat import mpu
from sat.helpers import print_rank0
from sgm.modules import UNCONDITIONAL_CONFIG
from sgm.modules.diffusionmodules.wrappers import OPENAIUNETWRAPPER
from sgm.util import (
    default,
    disabled_train,
    get_obj_from_str,
    instantiate_from_config,
    log_txt_as_img,
)
from torch import nn


class SATVideoDiffusionEngine(nn.Module):
    """SAT-based video diffusion engine for CogVideoX training.

    Wraps the DiffusionTransformer backbone, 3D VAE, T5 text encoder conditioner,
    denoiser, sampler, and loss function into a single trainable module.

    Supports both full SFT and LoRA parameter-efficient finetuning.

    Args:
        args: Parsed arguments namespace containing model_config and training settings.
    """

    def __init__(self, args, **kwargs):
        super().__init__()

        model_config = args.model_config

        log_keys = model_config.get("log_keys", None)
        input_key = model_config.get("input_key", "mp4")
        network_config = model_config.get("network_config", None)
        network_wrapper = model_config.get("network_wrapper", None)
        denoiser_config = model_config.get("denoiser_config", None)
        sampler_config = model_config.get("sampler_config", None)
        conditioner_config = model_config.get("conditioner_config", None)
        first_stage_config = model_config.get("first_stage_config", None)
        loss_fn_config = model_config.get("loss_fn_config", None)
        scale_factor = model_config.get("scale_factor", 1.0)
        latent_input = model_config.get("latent_input", False)
        disable_first_stage_autocast = model_config.get("disable_first_stage_autocast", False)
        no_cond_log = model_config.get("disable_first_stage_autocast", False)
        not_trainable_prefixes = model_config.get(
            "not_trainable_prefixes", ["first_stage_model", "conditioner"]
        )
        compile_model = model_config.get("compile_model", False)
        en_and_decode_n_samples_a_time = model_config.get("en_and_decode_n_samples_a_time", None)
        lr_scale = model_config.get("lr_scale", None)
        lora_train = model_config.get("lora_train", False)

        self.log_keys = log_keys
        self.input_key = input_key
        self.not_trainable_prefixes = not_trainable_prefixes
        self.en_and_decode_n_samples_a_time = en_and_decode_n_samples_a_time
        self.lr_scale = lr_scale
        self.lora_train = lora_train
        self.noised_image_input = model_config.get("noised_image_input", False)
        self.noised_image_all_concat = model_config.get("noised_image_all_concat", False)
        self.noised_image_dropout = model_config.get("noised_image_dropout", 0.0)

        # Determine precision
        if args.fp16:
            dtype = torch.float16
            dtype_str = "fp16"
        elif args.bf16:
            dtype = torch.bfloat16
            dtype_str = "bf16"
        else:
            dtype = torch.float32
            dtype_str = "fp32"
        self.dtype = dtype
        self.dtype_str = dtype_str

        # Initialize backbone network
        network_config["params"]["dtype"] = dtype_str
        model = instantiate_from_config(network_config)
        self.model = get_obj_from_str(default(network_wrapper, OPENAIUNETWRAPPER))(
            model, compile_model=compile_model, dtype=dtype
        )

        # Initialize diffusion components
        self.denoiser = instantiate_from_config(denoiser_config)
        self.sampler = instantiate_from_config(sampler_config) if sampler_config is not None else None
        self.conditioner = instantiate_from_config(
            default(conditioner_config, UNCONDITIONAL_CONFIG)
        )

        # Initialize frozen first-stage model (VAE)
        self._init_first_stage(first_stage_config)

        # Initialize loss function
        self.loss_fn = instantiate_from_config(loss_fn_config) if loss_fn_config is not None else None

        self.latent_input = latent_input
        self.scale_factor = scale_factor
        self.disable_first_stage_autocast = disable_first_stage_autocast
        self.no_cond_log = no_cond_log
        self.device = args.device

    def disable_untrainable_params(self):
        """Freeze parameters that should not be trained.

        For LoRA training: sets lr_scale=0 for non-LoRA parameters.
        For SFT training: freezes parameters matching not_trainable_prefixes.
        """
        total_trainable = 0
        if self.lora_train:
            for n, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if "lora_layer" not in n:
                    p.lr_scale = 0
                else:
                    total_trainable += p.numel()
        else:
            for n, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                flag = False
                for prefix in self.not_trainable_prefixes:
                    if n.startswith(prefix) or prefix == "all":
                        flag = True
                        break

                lora_prefix = ["matrix_A", "matrix_B"]
                for prefix in lora_prefix:
                    if prefix in n:
                        flag = False
                        break

                if flag:
                    p.requires_grad_(False)
                else:
                    total_trainable += p.numel()

        print_rank0(f"***** Total trainable parameters: {total_trainable} *****")

    def reinit(self, parent_model=None):
        """Reinitialize parameters from a parent model (for mixins)."""
        pass

    def _init_first_stage(self, config: dict):
        """Initialize the frozen VAE first-stage model."""
        model = instantiate_from_config(config).eval()
        model.train = disabled_train
        for param in model.parameters():
            param.requires_grad = False
        self.first_stage_model = model

    def forward(self, x: torch.Tensor, batch: dict) -> tuple[torch.Tensor, dict]:
        """Compute diffusion training loss.

        Args:
            x: Encoded video latents.
            batch: Training batch with conditioning info.

        Returns:
            Tuple of (mean loss, loss dict).
        """
        loss = self.loss_fn(self.model, self.denoiser, self.conditioner, x, batch)
        loss_mean = loss.mean()
        loss_dict = {"loss": loss_mean}
        return loss_mean, loss_dict

    def add_noise_to_first_frame(self, image: torch.Tensor) -> torch.Tensor:
        """Add noise to the first frame for image-to-video conditioning."""
        sigma = torch.normal(mean=-3.0, std=0.5, size=(image.shape[0],)).to(self.device)
        sigma = torch.exp(sigma).to(image.dtype)
        image_noise = torch.randn_like(image) * sigma[:, None, None, None, None]
        return image + image_noise

    def shared_step(self, batch: Dict) -> Any:
        """Main training step: encode video, compute loss.

        Args:
            batch: Dictionary with keys "mp4" (video), "txt" (captions), etc.

        Returns:
            Tuple of (loss, loss_dict).
        """
        x = self.get_input(batch)
        if self.lr_scale is not None:
            lr_x = F.interpolate(x, scale_factor=1 / self.lr_scale, mode="bilinear", align_corners=False)
            lr_x = F.interpolate(lr_x, scale_factor=self.lr_scale, mode="bilinear", align_corners=False)
            lr_z = self.encode_first_stage(lr_x, batch)
            batch["lr_input"] = lr_z

        x = x.permute(0, 2, 1, 3, 4).contiguous()
        if self.noised_image_input:
            image = x[:, :, 0:1]
            image = self.add_noise_to_first_frame(image)
            image = self.encode_first_stage(image, batch)

        x = self.encode_first_stage(x, batch)
        x = x.permute(0, 2, 1, 3, 4).contiguous()

        if self.noised_image_input:
            image = image.permute(0, 2, 1, 3, 4).contiguous()
            if self.noised_image_all_concat:
                image = image.repeat(1, x.shape[1], 1, 1, 1)
            else:
                image = torch.concat([image, torch.zeros_like(x[:, 1:])], dim=1)
            if random.random() < self.noised_image_dropout:
                image = torch.zeros_like(image)
            batch["concat_images"] = image

        gc.collect()
        torch.cuda.empty_cache()
        loss, loss_dict = self(x, batch)
        return loss, loss_dict

    def get_input(self, batch: dict) -> torch.Tensor:
        """Extract and cast input video from batch."""
        return batch[self.input_key].to(self.dtype)

    @torch.no_grad()
    def decode_first_stage(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latents back to pixel space using the VAE.

        Uses chunked decoding to manage GPU memory.
        """
        z = 1.0 / self.scale_factor * z
        n_samples = default(self.en_and_decode_n_samples_a_time, z.shape[0])
        n_rounds = math.ceil(z.shape[0] / n_samples)
        all_out = []
        for n in range(n_rounds):
            z_now = z[n * n_samples : (n + 1) * n_samples, :, 1:]
            latent_time = z_now.shape[2]
            fake_cp_size = min(10, latent_time // 2)
            recons = []
            start_frame = 0
            for i in range(fake_cp_size):
                end_frame = (
                    start_frame
                    + latent_time // fake_cp_size
                    + (1 if i < latent_time % fake_cp_size else 0)
                )
                use_cp = True if i == 0 else False
                clear_fake_cp_cache = True if i == fake_cp_size - 1 else False
                with torch.no_grad():
                    recon = self.first_stage_model.decode(
                        z_now[:, :, start_frame:end_frame].contiguous(),
                        clear_fake_cp_cache=clear_fake_cp_cache,
                        use_cp=use_cp,
                    )
                recons.append(recon)
                start_frame = end_frame
            recons = torch.cat(recons, dim=2)
            all_out.append(recons)
        return torch.cat(all_out, dim=0)

    @torch.no_grad()
    def encode_first_stage(self, x: torch.Tensor, batch: dict) -> torch.Tensor:
        """Encode video frames to latent space using the VAE."""
        frame = x.shape[2]

        if frame > 1 and self.latent_input:
            x = x.permute(0, 2, 1, 3, 4).contiguous()
            return x * self.scale_factor

        n_samples = default(self.en_and_decode_n_samples_a_time, x.shape[0])
        n_rounds = math.ceil(x.shape[0] / n_samples)
        all_out = []
        with torch.autocast("cuda", enabled=not self.disable_first_stage_autocast):
            for n in range(n_rounds):
                out = self.first_stage_model.encode(x[n * n_samples : (n + 1) * n_samples])
                all_out.append(out)
        z = torch.cat(all_out, dim=0)
        z = self.scale_factor * z
        return z

    @torch.no_grad()
    def sample(
        self,
        cond: Dict,
        uc: Union[Dict, None] = None,
        batch_size: int = 16,
        shape: Union[None, Tuple, List] = None,
        prefix=None,
        concat_images=None,
        ofs=None,
        **kwargs,
    ) -> torch.Tensor:
        """Generate video samples using the diffusion sampler.

        Args:
            cond: Conditioning embeddings.
            uc: Unconditional conditioning for CFG.
            batch_size: Number of samples to generate.
            shape: Latent shape (T, C, H, W).
            prefix: Optional prefix latents.
            concat_images: Optional image conditioning.
            ofs: Optional offset for I2V.

        Returns:
            Denoised latent samples.
        """
        randn = torch.randn(batch_size, *shape).to(torch.float32).to(self.device)

        if prefix is not None:
            randn = torch.cat([prefix, randn[:, prefix.shape[1] :]], dim=1)

        # Broadcast noise across model parallel group
        mp_size = mpu.get_model_parallel_world_size()
        if mp_size > 1:
            global_rank = torch.distributed.get_rank() // mp_size
            src = global_rank * mp_size
            torch.distributed.broadcast(randn, src=src, group=mpu.get_model_parallel_group())

        denoiser = lambda input, sigma, c, **addtional_model_inputs: self.denoiser(
            self.model, input, sigma, c, concat_images=concat_images, **addtional_model_inputs
        )

        samples = self.sampler(denoiser, randn, cond, uc=uc, ofs=ofs)
        return samples.to(self.dtype)
