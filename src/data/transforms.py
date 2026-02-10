"""Video transformation utilities for preprocessing training data.

Handles resizing, cropping, and padding of video frames to match
the target resolution expected by CogVideoX models.
"""

import numpy as np
import torch
import torchvision.transforms as TT
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode


def resize_for_rectangle_crop(
    arr: torch.Tensor,
    image_size: tuple[int, int],
    reshape_mode: str = "random",
) -> torch.Tensor:
    """Resize and crop a video tensor to the target resolution.

    Resizes while maintaining aspect ratio, then crops to exact target size.

    Args:
        arr: Video tensor of shape [T, C, H, W] or [1, T, C, H, W].
        image_size: Target (height, width) tuple.
        reshape_mode: Crop mode - "random" for random crop, "center" for center crop.

    Returns:
        Cropped video tensor of shape [T, C, target_H, target_W].
    """
    if arr.shape[3] / arr.shape[2] > image_size[1] / image_size[0]:
        arr = resize(
            arr,
            size=[image_size[0], int(arr.shape[3] * image_size[0] / arr.shape[2])],
            interpolation=InterpolationMode.BICUBIC,
        )
    else:
        arr = resize(
            arr,
            size=[int(arr.shape[2] * image_size[1] / arr.shape[3]), image_size[1]],
            interpolation=InterpolationMode.BICUBIC,
        )

    h, w = arr.shape[2], arr.shape[3]
    arr = arr.squeeze(0)

    delta_h = h - image_size[0]
    delta_w = w - image_size[1]

    if reshape_mode == "random" or reshape_mode == "none":
        top = np.random.randint(0, delta_h + 1)
        left = np.random.randint(0, delta_w + 1)
    elif reshape_mode == "center":
        top, left = delta_h // 2, delta_w // 2
    else:
        raise NotImplementedError(f"Unknown reshape_mode: {reshape_mode}")

    arr = TT.functional.crop(arr, top=top, left=left, height=image_size[0], width=image_size[1])
    return arr


def pad_last_frame(tensor: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Pad a video tensor to the target number of frames by repeating the last frame.

    Args:
        tensor: Video tensor of shape [T, H, W, C].
        num_frames: Target number of frames.

    Returns:
        Padded tensor with exactly num_frames frames.
    """
    if len(tensor) < num_frames:
        pad_length = num_frames - len(tensor)
        last_frame = tensor[-1]
        pad_tensor = last_frame.unsqueeze(0).expand(pad_length, *tensor.shape[1:])
        padded_tensor = torch.cat([tensor, pad_tensor], dim=0)
        return padded_tensor
    else:
        return tensor[:num_frames]
