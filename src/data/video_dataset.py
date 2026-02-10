"""Video dataset classes for CogVideoX SAT finetuning.

Provides two dataset implementations:
- SFTDataset: For supervised finetuning from local video files + text captions.
- VideoDataset: For large-scale training using WebDataset tar shards.
"""

import io
import os
import sys
import random
import threading
from functools import partial
from typing import Optional

import decord
import numpy as np
import torch
from decord import VideoReader
from torch.utils.data import Dataset

from src.data.transforms import pad_last_frame, resize_for_rectangle_crop


def load_video(
    video_data,
    sampling: str = "uniform",
    duration: Optional[float] = None,
    num_frames: int = 4,
    wanted_fps: Optional[int] = None,
    actual_fps: Optional[float] = None,
    skip_frms_num: float = 0.0,
    nb_read_frames: Optional[int] = None,
) -> torch.Tensor:
    """Load and sample frames from a video.

    Args:
        video_data: Path to video file or BytesIO object.
        sampling: Frame sampling strategy ("uniform").
        duration: Video duration in seconds.
        num_frames: Number of frames to sample.
        wanted_fps: Target frames per second.
        actual_fps: Actual video FPS.
        skip_frms_num: Number of frames to skip at start/end.
        nb_read_frames: Override for total readable frames.

    Returns:
        Video tensor of shape [T, H, W, C].
    """
    decord.bridge.set_bridge("torch")
    vr = VideoReader(uri=video_data, height=-1, width=-1)
    if nb_read_frames is not None:
        ori_vlen = nb_read_frames
    else:
        ori_vlen = min(int(duration * actual_fps) - 1, len(vr))

    max_seek = int(ori_vlen - skip_frms_num - num_frames / wanted_fps * actual_fps)
    start = random.randint(int(skip_frms_num), max(int(skip_frms_num), max_seek + 1))
    end = int(start + num_frames / wanted_fps * actual_fps)
    n_frms = num_frames

    if sampling == "uniform":
        indices = np.arange(start, end, (end - start) / n_frms).astype(int)
    else:
        raise NotImplementedError(f"Sampling mode '{sampling}' not supported")

    temp_frms = vr.get_batch(np.arange(start, end))
    assert temp_frms is not None
    tensor_frms = torch.from_numpy(temp_frms) if not isinstance(temp_frms, torch.Tensor) else temp_frms
    tensor_frms = tensor_frms[torch.tensor((indices - start).tolist())]

    return pad_last_frame(tensor_frms, num_frames)


def load_video_with_timeout(*args, timeout: int = 20, **kwargs) -> torch.Tensor:
    """Load video with a timeout to handle slow I/O.

    Args:
        *args: Arguments passed to load_video.
        timeout: Maximum seconds to wait.
        **kwargs: Keyword arguments passed to load_video.

    Returns:
        Video tensor from load_video.

    Raises:
        TimeoutError: If loading exceeds the timeout.
    """
    video_container = {}

    def target_function():
        video = load_video(*args, **kwargs)
        video_container["video"] = video

    thread = threading.Thread(target=target_function)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise TimeoutError("Loading video timed out")
    return video_container.get("video", None).contiguous()


def process_video(
    video_path,
    image_size: Optional[tuple] = None,
    duration: Optional[float] = None,
    num_frames: int = 4,
    wanted_fps: Optional[int] = None,
    actual_fps: Optional[float] = None,
    skip_frms_num: float = 0.0,
    nb_read_frames: Optional[int] = None,
) -> torch.Tensor:
    """Load and preprocess a video for training.

    Args:
        video_path: Path to video file or BytesIO.
        image_size: Target (height, width) for resizing.
        duration: Video duration in seconds.
        num_frames: Number of frames to extract.
        wanted_fps: Target FPS for sampling.
        actual_fps: Actual video FPS.
        skip_frms_num: Frames to skip at start/end.
        nb_read_frames: Override frame count.

    Returns:
        Preprocessed video tensor [T, C, H, W] in [-1, 1].
    """
    video = load_video_with_timeout(
        video_path,
        duration=duration,
        num_frames=num_frames,
        wanted_fps=wanted_fps,
        actual_fps=actual_fps,
        skip_frms_num=skip_frms_num,
        nb_read_frames=nb_read_frames,
    )

    video = video.permute(0, 3, 1, 2)  # [T, H, W, C] -> [T, C, H, W]

    if image_size is not None:
        video = resize_for_rectangle_crop(video, image_size, reshape_mode="center")

    return video


def process_fn_video(src, image_size, fps, num_frames, skip_frms_num=0.0, txt_key="caption"):
    """WebDataset processing function for video data.

    Yields preprocessed video items from a WebDataset source.
    """
    while True:
        r = next(src)
        if "mp4" in r:
            video_data = r["mp4"]
        elif "avi" in r:
            video_data = r["avi"]
        else:
            continue

        txt = r.get(txt_key, "")
        if isinstance(txt, bytes):
            txt = txt.decode("utf-8")
        else:
            txt = str(txt)

        duration = r.get("duration", None)
        if duration is not None:
            duration = float(duration)
        else:
            continue

        actual_fps = r.get("fps", None)
        if actual_fps is not None:
            actual_fps = float(actual_fps)
        else:
            continue

        required_duration = num_frames / fps + 2 * skip_frms_num / actual_fps
        if duration < required_duration:
            continue

        try:
            frames = process_video(
                io.BytesIO(video_data),
                num_frames=num_frames,
                wanted_fps=fps,
                image_size=image_size,
                duration=duration,
                actual_fps=actual_fps,
                skip_frms_num=skip_frms_num,
            )
            frames = (frames - 127.5) / 127.5
        except Exception as e:
            print(f"Error processing video: {e}")
            continue

        yield {
            "mp4": frames,
            "txt": txt,
            "num_frames": num_frames,
            "fps": fps,
        }


class VideoDataset:
    """WebDataset-based video dataset for large-scale training.

    Reads video data from WebDataset tar shards with mp4/avi files
    and caption fields. Suitable for streaming from cloud storage.

    Args:
        path: Path pattern to WebDataset shards.
        image_size: Target (height, width) resolution.
        num_frames: Number of frames per clip.
        fps: Target FPS for frame sampling.
        skip_frms_num: Frames to skip at video boundaries.
        nshards: Maximum number of shards.
        seed: Random seed for reproducibility.
        txt_key: Key for caption text in the dataset.
    """

    def __init__(
        self,
        path: str,
        image_size: tuple,
        num_frames: int,
        fps: int,
        skip_frms_num: float = 0.0,
        nshards: int = sys.maxsize,
        seed: int = 1,
        meta_names=None,
        shuffle_buffer: int = 1000,
        include_dirs=None,
        txt_key: str = "caption",
        **kwargs,
    ):
        from sgm.webds import MetaDistributedWebDataset

        if seed == -1:
            seed = random.randint(0, 1000000)
        if meta_names is None:
            meta_names = []

        if path.startswith(";"):
            path, include_dirs = path.split(";", 1)

        self._dataset = MetaDistributedWebDataset(
            path,
            partial(
                process_fn_video,
                num_frames=num_frames,
                image_size=image_size,
                fps=fps,
                skip_frms_num=skip_frms_num,
            ),
            seed,
            meta_names=meta_names,
            shuffle_buffer=shuffle_buffer,
            nshards=nshards,
            include_dirs=include_dirs,
        )

    @classmethod
    def create_dataset_function(cls, path, args, **kwargs):
        return cls(path, **kwargs)


class SFTDataset(Dataset):
    """Supervised fine-tuning dataset loading videos from local filesystem.

    Expects a directory structure with .mp4 files and corresponding .txt
    caption files. Videos are loaded via decord, resized, and normalized.

    Directory layout:
        data_dir/
            videos/
                video1.mp4
                video2.mp4
            labels/
                video1.txt
                video2.txt

    Args:
        data_dir: Root directory containing video files.
        video_size: Target (height, width) resolution.
        fps: Target FPS for frame sampling.
        max_num_frames: Maximum frames per clip (must be 4k+1 for 3D VAE).
        skip_frms_num: Number of transition frames to skip at start/end.
    """

    def __init__(
        self,
        data_dir: str,
        video_size: list[int],
        fps: int,
        max_num_frames: int,
        skip_frms_num: float = 3.0,
    ):
        super().__init__()

        self.video_size = video_size
        self.fps = fps
        self.max_num_frames = max_num_frames
        self.skip_frms_num = skip_frms_num

        self.video_paths = []
        self.captions = []

        for root, dirnames, filenames in os.walk(data_dir):
            for filename in filenames:
                if filename.endswith(".mp4"):
                    video_path = os.path.join(root, filename)
                    self.video_paths.append(video_path)

                    caption_path = video_path.replace(".mp4", ".txt").replace("videos", "labels")
                    if os.path.exists(caption_path):
                        caption = open(caption_path, "r").read().splitlines()[0]
                    else:
                        caption = ""
                    self.captions.append(caption)

    def __getitem__(self, index: int) -> dict:
        decord.bridge.set_bridge("torch")

        video_path = self.video_paths[index]
        vr = VideoReader(uri=video_path, height=-1, width=-1)
        actual_fps = vr.get_avg_fps()
        ori_vlen = len(vr)

        if ori_vlen / actual_fps * self.fps > self.max_num_frames:
            num_frames = self.max_num_frames
            start = int(self.skip_frms_num)
            end = int(start + num_frames / self.fps * actual_fps)
            end_safety = min(end, int(ori_vlen))
            indices = np.arange(start, end, (end - start) // num_frames).astype(int)
            temp_frms = vr.get_batch(np.arange(start, end_safety))
            assert temp_frms is not None
            tensor_frms = torch.from_numpy(temp_frms) if not isinstance(temp_frms, torch.Tensor) else temp_frms
            tensor_frms = tensor_frms[torch.tensor((indices - start).tolist())]
        elif ori_vlen > self.max_num_frames:
            num_frames = self.max_num_frames
            start = int(self.skip_frms_num)
            end = int(ori_vlen - self.skip_frms_num)
            indices = np.arange(start, end, max((end - start) // num_frames, 1)).astype(int)
            temp_frms = vr.get_batch(np.arange(start, end))
            assert temp_frms is not None
            tensor_frms = torch.from_numpy(temp_frms) if not isinstance(temp_frms, torch.Tensor) else temp_frms
            tensor_frms = tensor_frms[torch.tensor((indices - start).tolist())]
        else:
            # For short videos, align to 4k+1 frames (3D VAE requirement)
            start = int(self.skip_frms_num)
            end = int(ori_vlen - self.skip_frms_num)
            remainder = (end - start) % 4
            if remainder == 0:
                num_frames = (end - start) - 3
            else:
                num_frames = (end - start) - remainder + 1
            end = int(start + num_frames)
            temp_frms = vr.get_batch(np.arange(start, end))
            assert temp_frms is not None
            tensor_frms = torch.from_numpy(temp_frms) if not isinstance(temp_frms, torch.Tensor) else temp_frms

        tensor_frms = pad_last_frame(tensor_frms, self.max_num_frames)
        tensor_frms = tensor_frms.permute(0, 3, 1, 2)  # [T, H, W, C] -> [T, C, H, W]
        tensor_frms = resize_for_rectangle_crop(tensor_frms, self.video_size, reshape_mode="center")
        tensor_frms = (tensor_frms - 127.5) / 127.5

        return {
            "mp4": tensor_frms,
            "txt": self.captions[index],
            "num_frames": num_frames,
            "fps": self.fps,
        }

    def __len__(self) -> int:
        return len(self.video_paths)

    @classmethod
    def create_dataset_function(cls, path, args, **kwargs):
        return cls(data_dir=path, **kwargs)
