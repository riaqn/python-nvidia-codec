"""NVIDIA hardware video decoding for Python.

This package provides a Pythonic interface to NVIDIA's NVDEC hardware video
decoder, allowing fast GPU-accelerated video decoding with PyTorch integration.

Quick Start:
    from nvidia_codec.utils import Player
    import torch

    # Stream all frames from a video
    player = Player('/path/to/video.mp4')
    for time, frame in player.frames(torch.float32):
        process(frame)  # frame is [C, H, W] tensor on GPU

    # Extract a single frame
    with Player('/path/to/video.mp4') as player:
        time, frame = player.screenshot(timedelta(seconds=30), torch.uint8)

Requirements:
    - Linux, Python 3.13+
    - NVIDIA GPU with NVDEC support
    - NVIDIA driver (libnvcuvid.so.1, libcuda.so.1; no CUDA toolkit needed)
    - FFmpeg 9.x shared libraries (for demuxing)
    - PyTorch with CUDA support

Supported Codecs:
    - H.264 (AVC)
    - HEVC (H.265), 8/10-bit, 4:2:0 and 4:4:4
    - VP8, VP9
    - AV1 (requires Ampere or newer GPU)
    - MPEG-1, MPEG-2, MPEG-4
    - VC1 / WMV3 (older GPUs)

Exceptions:
    CodecNotSupportedError: Raised when the GPU doesn't support the video codec.
    NoFrameError: Raised when frame extraction fails.
"""

import logging

# Library convention: stay silent unless the application configures logging.
# This also covers "nvidia_codec.ffmpeg", which carries FFmpeg's own messages.
logging.getLogger(__name__).addHandler(logging.NullHandler())


class CodecNotSupportedError(Exception):
    """Raised when the codec is not supported by the GPU's NVDEC."""
    pass

class NoFrameError(Exception):
    """Raised when no frame could be extracted from the video."""
    pass
