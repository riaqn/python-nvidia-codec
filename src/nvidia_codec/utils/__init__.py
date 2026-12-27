"""High-level utilities for video decoding.

    - parse, VideoTrack, AudioTrack: Probe metadata without GPU
    - Decoder: GPU-accelerated decoder for a single video track
    - Player: Convenience — parse + best track + Decoder
"""
from importlib import import_module
from typing import TYPE_CHECKING

from .demux import parse, VideoTrack, AudioTrack

if TYPE_CHECKING:
    from .compat import extract_stream_ptr
    from .decode import Decoder
    from .player import Player


# Even compat imports CUDA bindings. Keep the existing exports available
# without loading the GPU stack when only probing a file.
_LAZY = {"extract_stream_ptr": "compat", "Decoder": "decode", "Player": "player"}
_SUBMODULES = ("compat", "color", "decode", "player")
__all__ = ["parse", "VideoTrack", "AudioTrack", "demux", *_LAZY, *_SUBMODULES]


def __getattr__(name):
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    if name in _LAZY:
        value = getattr(import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
