# python-nvidia-codec

A Pythonic library for NVIDIA Video Codec (NVDEC).

> The project is still in active development; expect breaking changes.

## Requirements

- Linux, Python 3.13+
- NVIDIA GPU with NVDEC support
- NVIDIA driver (provides `libnvcuvid.so.1` and `libcuda.so.1`; the CUDA
  toolkit is **not** needed)
- FFmpeg 9.x shared libraries for demuxing (`libavformat.so.63`,
  `libavcodec.so.63`, `libavutil.so.61`)
- PyTorch with CUDA support, NumPy

## Installation

```bash
pip install nvidia-codec
```

Or from source:
```bash
git clone https://github.com/riaqn/python-nvidia-codec.git
cd python-nvidia-codec
pip install -e .
```

## Usage

### Decode all frames

```python
from nvidia_codec.utils import Player
import torch

# Simplest: decode at native resolution
player = Player('/path/to/video.mp4')

for timestamp, frame in player.frames(torch.uint8):
    # frame is a torch tensor on GPU (CHW format)
    print(f'{timestamp}: {frame.shape}')
```

`frames()` without `start` continues from the demuxer's current position; it
only begins at the first frame on a freshly opened player. After a
`screenshot()` or a previous `frames()` pass, pass `start=timedelta(0)` to
decode from the beginning again.

### Screenshot (single frame extraction)

```python
from nvidia_codec.utils import Player
from datetime import timedelta
import torch

with Player('/path/to/video.mp4') as player:
    print(f'Duration: {player.duration}')

    # Get frame at 10 seconds (fast keyframe seek by default)
    timestamp, frame = player.screenshot(timedelta(seconds=10), torch.uint8)

    # For precise frame timing, use accurate=True (slower)
    timestamp, frame = player.screenshot(timedelta(seconds=10), torch.uint8, accurate=True)
```

### Advanced: crop, scale, and letterbox in hardware

All post-processing is done by the NVDEC hardware during decoding — no extra GPU passes needed.

```python
from nvidia_codec.utils import Player
import torch

player = Player(
    '/path/to/video.mp4',
    # Crop 100px from left/right, 50px from top/bottom
    cropping=lambda h, w: {'left': 100, 'top': 50, 'right': w - 100, 'bottom': h - 50},
    # Output buffer dimensions
    target_size=lambda h, w: (384, 384),
    # Place frame centered vertically; scaled to fit this rect, black bars outside
    target_rect=lambda h, w: {'left': 0, 'top': 36, 'right': 384, 'bottom': 348},
)

for timestamp, frame in player.frames(torch.float32):
    # frame is [3, 384, 384] with letterboxing
    process(frame)
```

## Supported Codecs

Codec support depends on your GPU:
- H.264 (AVC)
- H.265 (HEVC), including 10-bit and 4:4:4
- VP8, VP9 (including 10-bit)
- AV1 (Ampere+), including 10-bit
- MPEG-1, MPEG-2, MPEG-4 Part 2
- VC1/WMV3 (older GPUs only, removed in Turing)

Sources deeper than 8 bits are rounded to 8 bits by default; pass
`allow_high=True` to keep 16-bit surfaces where the GPU offers both. Odd
frame sizes are supported.

## Color

`frames()` / `screenshot()` return RGB converted with the stream's own YCbCr
matrix and range tags (BT.601, BT.709, BT.2020 NCL, SMPTE 240M, FCC; limited
or full range). Untagged streams are treated as limited range, with the
matrix chosen by frame size as players do: BT.709 for HD (at least 1280 wide
or more than 576 tall), BT.601 below that. Only the matrix and range are
applied: HDR material is **not** tone-mapped, it comes out PQ/HLG encoded. Nominal white maps to exactly 255 (or 1.0 for
float dtypes). `frames(pixel_format='yuv420p')` skips color math entirely and
returns the planar YUV samples.

### Rotation

Phone footage is often stored sideways with a display rotation in the
container. `VideoTrack.rotation` reports it, and `autorotate=True` applies it:

```python
with Player('/path/to/phone.mp4', autorotate=True) as player:
    # frames are upright: player.output_width x player.output_height
    for pts, frame in player.frames(torch.uint8):
        ...
```

It is off by default because a quarter turn swaps width and height relative
to the track's stored size.

## Why another Python library for NVIDIA Codec?

### Comparison to Video-Processing-Framework (VPF)

**Methodologies**: VPF is written fully in C++ and uses `pybind` to expose Python interfaces. PNC is written fully in Python and uses `ctypes` to access NVIDIA C interfaces. Our code tends to be more concise, less duplicative and easier to read and write. It also allows better interoperability with other Python libraries.

**Performance**: Preliminary tests show little to no difference in performance, because the heavy lifting is done on the GPU anyway. Both libraries can saturate the GPU decoder. PNC uses more CPU than VPF as expected from Python vs. C++, but still negligible (less than 10% of Ryzen 3100 single core for 8K×4K HEVC).

**Resource Management**:
- In VPF, `Surface` given to user is not owned by the user. It will be overwritten by new frames which is counter-intuitive. `Picture` is not exposed to user at all - they are always mapped (post-processed and copied) to `Surface` so the picture can be ready for new frames. The latter is inefficient when only a subset of `Pictures` are needed (e.g., screenshots).
- VPF allocates the bare minimum of resources needed for most decoding tasks. PNC allows the user to specify the amount of resources to be allocated for advanced applications. Users own the resources and decide when and whether to deal with them.
- Managing resources is not painful: similar to `pycuda`, we shift the burden of managing host/device resources to the Python garbage collector. Resources (such as `Picture` and `Surface`) are automatically freed when the user drops the reference.

## Limitations

- **One consumer per `Decoder`.** A `Decoder`/`Player` instance serves one
  `frames()`, `screenshots()` or `screenshot()` call at a time. Starting
  another one, or calling `free()` / leaving the `with` block, cancels the
  one in progress: its generator simply ends. Use separate instances (from
  any threads) for concurrent decodes of the same or different files.
- **Mid-stream format changes change the frame size.** When a stream
  switches resolution, chroma format or bit depth, the decoder is recreated
  and later frames have the new size, so tensors from one `frames()` pass may
  differ in shape. Pass a fixed `target_size` if you need them uniform. A
  change of codec is not supported.
- **Damaged packets are dropped**, not fatal: decoding continues at the next
  decodable frame.
- **Timestamp-less elementary streams** (e.g. raw Annex-B `.h264`/`.hevc`)
  carry no pts. Timestamps are synthesized by counting frames at the
  bitstream's frame rate from 0, the duration is unknown, and every seek
  decodes from the start of the file. Mux into a container for anything long.
- **AVI and other DTS-only containers** have no presentation timestamps;
  frames come out evenly spaced but may be labelled one reorder delay early,
  and with B-frames the frames right around a keyframe can come out damaged
  after a seek.
- **MPEG-PS / VOB** stamps only some frames. Sequential decoding is exact;
  after a seek, frames near an unstamped keyframe can be labelled a few
  frames off. MP4, MKV/WebM and MPEG-TS are frame-exact.
- **FFmpeg's log is redirected process-wide** on import. Instead of going to
  stderr, FFmpeg's warnings and errors become records of the Python logger
  `nvidia_codec.ffmpeg`. As with any library logger nothing is printed unless
  your application configures `logging`; adjust or silence it there, or with
  `nvidia_codec.ffmpeg.libavutil.set_log_level()`.
- **Embedded cover art** (`attached_pic` streams) is skipped by `Player`
  and reported by `VideoTrack.attached_pic` from `parse()`.

## Roadmap

- [x] Decoding
- Color Conversion
  - Source Format: NV12, P016, YUV444, YUV444_16Bit
  - Target Format: planar RGB (uint8 or float, CHW), planar YUV 4:2:0 (uint8)
  - Color Ranges: MPEG (limited), JPEG (full)
  - Color Space: BT.601, BT.709, BT.2020 NCL, SMPTE 240M, FCC
- [x] Built-in cropping and scaling via NV decoder
- [x] Thread-friendly (one consumer per decoder; decoders are independent)
- [ ] Encoder
- [x] PyTorch integration

## Acknowledgements

- Many thanks to @rarzumanyan for all the help and explanations!
- The blog posts from [myMusing](https://mymusing.co/tag/color/) are very helpful.
