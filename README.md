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

### Inspect tracks without a GPU

`parse()` accepts a path or URL. Metadata inspection loads the FFmpeg
libraries and works without a CUDA driver. Importing `Player` or `Decoder`
loads the GPU bindings.

```python
from pathlib import Path
from nvidia_codec.utils import VideoTrack, parse

for track in parse(Path("clip.mp4")):
    if isinstance(track, VideoTrack) and not track.attached_pic:
        print(track.index, track.width, track.height, track.duration)
```

### Decode all frames

```python
from nvidia_codec.utils import Player
import torch

with Player('/path/to/video.mp4') as player:
    for pts, frame in player.frames(torch.uint8):
        if isinstance(frame, Exception):
            raise frame
        print(player.track.pts2time(pts), frame.shape)  # CUDA tensor in CHW format
```

`frames()` without `start` continues from the demuxer's current position; it
only begins at the first frame on a freshly opened player. After a
`screenshot()` or a previous `frames()` pass, pass `start=timedelta(0)` to
decode from the beginning again. To return to an exact frame, pass its
integer presentation timestamp as `start_pts`. This avoids rounding to
the nearest microsecond when converting to a `timedelta`.

### Decode planar 10-bit YUV

```python
from nvidia_codec.utils import Player
import torch

with Player("clip.mp4", allow_high=True) as player:
    for pts, frame in player.frames(torch.uint16, pixel_format="yuv420p10le"):
        if isinstance(frame, Exception):
            raise frame
        # One contiguous CUDA tensor. Copy to the CPU only for raw byte output.
        raw_bytes = frame.cpu().numpy().tobytes()
```

The flat tensor holds Y, U, then V. Each sample occupies the low 10 bits of
a little-endian 16-bit word (0–1023). Each chroma plane has half the luma
width and height, rounded up. The pixel format determines the dtype for
both planar YUV formats.

Use `allow_high=True` to preserve the source precision. If NVDEC reduces a
high-bit-depth source to 8 bits, `frames()` yields a `ValueError` for that
frame. For 8-bit sources, sample values are multiplied by four. Higher
precision samples are rounded to 10 bits. 4:4:4 chroma is averaged in 2×2 blocks.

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

### Sample a video

`screenshots(dtype, max_interval)` starts at the first visible frame. It
returns triples of display time, frame or conversion exception, and an
optional keyframe index time. To resume at that keyframe, convert its
index time back to track units with `track.time2pts(kts)` and pass
`start_kts`. The interval must be positive. Each gap is bounded by the
requested interval unless adjacent source frames are farther apart.
Sampling faster than the frame rate returns each available frame once.

### Advanced: crop, scale, and letterbox in hardware

NVDEC crops and scales the stored frame before color conversion and rotation.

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

Use integer dimensions and nonempty rectangles inside the input or output
frame. NVDEC rounds some misaligned rectangles silently, so the decoder
raises `ValueError` for unsupported coordinates.

- The crop origin in the coded frame must have an even top and an even left.
  For 4:4:4 or greater than 8-bit input, the left must be a multiple of four.
  The origin includes any crop specified by the stream itself.
- When a target rectangle leaves horizontal padding, both horizontal edges
  must be multiples of four for 8-bit surfaces or two for 16-bit surfaces.
  With vertical padding, both vertical edges must be even.
- Full-width and full-height output can still have odd dimensions.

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
float dtypes). Both `yuv420p` (8-bit) and `yuv420p10le` (10-bit) skip the
RGB conversion and preserve the source color range.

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
  any threads) for concurrent decodes. Tracks from one `parse()` call
  share a demuxer and file position. Open a new `Player` or call `parse()`
  separately for each independent consumer. Closing a decoder frees NVDEC
  resources. The input stays open while its tracks are referenced.
- **Mid-stream format changes change the frame size.** When a stream
  switches resolution, chroma format or bit depth, the decoder is recreated
  and later frames have the new size, so tensors from one `frames()` pass may
  differ in shape. Pass a fixed `target_size` if you need them uniform. A
  change of codec is not supported.
- **Damaged packets.** The bitstream filter drops individual invalid
  packets. Repeated failures or other FFmpeg errors can stop decoding.
- **Timestamp-less elementary streams** (e.g. raw Annex-B `.h264`/`.hevc`)
  carry no pts. Timestamps are synthesized by counting frames at the
  bitstream's frame rate from 0, the duration is unknown, and every seek
  decodes from the start of the file. Mux into a container for anything long.
- **AVI and MPEG-PS timestamps.** FFmpeg reconstructs missing presentation
  timestamps for reordered AVI and sparse MPEG-PS/VOB streams. Indexed
  AVI files retain their original frame spacing, including when a frame
  spans multiple clock ticks. H.264 and HEVC in AVI can require decoding
  from a much earlier IDR frame when the stream uses open GOPs.
  Seeking in MPEG-PS may require reading earlier packets to recover intact
  timestamps. Damaged streams or discontinuous clocks can still be inexact.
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
  - Target Format: planar RGB (uint8 or float, CHW), planar YUV 4:2:0 (8-bit or 10-bit)
  - Color Ranges: MPEG (limited), JPEG (full)
  - Color Space: BT.601, BT.709, BT.2020 NCL, SMPTE 240M, FCC
- [x] Built-in cropping and scaling via NV decoder
- [x] Thread-friendly (one consumer per decoder; decoders are independent)
- [ ] Encoder
- [x] PyTorch integration

## Acknowledgements

- Many thanks to @rarzumanyan for all the help and explanations!
- The blog posts from [myMusing](https://mymusing.co/tag/color/) are very helpful.
