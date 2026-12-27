"""Color space conversion utilities for decoded video surfaces.

This module handles conversion from YUV color spaces (as output by NVDEC)
to RGB format using PyTorch operations on the GPU.

Supported input formats:
    - NV12 (8-bit 4:2:0)
    - P016 (16-bit 4:2:0)
    - YUV444 (8-bit 4:4:4)
    - YUV444_16Bit (16-bit 4:4:4)

Supported color spaces (YCbCr matrices):
    - BT.470BG / SMPTE 170M (SD video, PAL/NTSC)
    - BT.709 (HD video)
    - BT.2020 NCL (UHD/4K video)
    - SMPTE 240M, FCC (legacy)

Supported color ranges:
    - MPEG (limited range: Y 16-235, UV 16-240)
    - JPEG (full range: 0-255)

Only the matrix and range are applied. Transfer characteristics and
primaries are NOT touched: HDR (PQ / HLG) material comes out as PQ / HLG
encoded BT.2020 RGB, not tone-mapped.

Odd frame sizes are supported: 4:2:0 chroma then covers ceil(w/2) x
ceil(h/2) samples and the last chroma row/column is shared by one luma
row/column instead of two.
"""
import torch
import torch.nn.functional as F
from ..ffmpeg.include.libavutil import AVColorRange, AVColorSpace
from ..core.cuviddec import cudaVideoSurfaceFormat
from ..core.decode import Surface

_SEMI_PLANAR = (cudaVideoSurfaceFormat.NV12, cudaVideoSurfaceFormat.P016)
_PLANAR = (cudaVideoSurfaceFormat.YUV444, cudaVideoSurfaceFormat.YUV444_16Bit)
_16BIT = (cudaVideoSurfaceFormat.P016, cudaVideoSurfaceFormat.YUV444_16Bit)

# (Kr, Kb) luma coefficients per matrix
_KR_KB = {
    AVColorSpace.BT470BG: (0.299, 0.114),
    AVColorSpace.SMPTE170M: (0.299, 0.114),
    AVColorSpace.BT709: (0.2126, 0.0722),
    AVColorSpace.BT2020_NCL: (0.2627, 0.0593),
    AVColorSpace.SMPTE240M: (0.212, 0.087),
    AVColorSpace.FCC: (0.30, 0.11),
}


def _planes(surface: Surface):
    """Y, U, V views of a mapped surface, cropped to the true frame size.
    For 4:2:0 formats U and V are (ceil(h/2), ceil(w/2)); for 4:4:4, (h, w)."""
    fmt = surface.format
    width, height = surface.width, surface.height
    YUV = torch.as_tensor(surface, device=f'cuda:{surface.decoder.device}')
    if fmt in _SEMI_PLANAR:
        ah = surface.aligned_height
        Y = YUV[:height, :width]
        UV = YUV[ah:, :]             # (ah/2, aligned_width): U,V interleaved
        return Y, UV[:, 0::2], UV[:, 1::2]
    if fmt in _PLANAR:
        return YUV[0, :height], YUV[1, :height], YUV[2, :height]
    raise ValueError(f'unsupported surface format {fmt}')


def _source_depth(surface: Surface):
    """Bit depth of the samples as the bitstream coded them."""
    return surface.decoder.video_format.bit_depth_luma_minus8 + 8


def _fill_padding(image, rect, value, step=1):
    """Set padding on owned output only. P016 hardware padding can round
    to 129 instead of neutral 128, and full range needs a black level of 0."""
    h, w = image.shape[-2:]
    if rect.left:
        image[..., :rect.left // step].fill_(value)
    if rect.right // step < w:
        image[..., rect.right // step:].fill_(value)
    if rect.top:
        image[..., :rect.top // step, :].fill_(value)
    if rect.bottom // step < h:
        image[..., rect.bottom // step:, :].fill_(value)


def to_yuv420p(surface: Surface, source_range=AVColorRange.MPEG, *, bit_depth=8):
    """Return a contiguous 1D planar 4:2:0 CUDA tensor in Y, U, V order.

    Each chroma plane has ceil(H/2)·ceil(W/2) samples. For yuv420p10le
    each sample occupies the low 10 bits of a uint16. Preserve the source
    range and use source_range to set the black level of letterbox padding.
    """
    if bit_depth not in (8, 10):
        raise ValueError("bit_depth must be 8 or 10")
    fmt = surface.format
    # NVDEC stores samples in the high bits of each surface element.
    shift = (16 if fmt in _16BIT else 8) - bit_depth
    if shift < 0 and _source_depth(surface) > 8:
        raise ValueError("NVDEC reduced the source to 8 bits. For yuv420p10le, "
                         "use allow_high=True on a GPU with 16-bit surface support.")
    Y, U, V = _planes(surface)
    dtype = torch.uint16 if bit_depth == 10 else torch.uint8
    scale = 1 << (bit_depth - 8)
    peak = (1 << bit_depth) - 1

    def quantize(p):
        if shift == 0:
            return p
        p = p.to(torch.int32)  # uint16 shifts are unavailable on CUDA
        if shift > 0:
            p.add_(1 << (shift - 1)).bitwise_right_shift_(shift).clamp_(max=peak)
        else:
            p.mul_(scale)
        return p.to(dtype)

    if fmt in _PLANAR:
        # Average 4:4:4 chroma before rounding, including partial edge blocks.
        def subsample(c):
            c = c.to(torch.float32)
            if shift:
                c.mul_(2.0 ** -shift)
            c = F.avg_pool2d(c[None, None], 2, ceil_mode=True, count_include_pad=False)[0, 0]
            return c.round_().clamp_(0, peak).to(dtype)
        U, V = subsample(U), subsample(V)
    else:
        U, V = quantize(U), quantize(V)
    Y = quantize(Y)
    # reshape(-1) copies the (pitch-strided) planes to contiguous.
    flat = torch.cat([Y.reshape(-1), U.reshape(-1), V.reshape(-1)])
    rect = surface.decoder.decode_create_info.target_rect
    if rect.left or rect.top or rect.right < surface.width or rect.bottom < surface.height:
        black = 0 if source_range == AVColorRange.JPEG else 16 * scale
        _fill_padding(flat[:Y.numel()].view_as(Y), rect, black)
        _fill_padding(flat[Y.numel():].view(2, *U.shape), rect, 128 * scale, step=2)
    return flat


def rotate_yuv420p(flat, width, height, quarter_turns):
    """Rotate a planar 4:2:0 buffer from to_yuv420p() counter-clockwise by
    quarter_turns * 90 degrees. `width` / `height` describe the input; an odd
    number of turns yields a height x width picture."""
    cw, ch = (width + 1) // 2, (height + 1) // 2
    y_end, u_end = width * height, width * height + cw * ch
    planes = (flat[:y_end].view(height, width),
              flat[y_end:u_end].view(ch, cw),
              flat[u_end:].view(ch, cw))
    return torch.cat([torch.rot90(p, quarter_turns, dims=(0, 1)).reshape(-1) for p in planes])


def convert(surface : Surface,
        source_space : AVColorSpace,
        source_range : AVColorRange,
        target_dtype : torch.dtype):
    """Convert a decoded YUV surface to an RGB tensor.

    Performs color space conversion from YUV to RGB on the GPU using PyTorch.
    The conversion accounts for the video's color space (color matrix) and
    color range (limited vs full range). 4:2:0 chroma is upsampled by sample
    replication.

    Args:
        surface: Decoded Surface object from the NVDEC decoder.
        source_space: Color space of the input (e.g., AVColorSpace.BT709).
        source_range: Color range of the input (AVColorRange.MPEG for limited,
            AVColorRange.JPEG for full range).
        target_dtype: PyTorch dtype for the output tensor:
            - torch.uint8: Output values in [0, 255], rounded to nearest
            - torch.float16 / float32 / float64: Output values in [0, 1]

    Returns:
        torch.Tensor of shape [3, H, W] representing RGB image on GPU.
        Channel order is R, G, B. Values are clamped to valid range; nominal
        white maps to exactly 255 / 1.0.

    Raises:
        ValueError: If surface format, color space, color range, or target
            dtype is unsupported.
    """
    if target_dtype != torch.uint8 and not target_dtype.is_floating_point:
        raise ValueError(f'unsupported target dtype {target_dtype}')
    if source_space not in _KR_KB:
        raise ValueError(f"Unsupported color space {source_space}")
    kr, kb = _KR_KB[source_space]
    kg = 1 - kr - kb

    width, height = surface.width, surface.height
    fmt = surface.format
    Y, U, V = _planes(surface)

    # Scale of the stored samples. 8-bit surfaces hold plain 8-bit codes.
    # 16-bit surfaces hold the n-bit code MSB-aligned (code << (16 - n)), so
    # limited-range levels (which scale with 2^(n-8)) land on exact multiples
    # of 256 whatever n is, while the full-range maximum depends on n.
    if fmt in _16BIT:
        n = max(_source_depth(surface), 9)
        unit, peak, mid = 256.0, float(((1 << n) - 1) << (16 - n)), 32768.0
    else:
        unit, peak, mid = 1.0, 255.0, 128.0

    if source_range == AVColorRange.MPEG:
        y = (Y.to(torch.float32) - 16 * unit) / (219 * unit)
        u = (U.to(torch.float32) - 128 * unit) / (224 * unit)
        v = (V.to(torch.float32) - 128 * unit) / (224 * unit)
    elif source_range == AVColorRange.JPEG:
        y = Y.to(torch.float32) / peak
        u = (U.to(torch.float32) - mid) / peak
        v = (V.to(torch.float32) - mid) / peak
    else:
        raise ValueError(f'unsupported source range {source_range}')

    if fmt in _SEMI_PLANAR:
        # chroma is subsampled: replicate 2x2, crop the overhang of odd sizes
        u = u.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)[:height, :width]
        v = v.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)[:height, :width]

    rgb = torch.stack((
        y + (2 * (1 - kr)) * v,
        y - (2 * kb * (1 - kb) / kg) * u - (2 * kr * (1 - kr) / kg) * v,
        y + (2 * (1 - kb)) * u,
    ))

    _fill_padding(rgb, surface.decoder.decode_create_info.target_rect, 0)
    if target_dtype == torch.uint8:
        return rgb.mul_(255).round_().clamp_(0, 255).to(torch.uint8)
    return rgb.clamp_(0, 1).to(target_dtype)
