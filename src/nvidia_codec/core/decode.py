"""Low-level NVDEC decoder — thin wrapper around CUVID API.

This module provides the core decoding interface. It does NOT manage
threading or slot ownership; that is the caller's responsibility
(see nvidia_codec.utils.decode.Decoder for the higher-level interface).

Callbacks:
    pre_decode(pic_idx): Called before cuvidDecodePicture. The caller
        should block here if the picture slot is in use.
    post_decode(pic): Called when a decoded frame is ready for display
        (the "display callback"). pic is a Picture or None (EOS).
"""

from . import cuda
from .nvcuvid import *
from .. import CodecNotSupportedError
from ctypes import *
import operator
import weakref

import logging

log = logging.getLogger(__name__)

nvcuvid = cuda.load_library("libnvcuvid.so.1", "libnvcuvid.so")


def _integer(value, name):
    # Keep integer-like values (e.g. NumPy scalars), doing all arithmetic
    # in Python before assigning to the narrower fields in the C structs.
    if not isinstance(value, bool):
        try:
            return operator.index(value)
        except TypeError:
            pass
    raise ValueError(f"{name} must be an integer, got {value!r}")


def validate_num_pictures(value, minimum):
    """Validate the picture count before allocating decoder buffers."""
    count = _integer(value, "num_pictures")
    minimum = max(1, minimum)
    if not minimum <= count <= 32:
        raise ValueError(f"num_pictures must be between {minimum} and 32, got {count}")
    return count


def _full_rect(height, width):
    return {"left": 0, "top": 0, "right": width, "bottom": height}


def _checked_rect(name, rect, height, width):
    try:
        r = {key: _integer(rect[key], f"{name}.{key}")
             for key in ("left", "top", "right", "bottom")}
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{name} must supply left, top, right and bottom") from exc
    if not (0 <= r["left"] < r["right"] <= width
            and 0 <= r["top"] < r["bottom"] <= height):
        raise ValueError(f"{name} must be a nonempty rectangle inside {width}x{height}, got {r}")
    return r


def _checked_size(size):
    try:
        height, width = size
    except (TypeError, ValueError) as exc:
        raise ValueError("target_size must return (height, width)") from exc
    height = _integer(height, "target_size height")
    width = _integer(width, "target_size width")
    # SRECT uses signed shorts. Allow space for rounding an odd size up to even.
    if not (1 <= height <= 32766 and 1 <= width <= 32766):
        raise ValueError(f"target_size dimensions must be in [1, 32766], got {height}x{width}")
    return height, width


def _check_target_alignment(rect, width, surface_format):
    # With padding on either side, NVDEC rounds the x coordinates
    # down to whole 4-byte words. Full-width output has no such restriction.
    if rect["left"] != 0 or rect["right"] != width:
        step = 4 if surface_format in (cudaVideoSurfaceFormat.NV12, cudaVideoSurfaceFormat.YUV444) else 2
        if rect["left"] % step or rect["right"] % step:
            raise ValueError(f"target_rect left and right must be multiples of {step} "
                             "unless the rectangle spans the full width")
    if rect["top"] % 2 or rect["bottom"] % 2:
        raise ValueError("target_rect top and bottom must be even unless the rectangle spans the full height")


def _sequence_settings(vf):
    """Values used to configure decoding, cropping and colour conversion."""
    da = vf.display_area
    signal = vf.video_signal_description
    return {
        "codec": vf.codec,
        "coded_width": vf.coded_width,
        "coded_height": vf.coded_height,
        "display_area": (da.left, da.top, da.right, da.bottom),
        "chroma_format": vf.chroma_format,
        "bit_depth_luma_minus8": vf.bit_depth_luma_minus8,
        "progressive_sequence": vf.progressive_sequence,
        "matrix_coefficients": signal.matrix_coefficients,
        "video_full_range_flag": signal.video_full_range_flag,
    }


class Surface:
    """Post-processed decoded frame accessible as a CUDA array.

    Do not instantiate directly; use BaseDecoder.map(pic) instead.

    `width` / `height` are the true frame size. The mapped buffer itself is
    always even-sized (NVDEC cannot fill odd rectangles; see
    BaseDecoder.handleVideoSequence), so `__cuda_array_interface__` exposes
    the ALIGNED buffer — `aligned_height` x `aligned_width` — and consumers
    crop to height x width.
    """

    def __init__(self, decoder, index, params, stream, pts):
        self.decoder = decoder
        self.pts = pts

        self.params = CUVIDPROCPARAMS()
        memmove(byref(self.params), byref(params), sizeof(CUVIDPROCPARAMS))

        self.params.output_stream = stream

        self.c_devptr = c_ulonglong()
        self.c_pitch = c_uint()

        with cuda.Device(self.decoder.device):
            cuda.check(
                nvcuvid.cuvidMapVideoFrame64(
                    self.decoder.cuvid_decoder,
                    c_int(index),
                    byref(self.c_devptr),
                    byref(self.c_pitch),
                    byref(self.params),
                )
            )

    @property
    def format(self) -> cudaVideoSurfaceFormat:
        return self.decoder.surface_format

    @property
    def height(self):
        return self.decoder.target_height

    @property
    def width(self):
        return self.decoder.target_width

    @property
    def size(self):
        return {"width": self.width, "height": self.height}

    @property
    def aligned_height(self):
        return self.decoder.surface_height

    @property
    def aligned_width(self):
        return self.decoder.surface_width

    def free(self):
        if self.c_devptr and self.decoder.cuvid_decoder:
            with cuda.Device(self.decoder.device):
                cuda.check(
                    nvcuvid.cuvidUnmapVideoFrame64(
                        self.decoder.cuvid_decoder, self.c_devptr
                    )
                )
                self.c_devptr = c_ulonglong()

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass   # best-effort during finalization / shutdown

    @property
    def shape(self):
        return self.__cuda_array_interface__["shape"]

    @property
    def __cuda_array_interface__(self):
        format = self.format
        # Planes are stacked every `pitch * aligned_height` bytes. Semi-planar
        # 4:2:0: aligned_height luma rows, then aligned_height/2 rows of
        # interleaved U,V (aligned_width samples per row). Planar 4:4:4: three
        # planes of aligned_height rows each.
        ah, aw = self.aligned_height, self.aligned_width
        pitch = self.c_pitch.value
        if format == cudaVideoSurfaceFormat.NV12:
            shape = (ah // 2 * 3, aw)
            typestr = "|u1"
            strides = (pitch, 1)
        elif format == cudaVideoSurfaceFormat.P016:
            shape = (ah // 2 * 3, aw)
            typestr = "<u2"
            strides = (pitch, 2)
        elif format == cudaVideoSurfaceFormat.YUV444:
            shape = (3, ah, self.width)
            typestr = "|u1"
            strides = (pitch * ah, pitch, 1)
        elif format == cudaVideoSurfaceFormat.YUV444_16Bit:
            shape = (3, ah, self.width)
            typestr = "<u2"
            strides = (pitch * ah, pitch, 2)
        else:
            raise ValueError(f"unsupported format {format}")
        return {
            "shape": shape,
            "typestr": typestr,
            "strides": strides,
            "version": 3,
            "data": (self.c_devptr.value, False),
            # CAI v3 forbids stream 0; CUDA's stream 0 is the legacy
            # default stream, which the protocol spells as 1.
            "stream": self.params.output_stream or 1,
        }


class Picture:
    """Decoded frame before post-processing.

    A pure data object — index, proc params, pts. Deliberately holds NO
    reference to the decoder: the decoder tracks live Pictures in
    _slots/_recent, and a back-reference here would form a cycle that
    keeps the decoder (and its large NVDEC context) alive past the
    refcount-zero point, deferring cleanup to the cyclic GC. To turn a
    Picture into a Surface use Decoder.map(pic) (the decoder is always
    in scope where mapping happens).

    Slot ownership is managed by the caller via the pre_decode /
    post_decode callbacks.
    """

    def __init__(self, index, proc_params, pts):
        self.index = index
        self.params = proc_params
        self.pts = pts

    def free(self):
        """No-op. Slot ownership is managed by the caller."""
        pass


def decide_surface_format(
    chroma_format, bit_depth, supported_surface_formats, allow_high=False
):
    """Select the best surface format for the given video parameters.

    `allow_high` is a PREFERENCE: keep >8-bit sources at 16 bits when the
    decoder offers both. It is not a gate — some codec/depth combinations
    (10-bit AV1, 10-bit 4:4:4 HEVC) only offer 16-bit output, and then the
    16-bit format is returned regardless."""
    if chroma_format in [
        cudaVideoChromaFormat.YUV420,
        cudaVideoChromaFormat.MONOCHROME,
    ]:
        f = (
            cudaVideoSurfaceFormat.P016
            if bit_depth > 8 and allow_high
            else cudaVideoSurfaceFormat.NV12
        )
    elif chroma_format == cudaVideoChromaFormat.YUV444:
        f = (
            cudaVideoSurfaceFormat.YUV444_16Bit
            if bit_depth > 8 and allow_high
            else cudaVideoSurfaceFormat.YUV444
        )
    elif chroma_format == cudaVideoChromaFormat.YUV422:
        f = cudaVideoSurfaceFormat.NV12
    else:
        raise Exception(f"unexpected chroma format {chroma_format}")

    if f not in supported_surface_formats:
        # Same chroma layout at the other bit depth first, then anything.
        S = cudaVideoSurfaceFormat
        twin = {S.NV12: S.P016, S.P016: S.NV12,
                S.YUV444: S.YUV444_16Bit, S.YUV444_16Bit: S.YUV444}[f]
        for cand in (twin, S.NV12, S.P016, S.YUV444, S.YUV444_16Bit):
            if cand in supported_surface_formats:
                f = cand
                break
        else:
            raise Exception(
                f"No supported surface format (decoder offers {supported_surface_formats})")

    return f


class BaseDecoder:
    """NVDEC hardware decoder — thin wrapper around CUVID API.

    Threading and slot ownership are NOT managed here. Subclasses override
    pre_decode / post_decode to handle synchronization.
    """

    def catch_exception(self, func, return_on_error=0):
        # `func` is a bound method of self, and the wrapper records errors
        # on self.exception — both strong refs to self. The wrapper is
        # wrapped in a CFUNCTYPE and stored on self (self.handleXxxCallback),
        # so capturing self strongly here forms a self-cycle that makes the
        # decoder uncollectable by refcounting (only the cyclic GC can take
        # it — which under streaming load lags and balloons VRAM). Hold
        # self weakly instead; the callback only ever fires during a
        # send()/cuvidParseVideoData while a caller keeps the decoder
        # alive, so the weakref always resolves then. The None branch is
        # just belt-and-suspenders for a callback racing finalization.
        selfref = weakref.ref(self)
        fn = func.__func__
        def wrapper(*args, **kwargs):
            s = selfref()
            if s is None:
                return return_on_error
            try:
                return fn(s, *args, **kwargs)
            except BaseException as e:
                log.debug(f"callback exception logged {e}")
                s.exception = e
                log.debug(f"returning error code {return_on_error}")
                return return_on_error

        return wrapper

    def handleVideoSequence(self, pUserData, pVideoFormat):
        log.debug("sequence")
        vf = pVideoFormat.contents

        if self.cuvid_decoder:
            current = _sequence_settings(self.video_format)
            mismatches = [
                (key, current[key], value)
                for key, value in _sequence_settings(vf).items()
                if current[key] != value
            ]
            # A new SPS can require more reference pictures at the same size.
            allocated = self.decode_create_info.ulNumDecodeSurfaces
            if vf.min_num_decode_surfaces > allocated:
                mismatches.append(("decode_surfaces", allocated, vf.min_num_decode_surfaces))
            if not mismatches:
                return allocated
            diff = ", ".join(f"{k}: {old} -> {new}" for k, old, new in mismatches)
            if self.video_format.codec != vf.codec:
                # the parser itself is per-codec; nothing to recreate
                raise Exception(f"codec changed mid-stream: {diff}")
            # By the time the parser reports the new sequence it has already
            # displayed every picture of the old one, so the old decoder can
            # be replaced — once nobody is still using its pictures.
            log.info(f"sequence changed mid-stream ({diff}); recreating the decoder")
            self.before_reconfigure()
            with cuda.Device(self.device):
                cuda.check(nvcuvid.cuvidDestroyDecoder(self.cuvid_decoder))
            self.cuvid_decoder = CUvideodecoder()
        memmove(byref(self.video_format), byref(vf), sizeof(CUVIDEOFORMAT))

        caps = CUVIDDECODECAPS(
            eCodecType=vf.codec,
            eChromaFormat=vf.chroma_format,
            nBitDepthMinus8=vf.bit_depth_luma_minus8,
        )

        with cuda.Device(self.device):
            cuda.check(nvcuvid.cuvidGetDecoderCaps(byref(caps)))
        if caps.bIsSupported != 1:
            raise CodecNotSupportedError(
                f"Codec not supported: {cudaVideoCodec(vf.codec)}"
            )
        if not (caps.nMinWidth <= vf.coded_width <= caps.nMaxWidth
                and caps.nMinHeight <= vf.coded_height <= caps.nMaxHeight):
            raise CodecNotSupportedError(f"Unsupported coded size {vf.coded_width}x{vf.coded_height}")
        if ((vf.coded_width + 15) // 16) * ((vf.coded_height + 15) // 16) > caps.nMaxMBCount:
            raise CodecNotSupportedError("Too many macroblocks for this decoder")

        supported_surface_formats = []
        for surface_format in range(4):
            if caps.nOutputFormatMask & (1 << surface_format):
                supported_surface_formats.append(cudaVideoSurfaceFormat(surface_format))

        p = {
            "chroma_format": vf.chroma_format,
            "bit_depth": vf.bit_depth_luma_minus8 + 8,
            "supported_surface_formats": supported_surface_formats,
            "min_num_pictures": vf.min_num_decode_surfaces,
        }

        decision = {
            "num_pictures": p["min_num_pictures"] + 1,
            "num_surfaces": 1 + 1,
            "surface_format": decide_surface_format(
                p["chroma_format"], p["bit_depth"], p["supported_surface_formats"],
                allow_high=self.allow_high,
            ),
            "cropping": _full_rect,
            "target_size": lambda cropped_height, cropped_width: (
                cropped_height,
                cropped_width,
            ),
            "target_rect": _full_rect,
        }

        decision |= self.decide(p)
        num_pictures = validate_num_pictures(decision["num_pictures"], vf.min_num_decode_surfaces)
        num_surfaces = _integer(decision["num_surfaces"], "num_surfaces")
        if not 0 <= num_surfaces <= c_ulong(-1).value:
            raise ValueError("num_surfaces must fit in an unsigned long")
        if decision["surface_format"] not in supported_surface_formats:
            raise ValueError(f"Unsupported surface_format {decision['surface_format']}")

        # The picture size of THIS sequence, straight from the parser — not
        # self.height / self.width, which subclasses may answer from container
        # metadata while no decoder exists (as is the case right here).
        da = vf.display_area
        height, width = da.bottom - da.top, da.right - da.left
        c = _checked_rect("cropping", decision["cropping"](height, width), height, width)
        # NVDEC rounds the source origin down, even for planar 4:4:4.
        # On >8-bit input it can shift only the chroma when producing NV12.
        # Include any offset signalled by the sequence header. Odd crop
        # *sizes* are fine.
        left, top = da.left + c["left"], da.top + c["top"]
        x_step = 4 if (vf.bit_depth_luma_minus8
                       or vf.chroma_format == cudaVideoChromaFormat.YUV444) else 2
        if left % x_step or top % 2:
            raise ValueError("cropping origin in the coded frame must have left divisible by "
                             f"{x_step} and even top, got ({left}, {top})")
        src_width, src_height = c["right"] - c["left"], c["bottom"] - c["top"]
        target_height, target_width = _checked_size(decision["target_size"](src_height, src_width))
        tr = _checked_rect("target_rect", decision["target_rect"](target_height, target_width),
                           target_height, target_width)

        # NVDEC only fills even-sized rectangles: asked for an odd width or
        # height it leaves the last column / row black. So the surface is
        # always allocated on the next even size, and consumers crop back to
        # target_width x target_height (see Surface).
        even = lambda x: (x + 1) & ~1
        surface_width, surface_height = even(target_width), even(target_height)
        # Preserve 1:1 sampling on each unscaled axis independently.
        # Letterbox padding on the other axis does not change that ratio.
        if tr["left"] == 0 and tr["right"] == target_width:
            if src_width == target_width:
                src_width = surface_width
            tr["right"] = surface_width
        if tr["top"] == 0 and tr["bottom"] == target_height:
            if src_height == target_height:
                src_height = surface_height
            tr["bottom"] = surface_height
        _check_target_alignment(tr, surface_width, decision["surface_format"])

        display_area = SRECT(left=left, top=top, right=left + src_width, bottom=top + src_height)
        target_rect = SRECT(**tr)

        self.decode_create_info = CUVIDDECODECREATEINFO(
            ulWidth=vf.coded_width,
            ulHeight=vf.coded_height,
            ulNumDecodeSurfaces=num_pictures,
            CodecType=vf.codec,
            ChromaFormat=vf.chroma_format,
            ulCreationFlags=cudaVideoCreateFlags.PreferCUVID,
            bitDepthMinus8=vf.bit_depth_luma_minus8,
            ulIntraDecodeOnly=0,
            ulMaxWidth=vf.coded_width,
            ulMaxHeight=vf.coded_height,
            display_area=display_area,
            OutputFormat=decision["surface_format"],
            DeinterlaceMode=(
                cudaVideoDeinterlaceMode.Weave
                if vf.progressive_sequence
                else cudaVideoDeinterlaceMode.Adaptive
            ),
            ulTargetWidth=surface_width,
            ulTargetHeight=surface_height,
            ulNumOutputSurfaces=num_surfaces,
            vidLock=None,
            target_rect=target_rect,
            enableHistogram=0,
        )

        with cuda.Device(self.device):
            cuda.check(
                nvcuvid.cuvidCreateDecoder(
                    byref(self.cuvid_decoder), byref(self.decode_create_info)
                )
            )

        self._target_size = (target_width, target_height)
        log.debug("sequence successful")
        return num_pictures

    @property
    def codec(self):
        return self.decode_create_info.CodecType

    @property
    def height(self):
        return (
            self.video_format.display_area.bottom - self.video_format.display_area.top
        )

    @property
    def width(self):
        return (
            self.video_format.display_area.right - self.video_format.display_area.left
        )

    def _require_sequence(self):
        if self._target_size is None:
            raise RuntimeError(
                "output geometry is only known once the first packet has been decoded")

    @property
    def target_width(self):
        """Width of the frames this decoder outputs (after crop / scale)."""
        self._require_sequence()
        return self._target_size[0]

    @property
    def target_height(self):
        self._require_sequence()
        return self._target_size[1]

    @property
    def surface_width(self):
        """Width of the mapped NVDEC surface: target_width rounded up to even."""
        self._require_sequence()
        return self.decode_create_info.ulTargetWidth

    @property
    def surface_height(self):
        self._require_sequence()
        return self.decode_create_info.ulTargetHeight

    @property
    def surface_format(self):
        self._require_sequence()
        return self.decode_create_info.OutputFormat

    def pre_decode(self, idx):
        """NVDEC is reclaiming picture slot idx. After this returns,
        slot ownership is transferred back to NVDEC."""
        raise NotImplementedError

    def before_reconfigure(self):
        """The stream changed format and the NVDEC decoder is about to be
        destroyed and recreated. Must only return once no Picture or Surface
        of the current decoder is in use any more."""
        pass

    def post_decode(self, pic):
        """NVDEC is releasing picture slot for display.
        pic is a Picture or None (EOS)."""
        raise NotImplementedError

    def handlePictureDecode(self, pUserData, pPicParams):
        log.debug("decode")
        pp = pPicParams.contents
        log.debug(f"decode picture index: {pp.CurrPicIdx}")

        self.pre_decode(pp.CurrPicIdx)

        with cuda.Device(self.device):
            cuda.check(nvcuvid.cuvidDecodePicture(self.cuvid_decoder, byref(pp)))

        return 1

    def handlePictureDisplay(self, pUserData, pDispInfo):
        log.debug("display")
        if not bool(pDispInfo):
            self.post_decode(None)
            return 1
        di = pDispInfo.contents

        params = CUVIDPROCPARAMS(
            progressive_frame=di.progressive_frame,
            second_field=di.repeat_first_field + 1,
            top_field_first=di.top_field_first,
            unpaired_field=di.repeat_first_field < 0,
        )

        picture = Picture(di.picture_index, params, di.timestamp)
        self.post_decode(picture)
        return 1

    def map(self, pic, stream: int = 0):
        """Map a decoded Picture to a Surface (post-processed frame).
        Lives on the decoder (not Picture.map) so Picture needn't hold a
        decoder back-reference — see Picture's docstring."""
        return Surface(self, pic.index, pic.params, stream, pic.pts)

    def handleOperatingPoint(self, pUserData, pOPInfo):
        opi = pOPInfo.contents
        if opi.codec == cudaVideoCodec.AV1:
            if opi.av1.operating_points_cnt > 1:
                if self.operating_point >= opi.av1.operating_points_cnt:
                    self.operating_point = 0
                return self.operating_point | (1 << 10 if self.disp_all_layers else 0)
        return -1

    def __init__(
        self,
        codec: cudaVideoCodec,
        decide=lambda p: {},
        device=None,
        extradata=None,
        coded_width=0,
        coded_height=0,
        clock_rate=0,
        allow_high=False,
    ):
        """
        clock_rate: timestamp units per second (0 = NVDEC's default 10 MHz).
            The parser uses it to interpolate a timestamp for pictures whose
            packet was sent without one (pts None in send()).
        allow_high: prefer 16-bit output surfaces for >8-bit sources.
        """
        self.decide = decide
        self.allow_high = allow_high
        self._target_size = None   # (width, height), set by the sequence callback
        self.exception = None
        self.cuvid_parser = CUvideoparser()
        self.cuvid_decoder = CUvideodecoder()


        self.operating_point = 0
        self.disp_all_layers = False

        self.video_format = CUVIDEOFORMAT()

        self.handleVideoSequenceCallback = PFNVIDSEQUENCECALLBACK(
            self.catch_exception(self.handleVideoSequence)
        )
        self.handlePictureDecodeCallback = PFNVIDDECODECALLBACK(
            self.catch_exception(self.handlePictureDecode)
        )
        self.handlePictureDisplayCallback = PFNVIDDISPLAYCALLBACK(
            self.catch_exception(self.handlePictureDisplay)
        )
        self.handleOperatingPointCallback = PFNVIDOPPOINTCALLBACK(
            self.catch_exception(self.handleOperatingPoint, -1)
        )

        self.ext_video_info = None
        pExtVideoInfo = None
        if extradata is not None and len(extradata) > 0:
            self.ext_video_info = CUVIDEOFORMATEX()
            self.ext_video_info.format.codec = codec
            self.ext_video_info.format.coded_width = coded_width
            self.ext_video_info.format.coded_height = coded_height
            self.ext_video_info.format.chroma_format = 1
            copy_len = min(len(extradata), 1024)
            if copy_len < len(extradata):
                # Harmless where a bitstream filter also injects the headers
                # in-band (H.264 / HEVC / MPEG-4); it matters for VC-1.
                log.info(
                    f"extradata is {len(extradata)} bytes; only the first 1024 "
                    f"are passed to the parser (CUVIDEOFORMATEX limit)")
            memmove(self.ext_video_info.raw_seqhdr_data, extradata, copy_len)
            self.ext_video_info.format.seqhdr_data_length = copy_len
            pExtVideoInfo = pointer(self.ext_video_info)
            log.debug(
                f"Passing {copy_len} bytes of extradata to parser, size={coded_width}x{coded_height}"
            )

        p = CUVIDPARSERPARAMS(
            CodecType=codec,
            ulMaxNumDecodeSurfaces=0,
            ulClockRate=clock_rate,
            ulErrorThreshold=0,
            ulMaxDisplayDelay=0,
            pUserData=None,
            pfnSequenceCallback=self.handleVideoSequenceCallback,
            pfnDecodePicture=self.handlePictureDecodeCallback,
            pfnDisplayPicture=self.handlePictureDisplayCallback,
            pfnGetOperatingPoint=self.handleOperatingPointCallback,
            pExtVideoInfo=pExtVideoInfo,
        )

        self.device = cuda.get_current_device(device)

        caps = CUVIDDECODECAPS(
            eCodecType=codec, eChromaFormat=1, nBitDepthMinus8=0
        )
        with cuda.Device(self.device):
            cuda.check(nvcuvid.cuvidGetDecoderCaps(byref(caps)))
        if caps.bIsSupported != 1:
            raise CodecNotSupportedError(
                f"Codec not supported: {cudaVideoCodec(codec)}"
            )

        cuda.check(
            nvcuvid.cuvidCreateVideoParser(byref(self.cuvid_parser), byref(p))
        )

    def send(self, packet):
        """Send a compressed packet to the decoder.

        Calls self.pre_decode(idx) before each decode and
        self.post_decode(pic) for each displayed frame.

        Args:
            packet: (pts, data) tuple or None for end-of-stream. pts may be
                None when the container has no presentation timestamp for
                this packet; the parser then interpolates one (see
                clock_rate).
        """
        if not self.cuvid_parser:
            raise RuntimeError("decoder has been freed")
        if packet is None:
            p = CUVIDSOURCEDATAPACKET(
                flags=(
                    CUvideopacketflags.ENDOFSTREAM | CUvideopacketflags.NOTIFY_EOS
                ).value,
                payload_size=0,
                payload=None,
                timestamp=0,
            )
        else:
            pts, data = packet
            p = CUVIDSOURCEDATAPACKET(
                flags=CUvideopacketflags.TIMESTAMP.value if pts is not None else 0,
                payload_size=data.shape[0],
                payload=data.ctypes.data_as(POINTER(c_uint8)),
                timestamp=pts if pts is not None else 0,
            )
        # self.exception relays an error out of a ctypes callback (which
        # can't propagate through the C parser). Clear it as we consume
        # it: a retained exception keeps its __traceback__ alive, whose
        # frames reference self, pinning the decoder. Raise it WITHOUT
        # binding it to a local here — a `e = self.exception; raise e`
        # would put `e` in this frame, and the raised exception's
        # traceback includes this same frame → e ↔ frame cycle, defeating
        # the point. `try: raise self.exception finally: clear` keeps the
        # exception out of this frame's locals.
        self.exception = None
        try:
            with cuda.Device(self.device):
                cuda.check(nvcuvid.cuvidParseVideoData(self.cuvid_parser, byref(p)))
        except cuda.CUError:
            if self.exception is None:
                raise
            # else: a callback captured a more specific exception — it's
            # raised (and cleared) below in preference to the CUError.
        if self.exception is not None:
            try:
                raise self.exception
            finally:
                self.exception = None

    def free(self):
        # __del__ can call this during interpreter shutdown, by which
        # point module globals (nvcuvid, cuda, the ctypes types) may be
        # torn down to None — calling through them then raises
        # "NoneType is not callable". The OS reclaims the GPU context on
        # process exit regardless, so just bail if our entry points are
        # gone. (Now reachable because the decoder is refcount-collectable
        # — its self-reference cycles were removed — so __del__ actually
        # runs at shutdown instead of the object leaking.)
        if nvcuvid is None or cuda is None:
            return
        if getattr(self, 'cuvid_parser', None):
            cuda.check(nvcuvid.cuvidDestroyVideoParser(self.cuvid_parser))
            self.cuvid_parser = CUvideoparser()
        if getattr(self, 'cuvid_decoder', None):
            with cuda.Device(self.device):
                cuda.check(nvcuvid.cuvidDestroyDecoder(self.cuvid_decoder))
                self.cuvid_decoder = CUvideodecoder()

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass   # best-effort during finalization / shutdown

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.free()
