"""GPU-accelerated video decoding using NVIDIA NVDEC."""

import collections
from contextlib import contextmanager
from ctypes import string_at
from datetime import timedelta
from fractions import Fraction
import numpy as np
from queue import Queue, ShutDown
import sys
import threading
import weakref

from ..ffmpeg.libavcodec import BSFContext
from ..ffmpeg.libavformat import FormatContext, AVCodecID
from ..ffmpeg.include.libavcodec import AV_PKT_FLAG_DISCARD, AV_PKT_FLAG_KEY
from ..ffmpeg.include.libavutil import (
    AV_NOPTS_VALUE,
    AVColorRange,
    AVColorSpace,
)
from .compat import av2cuda, extract_stream_ptr
from ._extradata import _has_idr
from ..core.decode import BaseDecoder, validate_num_pictures
from ..ffmpeg.common import AVException
from .color import convert, rotate_yuv420p, to_yuv420p
from .. import NoFrameError

import torch
import logging


log = logging.getLogger(__name__)


class _Held:
    """The newest decoded picture, kept UNCONVERTED until it is actually needed.

    "The frame on screen at time T" is the last picture with pts <= T, which
    is only known once a later picture shows up — so the walk towards T has
    to hang on to a running candidate. Converting every candidate would cost
    a full colour conversion per decoded frame; locking the candidate's slot
    (as this used to) self-deadlocks the decoding thread as soon as NVDEC
    wants that very slot back. Instead the picture is merely remembered, and
    a reclaim hook converts it (`make(pic)`) at the last possible moment:
    from pre_decode, right before NVDEC overwrites the slot.

    Single-threaded by construction: set/take/clear and the hook all run on
    the thread that is driving the decoder.
    """

    def __init__(self, decoder, make):
        self._decoder = decoder
        self._make = make
        self._pic = None
        self._value = None
        self._has = False

    def __bool__(self):
        return self._has

    def set(self, pic):
        self.clear()
        self._pic = pic
        self._has = True
        self._decoder._reclaim_hooks[pic.index] = self._materialise

    def _materialise(self):
        pic, self._pic = self._pic, None
        self._decoder._reclaim_hooks.pop(pic.index, None)
        self._value = self._make(pic)

    def take(self):
        """make(pic) for the held picture, or None if nothing is held."""
        if not self._has:
            return None
        if self._pic is not None:
            self._materialise()
        try:
            return self._value
        finally:
            self.clear()

    def clear(self):
        if self._pic is not None:
            self._decoder._reclaim_hooks.pop(self._pic.index, None)
        self._pic = None
        self._value = None
        self._has = False


class Decoder(BaseDecoder):
    """GPU-accelerated decoder for a single VideoTrack.

    Subclasses BaseDecoder to add threading, synchronization, and
    high-level decode methods (screenshot, screenshots).

    frames() and screenshots() each use one worker. Only that worker touches
    the decoder and maps pictures. A bounded queue carries independent CUDA
    tensors to the consumer. Starting another operation or closing the decoder
    cancels and joins the worker before accessing NVDEC.

    Args:
        num_pictures: Callable(min_pics) -> int, returns the total number of
            picture slots (must be >= min_pics and <= 32). Higher values keep
            more decoded pictures available for nearby accurate screenshots.
            Default: lambda min_pics: min_pics + 4.
        allow_high: Prefer 16-bit surfaces (P016 / YUV444_16Bit) for >8-bit
            sources instead of letting NVDEC round them to 8 bits. Sources
            for which the GPU only offers 16-bit output (10-bit AV1, 10-bit
            4:4:4 HEVC) use it regardless. Both paths produce the same RGB
            range; the 16-bit one keeps the extra precision for float dtypes.
        autorotate: Apply the container's display rotation (track.rotation,
            multiples of 90 degrees) to every frame, so footage stored
            sideways comes out upright. Off by default: a quarter turn swaps
            the output's width and height — see output_width / output_height.
            cropping / target_size / target_rect always refer to the frame
            as stored, before rotation.

    A stream that changes resolution, chroma format or bit depth part-way
    (concatenated recordings, adaptive streams) is followed: the NVDEC
    decoder is recreated at the switch and the frames that come after have
    the new size (target_size etc. are re-evaluated for it).
    """

    def __init__(
        self,
        track,
        num_pictures=lambda min_pics: min_pics + 4,
        target_size=None,
        cropping=None,
        target_rect=None,
        device=None,
        allow_high=False,
        autorotate=False,
    ):
        self.track = track
        self._operation_lock = threading.Lock()
        self._decoding_thread = None
        self._display_callback = None
        self._discard_pts = set()
        self._surface_stream = None
        self._surface_read = None
        self._slots = {}  # slot_idx -> Picture, tracks what's in each decode buffer
        self._recent = collections.deque()  # recent frames in display order, reset on seek
        self._reclaim_hooks = {}  # slot_idx -> callable run just before NVDEC reuses the slot
        self._worker = None  # (thread, queue) of the running frames()/screenshots() producer
        self._container_has_pts = track.fc.format_name == "mpeg"
        self._avi_open_gop = False
        self._prefetched = None  # packet already read while locating a seek target
        # VP8 / VP9 never reorder: a frame is displayed while its own packet
        # is being fed. NVDEC's timestamp queue, however, counts one entry per
        # DECODED picture, so every hidden (alt-ref) frame — packed into a
        # superframe with a visible one — makes the visible frame come out
        # with the previous timestamp and leaves all later frames one behind
        # until the next keyframe. For these codecs the display timestamp is
        # therefore taken from the packet in flight (see post_decode).
        self._pts_from_packet = track.codec_id in (AVCodecID.VP8, AVCodecID.VP9)
        self._cur_pts = None  # pts of the packet currently inside send()
        self._last_key = None
        self._landing_key = None  # first key packet following a seek
        self._seeking = False

        # Everything that may need to probe the stream is resolved HERE, on the
        # caller's thread and before any packet is read: colour tags (MP4
        # without a colr atom only has them in the bitstream), extradata and
        # frame size. Doing it lazily from a decode callback would race the
        # producer thread, and doing it after the BSF copied codecpar would
        # leave the BSF without the probed extradata.
        self._track_space = track.color_space()
        self._track_range = track.color_range(AVColorRange.MPEG)
        # In elementary and MPEG streams all tags come from the bitstream.
        # A probe may already be reporting the *next* sequence's tags.
        self._bitstream_color = track.fc.format_name in ("h264", "hevc", "mpegts", "mpeg")

        # Display rotation, applied to the output only on request: a quarter
        # turn swaps width and height, which callers sizing buffers from the
        # track's dimensions must opt into.
        self._rot_k = 0
        if autorotate:
            quarter_turns = round(track.rotation / 90)
            if abs(track.rotation - 90 * quarter_turns) < 0.5:
                self._rot_k = quarter_turns % 4
            else:
                log.warning(f"display rotation of {track.rotation} degrees is not a "
                            f"multiple of 90; frames are left as stored")
        extradata = track.extradata
        coded_width, coded_height = track.width, track.height

        # Timestamp units per second, when that is a whole number: lets the
        # NVDEC parser interpolate a pts for packets the container left
        # without one (see _pump).
        tb = track._time_base
        self._clock_rate = tb.denominator if tb.numerator == 1 and tb.denominator < 2**31 else 0

        codec_id = track.codec_id
        if codec_id == AVCodecID.HEVC:
            f = "hevc_mp4toannexb,dump_extra"
        elif codec_id == AVCodecID.H264:
            f = "h264_mp4toannexb,dump_extra"
        elif codec_id == AVCodecID.MPEG4:
            f = "dump_extra"
        else:
            f = None

        self.bsf = BSFContext(f, track.stream.codecpar.contents, track.stream.time_base)

        # BaseDecoder stores this as self.decide and calls it from the
        # sequence callback. Capture self weakly: a strong capture here
        # plus that storage is another self-cycle that would keep the
        # decoder uncollectable by refcounting (same reasoning as the
        # ctypes callbacks). decide only runs during decode, while self
        # is alive, so the weakref always resolves.
        selfref = weakref.ref(self)
        def decide(p):
            s = selfref()
            minimum = p["min_num_pictures"]
            num_pics = validate_num_pictures(num_pictures(minimum), minimum)
            s._sequence_color()
            s._recent = collections.deque(maxlen=num_pics)
            d = {
                "num_pictures": num_pics,
                "num_surfaces": 1,
            }
            if target_size is not None:
                d["target_size"] = target_size
            if cropping is not None:
                d["cropping"] = cropping
            if target_rect is not None:
                d["target_rect"] = target_rect
            return d

        super().__init__(
            av2cuda(codec_id),
            decide=decide,
            device=torch.cuda.current_device() if device is None else device,
            extradata=extradata,
            coded_width=coded_width,
            coded_height=coded_height,
            clock_rate=self._clock_rate,
            allow_high=allow_high,
        )

    @property
    def duration(self):
        """Track duration as a timedelta, or None if the container doesn't say."""
        return self.track.duration

    @property
    def output_width(self):
        """Width of the decoded frames: target_width,
        or target_height if autorotate turns them by a quarter."""
        return self.target_height if self._rot_k % 2 else self.target_width

    @property
    def output_height(self):
        return self.target_width if self._rot_k % 2 else self.target_height

    def _sequence_color(self):
        """Choose tags for this sequence, before applying any crop or resize."""
        vf = self.video_format
        da = vf.display_area
        space = self._track_space
        color_range = self._track_range
        # H.264/HEVC VUI can change within a stream. Some other parsers
        # synthesize values even when no matrix was signalled (e.g. MPEG-4).
        if self.track.codec_id in (AVCodecID.H264, AVCodecID.HEVC):
            signal = vf.video_signal_description
            if self._bitstream_color or signal.matrix_coefficients != AVColorSpace.UNSPECIFIED:
                space = AVColorSpace(signal.matrix_coefficients)
            if signal.video_full_range_flag:
                color_range = AVColorRange.JPEG
            elif self._bitstream_color or signal.matrix_coefficients != AVColorSpace.UNSPECIFIED:
                color_range = AVColorRange.MPEG
        if space == AVColorSpace.UNSPECIFIED:
            hd = da.right - da.left >= 1280 or da.bottom - da.top > 576
            space = AVColorSpace.BT709 if hd else AVColorSpace.BT470BG
        self._color_space = space
        self._color_range = color_range

    def before_reconfigure(self):
        """Rescue a pending candidate before NVDEC replaces its buffers."""
        for hook in list(self._reclaim_hooks.values()):
            hook()
        self._finish_surface_reads()
        self._slots.clear()
        self._recent.clear()

    @property
    def width(self):
        """Display width. Before the first packet is decoded NVDEC hasn't
        seen a sequence header yet; the container's value is reported."""
        return super().width if self.cuvid_decoder else self.track.width

    @property
    def height(self):
        return super().height if self.cuvid_decoder else self.track.height

    def pre_decode(self, idx):
        """Rescue a pending candidate before NVDEC overwrites its slot."""
        hook = self._reclaim_hooks.pop(idx, None)
        if hook is not None:
            hook()
        self._slots.pop(idx, None)

    # ---- producer-thread lifecycle -------------------------------------

    @contextmanager
    def _operation(self):
        # A callback can run on either the synchronous caller or the worker.
        # Never destroy or re-enter the parser while it is invoking Python.
        if self._decoding_thread is threading.current_thread():
            raise RuntimeError("cannot re-enter the decoder from its callback")
        with self._operation_lock:
            yield

    def _stop_worker(self):
        if self._worker is None:
            return
        thread, q = self._worker
        q.shutdown(immediate=True)
        thread.join()
        self._worker = None

    def _begin(self):
        if not self.cuvid_parser:
            raise RuntimeError("decoder has been freed")
        self._stop_worker()

    def _stream(self, produce, args, queue_size):
        """Relay results and errors from a single producer. Shutdown also
        wakes a producer blocked on a full queue or a consumer waiting for EOF."""
        q = Queue(maxsize=queue_size)

        def run():
            self._decoding_thread = threading.current_thread()
            try:
                produce(q, *args)
            except BaseException as exc:
                try:
                    q.put(exc)
                except ShutDown:
                    pass
            finally:
                self._decoding_thread = None
                q.shutdown()

        with self._operation():
            self._begin()
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            worker = self._worker = (thread, q)
        try:
            while True:
                try:
                    item = q.get()
                except ShutDown:
                    return
                if isinstance(item, BaseException):
                    try:
                        raise item from None
                    finally:
                        # Its traceback includes this frame and the decoder.
                        del item
                pts, frame, tag, event = item
                if event is not None:
                    event.synchronize()
                    # The tensor was allocated on the producer's stream. Its
                    # storage must also outlive work on the consumer's stream.
                    frame.record_stream(torch.cuda.current_stream(self.device))
                yield pts, frame, tag
        finally:
            # At interpreter shutdown daemon threads may already be frozen.
            # A callback in the new operation may drop the old iterator
            # while already holding the lock. A cancelled worker needs no
            # further cleanup. Recheck under the lock for concurrent callers.
            if sys is not None and not sys.is_finalizing() and self._worker is worker:
                q.shutdown(immediate=True)
                if thread is not threading.current_thread():
                    with self._operation_lock:
                        if self._worker is worker:
                            self._stop_worker()

    def _enqueue(self, q, result, tag=None):
        pts, frame = result
        event = None
        if not isinstance(frame, Exception):
            event = torch.cuda.Event()
            event.record(stream=torch.cuda.current_stream(self.device))
        try:
            q.put((pts, frame, tag, event))
        except ShutDown:
            # Let NVDEC finish the current packet before _feed stops it.
            pass

    def free(self):
        """Cancel any producer before destroying the decoder and parser."""
        if sys is None or sys.is_finalizing() or not hasattr(self, "_operation_lock"):
            return
        with self._operation():
            self._stop_worker()
            self._finish_surface_reads()
            self._recent.clear()
            self._slots.clear()
            super().free()

    def post_decode(self, pic):
        """Track displayed pictures. Decode edit-list preroll for references,
        but never offer it as a frame or a cached screenshot."""
        if pic is not None:
            if self._pts_from_packet and self._cur_pts is not None:
                pic.pts = self._cur_pts
            if pic.pts in self._discard_pts:
                self._discard_pts.remove(pic.pts)
                return
            # An open GOP can emit leading pictures which need references
            # before our seek point. Neither display nor cache those.
            if self._landing_key is not None and pic.pts < self._landing_key[0]:
                return
            self._slots[pic.index] = pic
            self._recent.append(pic)
        if self._display_callback is not None:
            self._display_callback(pic)

    def _recent_at(self, target_pts):
        """Return the exact cached picture on screen, if its slot survives.

        A surviving older reference picture cannot stand in for a B-frame
        whose slot has already been reused.
        """
        if self._recent and self._recent[-1].pts >= target_pts:
            for pic in reversed(self._recent):
                if pic.pts <= target_pts:
                    return pic if self._slots.get(pic.index) is pic else None
        return None

    def with_callbacks(self, func, post_decode=None):
        """Run func with a temporary display callback after slot tracking."""
        saved = self._display_callback
        if post_decode is not None:
            self._display_callback = post_decode
        try:
            return func()
        finally:
            self._display_callback = saved

    def _seek_to_keyframe(self, kts):
        """Seek to a keyframe by its DTS. Flushes NVDEC parser, resets state.

        `kts` is the keyframe's DECODE timestamp (as returned by
        `_keyframe_before` / `_keyframe_after`). After the seek the
        first packet `_pump` reads will be the keyframe's packet;
        the corresponding decoded Picture's `pts` may differ from
        `kts` by up to `codecpar.video_delay` frames (B-frame reorder).
        """
        self._prefetched = None
        if self.track.fc.format_name == "mpeg":
            self._seek_program_stream(kts, by_dts=True)
        else:
            self.track.fc.seek_file(self.track.stream, kts, min_ts=kts, max_ts=kts)
        self._flush_after_seek()

    def _flush_after_seek(self):
        """The demuxer was repositioned: drop what NVDEC still holds."""
        self.with_callbacks(lambda: self.send(None), post_decode=lambda pic: None)
        self._recent.clear()
        self._slots.clear()
        self._discard_pts.clear()
        self._last_key = self._landing_key = None
        self._seeking = True

    def _rewind(self):
        """Position the demuxer on the first packet; flush NVDEC, reset state."""
        fc = self.track.fc
        try:
            if not self.track.timestamped:
                fc.seek_start()
            else:
                # A timestamp seek alone can land after the initial keyframe.
                self._native_seek_to_keyframe(self.track._start_time)
        except AVException:
            try:
                fc.seek_start()
            except AVException:
                pass    # unseekable input: carry on from wherever it is
        self._flush_after_seek()

    def _seek_before_pts(self, target_pts):
        """Seek so the next packet is the keyframe with pts <= target_pts, using the
        demuxer's NATIVE backward seek (avformat_seek_file -> read_seek), then flush
        NVDEC and reset state (same teardown as _seek_to_keyframe).

        Why not _keyframe_before() + _seek_to_keyframe()? That reads the IN-MEMORY
        index_entries, which avformat_find_stream_info seeds with a few near-t0 entries
        at open. For a far target, index_get_entry_from_timestamp() then returns that
        STALE near-start keyframe (not None) -> we seek to ~BOF and decode-walk the whole
        file (e.g. 160s to reach a 2835s offset). The native seek instead triggers the
        demuxer's read_seek: for MKV that LAZILY parses the on-disk Cues that probing left
        unloaded (an O(1) index seek, exactly what `ffmpeg -ss` does); index-less
        containers fall back to avformat's generic byte-bisection. Either way: no full
        packet/frame traversal. Only if avformat cannot seek the container at all do we
        fall back to the in-memory-index path (then BOF)."""
        try:
            if self.track.timestamped:
                self._native_seek_to_keyframe(target_pts)
            else:
                # Raw elementary stream: the demuxer has no notion of time, so
                # the only position it can find reliably is the beginning.
                # The NVDEC parser restarts its frame count from there too.
                self.track.fc.seek_start()
        except AVException:
            kts = self._keyframe_before(target_pts)
            if kts is None:
                kts = self._keyframe_after(0)
            if kts is not None:
                return self._seek_to_keyframe(kts)
        self._flush_after_seek()

    def _seek_program_stream(self, target, by_dts=False):
        """MPEG-PS seeks can land mid-PES. FFmpeg stamps the fragment
        with the next picture's timestamp and may misdate that picture
        too. Look for a keyframe with intact preceding packets, then replay
        the same window up to it, retaining only the selected packet.
        """
        fc, stream = self.track.fc, self.track.stream
        window = max(1, int(Fraction(1, 2) / self.track._time_base))

        def position(start):
            if start <= self.track._start_time:
                fc.seek_start()
            else:
                fc.seek_file(stream, start, max_ts=start)

        while True:
            start = target - window
            try:
                position(start)
            except AVException:
                break
            at_start = start <= self.track._start_time
            best = None
            anchors = 0
            for i, pkt in enumerate(fc.read_packets(stream)):
                if pkt.av.dts > target:
                    break
                # A single PES may cover many pictures. While genpts is
                # interpolating from the partial PES, even a keyframe far
                # into it can have a plausible but wrong timestamp. Wait
                # for two subsequent PES boundaries to restore the clock.
                if not at_start and anchors < 2:
                    if i and pkt.av.pos >= 0:
                        anchors += 1
                    continue
                stamp = pkt.av.dts if by_dts else pkt.av.pts
                if pkt.av.flags & AV_PKT_FLAG_KEY and AV_NOPTS_VALUE < stamp <= target:
                    best = i
            if best is not None:
                position(start)
                for i, pkt in enumerate(fc.read_packets(stream)):
                    if i == best:
                        self._prefetched = pkt
                        return
                break
            if at_start:
                break
            window *= 2
        fc.seek_start()

    def _native_seek_to_keyframe(self, target_pts, max_windows=24):
        """Position the demuxer on the last keyframe that is displayed at or
        before target_pts. Raises AVException if the container cannot seek at
        all (the caller falls back to the in-memory index).

        avformat_seek_file(max_ts=target) positions on the last packet with
        dts <= target. Indexed containers (MP4 / MKV) snap that to a keyframe,
        and the landing packet is simply confirmed. Index-less ones (MPEG-TS /
        M2TS / MPEG-PS) bisect on dts with no notion of keyframes ("FIXME
        keyframe?" in mpegts.c) and land mid-GOP — NVDEC would then discard
        everything up to the NEXT keyframe and the frame handed back would be
        up to a GOP late. (ffmpeg's CLI papers over this with a fixed 3/23 s
        dts heuristic.) The landing packet can also BE a keyframe and still be
        wrong: with B-frames a keyframe's dts precedes its pts, so for a
        target inside that window the frame on screen belongs to the GOP
        before.

        In both cases the right keyframe lies earlier in the file, at an
        unknown distance. It is found by reading — not decoding — backwards in
        growing windows: seek a little earlier, scan the packets up to where
        the previous window began, and remember the last qualifying keyframe
        seen. One landing exactly on that keyframe's dts finishes the job.
        (Hoping to land on a keyframe by stepping back blindly, as this used
        to, almost never works and degenerated into decoding from the start
        of the file on every seek.)
        """
        fc, stream = self.track.fc, self.track.stream
        tb = self.track._time_base
        lowest = -(2**63)
        self._prefetched = None
        if fc.format_name == "mpeg":
            return self._seek_program_stream(target_pts)

        def seek_start():
            if fc.format_name == "avi":
                # A byte seek skips the AVI header and can lose the first GOP.
                fc.seek_file(stream, stream.start_time, max_ts=stream.start_time)
            else:
                fc.seek_start()

        def qualifies(pkt):
            pts, dts = pkt.av.pts, pkt.av.dts
            if pts != AV_NOPTS_VALUE and dts != AV_NOPTS_VALUE and pts != dts:
                self._container_has_pts = True
            if not pkt.av.flags & AV_PKT_FLAG_KEY or pkt.av.size <= 0 or not pkt.av.data:
                return False
            if fc.format_name == "avi" and self.track.codec_id in (AVCodecID.H264, AVCodecID.HEVC):
                # AVI genpts cannot tell how many pictures precede a
                # recovery point in display order. Only IDRs can safely
                # start a decode at the indexed timestamp.
                if not _has_idr(string_at(pkt.av.data, pkt.av.size), self.track.extradata,
                                self.track.codec_id == AVCodecID.HEVC):
                    self._avi_open_gop = True
                    return False
            if pts != AV_NOPTS_VALUE:
                return pts <= target_pts
            # Accept unstamped keyframes only on DTS-only streams.
            return not self._container_has_pts

        fc.seek_file(stream, target_pts, min_ts=lowest, max_ts=target_pts)
        first = next(fc.read_packets(stream), None)
        if first is None or qualifies(first) or first.av.dts == AV_NOPTS_VALUE:
            # Reuse the landing packet. A second seek can land differently
            # now that the demuxer has extended its in-memory index.
            self._prefetched = first
            return

        scanned_from = first.av.dts          # packets from here on are known not to qualify
        window = max(1, int(Fraction(1, 2) / tb))     # start with half a second
        best = None
        for _ in range(max_windows):
            at_start = False
            window_target = scanned_from - window
            try:
                fc.seek_file(stream, window_target, max_ts=window_target)
            except AVException:
                seek_start()              # the window reaches past the first packet
                at_start = True
            window_start = None
            for pkt in fc.read_packets(stream):
                dts = pkt.av.dts
                if dts == AV_NOPTS_VALUE:
                    continue
                if window_start is None:
                    window_start = dts
                if dts >= scanned_from:
                    break
                if qualifies(pkt):
                    best = dts               # keep the LAST one in the window
            if best is not None or at_start or window_start is None or window_start >= scanned_from:
                break
            scanned_from = window_start
            window *= 2

        if best is None:
            seek_start()
        elif "mp4" in fc.format_name:
            # A backward seek can skip an extra GOP in MP4.
            fc.seek_file(stream, best, min_ts=best, max_ts=best)
        else:
            fc.seek_file(stream, best, max_ts=best)

    def _finish_surface_reads(self):
        if self._surface_read is not None:
            self._surface_read.synchronize()
            self._surface_read = self._surface_stream = None

    def _map_and_convert(self, pic, dtype, pixel_format='rgb'):
        """Copy a picture out of NVDEC while its slot is still valid."""
        try:
            stream = torch.cuda.current_stream(self.device)
            # NVDEC reuses one output surface. Unmapping it does not wait
            # for PyTorch's asynchronous reads. Order the next map after
            # them even if the caller switched streams between screenshots.
            if self._surface_read is None:
                self._surface_read = torch.cuda.Event()
            elif self._surface_stream != stream:
                stream.wait_event(self._surface_read)
            surface = self.map(pic, extract_stream_ptr(stream))
            try:
                if pixel_format in ('yuv420p', 'yuv420p10le'):
                    depth = 10 if pixel_format == 'yuv420p10le' else 8
                    frame = to_yuv420p(surface, self._color_range, bit_depth=depth)
                    if self._rot_k:
                        frame = rotate_yuv420p(frame, surface.width, surface.height, self._rot_k)
                else:
                    frame = convert(surface, self._color_space, self._color_range, dtype)
                    if self._rot_k:
                        frame = torch.rot90(frame, self._rot_k, dims=(1, 2))
            finally:
                try:
                    self._surface_read.record(stream)
                    self._surface_stream = stream
                finally:
                    surface.free()
        except Exception as exc:
            return pic.pts, exc
        return pic.pts, frame

    @staticmethod
    def _validate_dtype(dtype):
        if not isinstance(dtype, torch.dtype) or not (dtype == torch.uint8 or dtype.is_floating_point):
            raise ValueError(f"unsupported dtype {dtype} for rgb output")

    def screenshot(self, target: timedelta, dtype: torch.dtype, accurate: bool = False):
        """Extract a frame at the specified timestamp. Synchronous (no thread).

        accurate=False returns the keyframe at or before `target` (fast);
        accurate=True decodes forward to the frame actually on screen at
        `target`. A target past the end yields the last frame.

        Returns (timedelta, frame). Raises NoFrameError if nothing could be
        decoded there, or the conversion's own error (e.g. ValueError for an
        unsupported colour matrix).
        """
        self._validate_dtype(dtype)
        with self._operation():
            self._begin()
            self._decoding_thread = threading.current_thread()
            try:
                pts, frame = self._screenshot(self.track.time2pts(target), dtype, accurate, target)
            finally:
                self._decoding_thread = None
            if isinstance(frame, Exception):
                try:
                    raise frame
                finally:
                    del frame
            return self.track.pts2time(pts), frame

    def _screenshot(self, target_pts, dtype, accurate, target):
        if accurate:
            best = self._recent_at(target_pts)
            if best is not None:
                return self._map_and_convert(best, dtype)

        self._seek_before_pts(target_pts)
        held = _Held(self, lambda pic: self._map_and_convert(pic, dtype))
        done = False

        def display(pic):
            nonlocal done
            if done or pic is None:
                return
            # Keep the last frame at or before the target. If we landed
            # after it, the first visible frame is the only candidate.
            if not held or pic.pts <= target_pts:
                held.set(pic)
            done = not accurate or pic.pts >= target_pts

        try:
            self._pump(lambda: done, display)
            if not held:
                raise NoFrameError(f"No frame found at {target}")
            return held.take()
        finally:
            held.clear()

    def _packets(self):
        if self._prefetched is not None:
            pkt, self._prefetched = self._prefetched, None
            yield pkt
        yield from self.track.fc.read_packets(self.track.stream)

    def _pump(self, done, post_decode, out_q=None):
        """Decode until done() or EOF. Return True if the parser was drained."""
        return self.with_callbacks(lambda: self._feed(done, out_q), post_decode)

    def _feed(self, done, out_q):
        for pkt in self.bsf.filter(self._packets(), reuse=True):
            if pkt.av.size <= 0 or not pkt.av.data:
                continue    # side-data-only packet: nothing to decode
            if pkt.av.flags & AV_PKT_FLAG_KEY:
                self._last_key = (pkt.av.pts, pkt.av.dts)
                if self._seeking:
                    self._landing_key = self._last_key
                    self._seeking = False
            self._cur_pts = self._packet_pts(pkt)
            if pkt.av.flags & AV_PKT_FLAG_DISCARD and self._cur_pts is not None:
                self._discard_pts.add(self._cur_pts)
            try:
                payload = np.ctypeslib.as_array(pkt.av.data, (pkt.av.size,))
                self.send((self._cur_pts, payload))
            finally:
                self._cur_pts = None
            # Never drop a packet fetched during cancellation. Later frames
            # can still depend on it when the caller resumes without a seek.
            if out_q is not None and out_q.is_shutdown:
                raise ShutDown
            if done():
                return False
        self.send(None)
        return True

    def _packet_pts(self, pkt):
        """Timestamp to hand NVDEC with this packet, or None to let its parser
        make one up.

        NVDEC does not keep a timestamp attached to "its" picture: it hands
        the pending timestamps back in ascending order as frames are
        displayed. So what matters is that the SET of values fed in equals
        the set of display times. Three cases when the packet has no pts:

        - No dts either (raw elementary stream): None. The parser counts
          frames at the bitstream's own frame rate, in _clock_rate units,
          starting from 0.
        - The container does carry presentation times — some earlier packet
          had pts != dts — and merely skipped this one (MPEG-PS / VOB stamp
          only the first frame of each PES packet): None, the parser
          interpolates from its neighbours. Substituting dts here is wrong
          for every reordered frame and yielded duplicate and backwards
          timestamps.
        - The container only has decode times (AVI: pts absent or equal to
          dts throughout): dts for every such packet. Sorted, they are the
          display times shifted by the constant reorder delay — regular and
          monotonic, which the parser's interpolation is not for MPEG-4.
        """
        pts, dts = pkt.av.pts, pkt.av.dts
        if pts != AV_NOPTS_VALUE:
            if dts != AV_NOPTS_VALUE and pts != dts:
                self._container_has_pts = True
            return pts
        if dts == AV_NOPTS_VALUE:
            return None

        if self._container_has_pts and self._clock_rate:
            return None
        return dts

    def _keyframe_before(self, dts):
        """Find the keyframe at-or-before `dts` (in DECODE timestamp).

        Returns the keyframe's DTS, or None.

        DTS, NOT PTS. The container's stream index — and ffmpeg's
        underlying `avformat_seek_file` — operate on DTS (decode order
        is monotonic; display order isn't, with B-frames). For frames
        with B-frame reordering, the keyframe at DTS=K may DISPLAY
        (PTS) somewhat later, by up to `codecpar.video_delay` frames.
        Callers wanting a PTS-based "before" must compensate for this
        offset; this method alone does not.
        """
        entry = FormatContext.index_get_entry_from_timestamp(
            self.track.stream, dts, 1
        )
        if entry is None:
            return None
        return entry.timestamp

    def _keyframe_after(self, dts):
        """Find the first keyframe after `dts` (in DECODE timestamp).

        Returns the keyframe's DTS, or None. Same DTS-vs-PTS caveat as
        `_keyframe_before` — see that docstring.
        """
        entry = FormatContext.index_get_entry_from_timestamp(
            self.track.stream, dts + 1, 0
        )
        if entry is None or entry.timestamp <= dts:
            return None
        return entry.timestamp

    # Containers whose demuxer keeps a genuine keyframe index. The others
    # (MPEG-TS, MPEG-PS, ...) seek by bisecting timestamps and record EVERY
    # packet they touch as a "keyframe" index entry, so their index cannot be
    # used to plan where to seek.
    _INDEXED_CONTAINERS = {"mp4", "matroska", "avi"}

    def _screenshots_decode(self, q, max_gap, start_kts, dtype):
        """Sample in display order. Seek over short GOPs and walk longer ones.

        Each deadline is measured from the last *emitted* picture. If no
        frame falls exactly on it, keep the preceding picture and emit it
        when we see the first one past it. This also handles variable frame
        rates, sub-frame intervals and multiple pictures in the EOF drain.
        """
        self._avi_open_gop = False
        if start_kts is None:
            self._rewind()
        else:
            self._seek_to_keyframe(start_kts)

        formats = self.track.fc.format_name.split(",")
        indexed = not self._INDEXED_CONTAINERS.isdisjoint(formats)
        # Matroska cues contain presentation timestamps. A reordered
        # keyframe often has no decode timestamp after an MKV seek.
        key_index = 0 if "matroska" in formats else 1
        held = _Held(self, lambda pic: self._map_and_convert(pic, dtype))
        last = None
        tried_key = None
        jump = False
        landing = True

        def emit(result, kts=None):
            nonlocal last, jump
            self._enqueue(q, result, kts)
            last = result[0]
            # Walk forward if the AVI index includes non-IDR recovery
            # points, avoiding repeated searches back to the same IDR.
            jump = self.track.timestamped and not self._avi_open_gop

        def sample(pic):
            nonlocal landing
            if pic is None:
                return
            if landing:
                landing = False
                if last is None:
                    emit(self._map_and_convert(pic, dtype), start_kts)
                    return
                if last < pic.pts <= last + max_gap:
                    key = self._landing_key
                    kts = key[key_index] if key is not None and key[key_index] != AV_NOPTS_VALUE else None
                    emit(self._map_and_convert(pic, dtype), kts)
                    return
            if pic.pts <= last:
                return
            if pic.pts > last + max_gap and held:
                emit(held.take())
            if pic.pts >= last + max_gap:
                held.clear()
                emit(self._map_and_convert(pic, dtype))
            else:
                held.set(pic)

        try:
            while True:
                jump = False
                eof = self._pump(lambda: jump, sample, q)
                if eof:
                    if last is None:
                        raise NoFrameError("no frame at start of video")
                    if held:
                        emit(held.take())
                    return

                # Try at most one backward search per GOP on index-less
                # demuxers. With an index, skip searches that cannot save
                # decoding. Native seeks check the actual presentation time.
                key = self._key_dts(None)
                if indexed:
                    next_key = self._keyframe_before(last + max_gap)
                    if next_key is None or next_key <= last + max_gap // 2:
                        continue
                elif key is None or (tried_key is not None and key <= tried_key):
                    continue
                tried_key = key
                held.clear()
                self._seek_before_pts(last + max_gap)
                landing = True
        finally:
            held.clear()

    def _key_dts(self, fallback):
        if self._last_key is not None and self._last_key[1] != AV_NOPTS_VALUE:
            return self._last_key[1]
        return fallback

    def screenshots(self, dtype: torch.dtype, max_interval: timedelta, start_kts=None):
        """Sample from the start, or from a keyframe index timestamp.

        Yields (timedelta, frame_or_exception, keyframe_timedelta_or_none).
        Gaps are at most max_interval unless adjacent frames in the source
        are further apart. Never repeats the same frame to fill a gap.
        """
        self._validate_dtype(dtype)
        if max_interval <= timedelta(0):
            raise ValueError("max_interval must be positive")
        max_gap = max(1, self.track.time2pts(max_interval) - self.track._start_time)
        return self._screenshots(max_gap, start_kts, dtype)

    def _screenshots(self, max_gap, start_kts, dtype):
        as_time = self.track.pts2time
        for pts, frame, kts in self._stream(self._screenshots_decode, (max_gap, start_kts, dtype), 2):
            resume = as_time(kts) if kts is not None else None
            # A timedelta rounds to microseconds while time2pts truncates
            # to whole ticks. Round a resume marker outward so that a
            # round-trip cannot seek to the preceding GOP (e.g. 29.97 fps).
            if resume is not None:
                delta = kts - self.track.time2pts(resume)
                if delta:
                    resume += timedelta(microseconds=1 if delta > 0 else -1)
            yield as_time(pts), frame, resume

    def _frames_thread(self, q, dtype, start_pts, end_pts, pixel_format):
        if start_pts is not None:
            self._seek_before_pts(start_pts)
        emitting = start_pts is None
        finished = False

        def make(pic):
            return self._map_and_convert(pic, dtype, pixel_format)

        candidate = _Held(self, make)

        def display(pic):
            nonlocal emitting, finished
            if pic is None or finished:
                return
            if not emitting:
                if pic.pts <= start_pts:
                    candidate.set(pic)
                    return
                if candidate:
                    self._enqueue(q, candidate.take())
                emitting = True
            if end_pts is not None and pic.pts > end_pts:
                finished = True
                return
            self._enqueue(q, make(pic))

        try:
            self._pump(lambda: finished, display, q)
            if candidate:
                self._enqueue(q, candidate.take())
        finally:
            candidate.clear()

    def frames(self, dtype: torch.dtype, start: timedelta = None,
               end: timedelta = None, start_pts: int = None,
               end_pts: int = None, queue_size: int = 16,
               pixel_format: str = 'rgb'):
        """Yield (int_pts, frame_or_exception) for every decoded frame in
        display order. Decodes ALL frames (B-frames included).

        POSITION: without `start` / `start_pts` this does NOT rewind. It
        decodes from wherever the demuxer currently is — the beginning on
        a fresh Decoder, but after a `screenshot()`, `screenshots()` or an
        earlier `frames()` it carries on from where the demuxer was left
        (which is ahead of the last frame you were handed, by whatever was
        buffered; nothing if that was EOF). Pass `start=timedelta(0)` to
        decode from the start of the file regardless of what ran before.

        The yielded `int_pts` is the raw track pts (same units as
        `pic.pts`, including the demuxer's `start_time` offset). Pass
        through `track.pts2time(pts)` if you need a `timedelta`. Yielding
        the integer directly avoids the lossy round-trip through float
        seconds that breaks boundary-frame alignment when callers
        re-feed timestamps back to the decoder.

        `start` / `start_pts` (mutually exclusive, optional): the first
        yielded frame is the one with the LARGEST pts ≤ start (the
        frame "on screen" at this point). Pass `start_pts` (int) when
        you have a raw track pts to anchor to — no rounding through
        seconds. `start` (timedelta) is a convenience that calls
        `time2pts` internally.

        `end` / `end_pts` (mutually exclusive, optional): the last yielded
        frame is the last one with pts ≤ end; decoding stops at the first
        frame past it. Same `int` vs `timedelta` choice as `start`.

        `pixel_format`: 'rgb' → (3, H, W) RGB tensor of `dtype` (uint8 or a
        floating dtype). 'yuv420p' and 'yuv420p10le' return flat Y, U, V
        planes as uint8 and uint16 (0–1023) respectively, ignoring `dtype`.
        Use allow_high=True to preserve 10-bit samples. If NVDEC reduced
        a high-bit-depth source to 8 bits, 'yuv420p10le' yields a ValueError.

        Arguments are validated when frames() is called, not at the first
        next().

        Streams via a bounded queue: the producer thread maps + frees each
        picture inline (so the slot is released back to NVDEC immediately),
        then puts the converted CUDA tensor on a queue of size `queue_size`.
        A bounded queue gives backpressure — the producer blocks when the
        consumer is slow, capping VRAM use to roughly `queue_size` frames
        (16 float32 4K frames are ~1.6 GB: lower it for large frames).
        A CUDA Event is recorded per frame; the consumer must synchronize
        on it before reading the tensor (the generator does this for you).
        """
        if pixel_format not in ('rgb', 'yuv420p', 'yuv420p10le'):
            raise ValueError(f"pixel_format must be 'rgb', 'yuv420p' or 'yuv420p10le', got {pixel_format!r}")
        if pixel_format == 'rgb':
            self._validate_dtype(dtype)
        if start is not None and start_pts is not None:
            raise ValueError("pass either start or start_pts, not both")
        if end is not None and end_pts is not None:
            raise ValueError("pass either end or end_pts, not both")
        if not isinstance(queue_size, int) or queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        if end is not None:
            end_pts = self.track.time2pts(end)
        if start is not None:
            start_pts = self.track.time2pts(start)
        if start_pts is not None and end_pts is not None and start_pts > end_pts:
            raise ValueError("start must not be after end")
        return self._frames(dtype, start_pts, end_pts, queue_size, pixel_format)

    def _frames(self, dtype, start_pts, end_pts, queue_size, pixel_format):
        args = dtype, start_pts, end_pts, pixel_format
        for pts, frame, _ in self._stream(self._frames_thread, args, queue_size):
            yield pts, frame
