"""GPU-accelerated video decoding using NVIDIA NVDEC."""

import collections
from datetime import timedelta
from fractions import Fraction
import numpy as np
from queue import Queue, ShutDown
import sys
import threading
import weakref

from ..ffmpeg.libavcodec import BSFContext
from ..ffmpeg.libavformat import FormatContext, AVCodecID
from ..ffmpeg.include.libavcodec import AV_PKT_FLAG_KEY
from ..ffmpeg.include.libavutil import (
    AV_NOPTS_VALUE,
    AVColorRange,
    AVColorSpace,
)
from .compat import av2cuda, extract_stream_ptr
from ..core.decode import BaseDecoder, Picture, Surface
from ..ffmpeg.common import AVException
from .color import convert, rotate_yuv420p, to_yuv420p
from .demux import VideoTrack
from .. import NoFrameError

import torch
import logging


log = logging.getLogger(__name__)




class OwnedSurface:
    """Maps a Picture under the decoder's output-surface semaphore.

    The semaphore (sized to ulNumOutputSurfaces) must be held BEFORE
    cuvidMapVideoFrame64 runs — two concurrent maps with one output
    surface would overwrite each other — so the map happens here, not
    in the caller. free() unmaps and releases.
    """

    def __init__(self, decoder, pic, stream):
        decoder._surface_sem.acquire()
        try:
            self._surface = decoder.map(pic, stream)
        except BaseException:
            decoder._surface_sem.release()
            raise

    def __getattr__(self, name):
        return getattr(self._surface, name)

    @property
    def __cuda_array_interface__(self):
        return self._surface.__cuda_array_interface__

    def free(self):
        if self._surface is not None:
            self._surface.free()
            self._surface.decoder._surface_sem.release()
            self._surface = None


class OwnedPicture:
    """Wraps a Picture with consumer ownership of the slot via lock.

    Acquires the slot lock on creation. free() releases it.
    map() returns an OwnedSurface. Holds the decoder explicitly (Picture
    no longer back-references it — see Picture's docstring); an
    OwnedPicture is transient (a candidate or a queued item), never
    stored in the decoder's _slots/_recent, so this ref forms no cycle.
    """

    def __init__(self, decoder, pic):
        self._decoder = decoder
        self._pic = pic
        decoder._slot_locks[pic.index].acquire()

    @property
    def pts(self):
        return self._pic.pts

    @property
    def index(self):
        return self._pic.index

    def free(self):
        if self._pic is not None:
            self._decoder._slot_locks[self._pic.index].release()
            self._pic = None

    def map(self, stream=0):
        assert self._pic is not None, "Picture already freed"
        return OwnedSurface(self._decoder, self._pic, stream)


class _Converted:
    """A screenshot the producer already had to convert (its slot was about
    to be reused); queued in place of an OwnedPicture."""

    def __init__(self, result):
        self.result = result     # (timedelta, frame_or_exception)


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

    def take_picture(self):
        """The held picture itself if it is still intact in its slot (and
        release it), else None — use take() for the converted value then."""
        if self._pic is None:
            return None
        pic = self._pic
        self.clear()
        return pic

    def take(self):
        """make(pic) for the held picture, or None if nothing is held."""
        if not self._has:
            return None
        if self._pic is not None:
            self._materialise()
        value, self._value, self._has = self._value, None, False
        return value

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

    Owns all synchronization:
    - Per-slot locks for picture slots (pre_decode blocks, OwnedPicture.free releases)
    - Surface semaphore for cuvidMapVideoFrame64 (OwnedSurface manages)
    - The producer thread behind frames() / screenshots(): at most one runs
      at a time. Starting another operation, or free(), cancels and joins it
      first, so the NVDEC decoder is never torn down or re-entered while a
      producer is inside it.

    Args:
        num_pictures: Callable(min_pics) -> int, returns the total number of
            picture slots (must be >= min_pics and <= 32). Higher values allow
            better pipelining between decode and consumer threads.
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
        self._slot_locks = None  # initialized in decide(), after we know num_pictures
        self._surface_sem = None
        self._slots = {}  # slot_idx -> Picture, tracks what's in each decode buffer
        self._recent = collections.deque()  # recent frames in display order, reset on seek
        self._reclaim_hooks = {}  # slot_idx -> callable run just before NVDEC reuses the slot
        self._worker = None  # (thread, queue) of the running frames()/screenshots() producer
        self._container_has_pts = False  # saw a packet whose pts differs from its dts
        # VP8 / VP9 never reorder: a frame is displayed while its own packet
        # is being fed. NVDEC's timestamp queue, however, counts one entry per
        # DECODED picture, so every hidden (alt-ref) frame — packed into a
        # superframe with a visible one — makes the visible frame come out
        # with the previous timestamp and leaves all later frames one behind
        # until the next keyframe. For these codecs the display timestamp is
        # therefore taken from the packet in flight (see post_decode).
        self._pts_from_packet = track.codec_id in (AVCodecID.VP8, AVCodecID.VP9)
        self._cur_pts = None  # pts of the packet currently inside send()
        self._last_key = None  # (pts, dts) of the newest keyframe packet fed; a new tuple each time

        # Everything that may need to probe the stream is resolved HERE, on the
        # caller's thread and before any packet is read: colour tags (MP4
        # without a colr atom only has them in the bitstream), extradata and
        # frame size. Doing it lazily from a decode callback would race the
        # producer thread, and doing it after the BSF copied codecpar would
        # leave the BSF without the probed extradata.
        self._color_space = track.guessed_color_space()
        self._color_range = track.color_range(AVColorRange.MPEG)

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
            num_pics = num_pictures(p["min_num_pictures"])
            s._slot_locks = [threading.Lock() for _ in range(num_pics)]
            s._surface_sem = threading.Semaphore(1)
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
        """Width of the frames frames()/screenshot() yield: target_width,
        or target_height if autorotate turns them by a quarter."""
        return self.target_height if self._rot_k % 2 else self.target_width

    @property
    def output_height(self):
        return self.target_width if self._rot_k % 2 else self.target_height

    def before_reconfigure(self):
        """The NVDEC decoder is about to be replaced (mid-stream format
        change). Runs on the decoding thread, inside the sequence callback."""
        # Candidates remembered but not yet converted: convert them now.
        for hook in list(self._reclaim_hooks.values()):
            hook()
        self._reclaim_hooks.clear()
        # Pictures queued for the consumer own their slot until it has mapped
        # them, and a mapped surface holds the semaphore until it is unmapped:
        # taking every lock waits for all of that. They are never released —
        # decide() creates a fresh set for the new decoder. (Cancelling the
        # operation drains the queue, which also unblocks this.)
        for lock in self._slot_locks:
            lock.acquire()
        self._surface_sem.acquire()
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
        """NVDEC reclaims slot idx. Give a _Held candidate its last chance to
        be converted, clear tracking, wait for the consumer if it owns the slot."""
        hook = self._reclaim_hooks.pop(idx, None)
        if hook is not None:
            hook()
        self._slots.pop(idx, None)
        with self._slot_locks[idx]:
            pass

    # ---- producer-thread lifecycle -------------------------------------

    @staticmethod
    def _drain(q):
        """Empty a shut-down queue, releasing the slot of every queued picture."""
        try:
            while True:
                item = q.get()
                if isinstance(item, tuple) and item and isinstance(item[0], OwnedPicture):
                    item[0].free()
        except ShutDown:
            pass

    def _start_worker(self, target, args, q):
        self._stop_worker()
        thread = threading.Thread(target=target, args=args, daemon=True)
        self._worker = (thread, q)
        thread.start()
        return thread

    def _finish_worker(self, thread, q):
        """Cancel a producer and wait until it is out of the decoder.

        Shutting the queue is the cancel signal (see _pump). Every place the
        producer can block is then unblocked from here: q.put raises ShutDown,
        and a wait on a picture slot ends once the queued pictures owning
        slots are drained. What remains is bounded C calls, so the join loop
        terminates — and it must not time out: carrying on while the producer
        is still inside libnvcuvid is what crashes.
        """
        if sys is None or sys.is_finalizing():
            return   # interpreter teardown: threads are frozen, modules half gone
        try:
            q.shutdown()
        except Exception:
            pass
        while True:
            self._drain(q)
            try:
                thread.join(0.05)
            except RuntimeError:
                break   # joining ourselves, or the interpreter is finalizing
            if not thread.is_alive():
                break
        self._drain(q)
        if self._worker is not None and self._worker[0] is thread:
            self._worker = None

    def _stop_worker(self):
        worker = getattr(self, '_worker', None)
        if worker is not None:
            self._finish_worker(*worker)

    def _put_owned(self, q, pic, tag):
        """Queue (OwnedPicture(pic), tag). If the queue was shut meanwhile the
        slot lock is released again — otherwise it would stay locked forever
        and the next decode into that slot would hang."""
        owned = OwnedPicture(self, pic)
        try:
            q.put((owned, tag))
        except BaseException:
            owned.free()
            raise

    def free(self):
        """Release the NVDEC decoder. Stops a running frames()/screenshots()
        producer first; their generators then simply end."""
        if sys is None or sys.is_finalizing():
            return   # daemon producers are frozen; the OS reclaims the GPU context
        self._stop_worker()
        super().free()

    def post_decode(self, pic):
        """NVDEC releases slot for display. Record in tracking."""
        if pic is not None:
            if self._pts_from_packet and self._cur_pts is not None:
                pic.pts = self._cur_pts
            self._slots[pic.index] = pic
            self._recent.append(pic)

    def _is_valid(self, pic):
        """Check if a picture's slot hasn't been overwritten by NVDEC."""
        return self._slots.get(pic.index) is pic

    def _recent_at(self, target_pts):
        """The frame on screen at target_pts if the current contiguous decode
        run already covers it: the newest frame in _recent with pts <= target,
        provided a later frame (or that exact pts) was decoded too.

        Returns (found, pic). found=False: not covered — decode on / seek.
        found=True, pic=None: covered, but that frame's slot has already been
        reused. An OLDER frame whose slot happens to survive (reference
        frames outlive the B-frames displayed after them) is NOT a substitute
        — handing that out was a silent off-by-a-few-frames error.
        """
        if not self._recent or self._recent[-1].pts < target_pts:
            return False, None
        best = next((p for p in reversed(self._recent) if p.pts <= target_pts), None)
        if best is None:
            return False, None
        return True, (best if self._is_valid(best) else None)

    def with_callbacks(self, func, post_decode=None):
        """Run func() with a temporary post_decode extension.

        The override runs AFTER the base post_decode (slot tracking is
        always preserved). Restores on return.
        """
        if post_decode is None:
            return func()
        saved = self.__dict__.get('post_decode')
        override = post_decode
        def chained(pic):
            Decoder.post_decode(self, pic)
            override(pic)
        self.post_decode = chained
        try:
            return func()
        finally:
            if saved is not None:
                self.post_decode = saved
            elif 'post_decode' in self.__dict__:
                del self.__dict__['post_decode']

    def _seek_to_keyframe(self, kts):
        """Seek to a keyframe by its DTS. Flushes NVDEC parser, resets state.

        `kts` is the keyframe's DECODE timestamp (as returned by
        `_keyframe_before` / `_keyframe_after`). After the seek the
        first packet `_pump` reads will be the keyframe's packet;
        the corresponding decoded Picture's `pts` may differ from
        `kts` by up to `codecpar.video_delay` frames (B-frame reorder).
        """
        self.track.fc.seek_file(self.track.stream, kts, min_ts=kts, max_ts=kts)
        self._flush_after_seek()

    def _flush_after_seek(self):
        """The demuxer was repositioned: drop what NVDEC still holds."""
        self.with_callbacks(lambda: self.send(None), post_decode=lambda pic: None)
        self._recent.clear()

    def _rewind(self):
        """Position the demuxer on the first packet; flush NVDEC, reset state."""
        fc, stream = self.track.fc, self.track.stream
        try:
            if not self.track.timestamped:
                raise AVException(0)
            # The keyframe-checked seek: a plain timestamp seek on an
            # index-less container (MPEG-TS) lands on the first packet whose
            # dts is at or before the first PTS — i.e. past the first keyframe.
            # Where no keyframe can be found that way it raises, and the
            # byte-level rewind below takes over.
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
                self.track.fc.seek_file(self.track.stream, kts, min_ts=kts, max_ts=kts)
        self._flush_after_seek()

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

        def qualifies(pkt):
            pts, dts = pkt.av.pts, pkt.av.dts
            if pts != AV_NOPTS_VALUE and dts != AV_NOPTS_VALUE and pts != dts:
                self._container_has_pts = True
            if not pkt.av.flags & AV_PKT_FLAG_KEY:
                return False
            if pts != AV_NOPTS_VALUE:
                return pts <= target_pts
            # An unstamped keyframe. In a container that has no presentation
            # times at all (AVI) that is every keyframe: fine. In one that
            # does (MPEG-PS stamps only some frames) decoding should not START
            # there — after a seek the parser has no neighbouring timestamps
            # to date it from. Start at the stamped keyframe before it.
            return not self._container_has_pts

        fc.seek_file(stream, target_pts, min_ts=lowest, max_ts=target_pts)
        first = next(fc.read_packets(stream), None)
        if first is None or qualifies(first) or first.av.dts == AV_NOPTS_VALUE:
            # A good keyframe, EOF, or nothing to reason with: the peek
            # consumed a packet, so seek once more to restore the position.
            fc.seek_file(stream, target_pts, min_ts=lowest, max_ts=target_pts)
            return

        scanned_from = first.av.dts          # packets from here on are known not to qualify
        window = max(1, int(Fraction(1, 2) / tb))     # start with half a second
        best = None
        for _ in range(max_windows):
            at_start = False
            try:
                fc.seek_file(stream, scanned_from - window, min_ts=lowest, max_ts=scanned_from - window)
            except AVException:
                fc.seek_start()              # the window reaches past the first packet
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

        if best is not None:
            fc.seek_file(stream, best, min_ts=lowest, max_ts=best)
        else:
            # No keyframe at or before the target: start from the beginning
            # and let the decoder pick up at the first one it finds.
            fc.seek_start()

    def _map_and_convert(self, pic, dtype, pixel_format='rgb'):
        """Map a Picture (or OwnedPicture) to a tensor. Frees pic and surface.
        Returns (timedelta, frame) on success, (timedelta, exception) on error.

        pixel_format='rgb' (default) → (3,H,W) RGB via convert() (color matrix).
        pixel_format='yuv420p' → 1D planar I420 uint8 via to_yuv420p() (no color
        math, half the bytes) — for piping straight to an encoder."""
        t = None
        try:
            t = self.track.pts2time(pic.pts)
            stream = extract_stream_ptr(torch.cuda.current_stream(self.device))
            # Both OwnedPicture (owns its slot) and bare Picture map under
            # the output-surface semaphore; .free() on either is safe.
            if isinstance(pic, OwnedPicture):
                surface = pic.map(stream)
            else:
                surface = OwnedSurface(self, pic, stream)
        except Exception as e:
            return (t, e)
        finally:
            pic.free()
        try:
            if pixel_format == 'yuv420p':
                frame = to_yuv420p(surface)
            else:
                frame = convert(surface, self._color_space, self._color_range, dtype)
            if self._rot_k:
                if pixel_format == 'yuv420p':
                    frame = rotate_yuv420p(frame, surface.width, surface.height, self._rot_k)
                else:
                    frame = torch.rot90(frame, self._rot_k, dims=(1, 2))
            return (t, frame)
        except Exception as e:
            return (t, e)
        finally:
            surface.free()

    def screenshot(self, target: timedelta, dtype: torch.dtype, accurate: bool = False):
        """Extract a frame at the specified timestamp. Synchronous (no thread).

        accurate=False returns the keyframe at or before `target` (fast);
        accurate=True decodes forward to the frame actually on screen at
        `target`. A target past the end yields the last frame.

        Returns (timedelta, frame). Raises NoFrameError if nothing could be
        decoded there, or the conversion's own error (e.g. ValueError for an
        unsupported colour matrix).
        """
        self._stop_worker()
        target_pts = self.track.time2pts(target)
        t, frame = self._screenshot(target_pts, dtype, accurate, target)
        if isinstance(frame, Exception):
            raise frame
        return t, frame

    def _screenshot(self, target_pts, dtype, accurate, target):
        # Serve from _recent without seeking only when the current contiguous decode run
        # has already reached target — then the newest cached frame ≤ target is the
        # genuine on-screen frame (see _recent_at). Otherwise, or if that frame's slot
        # is gone, seek.
        found, best = self._recent_at(target_pts)
        if found and best is not None:
            return self._map_and_convert(best, dtype)

        # Cache miss → native seek to the keyframe ≤ target, then decode forward. The
        # demuxer's read_seek is O(1) (lazy-parses MKV Cues; byte-bisects otherwise), so
        # this never BOF-walks. See _seek_before_pts.
        self._seek_before_pts(target_pts)

        # Decode packet by packet. In accurate mode the running candidate (last
        # frame ≤ target) is only remembered, not converted — see _Held — so a
        # long GOP costs one colour conversion, not one per frame.
        result = [None]
        done = [False]
        held = _Held(self, lambda pic: self._map_and_convert(pic, dtype))

        def _post(pic):
            if done[0] or pic is None:
                return
            if not accurate:
                result[0] = self._map_and_convert(pic, dtype)
                done[0] = True
            elif pic.pts > target_pts:
                result[0] = held.take()
                if result[0] is None:      # nothing at or before target: first frame after
                    result[0] = self._map_and_convert(pic, dtype)
                done[0] = True
            else:
                held.set(pic)

        try:
            self._pump(lambda: done[0], _post)
            if result[0] is None:
                result[0] = held.take()    # EOF: the last frame is the one on screen
        finally:
            held.clear()

        if result[0] is None:
            raise NoFrameError(f"No frame found at {target}")
        return result[0]

    def _pump(self, done, post_decode, out_q=None):
        """Read packets and send them one at a time, calling post_decode for each frame.
        Stops when done() returns True or EOF. Flushes on EOF.

        `out_q` is the output queue this worker produces into. Shutting
        that queue is the cancel signal — the consumer (or the generator's
        teardown) calls out_q.shutdown() when it's no longer interested,
        and the per-packet `is_shutdown` check below stops the worker.
        This is what unwinds a worker stuck in a long pre-window /
        beginning-of-file seek walk, where it decodes packet after packet
        without ever calling out_q.put (so the put-side ShutDown never
        fires). We reuse the queue's own shutdown state rather than a
        separate cancel flag: one primitive, already shared between the
        two threads. Synchronous callers (screenshot) pass no queue."""
        for pkt in self.bsf.filter(self.track.fc.read_packets(self.track.stream), reuse=True):
            if out_q is not None and out_q.is_shutdown:
                raise ShutDown
            if pkt.av.size <= 0 or not pkt.av.data:
                continue    # side-data-only packet: nothing to decode
            if pkt.av.flags & AV_PKT_FLAG_KEY:
                self._last_key = (pkt.av.pts, pkt.av.dts)
            self._cur_pts = self._packet_pts(pkt)
            try:
                self.with_callbacks(
                    lambda pkt=pkt: self.send((self._cur_pts, np.ctypeslib.as_array(pkt.av.data, (pkt.av.size,)))),
                    post_decode=post_decode)
            finally:
                self._cur_pts = None
            if done():
                return
        self.with_callbacks(lambda: self.send(None), post_decode=post_decode)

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

    def _screenshot_keyframe(self, pic_q, kts):
        """Seek to keyframe kts (if not None), then decode until one frame arrives.
        Always puts exactly one item on pic_q: either (OwnedPicture, kts) or ((pts, exception), kts).
        Returns the PTS of the emitted frame, or None if nothing was produced.
        """
        result = [None]
        def _post(pic):
            if result[0] is not None or pic is None:
                return
            result[0] = pic.pts
            self._put_owned(pic_q, pic, kts)
        try:
            if kts is not None:
                self._seek_to_keyframe(kts)
            self._pump(lambda: result[0] is not None, _post, pic_q)
            if result[0] is None:
                if kts is None:
                    raise NoFrameError("no frame at start of video")
                pic_q.put(((kts, NoFrameError(f"no frame at keyframe {kts}")), kts))
        except Exception as e:
            if isinstance(e, ShutDown):
                raise e from None
            if kts is None:
                raise
            pic_q.put(((kts, e), kts))
        return result[0]

    def _decode_forward_to(self, target_pts, pic_q, dtype):
        """Decode forward (no seek) to target_pts; queue the frame on screen
        at target_pts, or raise.

        Contract:
        - Success: queue the newest frame with pts <= target — as an
          OwnedPicture if its slot is still intact, or as a _Converted result
          if the producer had to convert it before NVDEC reused the slot.
          Returns that frame's pts.
        - Skip (the stream jumps past target with no frame at or before it in
          this decode run): raises NoFrameError. Nothing queued.
        - EOF: raises EOFError. Nothing queued.
        - Decoder exceptions propagate directly. Nothing queued.
        """
        # Already covered by what was decoded before this call?
        found, best = self._recent_at(target_pts)
        if found:
            if best is None:
                raise NoFrameError(f"frame at {target_pts} is no longer available")
            self._put_owned(pic_q, best, None)
            return best.pts

        # outcome: None=not done; True=frame queued; pts int=skip at that pts.
        outcome = [None]
        queued_pts = [None]
        held_pts = [None]
        held = _Held(self, lambda pic: self._map_and_convert(pic, dtype))
        # The last frame of the previous run is the candidate until a newer
        # one at or before target shows up.
        if self._recent and self._is_valid(self._recent[-1]):
            held.set(self._recent[-1])
            held_pts[0] = self._recent[-1].pts

        def _queue_held():
            pic = held.take_picture()
            if pic is not None:
                self._put_owned(pic_q, pic, None)
            else:
                result = held.take()
                if result is None:
                    return False
                pic_q.put((_Converted(result), None))
            queued_pts[0] = held_pts[0]
            return True

        def _post(pic):
            if outcome[0] is not None or pic is None:
                return
            if pic.pts < target_pts:
                held.set(pic)
                held_pts[0] = pic.pts
            elif pic.pts == target_pts:
                held.clear()
                self._put_owned(pic_q, pic, None)
                queued_pts[0] = pic.pts
                outcome[0] = True
            else:
                outcome[0] = True if _queue_held() else pic.pts

        try:
            self._pump(lambda: outcome[0] is not None, _post, pic_q)
        finally:
            held.clear()
        if outcome[0] is True:
            return queued_pts[0]
        if outcome[0] is not None:
            raise NoFrameError(
                f"gap: target {target_pts}, first decoded pts {outcome[0]}"
            )
        raise EOFError(f"EOF at target {target_pts}")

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
    _INDEXED_CONTAINERS = ("mp4", "matroska", "avi")

    def _screenshots_decode(self, max_interval, start_kts, pic_q, dtype):
        """Decode loop for screenshots: sample a frame at least every
        max_interval, seeking between keyframes where that saves decoding."""
        tb = self.track._time_base
        max_gap = max(1, int(Fraction(max_interval // timedelta(microseconds=1), 1_000_000) / tb))

        # Start from the first frame (unless told where to start), whatever
        # ran on this decoder before. Seeking also makes the demuxer load its
        # full index (e.g. lazy MKV Cues), which the indexed walk relies on:
        # probing alone seeds only a few entries near t0.
        if start_kts is None:
            self._rewind()

        if not self.track.timestamped:
            # Raw elementary stream: every seek is a rewind, so just walk it.
            first = self._screenshot_keyframe(pic_q, start_kts)
            if first is not None:
                self._screenshots_walk(first, first, max_gap, pic_q, dtype)
        elif any(name in self.track.fc.format_name for name in self._INDEXED_CONTAINERS):
            self._screenshots_indexed(max_gap, start_kts, pic_q, dtype)
        else:
            self._screenshots_seeking(max_gap, start_kts, pic_q, dtype)

    def _key_dts(self, fallback):
        """Decode timestamp of the keyframe packet that started the current
        run — what _seek_to_keyframe wants — or `fallback` if it has none."""
        if self._last_key is not None and self._last_key[1] != AV_NOPTS_VALUE:
            return self._last_key[1]
        return fallback

    def _screenshots_walk(self, current_pts, emitted_pts, max_gap, pic_q, dtype, until_new_key=False):
        """Sample every max_gap by decoding straight on from the current
        position, to the end of the stream — or, with until_new_key, until
        the stream moves into another GOP.

        Returns the pts to continue from (None when the stream ended). On EOF
        the last frame is queued as the final sample if it is new."""
        gop_key = self._last_key
        while True:
            current_pts += max_gap
            try:
                emitted_pts = self._decode_forward_to(current_pts, pic_q, dtype)
            except ShutDown:
                raise
            except EOFError:
                best = self._recent[-1] if self._recent else None
                if best is not None and self._is_valid(best) and best.pts > emitted_pts:
                    self._put_owned(pic_q, best, None)
                return None
            except NoFrameError as e:
                # a hole in the stream at this point: report it, keep sampling
                pic_q.put(((current_pts, e), None))
            except Exception as e:
                pic_q.put(((current_pts, e), None))
                return None
            if until_new_key and self._last_key is not gop_key:
                return current_pts

    def _screenshots_indexed(self, max_gap, start_kts, pic_q, dtype):
        """Plan from the container's keyframe index: jump keyframe to keyframe
        while they are at most max_gap apart, and fill longer GOPs evenly by
        decoding forward. All planning is in DECODE time (kts); a keyframe's
        frame is displayed a constant reorder delay later."""
        kts = start_kts

        while True:
            current_pts = self._screenshot_keyframe(pic_q, kts)
            if current_pts is None:
                # the keyframe failed (kts is never None here — first frame raises directly)
                current_pts = kts
            elif kts is None:
                # First frame of the file: continue from its keyframe's DTS.
                # (Its PTS is later by the reorder delay; planning from that
                # stretched the first interval past max_gap.)
                kts = self._key_dts(current_pts)

            next_kf = self._keyframe_before(kts + max_gap)
            if next_kf is not None and next_kf > kts + max_gap // 2:
                kts = next_kf
                continue

            far_kf = self._keyframe_after(kts)
            if far_kf is not None and far_kf <= kts + max_gap:
                # Contradicts _keyframe_before returning None — index was built by seeking.
                # Treat as no keyframe.
                far_kf = None
            if far_kf is None:
                self._screenshots_walk(current_pts, current_pts, max_gap, pic_q, dtype)
                return

            gap = far_kf - kts
            n = (gap // max_gap) + 1
            for j in range(1, n):
                target = current_pts + gap * j // n
                try:
                    self._decode_forward_to(target, pic_q, dtype)
                except ShutDown:
                    raise
                except Exception as e:
                    # EOF or skip mid-gap → record frame-level error.
                    # No useful "last frame" substitute here because
                    # these are intermediate gap-fill samples.
                    pic_q.put(((target, e), None))
                    break
            kts = far_kf

    def _screenshots_seeking(self, max_gap, start_kts, pic_q, dtype):
        """Index-free sampling for containers without a trustworthy keyframe
        index. For each next sample time, seek to the keyframe at or before
        it (the keyframe-checked native seek). If that keyframe is a real step
        forward it IS the sample — one seek, one decoded frame. If not, the
        GOP here is longer than the interval: decode on from it, sampling
        every max_gap, until the stream reaches the next GOP; then try
        jumping again."""
        last = self._screenshot_keyframe(pic_q, start_kts)
        if last is None:
            last = start_kts
        while True:
            target = last + max_gap
            self._seek_before_pts(target)
            got = [None]

            def _post(pic):
                if got[0] is None and pic is not None:
                    got[0] = pic
            self._pump(lambda: got[0] is not None, _post, pic_q)
            key = got[0]
            if key is None:
                return                      # nothing decodable from here on
            if key.pts > last + max_gap // 2:
                self._put_owned(pic_q, key, self._key_dts(key.pts))
                last = key.pts
                continue
            # key is the frame the walk starts from; nothing newer than `last`
            # has been sampled yet.
            last = self._screenshots_walk(last, last, max_gap, pic_q, dtype, until_new_key=True)
            if last is None:
                return

    def _screenshots_thread(self, max_interval, start_kts, pic_q, dtype):
        try:
            self._screenshots_decode(max_interval, start_kts, pic_q, dtype)
            pic_q.put(None)
        except ShutDown:
            pass  # consumer no longer interested
        except Exception as e:
            pic_q.put(e)

    def screenshots(self, dtype: torch.dtype, max_interval: timedelta, start_kts=None):
        """Take screenshots throughout the video with interval <= max_interval.

        Always covers the video from its first frame (or from `start_kts`, a
        keyframe decode timestamp), regardless of what the decoder did before.

        Spawns a worker thread. Consumer (main thread) maps+frees pics,
        releasing picture slots for the decoder.

        Yields:
            (timedelta, frame_or_exception, kts_timedelta_or_none)
        """
        pic_q = Queue()
        thread = self._start_worker(
            self._screenshots_thread, (max_interval, start_kts, pic_q, dtype), pic_q)

        try:
            while True:
                try:
                    item = pic_q.get()
                except ShutDown:
                    break   # cancelled (free(), or another operation started)
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item from None
                payload, kts_int = item
                kts_td = self.track.pts2time(kts_int) if kts_int is not None else None
                if isinstance(payload, OwnedPicture):
                    t, frame_or_err = self._map_and_convert(payload, dtype)
                    yield (t, frame_or_err, kts_td)
                elif isinstance(payload, _Converted):
                    t, frame_or_err = payload.result
                    yield (t, frame_or_err, kts_td)
                else:
                    err_pts, exc = payload
                    yield (self.track.pts2time(err_pts), exc, kts_td)
        finally:
            # Consumer is done (exhausted / break / close / error): cancel the
            # producer, release every queued picture's slot, and wait for it.
            self._finish_worker(thread, pic_q)

    def _frames_thread(self, dtype, end_pts, q, start_pts, pixel_format='rgb'):
        # _Stop: reached end_pts — the requested [start, end] window is
        # fully decoded, finish normally. Cancellation is signalled by
        # the consumer shutting `q`; _pump sees q.is_shutdown and raises
        # ShutDown, caught below.
        class _Stop(Exception):
            pass

        # If start_pts is given, the first yielded pic must be the one
        # with the LARGEST pts <= start_pts (the frame "on screen" at
        # `start`). Phase 1: walk forward remembering the running best
        # candidate (a _Held: unconverted, and rescued by a reclaim hook
        # if NVDEC wants its slot back). When a pic with pts > start_pts
        # arrives, the candidate is the answer — emit it, then enter
        # phase 2 and emit every subsequent pic normally.
        emitting = [start_pts is None]

        def _convert(pic):
            # Capture pic.pts (int track pts) — the queued item carries the
            # raw int so callers get bit-exact pts (no float round-trip loss).
            pts_int = pic.pts
            _, frame_or_err = self._map_and_convert(pic, dtype, pixel_format)
            evt = None
            if not isinstance(frame_or_err, Exception):
                evt = torch.cuda.Event()
                evt.record(stream=torch.cuda.current_stream(self.device))
            return (pts_int, frame_or_err, evt)

        candidate = _Held(self, _convert)

        def _post(pic):
            if pic is None:
                return
            if not emitting[0]:
                if pic.pts <= start_pts:
                    candidate.set(pic)     # better candidate
                    return
                # First pic past start_pts: emit the candidate (or just this
                # pic, if no earlier frame existed) and switch to phase 2.
                item = candidate.take()
                if item is not None:
                    q.put(item)
                emitting[0] = True
                # Fall through to emit this pic too.
            if end_pts is not None and pic.pts > end_pts:
                raise _Stop
            q.put(_convert(pic))           # blocks if queue full
        try:
            self._pump(lambda: False, _post, q)
            # EOF before any pic crossed start_pts: emit the final
            # candidate if we ever found one.
            if not emitting[0]:
                item = candidate.take()
                if item is not None:
                    q.put(item)
        except _Stop:
            pass
        except ShutDown:
            pass
        except Exception as e:
            try:
                q.put(e)
            except ShutDown:
                pass
        finally:
            candidate.clear()
            try:
                q.put(None)
            except ShutDown:
                pass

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
        floating dtype); 'yuv420p' → 1D planar I420 uint8 tensor (`dtype`
        is ignored).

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
        if pixel_format not in ('rgb', 'yuv420p'):
            raise ValueError(f"pixel_format must be 'rgb' or 'yuv420p', not {pixel_format!r}")
        if pixel_format == 'rgb' and dtype != torch.uint8 and not dtype.is_floating_point:
            raise ValueError(f"unsupported dtype {dtype} for rgb output")
        if start is not None and start_pts is not None:
            raise ValueError("pass either start or start_pts, not both")
        if end is not None and end_pts is not None:
            raise ValueError("pass either end or end_pts, not both")
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        if end is not None:
            end_pts = self.track.time2pts(end)
        if start is not None:
            start_pts = self.track.time2pts(start)
        return self._frames(dtype, start_pts, end_pts, queue_size, pixel_format)

    def _frames(self, dtype, start_pts, end_pts, queue_size, pixel_format):
        self._stop_worker()
        if start_pts is not None:
            # Native demuxer seek to the keyframe <= start_pts. Delegating to
            # read_seek (rather than the in-memory index via _keyframe_before)
            # both parses deferred MKV Cues lazily and avoids the stale-near-t0
            # keyframe that made far seeks decode-walk from BOF. See
            # _seek_before_pts for the full rationale.
            self._seek_before_pts(start_pts)

        q = Queue(maxsize=queue_size)
        thread = self._start_worker(
            self._frames_thread, (dtype, end_pts, q, start_pts, pixel_format), q)
        try:
            while True:
                try:
                    item = q.get()
                except ShutDown:
                    break   # cancelled (free(), or another operation started)
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item from None
                pts_int, frame_or_err, evt = item
                if evt is not None:
                    evt.synchronize()
                yield pts_int, frame_or_err
        finally:
            # The consumer is done (exhausted / break / close / error).
            # Shutting q is the cancel signal: a producer blocked in
            # q.put wakes with ShutDown, and a producer mid seek-walk
            # sees q.is_shutdown on its next _pump packet and unwinds.
            self._finish_worker(thread, q)

    # __del__, __enter__, __exit__ are inherited from BaseDecoder and call
    # free() above, which stops the producer before destroying the decoder.
