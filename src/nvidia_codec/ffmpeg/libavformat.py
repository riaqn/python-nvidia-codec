# adapters for FFMPEG
# relies directly on the C library
# not pyav

from ctypes import *
import os
import threading

from .include.libavutil import *
from .include.libavcodec import *
from .include.libavformat import *
from .libavcodec import Packet
from .libavutil import lib as avutil

from .common import AVException, check


import logging

log = logging.getLogger(__name__)

# Pin the ABI major to ffmpeg 9 (libavformat 63), matching the libavcodec.so.63
# pin in ffmpeg/libavcodec.py: struct layouts + enum values in include/ track
# ffmpeg 9, so a system upgrade fails loudly at load instead of mis-reading.
lib = cdll.LoadLibrary("libavformat.so.63")

_version = lib.avformat_version()
_major = _version >> 16
if _major != 63:
    raise ImportError(
        f"nvidia-codec requires FFmpeg 9.x (libavformat 63), "
        f"but found libavformat {_major}.{(_version >> 8) & 0xff}.{_version & 0xff}"
    )


class FormatContext:
    """An opened demuxer.

    libavformat contexts are not thread-safe, and this one is shared between
    a decoder's producer thread (reading packets) and whatever thread touches
    lazily-probed track metadata (duration, colour tags, ...). Every call
    into libavformat therefore goes through `self._lock`.
    """

    def __init__(self, url: str | bytes | os.PathLike):
        self._lock = threading.RLock()
        path = os.fsencode(url)
        if b"\x00" in path:
            raise ValueError("embedded null byte in input path")
        ptr = POINTER(AVFormatContext)()
        check(lib.avformat_open_input(byref(ptr), c_char_p(path), None, None))
        self.av = ptr.contents
        # Reconstruct presentation times for reordered AVI and sparse
        # MPEG-PS from adjacent packets. Do this before the first read.
        self._reordered_avi = set()
        if self.format_name == "avi":
            self.probe()
            self._reordered_avi = {
                s.index for s in self.streams if s.codecpar.contents.video_delay
            }
        if self.format_name == "mpeg" or self._reordered_avi:
            check(avutil.av_opt_set(byref(self.av), b"fflags", b"+genpts", 0))

    def __del__(self):
        if lib is not None and hasattr(self, "av"):   # lib is None once the module is torn down at exit
            lib.avformat_close_input(byref(pointer(self.av)))

    @property
    def format_name(self):
        """The demuxer's name list as FFmpeg reports it, e.g. 'mov,mp4,m4a,3gp,3g2,mj2',
        'matroska,webm', 'mpegts'."""
        if not self.av.iformat:
            return ""
        name = cast(self.av.iformat, POINTER(c_char_p))[0]    # AVInputFormat.name is its first member
        return name.decode("utf-8") if name else ""

    def read_packet(self, pkt: Packet):
        with self._lock:
            check(lib.av_read_frame(byref(self.av), byref(pkt.av)))

    def read_packets(self, stream: AVStream):
        while True:
            pkt = Packet()
            try:
                self.read_packet(pkt)  # we own the packet
            except AVException as e:
                if e.errnum == AVERROR_EOF:
                    break
                else:
                    raise

            if pkt.av.stream_index == stream.index:
                if stream.index in self._reordered_avi and pkt.av.pts != AV_NOPTS_VALUE:
                    # genpts yields the next display slot, including a final
                    # synthetic timestamp one tick past the last packet. AVI
                    # can use multiple, irregular ticks per frame. Move back
                    # one *indexed picture* to preserve the stream timeline.
                    backward_any = 1 | 4  # AVSEEK_FLAG_BACKWARD | AVSEEK_FLAG_ANY
                    with self._lock:
                        entry = self.index_get_entry_from_timestamp(stream, pkt.av.pts - 1, backward_any)
                        if entry is not None:
                            pkt.av.pts = entry.timestamp
                log.debug(f"demuxed dts={pkt.av.dts} pts={pkt.av.pts}")
                yield pkt  # ownership transferred outside

    def find_stream_info(self):
        with self._lock:
            check(lib.avformat_find_stream_info(byref(self.av), None))

    def probe(self):
        """Probe stream info. Safe to call multiple times (no-op after first)
        and from any thread. Packets read while probing are buffered by
        libavformat and returned by later reads, so nothing is lost."""
        with self._lock:
            if getattr(self, '_probed', False):
                return
            self.find_stream_info()
            self._probed = True

    def seek_file(self, stream: AVStream, ts: int, min_ts=-(2**63), max_ts=(2**63) - 1):
        with self._lock:
            check(
                lib.avformat_seek_file(
                    byref(self.av),
                    c_int(stream.index),
                    c_int64(min_ts),
                    c_int64(ts),
                    c_int64(max_ts),
                    c_int(0),
                )
            )

    def seek_start(self):
        """Rewind to the first byte of the input."""
        AVSEEK_FLAG_BYTE = 2
        with self._lock:
            check(
                lib.avformat_seek_file(
                    byref(self.av), c_int(-1), c_int64(-(2**63)), c_int64(0),
                    c_int64(2**63 - 1), c_int(AVSEEK_FLAG_BYTE),
                )
            )

    @staticmethod
    def index_get_entry_from_timestamp(
        stream: AVStream, timestamp: int, flags: int = 0
    ):
        """Find the index entry with the nearest timestamp at or before the given timestamp.

        Args:
            stream: The AVStream to search.
            timestamp: Target timestamp in stream time_base units.
            flags: AVSEEK_FLAG_BACKWARD (1) to find entry at or before timestamp.

        Returns:
            AVIndexEntry or None if not found.
        """
        lib.avformat_index_get_entry_from_timestamp.restype = POINTER(AVIndexEntry)
        result = lib.avformat_index_get_entry_from_timestamp(
            byref(stream), c_int64(timestamp), c_int(flags)
        )
        if result:
            return result.contents
        return None

    @property
    def streams(self):
        for i in range(self.av.nb_streams):
            yield self.av.streams[i].contents
