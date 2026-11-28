from ctypes import *
from .include.libavutil import AVDictionaryEntry
from ..core.cuda import load_library

# ffmpeg 9: libavutil 61 (alongside libavcodec/libavformat 63). The versioned
# name comes first — the bare .so symlink only ships with -dev packages and
# may point at a different major.
lib = load_library("libavutil.so.61", "libavutil.so")

lib.av_dict_get.restype = POINTER(AVDictionaryEntry)
lib.av_dict_get.argtypes = [c_void_p, c_char_p, c_void_p, c_int]
lib.av_display_rotation_get.restype = c_double
lib.av_display_rotation_get.argtypes = [c_void_p]

_log_callback_type = CFUNCTYPE(None, c_void_p, c_int, c_char_p, c_void_p)
_noop_log = _log_callback_type(lambda *_: None)
_default_log = cast(lib.av_log_default_callback, _log_callback_type)

AV_LOG_QUIET = -8
AV_LOG_ERROR = 16
AV_LOG_WARNING = 24
AV_LOG_INFO = 32


def set_log_level(level=None):
    """Control FFmpeg's log output. NOTE: this is PROCESS-WIDE — it affects
    every user of this libavutil in the process, not just this package.

    level=None (the state after import): fully silent. A no-op callback is
    installed, because av_log_set_level(AV_LOG_QUIET) alone still lets some
    demuxer messages through to stderr.
    level=<int> (e.g. AV_LOG_WARNING): restore FFmpeg's default stderr
    logger at that level.
    """
    if level is None:
        lib.av_log_set_callback(_noop_log)
        lib.av_log_set_level(AV_LOG_QUIET)
    else:
        lib.av_log_set_callback(_default_log)
        lib.av_log_set_level(int(level))


# Silent by default: the demuxers are chatty on stderr for perfectly usable
# files. Call set_log_level(AV_LOG_WARNING) to get FFmpeg's messages back.
set_log_level(None)


def dict_get(metadata, key):
    """Get a metadata tag value. Returns string or None."""
    entry = lib.av_dict_get(metadata, key.encode("utf-8"), None, 0)
    if entry:
        return entry.contents.value.decode("utf-8")
    return None


def strerror(errnum):
    buf = (c_char * 256)()
    lib.av_strerror(c_int(errnum), buf, 256)
    return buf.value.decode("utf-8")



def display_rotation(matrix_ptr):
    """Counter-clockwise rotation in degrees encoded by a display matrix."""
    return lib.av_display_rotation_get(matrix_ptr)
