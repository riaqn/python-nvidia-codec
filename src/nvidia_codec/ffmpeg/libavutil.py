from ctypes import *
import atexit
import logging
import platform
import threading

from .include.libavutil import AVDictionaryEntry

# Pin the FFmpeg 9 ABI alongside libavcodec and libavformat.
lib = cdll.LoadLibrary("libavutil.so.61")

lib.av_dict_get.restype = POINTER(AVDictionaryEntry)
lib.av_dict_get.argtypes = [c_void_p, c_char_p, c_void_p, c_int]
lib.av_display_rotation_get.restype = c_double
lib.av_display_rotation_get.argtypes = [c_void_p]

# ---- logging ---------------------------------------------------------------
#
# FFmpeg writes its log to stderr by default, and its demuxers are chatty
# there for perfectly usable files. libavutil has ONE log callback per
# process, so whatever this package does with it applies to every user of the
# library in the process. Rather than throwing the messages away, they are
# routed into Python's logging as the "nvidia_codec.ffmpeg" logger, where an
# application can show, filter or ignore them like any other log. The package
# installs a NullHandler (see nvidia_codec/__init__.py), so nothing is printed
# unless the application configures logging.

AV_LOG_QUIET = -8
AV_LOG_PANIC = 0
AV_LOG_FATAL = 8
AV_LOG_ERROR = 16
AV_LOG_WARNING = 24
AV_LOG_INFO = 32
AV_LOG_VERBOSE = 40
AV_LOG_DEBUG = 48

log = logging.getLogger("nvidia_codec.ffmpeg")

_log_callback_type = CFUNCTYPE(None, c_void_p, c_int, c_char_p, c_void_p)
_default_log = cast(lib.av_log_default_callback, _log_callback_type)

lib.av_log_format_line2.restype = c_int
lib.av_log_format_line2.argtypes = [
    c_void_p, c_int, c_char_p, c_void_p, c_char_p, c_int, POINTER(c_int)]

# The callback receives a C va_list, which it can only hand on to
# av_log_format_line2. ctypes can do that where a va_list argument is passed
# as a pointer (x86-64); elsewhere messages are dropped instead.
_CAN_FORMAT = platform.machine() in ("x86_64", "AMD64")

_threshold = AV_LOG_WARNING     # FFmpeg levels above (less severe than) this are dropped
_state_lock = threading.Lock()
_print_prefix = c_int(1)
_partial = ""                   # av_log builds some lines from several calls
_last = None                    # (python level, text) of the last line emitted
_repeats = 0


def _python_level(level):
    if level <= AV_LOG_FATAL:
        return logging.CRITICAL
    if level <= AV_LOG_ERROR:
        return logging.ERROR
    if level <= AV_LOG_WARNING:
        return logging.WARNING
    if level <= AV_LOG_INFO:
        return logging.INFO
    return logging.DEBUG


def _on_log(ptr, level, fmt, vl):
    global _partial, _last, _repeats
    try:
        level &= 0xff           # the upper bits carry a colour hint
        if level > _threshold:
            return
        pylevel = _python_level(level)
        if not log.isEnabledFor(pylevel):
            return
        buf = create_string_buffer(1024)
        with _state_lock:
            length = lib.av_log_format_line2(ptr, level, fmt, vl, buf, len(buf), byref(_print_prefix))
            text = _partial + buf.value.decode("utf-8", "replace")
            # A truncated line may have lost its final newline. Do not
            # keep appending the following records to it indefinitely.
            if length >= len(buf):
                text += "…"
            elif not text.endswith("\n") and len(text) < 4096:
                _partial = text
                return
            _partial = ""
            text = text.rstrip()
            if (pylevel, text) == _last:
                _repeats += 1   # collapse runs, as FFmpeg's own logger does
                return
            repeats, _repeats = _repeats, 0
            previous, _last = _last, (pylevel, text)
        if repeats:
            log.log(previous[0], "(previous message repeated %d more times)", repeats)
        if text:
            log.log(pylevel, "%s", text)
    except Exception:
        pass                    # never let an exception escape into C


_forward_log = _log_callback_type(_on_log if _CAN_FORMAT else (lambda *_: None))


def set_log_level(level=AV_LOG_WARNING):
    """Choose which FFmpeg messages reach the "nvidia_codec.ffmpeg" logger.

    level=<AV_LOG_*>: forward messages at that severity or worse. FFmpeg's
        ERROR / WARNING / INFO map onto the Python levels of the same name;
        anything more verbose arrives as DEBUG. The default after import is
        AV_LOG_WARNING.
    level=None: forward nothing.

    Whether a forwarded message is then actually shown is up to the
    application's logging configuration, as for any library logger.

    NOTE: FFmpeg's log callback is process-wide. Importing this package
    takes it over (nothing is written to stderr by FFmpeg any more), for
    every user of libavutil in the process.
    """
    global _threshold
    _threshold = AV_LOG_QUIET if level is None else int(level)
    lib.av_log_set_level(_threshold)


lib.av_log_set_callback(_forward_log)
set_log_level(AV_LOG_WARNING)


@atexit.register
def _restore_default_log():
    # The callback thunk is freed with this module; FFmpeg threads must not
    # be able to call into it afterwards.
    lib.av_log_set_level(AV_LOG_QUIET)
    lib.av_log_set_callback(_default_log)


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
