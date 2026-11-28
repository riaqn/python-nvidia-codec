"""Regression tests for defects found in review. Each test names the bug it pins.

Clips are synthesized with the ffmpeg CLI; tests whose encoder is missing skip.
Needs an NVIDIA GPU. Run with:  python -m pytest tests/
"""
from datetime import timedelta
import faulthandler
import gc
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pytest
import torch

from nvidia_codec import NoFrameError
from nvidia_codec.core.cuviddec import cudaVideoSurfaceFormat
from nvidia_codec.ffmpeg.include.libavutil import AVColorRange, AVColorSpace
from nvidia_codec.utils import AudioTrack, Decoder, Player, VideoTrack, parse
import nvidia_codec.utils.decode as decode_module

W, H, FPS = 320, 240, 25

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and torch.cuda.is_available()),
    reason="needs ffmpeg CLI and a CUDA GPU",
)

_ENCODERS = None


def _has_encoder(name):
    global _ENCODERS
    if _ENCODERS is None:
        _ENCODERS = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                                   capture_output=True, text=True, timeout=30).stdout
    return f" {name} " in _ENCODERS


@pytest.fixture(scope="module")
def media():
    """media(name, *ffmpeg_args, src=..., needs=encoder) -> path, built once."""
    d = tempfile.mkdtemp(prefix="nvc-regress-")
    built = {}

    def make(name, *args, src=f"testsrc2=size={W}x{H}:rate={FPS}:duration=3", needs=None, inputs=None):
        if needs and not _has_encoder(needs):
            pytest.skip(f"ffmpeg lacks {needs}")
        if name not in built:
            path = os.path.join(d, name)
            source = inputs if inputs is not None else ["-f", "lavfi", "-i", src]
            subprocess.run(["ffmpeg", "-v", "error", "-y", *source, *args, path],
                           check=True, timeout=300)
            built[name] = path
        return built[name]

    yield make
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(autouse=True)
def watchdog():
    """Several of these bugs were hangs: dump stacks and die instead of blocking CI."""
    faulthandler.dump_traceback_later(120, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def _h264(media, name="base.mp4", *extra):
    return media(name, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "25", *extra, needs="libx264")


def _ffmpeg_raw(path, pix_fmt):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
                         capture_output=True, check=True, timeout=120).stdout
    return np.frombuffer(out, np.uint8)


# ---- lifecycle -------------------------------------------------------------

def test_leaving_with_block_while_generator_is_live(media):
    """free() used to destroy the NVDEC decoder under the running producer
    thread (SIGSEGV). It must stop the producer first; the generator just ends."""
    clip = media("long.mp4", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
                 "-g", "50", src="testsrc2=size=1280x720:rate=30:duration=8", needs="libx264")
    for _ in range(15):
        with Player(clip) as p:
            g = p.frames(torch.uint8, queue_size=64)
            next(g)
        assert sum(1 for _ in g) == 0
    for _ in range(5):
        with Player(clip) as p:
            g = p.screenshots(torch.uint8, timedelta(seconds=0.5))
            next(g)
        assert sum(1 for _ in g) == 0


def test_use_after_free_is_an_error_not_a_crash(media):
    p = Player(_h264(media))
    p.free()
    p.free()                                    # idempotent
    with pytest.raises(RuntimeError, match="freed"):
        p.screenshot(timedelta(seconds=1), torch.uint8)
    with pytest.raises(RuntimeError, match="freed"):
        list(p.frames(torch.uint8))


def test_new_operation_cancels_the_suspended_one(media):
    with Player(_h264(media)) as p:
        g = p.frames(torch.uint8)
        next(g)
        t, _ = p.screenshot(timedelta(seconds=2), torch.uint8, accurate=True)
        assert abs(t.total_seconds() - 2.0) < 1e-3
        assert sum(1 for _ in g) == 0           # cancelled, not corrupted
        assert sum(1 for _ in p.frames(torch.uint8, start=timedelta(0))) == 75


def test_closing_screenshots_early_releases_slot_locks(media):
    """With VP8/VP9 (displayed in the same packet as decoded) the producer could
    take a slot lock and then fail to enqueue on the shut-down queue; the lock
    stayed held and the next decode into that slot hung forever."""
    clip = media("long.webm", "-pix_fmt", "yuv420p", "-c:v", "libvpx-vp9", "-g", "25",
                 "-b:v", "800k", "-deadline", "realtime", "-cpu-used", "8",
                 src="testsrc2=size=640x360:rate=25:duration=12", needs="libvpx-vp9")
    for _ in range(4):
        p = Player(clip)
        for i, _ in enumerate(p.screenshots(torch.uint8, timedelta(seconds=0.5))):
            time.sleep(0.2)                     # slow consumer: producer blocks on a slot
            if i == 1:
                break
        assert not any(l.locked() for l in p._slot_locks)
        n = sum(1 for _ in p.frames(torch.uint8, start=timedelta(0), end=timedelta(seconds=2)))
        assert n == 51


@pytest.mark.parametrize("codec_args", [
    ("-c:v", "libx264", "-bf", "8", "-b_strategy", "0", "-refs", "6",
     "-x264-params", "b-pyramid=normal:keyint=50"),
    ("-c:v", "libx264", "-g", "25"),
])
def test_minimal_picture_slots_do_not_deadlock(media, codec_args):
    """num_pictures == min is documented as valid. frames(start=) used to hold the
    candidate picture's slot lock on the producer thread, which then blocked on
    it itself as soon as NVDEC wanted that slot back."""
    clip = media(f"slots{abs(hash(codec_args)) % 1000}.mp4", "-pix_fmt", "yuv420p", *codec_args, needs="libx264")
    track = [t for t in parse(clip) if isinstance(t, VideoTrack)][0]
    d = Decoder(track, num_pictures=lambda m: m)
    for target in (0.5, 1.3, 2.2):
        expect = int(target * FPS + 1e-6) / FPS
        pts, _ = next(iter(d.frames(torch.uint8, start=timedelta(seconds=target))))
        assert abs(track.pts2time(pts).total_seconds() - expect) < 1e-3
        t, _ = d.screenshot(timedelta(seconds=target), torch.uint8, accurate=True)
        assert abs(t.total_seconds() - expect) < 1e-3


def test_accurate_screenshot_converts_one_frame(media, monkeypatch):
    """It used to run a full colour conversion for every frame between the
    keyframe and the target."""
    clip = media("gop.mp4", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "75", needs="libx264")
    calls = [0]
    real = decode_module.convert
    monkeypatch.setattr(decode_module, "convert", lambda *a, **k: (calls.__setitem__(0, calls[0] + 1), real(*a, **k))[1])
    with Player(clip) as p:
        t, _ = p.screenshot(timedelta(seconds=2.8), torch.uint8, accurate=True)
    assert abs(t.total_seconds() - 2.8) < 1e-3
    assert calls[0] <= 2


# ---- demux -----------------------------------------------------------------

def test_audio_track_keeps_its_format_context_alive(media):
    """AudioTrack held a view into the demuxer's memory without owning it: for an
    audio-only file the context was freed as parse() returned."""
    clip = media("tone.m4a", "-c:a", "aac", inputs=["-f", "lavfi", "-i", "sine=frequency=440:duration=2"])
    track = parse(clip)[0]
    assert isinstance(track, AudioTrack)
    junk = [parse(clip) for _ in range(30)]
    del junk
    gc.collect()
    churn = [bytearray(4096) for _ in range(20000)]
    assert track.mime_codec == "mp4a.40.2"
    assert track.sample_rate == 44100
    del churn


def test_codec_strings(media):
    hevc = media("hevc.mp4", "-pix_fmt", "yuv420p", "-c:v", "libx265",
                 "-x265-params", "log-level=none", needs="libx265")
    t = [x for x in parse(hevc) if isinstance(x, VideoTrack)][0]
    # Main profile, compatibility flags reversed = 6, plus constraint bytes
    assert t.mime_codec.startswith("hev1.1.6.L")
    av1 = media("av1_10.mp4", "-pix_fmt", "yuv420p10le", "-c:v", "libsvtav1", "-g", "25", needs="libsvtav1")
    t = [x for x in parse(av1) if isinstance(x, VideoTrack)][0]
    assert t.mime_codec.endswith(".10")        # was reported as 12-bit


def test_rotation_is_reported(media):
    base = _h264(media)
    rot = media("rot.mp4", "-c", "copy", inputs=["-display_rotation", "90", "-i", base])
    assert [x for x in parse(rot) if isinstance(x, VideoTrack)][0].rotation == 90.0
    assert [x for x in parse(base) if isinstance(x, VideoTrack)][0].rotation == 0.0


# ---- colour ----------------------------------------------------------------

def _exact_rgb(path, w, h, kr, kb, full):
    """Reference conversion in float64 from ffmpeg's own decoded planes."""
    raw = _ffmpeg_raw(path, "yuv420p").astype(np.float64)
    cw, ch = (w + 1) // 2, (h + 1) // 2
    Y = raw[:w * h].reshape(h, w)
    U = raw[w * h:w * h + cw * ch].reshape(ch, cw).repeat(2, 0).repeat(2, 1)[:h, :w]
    V = raw[w * h + cw * ch:].reshape(ch, cw).repeat(2, 0).repeat(2, 1)[:h, :w]
    if full:
        y, u, v = Y / 255, (U - 128) / 255, (V - 128) / 255
    else:
        y, u, v = (Y - 16) / 219, (U - 128) / 224, (V - 128) / 224
    kg = 1 - kr - kb
    return np.stack([y + 2 * (1 - kr) * v,
                     y - 2 * kb * (1 - kb) / kg * u - 2 * kr * (1 - kr) / kg * v,
                     y + 2 * (1 - kb) * u]).clip(0, 1)


@pytest.mark.parametrize("name,tags,kr,kb,full", [
    ("untagged.mp4", (), 0.299, 0.114, False),
    ("bt709.mp4", ("-colorspace", "bt709", "-color_range", "tv"), 0.2126, 0.0722, False),
    ("bt709.mkv", ("-colorspace", "bt709", "-color_range", "tv"), 0.2126, 0.0722, False),
])
def test_colour_matrix_follows_the_stream_tags(media, name, tags, kr, kb, full):
    """MP4 without a colr atom carries the matrix only in the bitstream; it was
    read before probing, so BT.709 material was converted with BT.601. Also pins
    the arithmetic: exact against a float64 reference, white is 255 / 1.0."""
    clip = media(name, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "25", *tags, needs="libx264")
    ref = _exact_rgb(clip, W, H, kr, kb, full)
    with Player(clip) as p:
        if tags:
            assert p.track.color_space() == AVColorSpace.BT709
            assert p.track.color_range() == AVColorRange.MPEG
        _, u8 = next(iter(p.frames(torch.uint8)))
        _, f32 = next(iter(p.frames(torch.float32, start=timedelta(0))))
    assert np.abs(u8.cpu().numpy().astype(int) - np.rint(ref * 255).astype(int)).max() == 0
    assert np.abs(f32.cpu().numpy() - ref).max() < 1e-5


def test_white_is_white(media, tmp_path):
    """Nominal white (Y=235, U=V=128) used to come out as 254 / 0.9955."""
    raw = tmp_path / "white.yuv"
    raw.write_bytes((bytes([235]) * (W * H) + bytes([128]) * (W * H // 2)) * 5)
    clip = media("white.mp4", "-c:v", "libx264", "-qp", "0",    # no colour flags: they make ffmpeg rescale
                 inputs=["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "25", "-i", str(raw)],
                 needs="libx264")
    ref = _ffmpeg_raw(clip, "yuv420p")
    assert set(ref[:W * H].tolist()) == {235} and set(ref[W * H:].tolist()) == {128}
    with Player(clip) as p:
        _, u8 = next(iter(p.frames(torch.uint8)))
        _, f32 = next(iter(p.frames(torch.float32, start=timedelta(0))))
    assert u8.min().item() == 255
    assert f32.min().item() == pytest.approx(1.0, abs=1e-6)


def test_unsupported_matrix_raises_from_screenshot(media):
    """screenshot() used to RETURN the exception object in place of the frame."""
    # re-tag an existing stream as YCgCo (matrix_coefficients 8) without re-encoding
    clip = media("ycgco.mkv", "-c", "copy", "-bsf:v", "h264_metadata=matrix_coefficients=8",
                 inputs=["-i", _h264(media)])
    with Player(clip) as p:
        if p.track.color_space() != AVColorSpace.YCGCO:
            pytest.skip("encoder did not write the tag")
        with pytest.raises(ValueError, match="color space"):
            p.screenshot(timedelta(seconds=1), torch.uint8)
        _, r = next(iter(p.frames(torch.uint8, start=timedelta(0))))
        assert isinstance(r, ValueError)        # frames() reports per-frame errors in-band


# ---- formats ---------------------------------------------------------------

def test_odd_frame_size_is_sample_exact(media):
    """Odd sizes failed on every frame; NVDEC also leaves the last row/column
    black unless the surface is allocated on the even grid."""
    clip = media("odd.webm", "-vf", "scale=321:241,format=yuv420p", "-c:v", "libvpx-vp9",
                 "-g", "25", "-b:v", "2000k", needs="libvpx-vp9")
    with Player(clip) as p:
        assert (p.width, p.height) == (321, 241)
        _, yuv = next(iter(p.frames(torch.uint8, pixel_format="yuv420p")))
        assert (p.target_width, p.target_height) == (321, 241)
        assert (p.surface_width, p.surface_height) == (322, 242)
        _, rgb = next(iter(p.frames(torch.uint8, start=timedelta(0))))
        n = sum(1 for _, x in p.frames(torch.uint8, start=timedelta(0)) if not isinstance(x, Exception))
    assert rgb.shape == (3, 241, 321)
    assert n == 75
    ref = _ffmpeg_raw(clip, "yuv420p")
    assert yuv.shape == ref.shape and bool((yuv.cpu().numpy() == ref).all())


def test_odd_target_size(media):
    with Player(_h264(media), target_size=lambda h, w: (121, 161)) as p:
        _, frame = next(iter(p.frames(torch.uint8)))
    assert frame.shape == (3, 121, 161)
    assert frame[:, -1, :].float().mean() > 20 and frame[:, :, -1].float().mean() > 20   # edges are filled


def test_10bit_av1_decodes(media):
    """The GPU offers only 16-bit output for 10-bit AV1; the surface format was
    chosen as if 8-bit were always available, so it could not be decoded at all."""
    clip = media("av1_10.mp4", "-pix_fmt", "yuv420p10le", "-c:v", "libsvtav1", "-g", "25", needs="libsvtav1")
    try:
        p = Player(clip)
        frames = list(p.frames(torch.uint8))
    except Exception as e:
        if "not supported" in str(e):
            pytest.skip("GPU has no AV1 decoder")
        raise
    assert len(frames) == 75 and not any(isinstance(f, Exception) for _, f in frames)
    assert p.surface_format == cudaVideoSurfaceFormat.P016
    _, yuv = next(iter(p.frames(torch.uint8, start=timedelta(0), pixel_format="yuv420p")))
    ref = _ffmpeg_raw(clip, "yuv420p").astype(int)
    assert np.abs(yuv.cpu().numpy().astype(int) - ref).max() <= 1


# ---- timestamps ------------------------------------------------------------

def _pts(path, **kw):
    with Player(path) as p:
        return [pts for pts, _ in p.frames(torch.uint8, **kw)], p


def test_mpeg_ps_timestamps_are_monotonic(media):
    """MPEG-PS stamps only some frames. Substituting dts for the rest gave
    duplicate and backwards timestamps."""
    clip = media("ps.mpg", "-pix_fmt", "yuv420p", "-c:v", "mpeg2video", "-bf", "2", "-g", "12")
    pts, _ = _pts(clip)
    assert len(pts) == 75
    assert {b - a for a, b in zip(pts, pts[1:])} == {3600}


def test_avi_timestamps_are_regular(media):
    clip = media("b.avi", "-pix_fmt", "yuv420p", "-c:v", "mpeg4", "-bf", "2", "-g", "12")
    pts, _ = _pts(clip)
    assert len(pts) == 75
    assert len({b - a for a, b in zip(pts, pts[1:])}) == 1


def test_vp9_hidden_frames_do_not_shift_timestamps(media):
    """Each hidden (alt-ref) frame made NVDEC repeat a timestamp and label every
    following frame one frame early until the next keyframe."""
    clip = media("long.webm", "-pix_fmt", "yuv420p", "-c:v", "libvpx-vp9", "-g", "25",
                 "-b:v", "800k", "-deadline", "realtime", "-cpu-used", "8",
                 src="testsrc2=size=640x360:rate=25:duration=12", needs="libvpx-vp9")
    pts, _ = _pts(clip)
    assert pts == [i * 40 for i in range(300)]
    window, _ = _pts(clip, start=timedelta(0), end=timedelta(seconds=2))
    assert len(window) == 51


def test_raw_elementary_stream_gets_timestamps_and_seeks(media):
    base = _h264(media)
    raw = media("raw.h264", "-c", "copy", "-bsf:v", "h264_mp4toannexb", inputs=["-i", base])
    with Player(raw) as p:
        assert p.track.timestamped is False
        times = [p.track.pts2time(pts).total_seconds() for pts, _ in p.frames(torch.uint8)]
        assert len(times) == 75
        assert all(abs(t - i / FPS) < 1e-6 for i, t in enumerate(times))
        t, _ = p.screenshot(timedelta(seconds=1), torch.uint8, accurate=True)
        assert abs(t.total_seconds() - 1.0) < 1e-6
        t, _ = p.screenshot(timedelta(seconds=0.5), torch.uint8, accurate=True)   # backwards
        assert abs(t.total_seconds() - 0.48) < 1e-6


# ---- stream changes, damage, rotation, logging ----------------------------

def test_resolution_change_mid_stream(media, tmp_path):
    """Used to raise 'decoder already initialized with different format'."""
    small = _h264(media)
    big = media("big.mp4", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "25",
                src="testsrc2=size=640x360:rate=25:duration=2", needs="libx264")
    listing = tmp_path / "list.txt"
    listing.write_text(f"file '{small}'\nfile '{big}'\nfile '{small}'\n")
    clip = media("switch.mkv", "-c", "copy", inputs=["-f", "concat", "-safe", "0", "-i", str(listing)])
    with Player(clip) as p:
        shapes = [tuple(f.shape) for _, f in p.frames(torch.uint8, queue_size=2)]
        assert shapes == [(3, 240, 320)] * 75 + [(3, 360, 640)] * 50 + [(3, 240, 320)] * 75
        for target, shape in ((4.0, (3, 360, 640)), (1.0, (3, 240, 320)), (6.0, (3, 240, 320))):
            t, frame = p.screenshot(timedelta(seconds=target), torch.uint8, accurate=True)
            assert abs(t.total_seconds() - target) < 1e-3 and tuple(frame.shape) == shape
        sampled = {tuple(f.shape) for _, f, _ in p.screenshots(torch.uint8, timedelta(seconds=0.5))}
        assert sampled == {(3, 240, 320), (3, 360, 640)}
    with Player(clip, target_size=lambda h, w: (120, 160)) as p:       # a fixed size stays fixed
        assert {tuple(f.shape) for _, f in p.frames(torch.uint8, queue_size=2)} == {(3, 120, 160)}


def test_bit_depth_change_mid_stream(media, tmp_path):
    a = media("d8.ts", "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", "log-level=none:keyint=25",
              src="testsrc2=size=640x360:rate=25:duration=2", needs="libx265")
    b = media("d10.ts", "-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-x265-params", "log-level=none:keyint=25",
              "-output_ts_offset", "2", src="testsrc2=size=320x240:rate=25:duration=2", needs="libx265")
    joined = tmp_path / "depth.ts"
    joined.write_bytes(open(a, "rb").read() + open(b, "rb").read())
    with Player(str(joined), allow_high=True) as p:
        seen = []
        for _, f in p.frames(torch.float32, queue_size=1):
            seen.append((tuple(f.shape), p.surface_format.value))
    assert seen == [((3, 360, 640), cudaVideoSurfaceFormat.NV12)] * 50 + [((3, 240, 320), cudaVideoSurfaceFormat.P016)] * 50


def test_corrupt_packets_are_dropped_not_fatal(media, tmp_path):
    """One packet the bitstream filter rejected used to abort the whole decode."""
    data = bytearray(open(_h264(media), "rb").read())
    for offset in range(len(data) // 4, len(data) * 3 // 4, 3000):
        data[offset:offset + 400] = os.urandom(400)
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(data)
    with Player(str(bad)) as p:
        frames = list(p.frames(torch.uint8))
    assert 25 <= len(frames) <= 75
    assert not any(isinstance(f, Exception) for _, f in frames)


@pytest.mark.parametrize("angle", [90, -90, 180])
def test_autorotate_matches_ffmpeg(media, angle):
    base = _h264(media)
    clip = media(f"rot{angle}.mp4", "-c", "copy", inputs=["-display_rotation", str(angle), "-i", base])
    with Player(clip) as p:                                  # default: frames as stored
        _, stored = next(iter(p.frames(torch.uint8)))
        assert stored.shape == (3, H, W) and abs(p.track.rotation) in (90.0, 180.0)
    with Player(clip, autorotate=True) as p:
        _, rgb = next(iter(p.frames(torch.uint8)))
        _, yuv = next(iter(p.frames(torch.uint8, start=timedelta(0), pixel_format="yuv420p")))
        size = (p.output_width, p.output_height)
    assert size == ((H, W) if abs(angle) == 90 else (W, H))
    assert rgb.shape == (3, size[1], size[0])
    ref = _ffmpeg_raw(clip, "yuv420p")                       # ffmpeg applies the rotation itself
    assert yuv.shape == ref.shape and bool((yuv.cpu().numpy() == ref).all())


def test_untagged_hd_is_converted_as_bt709(media):
    clip = media("hd.mp4", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "25",
                 src="testsrc2=size=1280x720:rate=25:duration=1", needs="libx264")
    with Player(clip) as p:
        assert p.track.color_space() == AVColorSpace.UNSPECIFIED
        assert p.track.guessed_color_space() == AVColorSpace.BT709
        _, u8 = next(iter(p.frames(torch.uint8)))
    ref709 = np.rint(_exact_rgb(clip, 1280, 720, 0.2126, 0.0722, False) * 255).astype(int)
    assert np.abs(u8.cpu().numpy().astype(int) - ref709).max() <= 1
    small = [t for t in parse(_h264(media)) if isinstance(t, VideoTrack)][0]
    assert small.guessed_color_space() == AVColorSpace.BT470BG


def test_ffmpeg_messages_go_to_python_logging(media, tmp_path):
    truncated = tmp_path / "truncated.mp4"
    truncated.write_bytes(open(_h264(media), "rb").read()[:20000])
    script = (
        "import sys, logging\n"
        "if sys.argv[2] == 'configured': logging.basicConfig(level=logging.WARNING, format='%(name)s|%(levelname)s|%(message)s')\n"
        "from nvidia_codec.utils import parse\n"
        "try: parse(sys.argv[1])\n"
        "except Exception as e: print('raised', type(e).__name__)\n")
    def run(mode):
        return subprocess.run([os.sys.executable, "-c", script, str(truncated), mode],
                              capture_output=True, text=True, timeout=120)
    quiet = run("default")
    assert "raised AVException" in quiet.stdout
    assert quiet.stderr == ""                                # nothing printed unless logging is set up
    shown = run("configured")
    assert "nvidia_codec.ffmpeg|ERROR|" in shown.stderr and "moov atom not found" in shown.stderr


# ---- seeking and sampling on index-less containers ------------------------

def _ts_long_gop(media):
    return media("longgop.ts", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
                 "-g", "100", "-bf", "2", src="testsrc2=size=320x240:rate=25:duration=40", needs="libx264")


def test_ts_seek_does_not_decode_from_the_start(media, monkeypatch):
    """The keyframe search on MPEG-TS stepped back blindly, almost never landed
    on a keyframe, and fell back to decoding the file from its beginning on
    every seek: seconds per seek, growing with the position."""
    sent = [0]
    real = Decoder.send
    def counting(self, packet):
        sent[0] += packet is not None
        return real(self, packet)
    monkeypatch.setattr(Decoder, "send", counting)
    with Player(_ts_long_gop(media)) as p:
        for target in (35.5, 12.3, 27.9):
            sent[0] = 0
            t, _ = p.screenshot(timedelta(seconds=target), torch.uint8, accurate=True)
            assert abs(t.total_seconds() - int(target * FPS) / FPS) < 1e-3
            assert sent[0] <= 110, f"{sent[0]} packets decoded to reach {target} s (GOP is 100 frames)"


@pytest.mark.parametrize("container,codec_args", [
    ("mp4", ("-c:v", "libx264", "-g", "25", "-bf", "3")),
    ("mkv", ("-c:v", "libx264", "-g", "25", "-bf", "3")),
    ("ts", ("-c:v", "libx264", "-g", "25", "-bf", "3")),
    ("ts", ("-c:v", "libx264", "-g", "25", "-bf", "3", "-x264-params", "open-gop=1")),
    ("ts", ("-c:v", "mpeg2video", "-g", "12", "-bf", "2")),
    ("mkv", ("-c:v", "mpeg2video", "-g", "12", "-bf", "2")),
])
def test_every_frame_is_reachable_and_genuine_after_a_seek(media, container, codec_args):
    """For each frame: a fast screenshot, an accurate one and frames(start=)
    must return a real picture (identical to the one a sequential decode
    produces for that timestamp), and the accurate ones exactly that frame."""
    name = f"seek{abs(hash(codec_args)) % 10000}.{container}"
    clip = media(name, "-pix_fmt", "yuv420p", *codec_args,
                 needs=codec_args[1] if codec_args[1].startswith("lib") else None)
    with Player(clip) as p:
        full = {pts: frame for pts, frame in p.frames(torch.uint8)}
        assert len(full) == 75
        for pts, expected in full.items():
            target = p.track.pts2time(pts) + timedelta(milliseconds=10)
            t, fast = p.screenshot(target, torch.uint8)
            assert bool((fast == full[p.track.time2pts(t)]).all()), f"fast screenshot near {target}"
            t, exact = p.screenshot(target, torch.uint8, accurate=True)
            assert p.track.time2pts(t) == pts and bool((exact == expected).all())
            first_pts, first = next(iter(p.frames(torch.uint8, start=target)))
            assert first_pts == pts and bool((first == expected).all())


@pytest.mark.parametrize("container", ["mp4", "mkv", "ts"])
@pytest.mark.parametrize("interval", [1.0, 5.0])
def test_screenshots_cover_the_whole_video_at_the_interval(media, container, interval):
    """On MPEG-TS the demuxer's 'keyframe index' lists every packet its seeks
    touched; planning from it gave irregular samples, gaps over the interval,
    spurious errors, and results that depended on what had run before. And
    without start_kts sampling must begin at the first frame, not wherever a
    previous call left the demuxer."""
    base = _ts_long_gop(media)
    clip = base if container == "ts" else media(f"longgop.{container}", "-c", "copy", inputs=["-i", base])

    def sample(p):
        out = list(p.screenshots(torch.uint8, timedelta(seconds=interval)))
        assert not any(isinstance(f, Exception) for _, f, _ in out)
        return [round(t.total_seconds(), 2) for t, _, _ in out]

    with Player(clip) as p:
        times = sample(p)
        assert times[0] == 0.0 and times[-1] >= 40 - interval - 0.05
        gaps = [b - a for a, b in zip(times, times[1:])]
        assert min(gaps) > 0 and max(gaps) <= interval + 1e-6
        p.screenshot(timedelta(seconds=17), torch.uint8, accurate=True)
        assert sample(p) == times                       # independent of earlier operations
        next(iter(p.frames(torch.uint8, start=timedelta(seconds=30))))
        assert sample(p) == times


# ---- API -------------------------------------------------------------------

def test_argument_validation_is_eager(media):
    with Player(_h264(media)) as p:
        with pytest.raises(ValueError):
            p.frames(torch.uint8, pixel_format="bgr")
        with pytest.raises(ValueError):
            p.frames(torch.int32)
        with pytest.raises(ValueError):
            p.frames(torch.uint8, start=timedelta(seconds=1), start_pts=0)
        with pytest.raises(ValueError):
            p.frames(torch.uint8, end=timedelta(seconds=1), end_pts=0)
        assert (p.width, p.height) == (W, H)    # before anything was decoded
        window = list(p.frames(torch.uint8, start=timedelta(seconds=1), end=timedelta(seconds=2)))
        assert len(window) == 26                # both ends inclusive
        t, _ = p.screenshot(timedelta(seconds=99), torch.uint8, accurate=True)
        assert abs(t.total_seconds() - 2.96) < 1e-3   # past the end: last frame


def test_error_classes():
    """CUDAError (context could not be set up: a device-level failure) stays
    importable and distinct from per-file NVDEC errors; unknown codes format."""
    from nvidia_codec.core.cuda import CUDAError, CUError, Device
    assert issubclass(CUDAError, CUError)
    assert not isinstance(CUError(801), CUDAError)
    assert str(CUError(2)) == "out of memory"
    assert "123456" in str(CUError(123456))
    with pytest.raises(CUDAError):
        with Device(99):
            pass


def test_importing_does_not_initialise_cuda():
    """The package must stay importable in a process that forks before using the GPU."""
    code = ("import nvidia_codec.utils, nvidia_codec.core.cuda as c, torch;"
            "assert not c._initialized and not c._primary; assert not torch.cuda.is_initialized()")
    subprocess.run([os.sys.executable, "-c", code], check=True, timeout=120)
