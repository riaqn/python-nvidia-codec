"""NVDEC sequence changes and output geometry, using synthetic H.264 streams."""
from datetime import timedelta
import faulthandler
import shutil
import threading
import subprocess

import pytest
import torch


@pytest.fixture(scope="module")
def player():
    if not (shutil.which("ffmpeg") and torch.cuda.is_available()):
        pytest.skip("needs ffmpeg and a CUDA GPU")
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
                              timeout=30, check=True).stdout
    if b" libx264 " not in encoders:
        pytest.skip("needs libx264")
    from nvidia_codec.utils import Player
    return Player


def _h264(size="320x240", frames=5, refs=1, extra=()):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=10",
         "-frames:v", str(frames), "-c:v", "libx264", "-threads", "2", "-g", "50",
         "-bf", "0", "-refs", str(refs), *extra, "-f", "h264", "-"],
        capture_output=True, check=True, timeout=60,
    ).stdout


@pytest.fixture(scope="module")
def clip(player, tmp_path_factory):
    path = tmp_path_factory.mktemp("output") / "base.h264"
    path.write_bytes(_h264())
    return str(path)


def test_display_area_changes_inside_same_coded_size(player, tmp_path):
    # Both sequences occupy 20x15 macroblocks. Only the SPS crop changes.
    path = tmp_path / "crop.h264"
    path.write_bytes(_h264() + _h264("314x238"))
    with player(str(path)) as decoder:
        shapes = [tuple(frame.shape) for _, frame in decoder.frames(torch.uint8)]
    assert shapes == [(3, 240, 320)] * 5 + [(3, 238, 314)] * 5


def test_more_reference_pictures_at_same_resolution(player, tmp_path):
    first = _h264(frames=50, refs=1)
    second = _h264(frames=50, refs=14)
    path = tmp_path / "refs.h264"

    def decode(data):
        path.write_bytes(data)
        with player(str(path)) as decoder:
            return torch.stack([frame for _, frame in decoder.frames(torch.uint8, pixel_format="yuv420p")])

    expected = decode(second)
    joined = decode(first + second)
    assert len(expected) == 50 and len(joined) == 100
    assert torch.equal(joined[50:], expected)


@pytest.mark.parametrize("first_tags, second_tags", [
    (("-colorspace", "bt709", "-color_range", "tv"), ("-colorspace", "smpte170m", "-color_range", "tv")),
    (("-colorspace", "bt709", "-color_range", "tv"), ("-colorspace", "bt709", "-color_range", "pc")),
    (("-colorspace", "bt709", "-color_range", "pc"), ()),
    (("-color_range", "pc"), ("-color_range", "tv")),
])
def test_sequence_color_change_at_same_resolution(player, tmp_path, first_tags, second_tags):
    first, second = _h264(extra=first_tags), _h264(extra=second_tags)
    path = tmp_path / "tags.h264"

    def decode(data):
        path.write_bytes(data)
        with player(str(path)) as decoder:
            return torch.stack([frame for _, frame in decoder.frames(torch.uint8)])

    a, b = decode(first), decode(second)
    assert not torch.equal(a, b)
    assert torch.equal(decode(first + second), torch.cat([a, b]))
    # A probe can read the second sequence's tags before decoding the first.
    assert torch.equal(decode(second + first), torch.cat([b, a]))


@pytest.mark.parametrize("name, callback", [
    ("num_pictures", lambda minimum: minimum - 1),
    ("num_pictures", lambda minimum: 33),
    ("num_pictures", lambda minimum: 7.5),
    ("cropping", lambda h, w: dict(left=0, top=-2, right=w, bottom=h)),
    ("cropping", lambda h, w: dict(left=0, top=0, right=w + 65536, bottom=h)),
    ("cropping", lambda h, w: dict(left=8, top=0, right=8, bottom=h)),
    ("cropping", lambda h, w: dict(left=1, top=0, right=w - 1, bottom=h)),
    ("cropping", lambda h, w: dict(left=0, top=1, right=w, bottom=h)),
    ("target_size", lambda h, w: (h, 0)),
    ("target_size", lambda h, w: (32767, w)),
    ("target_size", lambda h, w: (h, w / 2)),
    ("target_rect", lambda h, w: dict(left=0, top=0, right=w, bottom=h + 1)),
    ("target_rect", lambda h, w: dict(left=0, top=0, right=w)),
    ("target_rect", lambda h, w: dict(left=2, top=2, right=w - 2, bottom=h - 2)),
    ("target_rect", lambda h, w: dict(left=0, top=1, right=w, bottom=h)),
])
def test_invalid_settings_rejected_before_decoder_creation(player, clip, monkeypatch, name, callback):
    from nvidia_codec.core.decode import nvcuvid

    def unexpected_create(*args):
        raise AssertionError("invalid arguments reached cuvidCreateDecoder")

    monkeypatch.setattr(nvcuvid, "cuvidCreateDecoder", unexpected_create)
    with player(clip, **{name: callback}) as decoder, pytest.raises(ValueError, match=name):
        next(decoder.frames(torch.uint8))


def test_odd_crop_size_at_even_origin(player, clip):
    with player(clip) as decoder:
        _, original = next(decoder.frames(torch.uint8))
    crop = lambda h, w: dict(left=2, top=4, right=w - 1, bottom=h - 1)
    with player(clip, cropping=crop) as decoder:
        _, cropped = next(decoder.frames(torch.uint8))
    assert torch.equal(cropped, original[:, 4:-1, 2:-1])


@pytest.mark.parametrize("fmt, allow_high, left, top", [
    ("yuv444p", False, 2, 2),
    ("yuv444p", False, 4, 1),
    ("yuv444p10le", True, 2, 2),
    ("yuv420p10le", True, 2, 2),
    ("yuv420p10le", False, 2, 2),
])
def test_hevc_crop_alignment(player, tmp_path, fmt, allow_high, left, top):
    from nvidia_codec import CodecNotSupportedError

    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"], timeout=30)
    if b" libx265 " not in encoders:
        pytest.skip("needs libx265")
    path = tmp_path / "crop.hevc"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240",
                    "-frames:v", "1", "-c:v", "libx265", "-pix_fmt", fmt,
                    "-x265-params", "log-level=error:pools=1", path], check=True, timeout=60)

    def decode(x, y):
        crop = lambda h, w: dict(left=x, top=y, right=x + 304, bottom=y + 224)
        with player(path, allow_high=allow_high, cropping=crop) as decoder:
            return next(decoder.frames(torch.uint8))[1]

    try:
        assert decode(4, 2).shape == (3, 224, 304)
    except CodecNotSupportedError:
        pytest.skip(f"GPU lacks HEVC {fmt} decoding")
    with pytest.raises(ValueError, match="cropping"):
        decode(left, top)


@pytest.mark.parametrize("pixel_format", ["rgb", "yuv420p"])
def test_full_range_letterbox_is_black(player, tmp_path, pixel_format):
    path = tmp_path / "full.h264"
    path.write_bytes(_h264(extra=("-color_range", "pc")))
    with player(str(path), target_size=lambda h, w: (240, 317),
                target_rect=lambda h, w: dict(left=0, top=12, right=w, bottom=h - 12)) as decoder:
        _, frame = next(decoder.frames(torch.uint8, pixel_format=pixel_format))
    if pixel_format == "yuv420p":
        frame = frame[:240 * 317].view(1, 240, 317)
    assert not frame[:, :12].any()
    assert not frame[:, -12:].any()
    assert frame[:, 12:-12, -1].any()


@pytest.mark.parametrize("level, black", [("tv", 16), ("pc", 0)])
def test_10bit_padding_is_neutral(player, tmp_path, level, black):
    from nvidia_codec import CodecNotSupportedError

    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"], timeout=30)
    if b" libx265 " not in encoders:
        pytest.skip("needs libx265")
    path = tmp_path / "bars.hevc"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240",
                    "-frames:v", "1", "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
                    "-color_range", level, "-colorspace", "bt709",
                    "-x265-params", "log-level=error:pools=1", path], check=True, timeout=60)

    def frame(fmt):
        with player(path, allow_high=True,
                    target_rect=lambda h, w: dict(left=4, top=4, right=w - 4, bottom=h - 4)) as decoder:
            return next(decoder.frames(torch.uint8, pixel_format=fmt))[1]

    try:
        rgb = frame("rgb")
        flat = frame("yuv420p")
        high = frame("yuv420p10le")
    except CodecNotSupportedError:
        pytest.skip("GPU lacks 10-bit HEVC decoding")
    y = flat[:320 * 240].view(240, 320)
    uv = flat[320 * 240:].view(2, 120, 160)
    assert high.dtype == torch.uint16
    y10 = high[:320 * 240].view(240, 320)
    uv10 = high[320 * 240:].view(2, 120, 160)
    for image, border, expected in ((rgb, 4, 0), (y, 4, black), (uv, 2, 128),
                                    (y10, 4, black * 4), (uv10, 2, 512)):
        assert (image[..., :border] == expected).all()
        assert (image[..., -border:] == expected).all()
        assert (image[..., :border, :] == expected).all()
        assert (image[..., -border:, :] == expected).all()


@pytest.mark.parametrize("width,height,x,y", [(317, 238, 0, 12), (316, 239, 12, 0)])
def test_letterbox_preserves_unscaled_odd_axis(player, clip, width, height, x, y):
    def crop(h, w):
        return dict(left=0, top=0, right=width, bottom=height)

    with player(clip, cropping=crop) as decoder:
        _, expected = next(decoder.frames(torch.uint8))
    with player(clip, cropping=crop, target_size=lambda h, w: (h + 2 * y, w + 2 * x),
                target_rect=lambda h, w: dict(left=x, top=y, right=w - x, bottom=h - y)) as decoder:
        _, padded = next(decoder.frames(torch.uint8))
    assert torch.equal(padded[:, y:y + height, x:x + width], expected)


@pytest.fixture
def watchdog():
    faulthandler.dump_traceback_later(60, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def test_reconfigure_can_drop_cancelled_iterator(player, tmp_path, watchdog):
    path = tmp_path / "switch.h264"
    path.write_bytes(_h264(frames=20) + _h264(size="256x192", frames=20))

    def size(h, w):
        if h == 192:
            old.close()
        return h, w

    with player(path, target_size=size) as decoder:
        old = decoder.frames(torch.uint8, queue_size=1)
        assert next(old)[1].shape == (3, 240, 320)
        t, frame = decoder.screenshot(timedelta(seconds=3), torch.uint8, accurate=True)
        assert t == timedelta(seconds=3) and frame.shape == (3, 192, 256)


def test_reconfigure_can_close_its_own_iterator(player, tmp_path, watchdog):
    path = tmp_path / "switch.h264"
    path.write_bytes(_h264(frames=20) + _h264(size="256x192", frames=20))
    reached = threading.Event()
    suspended = threading.Event()
    closed = threading.Event()

    def size(h, w):
        if h == 192:
            reached.set()
            assert suspended.wait(15)
            frames.close()
            closed.set()
        return h, w

    with player(path, target_size=size) as decoder:
        frames = decoder.frames(torch.uint8, queue_size=5)
        for _ in range(18):
            next(frames)
        assert reached.wait(15)
        suspended.set()
        decoder.free()
        assert closed.is_set()
