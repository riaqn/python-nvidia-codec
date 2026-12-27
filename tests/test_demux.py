"""Metadata tests. Only FFmpeg is required, no GPU or PyTorch."""
from datetime import timedelta
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave

import pytest

import nvidia_codec
from nvidia_codec.utils import AudioTrack, VideoTrack, parse
from nvidia_codec.utils._extradata import _av1_config, _hevc_profile_tier_level


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "音声.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", ""))
        out.writeframes(bytes(1600))
    return path


def test_cpu_only_import_and_parse(wav):
    # -S omits site packages. Block the driver too, even on GPU test hosts.
    script = """
import sys
def block_cuda(event, args):
    if event == "ctypes.dlopen" and args[0] and ("libcuda" in args[0] or "libnvcuvid" in args[0]):
        raise AssertionError(args[0])
sys.addaudithook(block_cuda)
import nvidia_codec.utils as utils
from nvidia_codec.utils import AudioTrack, VideoTrack, parse
track, = parse(sys.argv[1])
assert isinstance(track, AudioTrack) and track.sample_rate == 8000
assert {"Decoder", "Player", "extract_stream_ptr"} <= set(utils.__all__) <= set(dir(utils))
assert "torch" not in sys.modules and "nvidia_codec.core.cuda" not in sys.modules
"""
    root = Path(nvidia_codec.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-S", "-c", script, wav], check=True, timeout=30,
                   env={**os.environ, "PYTHONPATH": str(root)})


def test_filesystem_paths(wav):
    assert parse(wav)[0].mime_codec == "pcm"
    raw = os.fsencode(wav) + b"\xff"
    os.rename(wav, raw)
    assert parse(raw)[0].sample_rate == parse(os.fsdecode(raw))[0].sample_rate == 8000
    with pytest.raises(ValueError, match="null byte"):
        parse(raw + b"\x00other")


@pytest.fixture(scope="module")
def ffmpeg():
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg CLI")
    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"],
                                       text=True, timeout=30)

    def run(*args, encoder=None):
        if encoder and f" {encoder} " not in encoders:
            pytest.skip(f"ffmpeg lacks {encoder}")
        subprocess.run(["ffmpeg", "-v", "error", *args], check=True, timeout=60)

    return run


def test_audio_bitrate_is_probed(ffmpeg, tmp_path):
    path = tmp_path / "tone.aac"
    ffmpeg("-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac", path, encoder="aac")
    track, = parse(path)
    assert isinstance(track, AudioTrack)
    assert track.bit_rate > 0
    assert track.sample_rate == 44100


def test_matroska_duration_excludes_start_delay(ffmpeg, tmp_path):
    path = tmp_path / "offset.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=64x64:rate=25:duration=5",
           "-vf", "setpts=PTS+2/TB", "-c:v", "mpeg4", path, encoder="mpeg4")
    track, = parse(path)
    assert isinstance(track, VideoTrack)
    assert track.time2pts(timedelta(0)) > 0
    assert track.duration == timedelta(seconds=5)


@pytest.mark.parametrize("encoder,codec,tag", [
    ("libx264", "h264", "avc1"),
    ("libx265", "hevc", "hev1"),
])
def test_annex_b_matches_mp4(ffmpeg, tmp_path, encoder, codec, tag):
    mp4 = tmp_path / "clip.mp4"
    ts = tmp_path / "clip.ts"
    raw = tmp_path / f"clip.{codec}"
    opts = ("-x265-params", "log-level=error:pools=1") if codec == "hevc" else ()
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=0.6",
           "-c:v", encoder, "-tag:v", tag, *opts, mp4, encoder=encoder)
    ffmpeg("-i", mp4, "-c", "copy", ts, "-c", "copy", raw)
    expected = parse(mp4)[0].mime_codec
    assert expected.startswith(f"{tag}.")
    assert parse(ts)[0].mime_codec == parse(raw)[0].mime_codec == expected
    if codec == "hevc":
        hvc1 = tmp_path / "hvc1.mp4"
        ffmpeg("-i", mp4, "-c", "copy", "-tag:v", "hvc1", hvc1)
        assert expected.startswith("hev1.1.6.L")
        assert parse(hvc1)[0].mime_codec == "hvc1" + expected[4:]


def test_hevc_sps_emulation_prevention_and_truncation():
    # SPS with a three-byte start code and three emulation prevention bytes.
    sps = bytes.fromhex("000001 4201 01 01 6000000300 9000000300000300 3c")
    assert _hevc_profile_tier_level(sps) == bytes.fromhex("01 60000000 900000000000 3c")
    pps = bytes.fromhex("00000001 4401 c172b46240")
    assert _hevc_profile_tier_level(sps[:-1] + pps) is None
    assert _hevc_profile_tier_level(pps * 2) is None
    assert _hevc_profile_tier_level(b"\x01" * 12) is None


def test_av1_obu_and_ivf_match_mp4(ffmpeg, tmp_path):
    mp4, ivf, obu = (tmp_path / f"clip.{ext}" for ext in ("mp4", "ivf", "obu"))
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=0.3",
           "-pix_fmt", "yuv420p10le", "-c:v", "libaom-av1", "-threads", "2",
           "-cpu-used", "7", mp4, encoder="libaom-av1")
    ffmpeg("-i", mp4, "-c", "copy", ivf, "-c", "copy", "-f", "obu", obu)
    expected = parse(mp4)[0].mime_codec
    assert expected.startswith("av01.0.") and expected.endswith(".10")
    assert parse(ivf)[0].mime_codec == parse(obu)[0].mime_codec == expected


def test_av1_sequence_headers():
    # A temporal delimiter followed by a reduced 12-bit still picture header.
    still = bytes.fromhex("1200 0a07 581da7fbb58c20")
    assert _av1_config(still) == (2, 0, 0, 12)
    # High-profile 8-bit sequence with a two-byte leb128 payload size.
    assert _av1_config(bytes.fromhex("0a8a00 20000003b4ff736be408")) == (1, 0, 0, 8)
    # Timing information, equal picture intervals, level 4.0 and High tier.
    timed = bytes.fromhex("0a13 04000000040000002b000008bb4ff736be5010")
    assert _av1_config(timed) == (0, 8, 1, 10)
    assert _av1_config(still[:-1]) is None
    assert _av1_config(bytes.fromhex("0a02 0000")) is None
    assert _av1_config(bytes.fromhex("0a80")) is None
    assert _av1_config(bytes.fromhex("81000c")) is None


def test_long_ffmpeg_messages_stay_separate(caplog):
    from nvidia_codec.ffmpeg import libavutil as util

    if not util._CAN_FORMAT:
        pytest.skip("platform does not support FFmpeg log formatting")
    with caplog.at_level("WARNING", logger="nvidia_codec.ffmpeg"):
        util.lib.av_log(None, util.AV_LOG_WARNING, b"%s\n", b"x" * 2048)
        util.lib.av_log(None, util.AV_LOG_WARNING, b"next record\n")
    assert caplog.messages[-2].endswith("…")
    assert caplog.messages[-1] == "next record"


def test_bitstream_filter_does_not_drop_system_errors(monkeypatch):
    from errno import ENOMEM
    from nvidia_codec.ffmpeg.common import AVException
    from nvidia_codec.ffmpeg.libavcodec import BSFContext

    def fail(pkt):
        raise AVException(-ENOMEM)

    bsf = BSFContext.__new__(BSFContext)
    monkeypatch.setattr(bsf, "receive_packet", fail)
    with pytest.raises(AVException) as error:
        next(bsf.filter(iter(()), flush=False))
    assert error.value.errnum == -ENOMEM
