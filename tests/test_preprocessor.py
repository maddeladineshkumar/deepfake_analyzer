"""
Test suite for Media Preprocessor (Phase 1) of WhatsApp Panic Shield.
Covers audio normalization, silent video keyframe extraction, corrupt payload rejection,
/dev/shm tmpfs hygiene, and latency SLA verification.
"""

import gc
import io
import os
import struct
import subprocess
import tempfile
import time
import warnings
from typing import cast
from unittest import mock

import av
import numpy as np
import pytest
import soundfile as sf
from PIL import Image
from pydantic import ValidationError

from backend.app.core.errors import (
    AudioExtractionError,
    InvalidMediaError,
    MediaProcessingTimeoutError,
    MediaStorageError,
    PanicShieldError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from backend.app.schemas.preprocessor import PreprocessedMedia
from backend.app.services import preprocessor as preprocessor_mod
from backend.app.services.preprocessor import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    SHM_DIR,
    _decode_audio_stream,
    _detect_magic_media_type,
    _extract_video_keyframes,
    _is_attached_pic_stream,
    _resolve_shm_dir,
    _validate_container_integrity,
    preprocess_media,
)


def test_voice_note_normalization() -> None:
    """Verify voice note decoding, resampling to 16kHz Mono float32, and WAV bytes."""
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    with open(path, "rb") as f:
        data = f.read()
    result = preprocess_media(data, filename="voice_clone_1.wav")
    assert isinstance(result, PreprocessedMedia)
    assert result.media_type == "audio"
    assert result.has_audio is True
    assert result.has_visual is False
    assert result.audio_samples_16k is not None
    assert result.audio_samples_16k.dtype == np.float32
    assert -1.05 <= np.max(result.audio_samples_16k) <= 1.05
    assert -1.05 <= np.min(result.audio_samples_16k) <= 1.05
    assert result.duration_seconds > 0.0
    assert result.audio_pcm_bytes is not None
    assert len(result.audio_pcm_bytes) > 0
    assert len(result.keyframes) == 0


def test_silent_video_pipeline() -> None:
    """Verify silent MP4 video extraction (0 audio streams) and keyframe sampling."""
    path = "tests/benchmark_data/videos/edge_silent_cctv.mp4"
    if not os.path.exists(path):
        pytest.skip(f"Test video missing: {path}")
    with open(path, "rb") as f:
        data = f.read()
    result = preprocess_media(data, filename="edge_silent_cctv.mp4")
    assert isinstance(result, PreprocessedMedia)
    assert result.media_type == "video"
    assert result.has_visual is True
    assert result.has_audio is False
    assert result.audio_samples_16k is None
    assert result.audio_pcm_bytes is None
    assert len(result.keyframes) == 3
    for kf in result.keyframes:
        assert isinstance(kf, Image.Image)
        assert kf.mode == "RGB"
        assert max(kf.size) <= 512
    assert result.duration_seconds > 0.0


def test_corrupt_upload_rejection() -> None:
    """Verify truncated/corrupt image file triggers InvalidMediaError."""
    path = "tests/benchmark_data/images/edge_corrupt.jpg"
    with open(path, "rb") as f:
        data = f.read()
    with pytest.raises(InvalidMediaError):
        preprocess_media(data, filename="edge_corrupt.jpg")


def test_empty_payload_rejection() -> None:
    """Verify 0-byte payload unconditionally raises InvalidMediaError."""
    with pytest.raises(InvalidMediaError):
        preprocess_media(b"", filename="empty.mp3")


def test_unsupported_format_rejection() -> None:
    """Verify non-media binary payload raises UnsupportedFormatError (415)."""
    with pytest.raises(UnsupportedFormatError):
        preprocess_media(b"MZ\x90\x00\x03\x00\x00\x00", filename="malicious.exe")


def test_dev_shm_hygiene_stress() -> None:
    """Verify repeated temporary file creation leaves zero lingering files in /dev/shm."""
    path = "tests/benchmark_data/audio/voice_clone_2.wav"
    with open(path, "rb") as f:
        data = f.read()
    before_files = set(os.listdir("/dev/shm"))
    for _ in range(15):
        res = preprocess_media(data, filename="voice_clone_2.wav")
        assert res.has_audio is True
    after_files = set(os.listdir("/dev/shm"))
    new_files = after_files - before_files
    leaked_temp = [f for f in new_files if f.startswith("tmp")]
    assert len(leaked_temp) == 0, f"Leaked temporary files in /dev/shm: {leaked_temp}"


def test_preprocessor_latency_sla() -> None:
    """Verify image preprocessing completes well within the 120ms SLA threshold."""
    path = "tests/benchmark_data/images/debunk_1.jpg"
    with open(path, "rb") as f:
        data = f.read()
    t0 = time.perf_counter()
    res = preprocess_media(data, filename="debunk_1.jpg")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.has_visual is True
    assert elapsed_ms < 120.0, f"Latency SLA violated: {elapsed_ms:.2f}ms >= 120ms"


def test_multichannel_audio_downmix() -> None:
    """Verify stereo audio file is accurately downmixed to mono 16kHz."""
    sr = 44100
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    ch1 = 0.5 * np.sin(2 * np.pi * 440 * t)
    ch2 = 0.3 * np.sin(2 * np.pi * 880 * t)
    stereo = np.column_stack((ch1, ch2)).astype(np.float32)

    bio = io.BytesIO()
    sf.write(bio, stereo, sr, format="WAV")
    raw_wav = bio.getvalue()

    result = preprocess_media(raw_wav, filename="stereo_test.wav")
    assert result.has_audio is True
    assert result.audio_samples_16k is not None
    assert result.audio_samples_16k.ndim == 1
    assert result.audio_samples_16k.dtype == np.float32
    assert -1.0 <= np.max(result.audio_samples_16k) <= 1.0


def test_video_with_audio_pipeline() -> None:
    """Verify MP4 video containing both video and audio streams populates both modalities."""
    path = "/dev/shm/test_synth_av.mp4"
    c = av.open(path, mode="w", format="mp4")
    try:
        try:
            vstream = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vstream.width = 64
            vstream.height = 64
            vstream.pix_fmt = "yuv420p"

            astream = cast(av.AudioStream, c.add_stream("aac", rate=44100))
            astream.layout = "stereo"
            astream.format = "fltp"

            for i in range(10):
                img = Image.new("RGB", (64, 64), color=(0, i * 20, 0))
                vf = av.VideoFrame.from_image(img)
                for p in vstream.encode(vf):
                    c.mux(p)
            for p in vstream.encode():
                c.mux(p)

            audio_data = np.sin(2 * np.pi * 440 * np.linspace(0, 0.4, 44100 * 4 // 10)).astype(np.float32)
            planar_data = np.vstack((audio_data, audio_data))
            af = av.AudioFrame.from_ndarray(planar_data, format="fltp", layout="stereo")
            af.rate = 44100
            for p in astream.encode(af):
                c.mux(p)
            for p in astream.encode():
                c.mux(p)
        finally:
            c.close()

        with open(path, "rb") as f:
            synth_bytes = f.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)

    result = preprocess_media(synth_bytes, filename="test_synth_av.mp4")
    assert result.media_type == "video"
    assert result.has_visual is True
    assert result.has_audio is True
    assert len(result.keyframes) == 3
    assert result.audio_samples_16k is not None
    assert result.audio_pcm_bytes is not None


def test_video_fewer_than_3_frames_duplication() -> None:
    """Verify 1-frame and 2-frame videos duplicate the final frame to yield exactly 3 keyframes."""
    path_1frame = "/dev/shm/test_1frame.mp4"
    try:
        c = av.open(path_1frame, mode="w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width = 64
            vs.height = 64
            vs.pix_fmt = "yuv420p"
            img = Image.new("RGB", (64, 64), color=(255, 0, 0))
            vf = av.VideoFrame.from_image(img)
            for p in vs.encode(vf):
                c.mux(p)
            for p in vs.encode():
                c.mux(p)
        finally:
            c.close()

        with open(path_1frame, "rb") as f:
            data_1f = f.read()
    finally:
        if os.path.exists(path_1frame):
            os.unlink(path_1frame)

    res_1f = preprocess_media(data_1f, filename="test_1frame.mp4")
    assert len(res_1f.keyframes) == 3

    path_2frames = "/dev/shm/test_2frames.mp4"
    try:
        c = av.open(path_2frames, mode="w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width = 64
            vs.height = 64
            vs.pix_fmt = "yuv420p"
            for color in [(255, 0, 0), (0, 255, 0)]:
                img = Image.new("RGB", (64, 64), color=color)
                vf = av.VideoFrame.from_image(img)
                for p in vs.encode(vf):
                    c.mux(p)
            for p in vs.encode():
                c.mux(p)
        finally:
            c.close()

        with open(path_2frames, "rb") as f:
            data_2f = f.read()
    finally:
        if os.path.exists(path_2frames):
            os.unlink(path_2frames)

    res_2f = preprocess_media(data_2f, filename="test_2frames.mp4")
    assert len(res_2f.keyframes) == 3


def test_edge_audio_files() -> None:
    """Verify short audio and silent audio files decode without errors."""
    short_path = "tests/benchmark_data/audio/edge_short_audio.wav"
    with open(short_path, "rb") as f:
        data_short = f.read()
    res_short = preprocess_media(data_short, filename="edge_short_audio.wav")
    assert res_short.has_audio is True
    assert res_short.audio_samples_16k is not None
    assert len(res_short.audio_samples_16k) == 4800

    silent_path = "tests/benchmark_data/audio/edge_silent_audio.wav"
    with open(silent_path, "rb") as f:
        data_silent = f.read()
    res_silent = preprocess_media(data_silent, filename="edge_silent_audio.wav")
    assert res_silent.has_audio is True
    assert res_silent.audio_samples_16k is not None
    assert np.all(res_silent.audio_samples_16k == 0.0)


def test_missing_extension_probing() -> None:
    """Verify file without extension is accurately identified as image via probing."""
    path = "tests/benchmark_data/images/debunk_2.jpg"
    with open(path, "rb") as f:
        data = f.read()
    res = preprocess_media(data, filename="debunk_no_ext")
    assert res.media_type == "image"
    assert res.has_visual is True
    assert res.has_audio is False
    assert len(res.keyframes) == 1


def test_error_hierarchy_http_codes() -> None:
    """Verify all domain exceptions inherit from PanicShieldError with correct status codes."""
    base = PanicShieldError("base error", status_code=400)
    assert base.status_code == 400
    assert str(base) == "base error"

    inv = InvalidMediaError()
    assert isinstance(inv, PanicShieldError)
    assert inv.status_code == 400

    uns = UnsupportedFormatError()
    assert isinstance(uns, PanicShieldError)
    assert uns.status_code == 415

    timeout = MediaProcessingTimeoutError()
    assert isinstance(timeout, PanicShieldError)
    assert timeout.status_code == 504

    aud = AudioExtractionError()
    assert isinstance(aud, PanicShieldError)
    assert aud.status_code == 422


def test_video_keyframe_uniqueness_on_truncated_metadata() -> None:
    """Verify 4-frame video returns 3 distinct keyframes even if duration metadata is mismatched."""
    path = "/dev/shm/test_mismatch.mp4"
    try:
        c = av.open(path, "w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width, vs.height, vs.pix_fmt = 64, 64, "yuv420p"
            colors = [(0, 0, 0), (50, 50, 50), (100, 100, 100), (150, 150, 150)]
            for color in colors:
                img = Image.new("RGB", (64, 64), color=color)
                for p in vs.encode(av.VideoFrame.from_image(img)):
                    c.mux(p)
            for p in vs.encode():
                c.mux(p)
        finally:
            c.close()

        cin = av.open(path)
        try:
            vs_in = cin.streams.video[0]
            # Pass duration_seconds=10.0 to simulate false/truncated container metadata
            kfs, dur = _extract_video_keyframes(cin, vs_in, duration_seconds=10.0, temp_path=path)
        finally:
            cin.close()
    finally:
        if os.path.exists(path):
            os.unlink(path)

    assert len(kfs) == 3
    # Verify that the 3 keyframes are distinct (not all collapsed to the 4th frame)
    pixel_colors = [kf.getpixel((0, 0)) for kf in kfs]
    assert len(set(pixel_colors)) == 3, f"Keyframes collapsed to duplicates: {pixel_colors}"
    assert dur > 0.0


def test_video_with_corrupt_audio_fallback() -> None:
    """Verify video with failing audio stream extracts visual keyframes with has_audio=False."""
    path = "/dev/shm/test_synth_av.mp4"
    try:
        c = av.open(path, mode="w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width = 64
            vs.height = 64
            vs.pix_fmt = "yuv420p"
            as_ = cast(av.AudioStream, c.add_stream("aac", rate=44100))
            as_.layout = "stereo"
            as_.format = "fltp"

            for _ in range(5):
                img = Image.new("RGB", (64, 64), (0, 0, 0))
                for p in vs.encode(av.VideoFrame.from_image(img)):
                    c.mux(p)
            for p in vs.encode():
                c.mux(p)

            audio_data = np.zeros(4410, dtype=np.float32)
            af = av.AudioFrame.from_ndarray(np.vstack((audio_data, audio_data)), format="fltp", layout="stereo")
            af.rate = 44100
            for p in as_.encode(af):
                c.mux(p)
            for p in as_.encode():
                c.mux(p)
        finally:
            c.close()

        with open(path, "rb") as f:
            b = f.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)

    # Mock audio decoding returning 0 chunks
    with mock.patch("backend.app.services.preprocessor._decode_audio_stream", return_value=(False, None, None)):
        res = preprocess_media(b, "test_synth_av.mp4")
        assert res.media_type == "video"
        assert res.has_visual is True
        assert res.has_audio is False
        assert res.audio_samples_16k is None
        assert res.audio_pcm_bytes is None
        assert len(res.keyframes) == 3


def test_audio_zero_frames_rejection() -> None:
    """Verify audio file decoding 0 frames raises InvalidMediaError (400)."""
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    with open(path, "rb") as f:
        b = f.read()

    with mock.patch("backend.app.services.preprocessor._decode_audio_stream", return_value=(False, None, None)):
        with pytest.raises(InvalidMediaError) as exc_info:
            preprocess_media(b, "voice_clone_1.wav")
        assert "no decodable audio frames" in str(exc_info.value)


def test_audio_only_in_video_container() -> None:
    """Verify MP4 container with only audio stream is accurately classified as media_type='audio'."""
    path = "/dev/shm/test_audio_only.mp4"
    try:
        c = av.open(path, "w", format="mp4")
        try:
            as_ = cast(av.AudioStream, c.add_stream("aac", rate=44100))
            as_.layout = "stereo"
            as_.format = "fltp"

            audio_data = np.zeros(44100, dtype=np.float32)
            af = av.AudioFrame.from_ndarray(np.vstack((audio_data, audio_data)), format="fltp", layout="stereo")
            af.rate = 44100
            for p in as_.encode(af):
                c.mux(p)
            for p in as_.encode():
                c.mux(p)
        finally:
            c.close()

        with open(path, "rb") as f:
            b = f.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)

    res = preprocess_media(b, "audio_in_mp4.mp4")
    assert res.media_type == "audio"
    assert res.has_audio is True
    assert res.has_visual is False
    assert res.duration_seconds > 0.0
    assert len(res.keyframes) == 0


def test_error_message_path_sanitization() -> None:
    """Verify internal /dev/shm paths are not leaked in exception messages."""
    try:
        preprocess_media(b"RIFF\x00\x00\x00\x00WAVEfmt ", filename="user_secret.wav")
    except InvalidMediaError as e:
        assert "/dev/shm" not in str(e), f"Leaked temporary file path in error message: {e}"
        assert "user_secret.wav" in str(e)


def test_magic_number_detection_extensionless_corrupt() -> None:
    """Verify extensionless corrupt JPEG raises InvalidMediaError (400) via magic bytes."""
    path = "tests/benchmark_data/images/edge_corrupt.jpg"
    with open(path, "rb") as f:
        corrupt_jpg = f.read()

    with pytest.raises(InvalidMediaError):
        preprocess_media(corrupt_jpg, filename="edge_corrupt_no_ext")


def test_video_processing_performance_sla() -> None:
    """Verify 125-frame video keyframe extraction executes well under 150ms SLA."""
    path = "/dev/shm/test_perf_sla.mp4"
    try:
        c = av.open(path, "w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width, vs.height, vs.pix_fmt = 640, 480, "yuv420p"
            for i in range(125):
                img = Image.new("RGB", (640, 480), (i % 256, (i * 2) % 256, (i * 3) % 256))
                for p in vs.encode(av.VideoFrame.from_image(img)):
                    c.mux(p)
            for p in vs.encode():
                c.mux(p)
        finally:
            c.close()

        with open(path, "rb") as f:
            video_bytes = f.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)

    t0 = time.perf_counter()
    res = preprocess_media(video_bytes, "test_perf_sla.mp4")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(res.keyframes) == 3
    for kf in res.keyframes:
        assert max(kf.size) <= 512
    assert elapsed_ms < 150.0, f"Video keyframe SLA violated: {elapsed_ms:.2f}ms >= 150ms"


def test_high_resolution_image_downscaling() -> None:
    """Verify high resolution image (1920x1080) is downscaled preserving aspect ratio."""
    img = Image.new("RGB", (1920, 1080), color=(100, 150, 200))
    bio = io.BytesIO()
    img.save(bio, format="JPEG", quality=90)
    data = bio.getvalue()

    res = preprocess_media(data, filename="high_res.jpg")
    assert res.media_type == "image"
    assert len(res.keyframes) == 1
    kf = res.keyframes[0]
    assert kf.size == (512, 288)  # 1920x1080 scaled to max 512 preserving aspect ratio


# =============================================================================
# Phase 1 Hardening & Adversarial Regression Tests (F-01 through F-18)
# =============================================================================


def test_timeout_504_propagation_across_all_routes() -> None:
    """F-02: MediaProcessingTimeoutError (504) must propagate across .mp4, extensionless, and unknown extensions."""
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        video_bytes = f.read()

    for filename in ("clip.mp4", "clip_no_ext", "clip.exe"):
        with mock.patch(
            "backend.app.services.preprocessor._extract_video_keyframes",
            side_effect=MediaProcessingTimeoutError("decode exceeded 15s"),
        ):
            with pytest.raises(MediaProcessingTimeoutError) as exc_info:
                preprocess_media(video_bytes, filename=filename)
            assert exc_info.value.status_code == 504


def test_enospc_storage_error_and_fd_hygiene() -> None:
    """F-04 & F-15: ENOSPC on temp create/write raises MediaStorageError (507), scrubs /dev/shm, and closes fd."""
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()

    # 1. Temp creation failure
    with mock.patch(
        "backend.app.services.preprocessor.tempfile.NamedTemporaryFile",
        side_effect=OSError(28, "No space left on device: '/dev/shm/tmp_fail'"),
    ):
        with pytest.raises(MediaStorageError) as exc_info:
            preprocess_media(wav_bytes, filename="clip.wav")
        assert isinstance(exc_info.value, PanicShieldError)
        assert exc_info.value.status_code == 507
        assert "/dev/shm" not in str(exc_info.value)

    # 2. Write failure after temp file creation: fd must be closed and temp file unlinked
    before_files = set(os.listdir("/dev/shm"))
    created_handles = []
    real_ntf = tempfile.NamedTemporaryFile

    def _failing_write_ntf(*args, **kwargs):
        f = real_ntf(*args, **kwargs)
        created_handles.append(f)
        f.write = mock.MagicMock(side_effect=OSError(28, "No space left on device"))  # type: ignore[method-assign]
        return f

    with mock.patch("backend.app.services.preprocessor.tempfile.NamedTemporaryFile", side_effect=_failing_write_ntf):
        with pytest.raises(MediaStorageError) as exc_info:
            preprocess_media(wav_bytes, filename="clip.mp4")
        assert exc_info.value.status_code == 507
        assert "/dev/shm" not in str(exc_info.value)

    assert len(created_handles) == 1
    assert created_handles[0].closed is True
    after_files = set(os.listdir("/dev/shm"))
    assert len([name for name in (after_files - before_files) if name.startswith("tmp")]) == 0


def test_upload_size_limit_enforcement() -> None:
    """F-04: Uploads exceeding MAX_UPLOAD_BYTES are rejected with PayloadTooLargeError (413)."""
    with mock.patch.object(preprocessor_mod, "MAX_UPLOAD_BYTES", 1024):
        with pytest.raises(PayloadTooLargeError) as exc_info:
            preprocess_media(b"x" * 1025, filename="oversized.mp4")
        assert isinstance(exc_info.value, PanicShieldError)
        assert exc_info.value.status_code == 413


def test_truncated_audio_rejection_matrix() -> None:
    """F-01: Truncated WAV, MP3 (Xing & CBR), OGG, Opus, FLAC, and M4A are rejected with InvalidMediaError (400)."""
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()

    for frac in (0.25, 0.50, 0.90):
        with pytest.raises(InvalidMediaError):
            preprocess_media(wav_bytes[: int(len(wav_bytes) * frac)], filename=f"cut_{frac}.wav")

    # Non-finite float32 WAV samples must raise InvalidMediaError rather than ValidationError
    nan_bio = io.BytesIO()
    sf.write(
        nan_bio,
        np.array([0.1, np.nan, np.inf, -np.inf] * 50, dtype=np.float32),
        16000,
        format="WAV",
        subtype="FLOAT",
    )
    with pytest.raises(InvalidMediaError):
        preprocess_media(nan_bio.getvalue(), filename="nan_samples.wav")

    codec_cases = [
        ("libmp3lame", ".mp3", []),
        ("libmp3lame", ".mp3", ["-write_xing", "0"]),
        ("libvorbis", ".ogg", []),
        ("libopus", ".opus", []),
        ("flac", ".flac", []),
        ("aac", ".m4a", []),
    ]
    for codec, ext, extra in codec_cases:
        tmp_out = f"/dev/shm/pytest_trunc_{codec}_{len(extra)}{ext}"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", "tests/benchmark_data/audio/voice_clone_1.wav", "-c:a", codec, *extra, tmp_out],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            with open(tmp_out, "rb") as f:
                full_bytes = f.read()
        finally:
            if os.path.exists(tmp_out):
                os.unlink(tmp_out)

        # Complete file must succeed
        res_ok = preprocess_media(full_bytes, filename=f"full{ext}")
        assert res_ok.has_audio is True
        assert res_ok.duration_seconds > 3.5

        # Truncated slices must fail with InvalidMediaError
        for frac in (0.30, 0.60, 0.90):
            with pytest.raises(InvalidMediaError):
                preprocess_media(full_bytes[: int(len(full_bytes) * frac)], filename=f"cut{ext}")


def test_truncated_video_rejection_matrix() -> None:
    """Truncated faststart MP4, MKV, WebM, and AVI videos are rejected with InvalidMediaError (400)."""
    video_cases = [
        (".mp4", ["-movflags", "+faststart"]),
        (".mkv", []),
        (".webm", ["-c:v", "libvpx"]),
        (".avi", []),
    ]
    for ext, extra in video_cases:
        tmp_out = f"/dev/shm/pytest_vid_trunc{ext}"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", "tests/benchmark_data/videos/edge_silent_cctv.mp4", *extra, tmp_out],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            with open(tmp_out, "rb") as f:
                full_bytes = f.read()
        finally:
            if os.path.exists(tmp_out):
                os.unlink(tmp_out)

        res_ok = preprocess_media(full_bytes, filename=f"full{ext}")
        assert res_ok.media_type == "video"
        assert len(res_ok.keyframes) == 3

        for frac in (0.25, 0.50, 0.90):
            with pytest.raises(InvalidMediaError):
                preprocess_media(full_bytes[: int(len(full_bytes) * frac)], filename=f"cut{ext}")


def test_image_pixel_and_dimension_budget_no_oom() -> None:
    """F-03: 100 MP PNG is rejected pre-decode with < 50 MB RSS growth and zero warnings; extreme valid ratios work."""
    buf_100mp = io.BytesIO()
    Image.new("RGB", (10000, 10000), color=(10, 20, 30)).save(buf_100mp, format="PNG")
    png_100mp = buf_100mp.getvalue()

    def _rss_mb() -> float:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)

    rss_before = _rss_mb()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(InvalidMediaError) as exc_info:
            preprocess_media(png_100mp, filename="bomb_100mp.png")
    rss_after = _rss_mb()

    assert exc_info.value.status_code == 400
    assert (rss_after - rss_before) < 50.0
    assert len(caught) == 0, f"Unexpected decompression warnings: {[str(w.message) for w in caught]}"
    assert Image.MAX_IMAGE_PIXELS == MAX_IMAGE_PIXELS

    # Single side exceeding MAX_IMAGE_DIMENSION rejected
    buf_wide = io.BytesIO()
    Image.new("RGB", (MAX_IMAGE_DIMENSION + 500, 10), color=(1, 2, 3)).save(buf_wide, format="PNG")
    with pytest.raises(InvalidMediaError):
        preprocess_media(buf_wide.getvalue(), filename="too_wide.png")

    # Extreme aspect ratio within dimension/pixel cap succeeds
    buf_banner = io.BytesIO()
    Image.new("RGB", (10000, 1), color=(1, 2, 3)).save(buf_banner, format="PNG")
    res_banner = preprocess_media(buf_banner.getvalue(), filename="banner.png")
    assert res_banner.keyframes[0].size == (512, 1)


def test_exif_orientation_transposition() -> None:
    """F-05: EXIF orientation tags (e.g. Orientation=6) are applied before keyframe extraction."""
    img = Image.new("RGB", (400, 200), color=(120, 30, 60))
    for orient, expected_size in ((6, (200, 400)), (8, (200, 400)), (3, (400, 200))):
        exif = img.getexif()
        exif[274] = orient
        bio = io.BytesIO()
        img.save(bio, format="JPEG", exif=exif)
        res = preprocess_media(bio.getvalue(), filename=f"portrait_{orient}.jpg")
        assert res.keyframes[0].size == expected_size


def test_single_pass_video_keyframe_selection_and_duration() -> None:
    """F-06 & F-11: Lying metadata decodes stream only once and observed_duration includes final frame display."""
    class _CountingContainer:
        def __init__(self, inner: av.container.InputContainer) -> None:
            self._inner = inner
            self.decoded_frames = 0

        def decode(self, *args, **kwargs):
            for frame in self._inner.decode(*args, **kwargs):
                self.decoded_frames += 1
                yield frame

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    c = av.open("tests/benchmark_data/videos/edge_silent_cctv.mp4")
    try:
        counter = _CountingContainer(c)
        kfs, observed_dur = _extract_video_keyframes(
            container=counter,  # type: ignore[arg-type]
            video_stream=c.streams.video[0],
            duration_seconds=10.0,  # Lying duration triggers uniform fallback
            temp_path="",
        )
    finally:
        c.close()

    assert counter.decoded_frames == 50  # Single pass (never 100!)
    assert len(kfs) == 3
    assert observed_dur == pytest.approx(2.0, abs=1e-3)

    # Check 4-frame 25fps video reports 0.160s (not 0.120s)
    path_4f = "/dev/shm/test_dur_4f.mp4"
    try:
        c4 = av.open(path_4f, "w", format="mp4")
        try:
            vs = cast(av.VideoStream, c4.add_stream("libx264", rate=25))
            vs.width, vs.height, vs.pix_fmt = 64, 64, "yuv420p"
            for i in range(4):
                im = Image.new("RGB", (64, 64), (i * 50, i * 50, i * 50))
                for pkt in vs.encode(av.VideoFrame.from_image(im)):
                    c4.mux(pkt)
            for pkt in vs.encode():
                c4.mux(pkt)
        finally:
            c4.close()

        with open(path_4f, "rb") as f:
            b4 = f.read()
    finally:
        if os.path.exists(path_4f):
            os.unlink(path_4f)

    res_4f = preprocess_media(b4, filename="four_frames.mp4")
    assert res_4f.duration_seconds == pytest.approx(0.16, abs=1e-3)


def test_audio_duration_cap_and_timeout() -> None:
    """F-07: Audio path enforces max duration cap (413) and wall-clock timeout (504)."""
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()

    # Cap at 1.0s on 4.0s audio
    with mock.patch.object(preprocessor_mod, "MAX_AUDIO_DURATION_SECONDS", 1.0):
        with pytest.raises(PayloadTooLargeError) as exc_info:
            preprocess_media(wav_bytes, filename="long_voice.wav")
        assert exc_info.value.status_code == 413

    # Timeout during audio decode loop
    ticks = iter([0.0, 20.0, 20.0, 20.0])
    with mock.patch("backend.app.services.preprocessor.time.perf_counter", side_effect=lambda: next(ticks, 20.0)):
        with pytest.raises(MediaProcessingTimeoutError) as exc_info_to:
            preprocess_media(wav_bytes, filename="slow_voice.wav")
        assert exc_info_to.value.status_code == 504


def test_magic_first_content_over_extension_routing() -> None:
    """F-08: Content magic bytes override misleading extensions."""
    with open("tests/benchmark_data/images/debunk_1.jpg", "rb") as f:
        jpg_bytes = f.read()
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        mp4_bytes = f.read()

    res_img = preprocess_media(jpg_bytes, filename="actually_a_photo.mp4")
    assert res_img.media_type == "image"
    assert res_img.has_visual is True and res_img.has_audio is False
    assert len(res_img.keyframes) == 1

    res_aud1 = preprocess_media(wav_bytes, filename="actually_wav.mp4")
    assert res_aud1.media_type == "audio"
    assert res_aud1.has_audio is True and res_aud1.has_visual is False

    res_aud2 = preprocess_media(wav_bytes, filename="actually_wav.exe")
    assert res_aud2.media_type == "audio"

    res_vid = preprocess_media(mp4_bytes, filename="actually_video.jpg")
    assert res_vid.media_type == "video"
    assert res_vid.has_visual is True and len(res_vid.keyframes) == 3


def test_tightened_magic_signatures_and_non_media_rejection() -> None:
    """F-09: Text/garbage payloads starting with BM, FF FF, ID3, or abcdftyp fail with 415, not 400."""
    for payload in (
        b"BMW dealership invoice text, not an image at all",
        b"\xff\xff\xff\xffgarbage payload",
        b"abcdftypisom1234",
        b"ID3fake text document",
    ):
        with pytest.raises(UnsupportedFormatError) as exc_info:
            preprocess_media(payload, filename="notes.txt")
        assert exc_info.value.status_code == 415

    # Genuine BMP is still recognized and processed
    bmp_bio = io.BytesIO()
    Image.new("RGB", (64, 64), color=(20, 40, 60)).save(bmp_bio, format="BMP")
    res_bmp = preprocess_media(bmp_bio.getvalue(), filename="bitmap_no_ext")
    assert res_bmp.media_type == "image"
    assert res_bmp.keyframes[0].size == (64, 64)


def test_memory_error_not_swallowed() -> None:
    """F-10: MemoryError must never be masked as InvalidMediaError (400)."""
    with open("tests/benchmark_data/images/debunk_1.jpg", "rb") as f:
        jpg_bytes = f.read()

    with (
        mock.patch("backend.app.services.preprocessor.ImageOps.exif_transpose", side_effect=MemoryError("OOM")),
        pytest.raises(MemoryError),
    ):
        preprocess_media(jpg_bytes, filename="debunk_1.jpg")


def test_schema_audio_tensor_and_modality_invariants() -> None:
    """F-12: PreprocessedMedia rejects empty/wrong-dtype/2D/non-finite audio arrays and mismatched modalities."""
    valid_kf = Image.new("RGB", (16, 16))

    with pytest.raises(ValidationError):
        PreprocessedMedia(
            media_type="video",
            has_audio=True,
            has_visual=True,
            audio_samples_16k=np.array([], dtype=np.float32),
            keyframes=[valid_kf],
        )

    with pytest.raises(ValidationError):
        PreprocessedMedia(
            media_type="audio",
            has_audio=True,
            has_visual=False,
            audio_samples_16k=np.array([0.1, 0.2], dtype=np.float64),
        )

    with pytest.raises(ValidationError):
        PreprocessedMedia(
            media_type="audio",
            has_audio=True,
            has_visual=False,
            audio_samples_16k=np.zeros((1, 10), dtype=np.float32),
        )

    with pytest.raises(ValidationError):
        PreprocessedMedia(
            media_type="audio",
            has_audio=True,
            has_visual=False,
            audio_samples_16k=np.array([np.nan], dtype=np.float32),
        )

    with pytest.raises(ValidationError):
        PreprocessedMedia(
            media_type="video",
            has_audio=False,
            has_visual=True,
            audio_samples_16k=np.array([], dtype=np.float32),
            keyframes=[valid_kf],
        )

    with pytest.raises(ValidationError):
        PreprocessedMedia(media_type="video", has_audio=False, has_visual=True, keyframes=[])

    with pytest.raises(ValidationError):
        PreprocessedMedia(
            media_type="image",
            has_audio=True,
            has_visual=True,
            audio_samples_16k=np.ones(8, dtype=np.float32),
            keyframes=[valid_kf],
        )

    with pytest.raises(ValidationError):
        PreprocessedMedia(
            media_type="audio",
            has_audio=True,
            has_visual=True,
            audio_samples_16k=np.ones(8, dtype=np.float32),
            keyframes=[valid_kf],
        )

    with pytest.raises(ValidationError):
        PreprocessedMedia(media_type="audio", has_audio=False, has_visual=False)

    with pytest.raises(ValidationError):
        PreprocessedMedia(media_type="video", has_audio=False, has_visual=False)


def test_guarded_reopen_on_seek_failure() -> None:
    """F-13: Failing av.open after seek(0) failure raises sanitized InvalidMediaError, never raw PyAV error."""
    path = "/dev/shm/test_seek_fail.mp4"
    try:
        c = av.open(path, mode="w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width, vs.height, vs.pix_fmt = 64, 64, "yuv420p"
            as_ = cast(av.AudioStream, c.add_stream("aac", rate=44100))
            as_.layout = "stereo"
            as_.format = "fltp"

            for _ in range(3):
                for p in vs.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 64)))):
                    c.mux(p)
            for p in vs.encode():
                c.mux(p)
            af = av.AudioFrame.from_ndarray(np.zeros((2, 4410), dtype=np.float32), format="fltp", layout="stereo")
            af.rate = 44100
            for p in as_.encode(af):
                c.mux(p)
            for p in as_.encode():
                c.mux(p)
        finally:
            c.close()

        with open(path, "rb") as f:
            av_bytes = f.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)

    real_open = av.open
    open_calls = {"count": 0}

    class _BadSeekContainer:
        def __init__(self, inner):
            self._inner = inner

        def seek(self, *_args, **_kwargs):
            raise RuntimeError("seek failed on stream")

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def _wrapped_open(p, *args, **kwargs):
        open_calls["count"] += 1
        if open_calls["count"] == 1:
            return _BadSeekContainer(real_open(p, *args, **kwargs))
        raise RuntimeError(f"reopen failed at {p}")

    with mock.patch("backend.app.services.preprocessor.av.open", side_effect=_wrapped_open):
        with pytest.raises(InvalidMediaError) as exc_info:
            preprocess_media(av_bytes, filename="user_clip.mp4")
        assert "/dev/shm" not in str(exc_info.value)
        assert "user_clip.mp4" in str(exc_info.value)


def test_filename_sanitization_and_unicode() -> None:
    """F-14: Path traversal, control chars, and excessive length are stripped from original_filename."""
    with open("tests/benchmark_data/images/debunk_1.jpg", "rb") as f:
        jpg_bytes = f.read()

    assert preprocess_media(jpg_bytes, "../../etc/passwd.jpg").original_filename == "passwd.jpg"
    assert preprocess_media(jpg_bytes, "C:\\Users\\bob\\clip\n\x00.jpg").original_filename == "clip.jpg"
    long_res = preprocess_media(jpg_bytes, ("a" * 200) + ".jpg")
    assert len(long_res.original_filename) <= 128
    assert long_res.original_filename.endswith(".jpg")
    assert preprocess_media(jpg_bytes, "clip.ééé").original_filename == "clip.ééé"


def test_shm_dir_fail_fast_no_disk_fallback() -> None:
    """F-18: SHM_DIR resolves strictly to /dev/shm and fails fast rather than falling back to disk."""
    assert SHM_DIR == "/dev/shm"
    with (
        mock.patch("backend.app.services.preprocessor.os.path.isdir", return_value=False),
        pytest.raises(RuntimeError, match="NFR-03"),
    ):
        _resolve_shm_dir()


def test_corrupt_truncated_images_and_shm_fd_hygiene() -> None:
    """Truncated JPEG/PNG variants are rejected and 100 sequential A/V runs leak 0 fds or /dev/shm files."""
    jbuf = io.BytesIO()
    Image.new("RGB", (200, 200), (10, 50, 90)).save(jbuf, format="JPEG")
    jb = jbuf.getvalue()
    for cut in (1, 2, 8, 64):
        with pytest.raises(InvalidMediaError):
            preprocess_media(jb[:-cut], filename="cut.jpg")

    pbuf = io.BytesIO()
    Image.new("RGB", (200, 200), (10, 50, 90)).save(pbuf, format="PNG")
    pb = pbuf.getvalue()
    for frac in (0.5, 0.9, 0.99):
        with pytest.raises(InvalidMediaError):
            preprocess_media(pb[: int(len(pb) * frac)], filename="cut.png")

    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        mp4_bytes = f.read()

    # Warm up once and collect garbage before sampling fd count
    preprocess_media(wav_bytes, "warmup.wav")
    preprocess_media(mp4_bytes, "warmup.mp4")
    gc.collect()

    shm_before = set(os.listdir("/dev/shm"))
    fds_before = len(os.listdir("/proc/self/fd"))
    for _ in range(100):
        preprocess_media(wav_bytes, "loop.wav")
        preprocess_media(mp4_bytes, "loop.mp4")
    gc.collect()
    shm_after = set(os.listdir("/dev/shm"))
    fds_after = len(os.listdir("/proc/self/fd"))

    assert shm_after - shm_before == set()
    assert fds_after == fds_before


def test_hls_playlist_ssrf_and_lfi_blocked() -> None:
    """Playlist demuxers (HLS/m3u8/m3u) must never read local files or make network calls."""
    abs_vid = os.path.abspath("tests/benchmark_data/videos/edge_silent_cctv.mp4")
    hls_payload = f"#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:2.0,\n{abs_vid}\n#EXT-X-ENDLIST\n".encode()

    for fname in ("playlist.m3u8", "playlist.m3u", "playlist_no_ext"):
        with pytest.raises(UnsupportedFormatError) as exc_info:
            preprocess_media(hls_payload, filename=fname)
        assert exc_info.value.status_code == 415

    with pytest.raises(InvalidMediaError):
        preprocess_media(hls_payload, filename="disguised.mp4")


def test_audio_with_attached_pic_cover_art_stays_audio() -> None:
    """MP3/M4A/MP4 audio with embedded attached_pic cover art must classify as audio with full duration."""
    img_path = "tests/benchmark_data/images/debunk_1.jpg"
    wav_path = "tests/benchmark_data/audio/voice_clone_1.wav"

    for ext, acodec in (("mp4", "aac"), ("m4a", "aac"), ("mp3", "libmp3lame")):
        tmp_pic = f"/dev/shm/pytest_cover_{ext}.{ext}"
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", wav_path, "-i", img_path,
                    "-map", "0:a", "-map", "1:v",
                    "-c:a", acodec, "-c:v", "mjpeg", "-disposition:v:0", "attached_pic",
                    tmp_pic,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            with open(tmp_pic, "rb") as f:
                payload = f.read()
        finally:
            if os.path.exists(tmp_pic):
                os.unlink(tmp_pic)

        for fname in (f"song.{ext}", "song_no_ext", "song.mp4"):
            res = preprocess_media(payload, filename=fname)
            assert res.media_type == "audio"
            assert res.has_audio is True
            assert res.has_visual is False
            assert res.keyframes == []
            assert res.duration_seconds > 3.5


def test_isobmff_box_piped_webm_and_padded_mp3_truncation() -> None:
    """Catch faststart MP4 -50B truncation, streaming WebM unknown-size Segment truncation, and NUL-padded MP3 cuts."""
    # 1. Faststart MP4 truncated by 50 bytes at packet boundary inside mdat
    tmp_mp4 = "/dev/shm/pytest_box_trunc.mp4"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                "tests/benchmark_data/videos/edge_silent_cctv.mp4",
                "-movflags",
                "+faststart",
                "-c",
                "copy",
                tmp_mp4,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_mp4, "rb") as f:
            mp4_bytes = f.read()
    finally:
        if os.path.exists(tmp_mp4):
            os.unlink(tmp_mp4)

    for cut in (1, 10, 50, 200):
        with pytest.raises(InvalidMediaError):
            preprocess_media(mp4_bytes[:-cut], filename="cut_faststart.mp4")

    # 2. Piped/streaming WebM (unknown Segment VINT size 01ffffffffffffff)
    tmp_webm = "/dev/shm/pytest_live_pipe.webm"
    try:
        with open(tmp_webm, "wb") as fout:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    "tests/benchmark_data/videos/edge_silent_cctv.mp4",
                    "-c:v",
                    "libvpx",
                    "-f",
                    "webm",
                    "pipe:1",
                ],
                stdout=fout,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        with open(tmp_webm, "rb") as f:
            live_webm = f.read()
    finally:
        if os.path.exists(tmp_webm):
            os.unlink(tmp_webm)

    assert preprocess_media(live_webm, filename="live.webm").media_type == "video"
    for frac in (0.25, 0.50, 0.90):
        with pytest.raises(InvalidMediaError):
            preprocess_media(live_webm[: int(len(live_webm) * frac)], filename="cut_live.webm")

    # 3. MP3 with ID3v2 + NUL padding before first MPEG sync frame
    tmp_mp3 = "/dev/shm/pytest_nul_pad.mp3"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                "tests/benchmark_data/audio/voice_clone_1.wav",
                "-c:a",
                "libmp3lame",
                "-write_xing",
                "0",
                tmp_mp3,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_mp3, "rb") as f:
            mp3_bytes = f.read()
    finally:
        if os.path.exists(tmp_mp3):
            os.unlink(tmp_mp3)

    padded_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x20" + (b"\x00" * 32) + mp3_bytes
    assert preprocess_media(padded_mp3, filename="padded.mp3").has_audio is True
    for cut in (1, 50, len(padded_mp3) // 2):
        with pytest.raises(InvalidMediaError):
            preprocess_media(padded_mp3[:-cut], filename="cut_padded.mp3")


def test_jpeg_exif_thumb_motion_photo_gif_palette_and_16bit_images() -> None:
    """Verify EXIF-thumbnail JPEG EOI check, Motion Photo pass-through, GIF trailer, P+transparency, and 16-bit PNG."""
    # 1. JPEG with EXIF thumbnail containing 0xFFD9 truncated at -1/-2 bytes must be rejected
    jbuf = io.BytesIO()
    Image.new("RGB", (200, 200), (10, 50, 90)).save(jbuf, format="JPEG")
    jb = jbuf.getvalue()
    app1_payload = b"Exif\x00\x00\xff\xd9"
    app1 = b"\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload
    jb_exif = jb[:2] + app1 + jb[2:]
    for cut in (1, 2):
        with pytest.raises(InvalidMediaError):
            preprocess_media(jb_exif[:-cut], filename="exif_thumb_cut.jpg")

    # 2. Motion Photo JPEG (valid JPEG + trailing MP4 ending in 0xFF) must succeed
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        mp4 = f.read()
    res_mp = preprocess_media(jb + mp4 + b"\xff", filename="motion_photo.jpg")
    assert res_mp.media_type == "image" and len(res_mp.keyframes) == 1

    # 3. Truncated GIF (-1, -2 bytes missing 0x3B trailer) rejected; valid animated GIF accepted
    gbuf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(gbuf, format="GIF")
    gb = gbuf.getvalue()
    for cut in (1, 2):
        with pytest.raises(InvalidMediaError):
            preprocess_media(gb[:-cut], filename="cut.gif")
    agbuf = io.BytesIO()
    Image.new("RGB", (32, 32), (255, 0, 0)).save(
        agbuf, format="GIF", save_all=True, append_images=[Image.new("RGB", (32, 32), (0, 255, 0))]
    )
    assert preprocess_media(agbuf.getvalue(), filename="anim.gif").media_type == "image"

    # 4. Palette PNG with transparency must convert cleanly without UserWarning under -W error
    pbuf = io.BytesIO()
    Image.new("RGBA", (64, 64), (100, 150, 200, 128)).convert("P").save(pbuf, format="PNG")
    assert preprocess_media(pbuf.getvalue(), filename="palette_trans.png").keyframes[0].mode == "RGB"

    # 5. 16-bit grayscale PNG scales accurately instead of clipping to 255
    b16 = io.BytesIO()
    Image.fromarray(np.full((32, 32), 32768, dtype=np.uint16)).save(b16, format="PNG")
    assert preprocess_media(b16.getvalue(), filename="img16.png").keyframes[0].getpixel((0, 0)) == (128, 128, 128)


def test_video_displaymatrix_rotation_lying_short_metadata_and_combined_timeout() -> None:
    """Verify video DISPLAYMATRIX autorotation, lying-short metadata handling, and combined A/V timeout."""
    # 1. Portrait video with DISPLAYMATRIX 90/180/270
    tmp_base = "/dev/shm/pytest_rot_base.mp4"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=160x80:d=0.2", "-pix_fmt", "yuv420p", tmp_base],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        for deg, expected_size in ((90, (80, 160)), (180, (160, 80)), (270, (80, 160))):
            tmp_rot = f"/dev/shm/pytest_rot_{deg}.mp4"
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-display_rotation", str(deg), "-i", tmp_base, "-c", "copy", tmp_rot],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                with open(tmp_rot, "rb") as f:
                    rb = f.read()
            finally:
                if os.path.exists(tmp_rot):
                    os.unlink(tmp_rot)
            res = preprocess_media(rb, filename=f"rot_{deg}.mp4")
            assert res.keyframes[0].size == expected_size
    finally:
        if os.path.exists(tmp_base):
            os.unlink(tmp_base)

    # 2. Lying-short metadata (0.3s on 4.0s ramp video) must still span entire video
    tmp_ramp = "/dev/shm/pytest_ramp_short.mp4"
    try:
        c = av.open(tmp_ramp, "w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width, vs.height, vs.pix_fmt = 64, 64, "yuv420p"
            for i in range(100):
                val = int(i * 2.5)
                for pkt in vs.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 64), (val, val, val)))):
                    c.mux(pkt)
            for pkt in vs.encode():
                c.mux(pkt)
        finally:
            c.close()

        c_read = av.open(tmp_ramp)
        try:
            kfs, obs = _extract_video_keyframes(c_read, c_read.streams.video[0], duration_seconds=0.3, temp_path="")
        finally:
            c_read.close()
    finally:
        if os.path.exists(tmp_ramp):
            os.unlink(tmp_ramp)

    lumas = [
        px[0]
        for kf in kfs
        if isinstance((px := kf.getpixel((32, 32))), tuple)
    ]
    assert len(lumas) == 3
    assert lumas[2] > 180 and obs == pytest.approx(4.0, abs=0.05)

    # 3. Combined A/V processing budget must enforce single 15s SLA across audio + video
    tmp_av = "/dev/shm/pytest_combined_to.mp4"
    try:
        c = av.open(tmp_av, "w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width, vs.height, vs.pix_fmt = 64, 64, "yuv420p"
            as_ = cast(av.AudioStream, c.add_stream("aac", rate=44100))
            as_.layout = "stereo"
            as_.format = "fltp"
            for _ in range(3):
                for pkt in vs.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 64)))):
                    c.mux(pkt)
            for pkt in vs.encode():
                c.mux(pkt)
            af = av.AudioFrame.from_ndarray(np.zeros((2, 4410), dtype=np.float32), format="fltp", layout="stereo")
            af.rate = 44100
            for pkt in as_.encode(af):
                c.mux(pkt)
            for pkt in as_.encode():
                c.mux(pkt)
        finally:
            c.close()
        with open(tmp_av, "rb") as f:
            av_bytes = f.read()
    finally:
        if os.path.exists(tmp_av):
            os.unlink(tmp_av)

    # Audio uses 10s (within 15s), leaving < 0s for video -> must timeout 504 before/during video
    ticks = iter([0.0, 1.0, 2.0, 16.0])
    with mock.patch("backend.app.services.preprocessor.time.perf_counter", side_effect=lambda: next(ticks, 16.0)):
        with pytest.raises(MediaProcessingTimeoutError) as exc_to:
            preprocess_media(av_bytes, filename="combined_timeout.mp4")
        assert exc_to.value.status_code == 504


def test_avif_isobmff_not_video_ambiguous_ppm_and_dot_filenames() -> None:
    """Verify AVIF is never misclassified as video, P6 text -> 415, and '.'/'..' sanitization."""
    tmp_avif = "/dev/shm/pytest_still.avif"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=0.04", "-frames:v", "1", tmp_avif],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_avif, "rb") as f:
            avif_bytes = f.read()
    finally:
        if os.path.exists(tmp_avif):
            os.unlink(tmp_avif)

    reg_exts = Image.registered_extensions()
    avif_supported = ".avif" in reg_exts or "AVIF" in reg_exts.values()
    assert _detect_magic_media_type(avif_bytes[:512]) == ("image" if avif_supported else "unsupported_image")
    if avif_supported:
        res_avif = preprocess_media(avif_bytes, filename="photo.avif")
        assert res_avif.media_type == "image" and len(res_avif.keyframes) == 1
    else:
        with pytest.raises(UnsupportedFormatError) as exc_native:
            preprocess_media(avif_bytes, filename="photo.avif")
        assert exc_native.value.status_code == 415

    with mock.patch(
        "backend.app.services.preprocessor.Image.registered_extensions",
        return_value={**reg_exts, ".avif": "AVIF"},
    ):
        assert _detect_magic_media_type(avif_bytes[:512]) == "image"

    with mock.patch(
        "backend.app.services.preprocessor.Image.registered_extensions",
        return_value={".jpg": "JPEG", ".png": "PNG"},
    ):
        with pytest.raises(UnsupportedFormatError) as exc_info:
            preprocess_media(avif_bytes, filename="photo.avif")
        assert exc_info.value.status_code == 415

    with pytest.raises(UnsupportedFormatError) as exc_p6:
        preprocess_media(b"P6 10 10 255 not really", filename="notes.txt")
    assert exc_p6.value.status_code == 415

    with open("tests/benchmark_data/images/debunk_1.jpg", "rb") as f:
        jpg_bytes = f.read()
    assert preprocess_media(jpg_bytes, "..").original_filename == ""
    assert preprocess_media(jpg_bytes, ".").original_filename == ""
    assert preprocess_media(jpg_bytes, "evil\u202ename.jpg").original_filename == "evilname.jpg"


def test_video_displaymatrix_all_orientations_pixel_colors() -> None:
    """Verify DISPLAYMATRIX matches FFmpeg autorotation pixel colors and dimensions across all rotations and flips."""
    def _quadrant_labels(im: Image.Image) -> list[str]:
        w, h = im.size
        pts = [(w // 4, h // 4), (3 * w // 4, h // 4), (w // 4, 3 * h // 4), (3 * w // 4, 3 * h // 4)]
        labels: list[str] = []
        for pt in pts:
            px = im.getpixel(pt)
            assert isinstance(px, tuple) and len(px) >= 3
            r, g, b = px[0], px[1], px[2]
            if r > 180 and g < 80 and b < 80:
                labels.append("R")
            elif g > 180 and r < 80 and b < 80:
                labels.append("G")
            elif b > 180 and r < 80 and g < 80:
                labels.append("B")
            elif r > 180 and g > 180 and b < 80:
                labels.append("Y")
            else:
                labels.append(f"({r},{g},{b})")
        return labels

    def _build_4quad_mp4(path: str, width: int, height: int) -> None:
        img = Image.new("RGB", (width, height))
        half_w, half_h = width // 2, height // 2
        img.paste((255, 0, 0), (0, 0, half_w, half_h))
        img.paste((0, 255, 0), (half_w, 0, width, half_h))
        img.paste((0, 0, 255), (0, half_h, half_w, height))
        img.paste((255, 255, 0), (half_w, half_h, width, height))
        c = av.open(path, "w", format="mp4")
        try:
            vs = cast(av.VideoStream, c.add_stream("libx264", rate=25))
            vs.width, vs.height, vs.pix_fmt = width, height, "yuv420p"
            for _ in range(3):
                for pkt in vs.encode(av.VideoFrame.from_image(img)):
                    c.mux(pkt)
            for pkt in vs.encode():
                c.mux(pkt)
        finally:
            c.close()

    base_mp4 = "/dev/shm/pytest_dm_4quad.mp4"
    hi_mp4 = "/dev/shm/pytest_dm_4quad_hi.mp4"
    try:
        _build_4quad_mp4(base_mp4, 160, 80)
        cases = [
            ("none", [], (160, 80)),
            ("rot90", ["-display_rotation", "90"], (80, 160)),
            ("rot180", ["-display_rotation", "180"], (160, 80)),
            ("rot270", ["-display_rotation", "270"], (80, 160)),
            ("hflip", ["-display_hflip"], (160, 80)),
            ("vflip", ["-display_vflip"], (160, 80)),
            ("hvflip", ["-display_hflip", "-display_vflip"], (160, 80)),
            ("rot90_hflip", ["-display_rotation", "90", "-display_hflip"], (80, 160)),
            ("rot90_vflip", ["-display_rotation", "90", "-display_vflip"], (80, 160)),
            ("rot180_hflip", ["-display_rotation", "180", "-display_hflip"], (160, 80)),
            ("rot270_hflip", ["-display_rotation", "270", "-display_hflip"], (80, 160)),
            ("rot270_vflip", ["-display_rotation", "270", "-display_vflip"], (80, 160)),
        ]
        for label, flags, expected_size in cases:
            out_mp4 = f"/dev/shm/pytest_dm_{label}.mp4"
            ref_png = f"/dev/shm/pytest_dm_{label}.png"
            try:
                subprocess.run(
                    ["ffmpeg", "-y", *flags, "-i", base_mp4, "-c", "copy", out_mp4],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-i", out_mp4, "-frames:v", "1", ref_png],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                with open(out_mp4, "rb") as f:
                    vid_bytes = f.read()
                with Image.open(ref_png) as ref_opened:
                    ref_im = ref_opened.convert("RGB")
            finally:
                for p in (out_mp4, ref_png):
                    if os.path.exists(p):
                        os.unlink(p)

            res = preprocess_media(vid_bytes, filename=f"{label}.mp4")
            assert len(res.keyframes) == 3
            for kf in res.keyframes:
                assert kf.size == expected_size, f"{label}: size {kf.size} != {expected_size}"
                assert _quadrant_labels(kf) == _quadrant_labels(ref_im), (
                    f"{label}: colors {_quadrant_labels(kf)} != ffmpeg {_quadrant_labels(ref_im)}"
                )

        # High-resolution (>720p) reflected+rotated video exercises the pre-resize path
        _build_4quad_mp4(hi_mp4, 1400, 800)
        out_hi = "/dev/shm/pytest_dm_hi_90h.mp4"
        ref_hi = "/dev/shm/pytest_dm_hi_90h.png"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-display_rotation", "90", "-display_hflip", "-i", hi_mp4, "-c", "copy", out_hi],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", out_hi, "-frames:v", "1", ref_hi],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            with open(out_hi, "rb") as f:
                hi_bytes = f.read()
            with Image.open(ref_hi) as ref_opened:
                ref_hi_im = ref_opened.convert("RGB")
        finally:
            for p in (out_hi, ref_hi):
                if os.path.exists(p):
                    os.unlink(p)

        res_hi = preprocess_media(hi_bytes, filename="hi_90h.mp4")
        assert res_hi.keyframes[0].size == (293, 512)
        assert _quadrant_labels(res_hi.keyframes[0]) == _quadrant_labels(ref_hi_im)
    finally:
        for p in (base_mp4, hi_mp4):
            if os.path.exists(p):
                os.unlink(p)


def test_supported_image_formats_enforcement_and_mpo() -> None:
    """Reject obscure Pillow plugins (EPS/PPM/TGA) with 415 without Ghostscript execution; support valid MPO."""
    sample = Image.new("RGB", (32, 32), (10, 40, 80))

    eps_buf = io.BytesIO()
    sample.save(eps_buf, format="EPS")
    eps_bytes = eps_buf.getvalue()

    ppm_buf = io.BytesIO()
    sample.save(ppm_buf, format="PPM")
    ppm_bytes = ppm_buf.getvalue()

    tga_buf = io.BytesIO()
    sample.save(tga_buf, format="TGA")
    tga_bytes = tga_buf.getvalue()

    with mock.patch("PIL.EpsImagePlugin.Ghostscript") as gs_mock:
        for payload, fname in (
            (eps_bytes, "notes.txt"),
            (eps_bytes, "vector.eps"),
            (eps_bytes, "fake.jpg"),
            (ppm_bytes, "notes.txt"),
            (ppm_bytes, "data.bin"),
            (ppm_bytes, "fake.png"),
            (tga_bytes, "data.bin"),
            (tga_bytes, "sprite.tga"),
            (tga_bytes, "fake.bmp"),
        ):
            with pytest.raises(UnsupportedFormatError) as exc_info:
                preprocess_media(payload, filename=fname)
            assert exc_info.value.status_code == 415
        assert gs_mock.called is False

    # Valid MPO (multi-picture JPEG with EXIF Orientation=6) succeeds and respects orientation
    mpo_buf = io.BytesIO()
    img_main = Image.new("RGB", (80, 40), (200, 10, 10))
    img_aux = Image.new("RGB", (80, 40), (10, 200, 10))
    ex = img_main.getexif()
    ex[274] = 6
    img_main.save(mpo_buf, format="MPO", append_images=[img_aux], exif=ex)
    mpo_bytes = mpo_buf.getvalue()

    res_mpo = preprocess_media(mpo_bytes, filename="portrait_mpo.jpg")
    assert res_mpo.media_type == "image"
    assert res_mpo.keyframes[0].size == (40, 80)

    # Truncated primary JPEG inside MPO is rejected as InvalidMediaError (400)
    first_eoi = mpo_bytes.find(b"\xff\xd9")
    assert first_eoi > 0
    with pytest.raises(InvalidMediaError):
        preprocess_media(mpo_bytes[:first_eoi], filename="cut_mpo.jpg")


def test_isobmff_compatible_brands_mif1_msf1() -> None:
    """ISO-BMFF mif1/msf1 with avif in compatible_brands resolves as image (or 415 when AVIF unsupported)."""
    tmp_avif = "/dev/shm/pytest_mif1_src.avif"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=green:s=64x64:d=0.04", "-frames:v", "1", tmp_avif],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_avif, "rb") as f:
            avif_bytes = f.read()
    finally:
        if os.path.exists(tmp_avif):
            os.unlink(tmp_avif)

    reg_exts = Image.registered_extensions()
    avif_supported = ".avif" in reg_exts or "AVIF" in reg_exts.values()

    for major in (b"mif1", b"msf1"):
        patched = bytearray(avif_bytes)
        patched[8:12] = major
        if avif_supported:
            res = preprocess_media(bytes(patched), filename=f"image_{major.decode()}.avif")
            assert res.media_type == "image"
            assert len(res.keyframes) == 1
        else:
            assert _detect_magic_media_type(bytes(patched)[:512]) == "unsupported_image"
            with pytest.raises(UnsupportedFormatError) as exc_native:
                preprocess_media(bytes(patched), filename=f"image_{major.decode()}.avif")
            assert exc_native.value.status_code == 415

        with mock.patch(
            "backend.app.services.preprocessor.Image.registered_extensions",
            return_value={".jpg": "JPEG", ".png": "PNG"},
        ):
            with pytest.raises(UnsupportedFormatError) as exc_info:
                preprocess_media(bytes(patched), filename=f"image_{major.decode()}.avif")
            assert exc_info.value.status_code == 415

    # Long ftyp box (>128 bytes) placing avif after >30 dummy brands is still detected (update iloc offset too)
    orig_ftyp_len = struct.unpack(">I", avif_bytes[:4])[0]
    dummy_brands = b"miaf" * 35  # 140 bytes
    new_ftyp_len = orig_ftyp_len + len(dummy_brands)
    shifted_body = bytearray(avif_bytes[16:])
    iloc_idx = shifted_body.find(b"iloc")
    assert iloc_idx > 0
    # In this single-item iloc (v0, 4B offset/length), extent_offset sits 18 bytes after 'iloc'
    ext_off_pos = iloc_idx + 18
    old_ext_off = struct.unpack(">I", shifted_body[ext_off_pos : ext_off_pos + 4])[0]
    shifted_body[ext_off_pos : ext_off_pos + 4] = struct.pack(">I", old_ext_off + len(dummy_brands))
    long_ftyp_avif = (
        struct.pack(">I", new_ftyp_len)
        + b"ftypmif1"
        + avif_bytes[12:16]
        + dummy_brands
        + bytes(shifted_body)
    )
    assert _detect_magic_media_type(long_ftyp_avif[:512]) == (
        "image" if avif_supported else "unsupported_image"
    )
    with mock.patch(
        "backend.app.services.preprocessor.Image.registered_extensions",
        return_value={**reg_exts, ".avif": "AVIF"},
    ):
        assert _detect_magic_media_type(long_ftyp_avif[:512]) == "image"
    if avif_supported:
        res_long = preprocess_media(long_ftyp_avif, filename="long_ftyp_no_ext")
        assert res_long.media_type == "image"
    else:
        with pytest.raises(UnsupportedFormatError) as exc_long:
            preprocess_media(long_ftyp_avif, filename="long_ftyp_no_ext")
        assert exc_long.value.status_code == 415

    # mif1 without avif/heic compatible brand raises 415
    assert _detect_magic_media_type(b"\x00\x00\x00\x14ftypmif1\x00\x00\x00\x00miaf") == "unsupported_image"


def test_riff_subchunk_truncation_with_zero_or_max_riff_size() -> None:
    """Truncated WAV/AVI subchunk headers (5-7 bytes) and truncated AVI with riff_size=0/0xFFFFFFFF are rejected."""
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()

    for hdr_size in (b"\x00\x00\x00\x00", b"\xff\xff\xff\xff"):
        base_wav = bytearray(wav_bytes)
        base_wav[4:8] = hdr_size

        # Valid odd-sized LIST subchunk + 1-byte RIFF pad succeeds
        odd_list = b"LIST" + struct.pack("<I", 5) + b"INFO!" + b"\x00"
        res_ok = preprocess_media(bytes(base_wav) + odd_list, filename="streaming.wav")
        assert res_ok.media_type == "audio"

        # Incomplete 2-7 byte subchunk headers containing ASCII ID + binary size bytes must fail
        for bad_tail in (b"LIST\x10\x00", b"LIST\x10", b"data\x00\x01\x00", b"LI"):
            with pytest.raises(InvalidMediaError):
                preprocess_media(bytes(base_wav) + bad_tail, filename="trunc_subchunk.wav")

    # Truncated AVI with riff_size = 0 must also be rejected via subchunk check
    tmp_avi = "/dev/shm/pytest_avi_zero.avi"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", "tests/benchmark_data/videos/edge_silent_cctv.mp4", tmp_avi],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_avi, "rb") as f:
            avi_bytes = bytearray(f.read())
    finally:
        if os.path.exists(tmp_avi):
            os.unlink(tmp_avi)

    avi_bytes[4:8] = b"\x00\x00\x00\x00"
    with pytest.raises(InvalidMediaError):
        preprocess_media(bytes(avi_bytes[: len(avi_bytes) // 2]), filename="cut_zero_size.avi")


def test_attached_pic_classification_and_audio_container_duration_fallback() -> None:
    """Verify _is_attached_pic_stream edge cases and container.duration fallback when attached_pic exists."""
    # 1a. Silent MJPEG video without audio (even frames=0, avg_rate=None, base_rate=90000) is NOT attached_pic
    fake_silent_stream = mock.MagicMock()
    fake_silent_stream.disposition = None
    fake_silent_stream.codec_context.name = "mjpeg"
    fake_silent_stream.frames = 0
    fake_silent_stream.average_rate = None
    fake_silent_stream.base_rate = 90000
    assert _is_attached_pic_stream(fake_silent_stream, has_audio_stream=False, ext=".mp4") is False

    # Real silent 1-frame MJPEG MKV video (frames=0 in MKV) stays video
    tmp_mjpeg_mkv = "/dev/shm/pytest_silent_1f_mjpeg.mkv"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=64x64:d=0.04",
                "-frames:v",
                "1",
                "-c:v",
                "mjpeg",
                tmp_mjpeg_mkv,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_mjpeg_mkv, "rb") as f:
            mkv_bytes = f.read()
    finally:
        if os.path.exists(tmp_mjpeg_mkv):
            os.unlink(tmp_mjpeg_mkv)

    res_mkv = preprocess_media(mkv_bytes, filename="silent_1f.mkv")
    assert res_mkv.media_type == "video"
    assert res_mkv.has_visual is True and res_mkv.has_audio is False
    assert len(res_mkv.keyframes) == 3

    # 1b. Audio + cover-art with frames=1 and avg_rate=90000 on .mp4 or unrecognized extension IS attached_pic
    fake_cover_stream = mock.MagicMock()
    fake_cover_stream.disposition = None
    fake_cover_stream.codec_context.name = "mjpeg"
    fake_cover_stream.frames = 1
    fake_cover_stream.average_rate = 90000
    fake_cover_stream.base_rate = 90000
    assert _is_attached_pic_stream(fake_cover_stream, has_audio_stream=True, ext=".mp4") is True
    assert _is_attached_pic_stream(fake_cover_stream, has_audio_stream=True, ext=".bin") is True

    # 2. When audio_stream.duration is None on audio+attached_pic container, container.duration catches truncation
    img_path = "tests/benchmark_data/images/debunk_1.jpg"
    wav_path = "tests/benchmark_data/audio/voice_clone_1.wav"
    tmp_cover = "/dev/shm/pytest_cover_dur_none.mp3"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                wav_path,
                "-i",
                img_path,
                "-t",
                "1.0",
                "-map",
                "0:a",
                "-map",
                "1:v",
                "-c:a",
                "libmp3lame",
                "-c:v",
                "mjpeg",
                "-disposition:v:0",
                "attached_pic",
                tmp_cover,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        c_in = av.open(tmp_cover)
        try:
            proxy_stream = mock.MagicMock(wraps=c_in.streams.audio[0])
            proxy_stream.duration = None
            proxy_stream.time_base = c_in.streams.audio[0].time_base

            class _FakeContainer:
                def __init__(self, inner):
                    self._inner = inner
                    self.duration = int(4.0 * av.time_base)
                    self.streams = inner.streams

                def decode(self, stream):
                    real_stream = self._inner.streams.audio[0] if stream is proxy_stream else stream
                    return self._inner.decode(real_stream)

            with pytest.raises(InvalidMediaError, match="Truncated audio stream"):
                _decode_audio_stream(
                    container=_FakeContainer(c_in),  # type: ignore[arg-type]
                    audio_stream=proxy_stream,
                    raise_on_error=True,
                )
        finally:
            c_in.close()
    finally:
        if os.path.exists(tmp_cover):
            os.unlink(tmp_cover)


def test_ebml_validation_edge_cases_and_attachments() -> None:
    """EBML rejects truncated/unknown header size, unknown non-Cluster sizes, and handles Matroska Attachments."""
    # 1. Truncated EBML header size (esz is None due to truncated VINT)
    with pytest.raises(InvalidMediaError):
        _validate_container_integrity(b"\x1a\x45\xdf\xa3\x01", "trunc_ebml_sz.mkv")

    # 2. Unknown-size EBML header (0xFF) is invalid
    with pytest.raises(InvalidMediaError):
        _validate_container_integrity(b"\x1a\x45\xdf\xa3\xff\x42\x86\x81\x01", "unk_ebml_sz.mkv")

    # 3. Truncated Segment ID or Segment size VINT after valid EBML header
    ebml_hdr = b"\x1a\x45\xdf\xa3\x84\x42\x86\x81\x01"
    with pytest.raises(InvalidMediaError):
        _validate_container_integrity(ebml_hdr + b"\x18\x53", "trunc_seg_id.mkv")
    with pytest.raises(InvalidMediaError):
        _validate_container_integrity(ebml_hdr + b"\x18\x53\x80\x67\x01\xff", "trunc_seg_sz.mkv")

    # 4. Non-Cluster top-level element with unknown size (0xFF) must raise InvalidMediaError
    unk_seg = b"\x18\x53\x80\x67\x01\xff\xff\xff\xff\xff\xff\xff"
    unk_info = b"\x15\x49\xa9\x66\xff\x00"
    with pytest.raises(InvalidMediaError):
        _validate_container_integrity(ebml_hdr + unk_seg + unk_info, "unk_info.mkv")

    # 5. Unknown-size Cluster followed by Matroska Attachments (0x1941A469) passes when complete, fails if cut
    valid_info = b"\x15\x49\xa9\x66\x80"
    unk_cluster = b"\x1f\x43\xb6\x75\x01\xff\xff\xff\xff\xff\xff\xff\xe7\x81\x00"
    attachments = b"\x19\x41\xa4\x69\x82\x00\x00"
    full_ebml = ebml_hdr + unk_seg + valid_info + unk_cluster + attachments
    _validate_container_integrity(full_ebml, "with_attachments.mkv")

    with pytest.raises(InvalidMediaError):
        _validate_container_integrity(full_ebml[:-1], "cut_attachments.mkv")


def test_buffer_types_bytearray_memoryview_and_adts_truncation() -> None:
    """bytearray/memoryview payloads work seamlessly across modalities; invalid types and cut ADTS AAC reject."""
    with open("tests/benchmark_data/images/debunk_1.jpg", "rb") as f:
        jpg_bytes = f.read()
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        mp4_bytes = f.read()

    for wrapper in (bytearray, memoryview):
        r_img = preprocess_media(wrapper(jpg_bytes), filename="buf.jpg")
        assert r_img.media_type == "image" and len(r_img.keyframes) == 1

        r_aud = preprocess_media(wrapper(wav_bytes), filename="buf.wav")
        assert r_aud.media_type == "audio" and r_aud.has_audio is True

        r_vid = preprocess_media(wrapper(mp4_bytes), filename="buf.mp4")
        assert r_vid.media_type == "video" and len(r_vid.keyframes) == 3

    with pytest.raises(InvalidMediaError):
        preprocess_media("not_bytes", filename="bad.txt")  # type: ignore[arg-type]

    # Multi-dimensional memoryview size is checked via nbytes before bytes() coercion
    mv_2d = memoryview(np.zeros((2, 600), dtype=np.uint8))
    with mock.patch.object(preprocessor_mod, "MAX_UPLOAD_BYTES", 1024):
        with pytest.raises(PayloadTooLargeError) as exc_mv:
            preprocess_media(mv_2d, filename="oversized_mv.mp4")
        assert exc_mv.value.status_code == 413

    # ADTS AAC truncated inside trailing frame header
    tmp_aac = "/dev/shm/pytest_adts_trunc.aac"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                "tests/benchmark_data/audio/voice_clone_1.wav",
                "-c:a",
                "aac",
                "-f",
                "adts",
                tmp_aac,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_aac, "rb") as f:
            aac_bytes = f.read()
    finally:
        if os.path.exists(tmp_aac):
            os.unlink(tmp_aac)

    assert preprocess_media(aac_bytes, filename="full.aac").media_type == "audio"
    first_flen = ((aac_bytes[3] & 0x03) << 11) | (aac_bytes[4] << 3) | (aac_bytes[5] >> 5)
    for extra in (2, 5):
        with pytest.raises(InvalidMediaError):
            preprocess_media(aac_bytes[: first_flen + extra], filename="cut.aac")
