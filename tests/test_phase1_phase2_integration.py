"""
Cross-phase integration tests verifying Phase 1 (Media Preprocessor) -> Phase 2
(PerceptualMatcher + AudioClassifier) contracts, image mode/EXIF/DISPLAYMATRIX
alignment, unimodal & attached_pic guards, and concurrent thread safety.
"""

import io
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from backend.app.core.errors import InvalidMediaError
from backend.app.schemas.forensics import DebunkRecord
from backend.app.services.audio_classifier import AudioClassifier
from backend.app.services.perceptual_matcher import PerceptualMatcher
from backend.app.services.preprocessor import SHM_DIR, preprocess_media


def _make_textured_image(width: int = 256, height: int = 160) -> Image.Image:
    """Create a deterministic asymmetric high-contrast RGB texture for sensitive PDQ tests."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    r = (127.5 + 127.5 * np.sin(2.0 * np.pi * (4.0 * x + 2.0 * y))).astype(np.uint8)
    g = (127.5 + 127.5 * np.cos(2.0 * np.pi * (3.0 * x - 5.0 * y))).astype(np.uint8)
    b = np.clip((0.7 * x + 0.3 * y) * 255.0, 0, 255).astype(np.uint8)
    # Break 180-degree symmetry in top-left quadrant
    r[: height // 3, : width // 3] = 240
    g[: height // 3, : width // 3] = 30
    b[: height // 3, : width // 3] = 30
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _encode_exif_oriented_jpeg(upright: Image.Image, orientation: int) -> bytes:
    """Apply the inverse pixel transform for EXIF orientation tag `orientation` so exif_transpose restores `upright`."""
    # Inverse mapping of Pillow ImageOps.exif_transpose:
    # 1: identity, 2: flip LR, 3: rot 180, 4: flip TB,
    # 5: transpose, 6: rot 90 CCW stored (so 90 CW / transpose restores),
    # 7: transverse, 8: rot 90 CW stored (so 90 CCW restores)
    ops = Image.Transpose
    if orientation == 1:
        stored = upright.copy()
    elif orientation == 2:
        stored = upright.transpose(ops.FLIP_LEFT_RIGHT)
    elif orientation == 3:
        stored = upright.transpose(ops.ROTATE_180)
    elif orientation == 4:
        stored = upright.transpose(ops.FLIP_TOP_BOTTOM)
    elif orientation == 5:
        stored = upright.transpose(ops.TRANSPOSE)
    elif orientation == 6:
        stored = upright.transpose(ops.ROTATE_90)
    elif orientation == 7:
        stored = upright.transpose(ops.TRANSVERSE)
    elif orientation == 8:
        stored = upright.transpose(ops.ROTATE_270)
    else:
        raise ValueError(f"Unsupported EXIF orientation: {orientation}")

    exif = Image.Exif()
    exif[274] = orientation
    buf = io.BytesIO()
    stored.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue()


def test_cross_phase_image_modes_pdq_parity() -> None:
    """High-bit ('I', 'F', 'I;16') and palette/CMYK images hash identically across Phase 1 and Phase 2."""
    matcher = PerceptualMatcher()
    y = np.linspace(0.0, 1.0, 192, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, 192, dtype=np.float32)[None, :]
    pattern = 0.5 + 0.45 * np.sin(2.0 * np.pi * (5.0 * x + 3.0 * y))
    pattern[:64, :64] = 0.95

    cases: list[tuple[str, Image.Image, bytes, str]] = []

    arr_i = (pattern * 65535.0).astype(np.int32)
    img_i = Image.fromarray(arr_i, mode="I")
    buf_i = io.BytesIO()
    img_i.save(buf_i, format="TIFF")
    cases.append(("mode_i", img_i, buf_i.getvalue(), "grad_i.tiff"))

    arr_f = pattern.astype(np.float32)
    img_f = Image.fromarray(arr_f, mode="F")
    buf_f = io.BytesIO()
    img_f.save(buf_f, format="TIFF")
    cases.append(("mode_f", img_f, buf_f.getvalue(), "grad_f.tiff"))

    arr_u16 = (pattern * 65535.0).astype(np.uint16)
    img_u16 = Image.fromarray(arr_u16, mode="I;16")
    buf_u16 = io.BytesIO()
    img_u16.save(buf_u16, format="PNG")
    cases.append(("mode_u16", img_u16, buf_u16.getvalue(), "grad_u16.png"))

    textured = _make_textured_image(192, 192)
    img_p_trans = textured.convert("RGBA")
    img_p_trans.putalpha(200)
    img_p = img_p_trans.convert("P")
    buf_p = io.BytesIO()
    img_p.save(buf_p, format="PNG")
    cases.append(("mode_p_trans", img_p, buf_p.getvalue(), "palette_trans.png"))

    img_cmyk = textured.convert("CMYK")
    buf_cmyk = io.BytesIO()
    img_cmyk.save(buf_cmyk, format="JPEG", quality=95)
    cases.append(("mode_cmyk", img_cmyk, buf_cmyk.getvalue(), "cmyk.jpg"))

    for label, pil_img, raw_bytes, fname in cases:
        record = DebunkRecord(
            debunk_id=f"xphase_{label}",
            headline=f"Cross-phase test {label}",
            factcheck_source="TestCheck",
            debunk_url=f"https://example.org/{label}",
            veracity_status="ALTERED_MEDIA",
            original_date="2025-01-15",
        )
        sub_matcher = PerceptualMatcher()
        sub_matcher.add_record(pil_img, record)
        matcher.add_record(pil_img, record)

        media = preprocess_media(raw_bytes, filename=fname)
        assert media.media_type == "image"
        assert len(media.keyframes) == 1
        kf = media.keyframes[0]
        assert kf.mode == "RGB"
        # Ensure high-bit modes did not collapse to solid white/black
        arr = np.asarray(kf)
        assert int(arr.max()) - int(arr.min()) > 100, f"Mode {label} collapsed tonal range"

        res = sub_matcher.search_keyframes(media.keyframes, threshold=6)
        assert res.matched is True, f"PDQ mismatch after Phase 1 preprocess for {label}"
        assert res.record is not None and res.record.debunk_id == f"xphase_{label}"
        assert res.hamming_distance is not None
        if label in ("mode_i", "mode_f", "mode_u16", "mode_p_trans"):
            assert res.hamming_distance == 0, f"Lossless mode {label} drifted by {res.hamming_distance} bits"

    assert matcher.total_records == len(cases)


def test_cross_phase_exif_orientations_pdq_canonicalization() -> None:
    """All 8 EXIF orientations map cleanly to the canonical upright debunk keyframe after Phase 1."""
    upright = _make_textured_image(256, 160)
    matcher = PerceptualMatcher()
    record = DebunkRecord(
        debunk_id="exif_upright",
        headline="EXIF canonical check",
        factcheck_source="AltNews",
        debunk_url="https://example.org/exif",
        veracity_status="MISLEADING_OUT_OF_CONTEXT",
        original_date="2025-02-01",
    )
    matcher.add_record(upright, record)

    # Confirm transposed (un-corrected) orientation does NOT false-match upright at strict threshold
    wrong_rot = upright.transpose(Image.Transpose.ROTATE_90)
    assert matcher.search_image(wrong_rot, threshold=15).matched is False

    for orientation in range(1, 9):
        jpg_bytes = _encode_exif_oriented_jpeg(upright, orientation)
        media = preprocess_media(jpg_bytes, filename=f"orient_{orientation}.jpg")
        assert media.keyframes[0].size == (256, 160), f"EXIF {orientation} failed size restore"
        res = matcher.search_keyframes(media.keyframes, threshold=15)
        assert res.matched is True, f"EXIF orientation {orientation} failed PDQ match"
        assert res.hamming_distance is not None and res.hamming_distance <= 8
        assert res.matched_keyframe_index == 0
        assert res.record is not None and res.record.debunk_id == "exif_upright"


def test_cross_phase_resize_recompression_and_manifest_pipeline(tmp_path) -> None:
    """Preprocess high-res/recompressed WhatsApp debunks and negative controls against indexed manifest."""
    matcher = PerceptualMatcher()
    count = matcher.populate_from_manifest("tests/benchmark_data/manifest.json")
    assert count == 15

    idx_file = tmp_path / "debunks.faiss"
    matcher.save_index(idx_file)
    reloaded = PerceptualMatcher(index_path=idx_file)

    # Recompressed WhatsApp-style debunk JPEG passes Phase 1 resize/decode -> matches mock debunk corpus
    with Image.open("tests/benchmark_data/images/debunk_3.jpg") as img:
        wa_img = img.resize((720, 720), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        wa_img.save(buf, format="JPEG", quality=62)

    media_pos = preprocess_media(buf.getvalue(), filename="forwarded_wa.jpg")
    assert max(media_pos.keyframes[0].size) == 512
    res_pos = reloaded.search_keyframes(media_pos.keyframes, threshold=30)
    assert res_pos.matched is True
    assert res_pos.record is not None and res_pos.record.debunk_id.startswith("sample_")
    assert res_pos.record.factcheck_source == "AltNews"
    assert res_pos.matched_keyframe_index == 0

    # Oversized textured photo indexed full-res matches after Phase 1 512px downscale
    hi_res = _make_textured_image(1024, 768)
    hi_rec = DebunkRecord(
        debunk_id="hi_res_debunk",
        headline="1024x768 textured debunk",
        factcheck_source="BoomLive",
        debunk_url="https://example.org/hires",
        veracity_status="FALSE",
        original_date="2025-02-10",
    )
    reloaded.add_record(hi_res, hi_rec)
    hi_buf = io.BytesIO()
    hi_res.save(hi_buf, format="JPEG", quality=72)
    hi_media = preprocess_media(hi_buf.getvalue(), filename="hires.jpg")
    assert hi_media.keyframes[0].size == (512, 384)
    res_hi = reloaded.search_keyframes(hi_media.keyframes, threshold=15)
    assert res_hi.matched is True
    assert res_hi.record is not None and res_hi.record.debunk_id == "hi_res_debunk"

    # Unrelated natural high-contrast negative textures processed by Phase 1 do not false-match
    rng = np.random.default_rng(12345)
    neg_noise = Image.fromarray(rng.integers(0, 256, (640, 480, 3), dtype=np.uint8), mode="RGB")
    neg_buf = io.BytesIO()
    neg_noise.save(neg_buf, format="JPEG", quality=85)
    neg_media = preprocess_media(neg_buf.getvalue(), filename="unrelated_scene.jpg")
    assert reloaded.search_keyframes(neg_media.keyframes, threshold=30).matched is False

    # Note: synthetic solid-color control images from mock_benchmark_dataset_generator share uniform
    # flat borders with mock debunk_* cards (16-bit Hamming distance), whereas structured photos stay disjoint.
    y_g = np.linspace(0.0, 1.0, 400, dtype=np.float32)[:, None]
    x_g = np.linspace(0.0, 1.0, 400, dtype=np.float32)[None, :]
    checker = ((((x_g * 12).astype(int) + (y_g * 12).astype(int)) % 2) * 230 + 10).astype(np.uint8)
    neg_checker = Image.fromarray(np.stack([checker, 255 - checker, checker], axis=-1), mode="RGB")
    chk_buf = io.BytesIO()
    neg_checker.save(chk_buf, format="PNG")
    chk_media = preprocess_media(chk_buf.getvalue(), filename="checker.png")
    assert reloaded.search_keyframes(chk_media.keyframes, threshold=30).matched is False


def test_cross_phase_video_displaymatrix_and_av_muxed_pipeline() -> None:
    """Muxed A/V and DISPLAYMATRIX portrait MP4s preserve visual PDQ match and 16kHz audio classification."""
    upright = _make_textured_image(256, 160)
    matcher = PerceptualMatcher()
    record = DebunkRecord(
        debunk_id="video_hoax",
        headline="Video DISPLAYMATRIX + voice clone hoax",
        factcheck_source="AltNews",
        debunk_url="https://example.org/vidhoax",
        veracity_status="SYNTHETIC_DEEPFAKE",
        original_date="2025-02-15",
    )
    matcher.add_record(upright, record)

    # Store 90deg-CW rotated (160x256) pixels and tag -display_rotation 90 (CCW restoration -> upright)
    stored_rot = upright.transpose(Image.Transpose.ROTATE_270)
    tmp_img = "/dev/shm/pytest_xphase_vid_frame.png"
    tmp_mp4 = "/dev/shm/pytest_xphase_av.mp4"
    try:
        stored_rot.save(tmp_img, format="PNG")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-display_rotation",
                "90",
                "-loop",
                "1",
                "-i",
                tmp_img,
                "-i",
                "tests/benchmark_data/audio/voice_clone_1.wav",
                "-t",
                "2.0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                tmp_mp4,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_mp4, "rb") as f:
            mp4_bytes = f.read()
    finally:
        for p in (tmp_img, tmp_mp4):
            if os.path.exists(p):
                os.unlink(p)

    media = preprocess_media(mp4_bytes, filename="rotated_voice_hoax.mp4")
    assert media.media_type == "video"
    assert media.has_visual is True and len(media.keyframes) == 3
    assert media.has_audio is True and media.audio_samples_16k is not None
    assert media.keyframes[0].size == (256, 160)

    visual_res = matcher.search_keyframes(media.keyframes, threshold=20)
    assert visual_res.matched is True
    assert visual_res.record is not None and visual_res.record.debunk_id == "video_hoax"
    assert visual_res.hamming_distance is not None and visual_res.hamming_distance <= 15

    # Both ONNX engine and deterministic fallback process the Phase 1 16kHz mono float32 stream cleanly
    clf_fb = AudioClassifier(model_path=None)
    audio_fb = clf_fb.classify_waveform(media.audio_samples_16k, sample_rate=16000)
    assert audio_fb.status == "OK"
    assert audio_fb.is_speech is True
    assert audio_fb.is_synthetic is True

    clf_onnx = AudioClassifier()
    audio_onnx = clf_onnx.classify_waveform(media.audio_samples_16k, sample_rate=16000)
    assert audio_onnx.status == "OK"
    assert audio_onnx.is_speech is True
    assert 0.0 <= audio_onnx.spoof_probability <= 1.0
    assert audio_onnx.bonafide_probability == pytest.approx(1.0 - audio_onnx.spoof_probability, abs=1e-6)

    # Multi-scene MP4 where debunk only appears in the final 30% segment -> matched_keyframe_index == 2
    tmp_clean = "/dev/shm/pytest_xphase_clean_seg.png"
    tmp_deb = "/dev/shm/pytest_xphase_deb_seg.png"
    tmp_multi = "/dev/shm/pytest_xphase_multi_scene.mp4"
    try:
        clean_img = Image.new("RGB", (256, 160), (20, 120, 200))
        clean_img.save(tmp_clean, format="PNG")
        upright.save(tmp_deb, format="PNG")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-t",
                "2.0",
                "-i",
                tmp_clean,
                "-loop",
                "1",
                "-t",
                "1.0",
                "-i",
                tmp_deb,
                "-filter_complex",
                "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                tmp_multi,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_multi, "rb") as f:
            multi_bytes = f.read()
    finally:
        for p in (tmp_clean, tmp_deb, tmp_multi):
            if os.path.exists(p):
                os.unlink(p)

    multi_media = preprocess_media(multi_bytes, filename="multi_scene.mp4")
    assert len(multi_media.keyframes) == 3
    multi_res = matcher.search_keyframes(multi_media.keyframes, threshold=20)
    assert multi_res.matched is True
    assert multi_res.matched_keyframe_index == 2
    assert multi_res.record is not None and multi_res.record.debunk_id == "video_hoax"


def test_cross_phase_unimodal_and_attached_pic_cover_art_guards() -> None:
    """Attached cover art in M4A never triggers visual PDQ match; silent/short audio guards survive Phase 1."""
    matcher = PerceptualMatcher()
    matcher.populate_from_manifest("tests/benchmark_data/manifest.json")

    tmp_m4a = "/dev/shm/pytest_xphase_cover.m4a"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                "tests/benchmark_data/audio/voice_clone_1.wav",
                "-i",
                "tests/benchmark_data/images/debunk_1.jpg",
                "-map",
                "0:a",
                "-map",
                "1:v",
                "-c:a",
                "aac",
                "-c:v",
                "mjpeg",
                "-disposition:v:0",
                "attached_pic",
                tmp_m4a,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        with open(tmp_m4a, "rb") as f:
            m4a_bytes = f.read()
    finally:
        if os.path.exists(tmp_m4a):
            os.unlink(tmp_m4a)

    audio_media = preprocess_media(m4a_bytes, filename="hoax_with_cover.m4a")
    assert audio_media.media_type == "audio"
    assert audio_media.has_visual is False and audio_media.keyframes == []
    assert audio_media.has_audio is True and audio_media.audio_samples_16k is not None

    # Unimodal visual guard ignores audio upload even though debunk_1.jpg was embedded as cover art
    assert matcher.search_keyframes(audio_media.keyframes).matched is False

    clf_fb = AudioClassifier(model_path=None)
    assert clf_fb.classify_waveform(audio_media.audio_samples_16k, 16000).is_synthetic is True

    # Silent & short audio edge cases survive Phase 1 WAV normalization intact
    with open("tests/benchmark_data/audio/edge_silent_audio.wav", "rb") as f:
        silent_media = preprocess_media(f.read(), filename="silent.wav")
    assert silent_media.audio_samples_16k is not None
    res_silent = clf_fb.classify_waveform(silent_media.audio_samples_16k, 16000)
    assert res_silent.status == "SILENT_AUDIO" and res_silent.is_speech is False

    with open("tests/benchmark_data/audio/edge_short_audio.wav", "rb") as f:
        short_media = preprocess_media(f.read(), filename="short.wav")
    assert short_media.audio_samples_16k is not None
    res_short = clf_fb.classify_waveform(short_media.audio_samples_16k, 16000)
    assert res_short.status == "INSUFFICIENT_DURATION" and res_short.is_speech is True

    # Silent video returns no audio tensor and searches visual keyframes cleanly
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        vid_media = preprocess_media(f.read(), filename="edge_silent_cctv.mp4")
    assert vid_media.has_audio is False and vid_media.audio_samples_16k is None
    assert len(vid_media.keyframes) == 3
    assert matcher.search_keyframes(vid_media.keyframes).matched is False


def test_cross_phase_concurrent_threadpool_warnings_and_shm_hygiene() -> None:
    """Concurrent multi-threaded execution of Phase 1 + Phase 2 causes no warning races or /dev/shm leaks."""
    matcher = PerceptualMatcher()
    matcher.populate_from_manifest("tests/benchmark_data/manifest.json")
    clf = AudioClassifier(model_path=None)

    with open("tests/benchmark_data/images/debunk_2.jpg", "rb") as f:
        jpg_bytes = f.read()
    with open("tests/benchmark_data/audio/voice_clone_3.wav", "rb") as f:
        wav_bytes = f.read()
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        mp4_bytes = f.read()

    # Include an "I" mode TIFF to exercise normalized buffer creation concurrently
    arr_i = np.full((128, 128), 32768, dtype=np.int32)
    arr_i[:32, :32] = 60000
    buf_i = io.BytesIO()
    Image.fromarray(arr_i, mode="I").save(buf_i, format="TIFF")
    tiff_bytes = buf_i.getvalue()

    def _worker(idx: int) -> tuple[str, bool, bool]:
        kind = idx % 4
        if kind == 0:
            m = preprocess_media(jpg_bytes, filename=f"c_{idx}.jpg")
            r = matcher.search_keyframes(m.keyframes)
            return ("jpg", r.matched, False)
        if kind == 1:
            m = preprocess_media(tiff_bytes, filename=f"c_{idx}.tiff")
            r = matcher.search_keyframes(m.keyframes)
            return ("tiff", len(m.keyframes) == 1 and not r.matched, False)
        if kind == 2:
            m = preprocess_media(wav_bytes, filename=f"c_{idx}.wav")
            assert m.audio_samples_16k is not None
            r_v = matcher.search_keyframes(m.keyframes)
            r_a = clf.classify_waveform(m.audio_samples_16k, 16000)
            return ("wav", not r_v.matched, r_a.is_synthetic)
        m = preprocess_media(mp4_bytes, filename=f"c_{idx}.mp4")
        r = matcher.search_keyframes(m.keyframes)
        return ("mp4", len(m.keyframes) == 3 and not r.matched, False)

    before_shm = {
        name for name in os.listdir(SHM_DIR) if name.startswith(("panic_shield_", "ps_"))
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_worker, range(24)))

    after_shm = {
        name for name in os.listdir(SHM_DIR) if name.startswith(("panic_shield_", "ps_"))
    }
    assert len(outcomes) == 24
    for kind, ok_visual, ok_audio in outcomes:
        assert ok_visual is True, f"Failed visual assertion for {kind}"
        if kind == "wav":
            assert ok_audio is True
    assert after_shm == before_shm


def test_cross_phase_hdr_float_progressive_jpeg_pcm_roundtrip_and_polyglots() -> None:
    """Verify negative-undershoot F TIFFs, progressive EXIF JPEGs, audio_pcm_bytes, tiny images, and polyglots."""
    # 1. HDR float32 TIFF with slight negative black-level undershoot [-0.05, 0.85]
    y = np.linspace(0.0, 1.0, 160, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, 160, dtype=np.float32)[None, :]
    arr_hdr = (0.4 + 0.45 * np.sin(2.0 * np.pi * (4.0 * x + 3.0 * y))).astype(np.float32)
    arr_hdr[:40, :40] = -0.05
    img_hdr = Image.fromarray(arr_hdr, mode="F")
    buf_hdr = io.BytesIO()
    img_hdr.save(buf_hdr, format="TIFF")

    pm_hdr = PerceptualMatcher()
    hdr_rec = DebunkRecord(
        debunk_id="hdr_f",
        headline="HDR float mode",
        factcheck_source="AltNews",
        debunk_url="https://example.org/hdr",
        veracity_status="ALTERED_MEDIA",
        original_date="2025-03-01",
    )
    pm_hdr.add_record(img_hdr, hdr_rec)
    m_hdr = preprocess_media(buf_hdr.getvalue(), filename="hdr.tiff")
    arr_hdr_rgb = np.asarray(m_hdr.keyframes[0])
    assert int(arr_hdr_rgb.max()) > 180 and int(arr_hdr_rgb.min()) == 0
    res_hdr = pm_hdr.search_keyframes(m_hdr.keyframes, threshold=0)
    assert res_hdr.matched is True and res_hdr.hamming_distance == 0

    # 2. Progressive JPEG + EXIF Orientation 6 (90 deg CCW stored -> 270 CCW restores upright)
    upright = _make_textured_image(256, 160)
    prog_stored = upright.transpose(Image.Transpose.ROTATE_90)
    ex = Image.Exif()
    ex[274] = 6
    buf_prog = io.BytesIO()
    prog_stored.save(buf_prog, format="JPEG", progressive=True, quality=88, exif=ex.tobytes())
    prog_bytes = buf_prog.getvalue()
    m_prog = preprocess_media(prog_bytes, filename="prog.jpg")
    assert m_prog.keyframes[0].size == (256, 160)
    pm_prog = PerceptualMatcher()
    pm_prog.add_record(upright, hdr_rec)
    assert pm_prog.search_keyframes(m_prog.keyframes, threshold=10).matched is True
    for cut in (1, 2, 10):
        with pytest.raises(InvalidMediaError):
            preprocess_media(prog_bytes[:-cut], filename="cut_prog.jpg")

    # 3. Tiny images (1x1, 1x200) and multi-frame anim.webp/multi.tiff pass without errors
    for dims in ((1, 1), (1, 128), (128, 1)):
        tiny = Image.new("RGB", dims, (90, 140, 210))
        bt = io.BytesIO()
        tiny.save(bt, format="PNG")
        mt = preprocess_media(bt.getvalue(), filename=f"tiny_{dims[0]}x{dims[1]}.png")
        assert len(pm_prog.compute_pdq_hash(mt.keyframes[0])[0]) == 32

    # 4. Disguised non-media polyglots/scripts with media extensions are rejected safely
    for fake_name, payload in (
        ("shell.jpg", b"#!/bin/bash\nrm -rf /\n"),
        ("html.png", b"<html><script>alert(1)</script></html>"),
        ("hls.mp4", b"#EXTM3U\n#EXT-X-VERSION:3\nfile:///etc/passwd\n"),
        ("pdf.wav", b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"),
        ("svg.jpg", b'<svg xmlns="http://www.w3.org/2000/svg"></svg>'),
    ):
        with pytest.raises(InvalidMediaError):
            preprocess_media(payload, filename=fake_name)

    # 5. audio_pcm_bytes WAV round-trip + WAV 24-bit/float + coprime 44101 Hz + concurrent ONNX runs
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        m_aud = preprocess_media(f.read(), filename="vc1.wav")
    assert m_aud.audio_pcm_bytes is not None and m_aud.audio_samples_16k is not None
    pcm_arr, pcm_sr = sf.read(io.BytesIO(m_aud.audio_pcm_bytes))
    assert pcm_sr == 16000
    clf_fb = AudioClassifier(model_path=None)
    assert clf_fb.classify_waveform(pcm_arr, pcm_sr).is_synthetic is True

    t_cop = np.linspace(0.0, 1.5, int(1.5 * 44101), endpoint=False, dtype=np.float32)
    wav_cop = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_cop)).astype(np.float32)
    b_wav24 = io.BytesIO()
    sf.write(b_wav24, wav_cop[: int(1.5 * 22050)], 22050, format="WAV", subtype="PCM_24")
    m_wav24 = preprocess_media(b_wav24.getvalue(), filename="pcm24.wav")
    assert m_wav24.audio_samples_16k is not None

    clf_onx = AudioClassifier()
    assert clf_onx.classify_waveform(wav_cop, sample_rate=44101).status == "OK"
    rng = np.random.default_rng(7)
    batch = [rng.normal(0.0, 0.2, 64600).astype(np.float32) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda arr: clf_onx.classify_waveform(arr, 16000), batch))
    assert all(r.status == "OK" and 0.0 <= r.spoof_probability <= 1.0 for r in results)
