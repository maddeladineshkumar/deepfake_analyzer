"""
Comprehensive & Adversarial Test Suite for Phase 3 Multilingual ASR Engine
(backend/app/schemas/speech_vision.py & backend/app/services/asr_service.py).
"""

import glob
import inspect
import os
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from backend.app.schemas.speech_vision import ASRResult
from backend.app.services import asr_service as asr_mod
from backend.app.services.asr_service import (
    MIN_SILENCE_DURATION_MS,
    NEUTRAL_INITIAL_PROMPT,
    ASRService,
)
from backend.app.services.audio_classifier import AudioClassifier
from backend.app.services.preprocessor import SHM_DIR, preprocess_media


@pytest.fixture(scope="module")
def asr() -> ASRService:
    return ASRService()


# =============================================================================
# Mandated Phase 3 QA Tests (prompt.md)
# =============================================================================


def test_whisper_silent_audio(asr: ASRService) -> None:
    path = "tests/benchmark_data/audio/edge_silent_audio.wav"
    audio, sr = sf.read(path)
    res = asr.transcribe_audio(audio, sample_rate=sr)
    assert res.status == "OK"
    assert res.has_speech is False
    assert res.transcript.strip() == ""
    assert res.language_probability == 0.0
    assert res.duration_seconds == pytest.approx(3.0, abs=0.05)


def test_whisper_voice_transcription(asr: ASRService) -> None:
    path = "tests/benchmark_data/audio/authentic_audio_1.wav"
    audio, sr = sf.read(path)
    res = asr.transcribe_audio(audio, sample_rate=sr)
    assert res.status == "OK"
    assert res.has_speech is True
    assert len(res.transcript) > 0
    assert res.language_probability > 0.0
    assert res.duration_seconds > 3.0


def test_whisper_latency_sla(asr: ASRService) -> None:
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    audio, sr = sf.read(path)
    t0 = time.perf_counter()
    res = asr.transcribe_audio(audio, sample_rate=sr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.status == "OK"
    assert elapsed_ms < 800.0, (
        f"Whisper latency SLA violated: {elapsed_ms:.2f}ms >= 800ms"
    )


# =============================================================================
# Static Biasing Audit, Schema Contracts, Fallback & Adversarial Edge Cases
# =============================================================================


def test_static_unbiased_prompt_and_no_devanagari_audit() -> None:
    source = inspect.getsource(asr_mod)
    devanagari = [ch for ch in source if 0x0900 <= ord(ch) <= 0x097F]
    assert devanagari == [], (
        f"Forbidden Devanagari characters found in asr_service.py: {devanagari}"
    )
    assert (
        NEUTRAL_INITIAL_PROMPT
        == "WhatsApp forwarded audio message. Indian news, politics, and local events."
    )
    assert 'task="transcribe"' in source
    assert 'task="translate"' not in source
    assert "vad_filter=True" in source
    assert "min_silence_duration_ms" in source
    assert MIN_SILENCE_DURATION_MS == 500


def test_asr_result_schema_and_constructor_validation() -> None:
    res = ASRResult(
        detected_language="ta",
        language_probability=0.92,
        transcript="vanakkam",
        english_translation="",
        duration_seconds=2.5,
        has_speech=True,
    )
    assert res.status == "OK"

    for bad_kwargs in (
        {"language_probability": -0.01},
        {"language_probability": 1.01},
        {"language_probability": float("nan")},
        {"language_probability": float("inf")},
        {"duration_seconds": -0.1},
        {"duration_seconds": float("nan")},
    ):
        base: dict[str, object] = {
            "detected_language": "en",
            "language_probability": 0.5,
            "transcript": "ok",
            "english_translation": "ok",
            "duration_seconds": 1.0,
            "has_speech": True,
        }
        base.update(bad_kwargs)
        with pytest.raises(ValidationError):
            ASRResult(**base)  # type: ignore[arg-type]

    for bad_init in (
        {"cpu_threads": 0},
        {"cpu_threads": True},
        {"num_workers": 0},
        {"num_workers": True},
        {"beam_size": 0},
        {"beam_size": True},
        {"device": ""},
        {"compute_type": "   "},
        {"model_size_or_path": ""},
        {"initial_prompt": "\u092f\u0939"},  # Devanagari guard
    ):
        init_kwargs: dict[str, object] = {"model_size_or_path": None}
        init_kwargs.update(bad_init)
        with pytest.raises(ValueError):
            ASRService(**init_kwargs)  # type: ignore[arg-type]


def test_empty_silence_boundary_and_invalid_inputs(asr: ASRService) -> None:
    # 1. None and empty array inputs
    empty_inputs: tuple[object, ...] = (None, np.array([], dtype=np.float32), [])
    for empty_audio in empty_inputs:
        res = asr.transcribe_audio(empty_audio, sample_rate=16000)  # type: ignore[arg-type]
        assert res.detected_language == "unknown"
        assert res.language_probability == 0.0
        assert res.transcript == ""
        assert res.english_translation == ""
        assert res.duration_seconds == 0.0
        assert res.has_speech is False
        assert res.status == "OK"

    # 2. RMS energy threshold boundary (0.0049 -> silent; >= 0.005 -> non-silent)
    asr_fb = ASRService(model_size_or_path=None)
    quiet = np.full(16000, 0.0049, dtype=np.float32)
    res_quiet = asr_fb.transcribe_audio(quiet, sample_rate=16000)
    assert res_quiet.has_speech is False
    assert res_quiet.transcript == ""
    assert res_quiet.language_probability == 0.0
    assert res_quiet.duration_seconds == pytest.approx(1.0)

    audible = np.full(16000, 0.0051, dtype=np.float32)
    res_aud = asr_fb.transcribe_audio(audible, sample_rate=16000)
    assert res_aud.has_speech is True
    assert len(res_aud.transcript) > 0
    assert res_aud.language_probability > 0.0

    # 3. Ultra-short non-silent waveforms must not crash Silero VAD
    short_audio, short_sr = sf.read("tests/benchmark_data/audio/edge_short_audio.wav")
    res_short = asr.transcribe_audio(short_audio, sample_rate=short_sr)
    assert res_short.status == "OK"
    assert res_short.duration_seconds == pytest.approx(0.3, abs=0.02)

    for tiny_n in (100, 512):
        tiny_wave = np.full(tiny_n, 0.2, dtype=np.float32)
        res_tiny = asr.transcribe_audio(tiny_wave, sample_rate=16000)
        assert res_tiny.status == "OK"

    # 4. Invalid arrays / NaN / Inf / overflow / bad sample rates -> FAILED cleanly
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bad_cases = (
            (np.array([0.1, float("nan"), 0.2], dtype=np.float32), 16000),
            (np.array([0.1, float("inf")], dtype=np.float32), 16000),
            (np.full(16000, 1e40, dtype=np.float64), 16000),
            (np.ones((2, 2, 2), dtype=np.float32), 16000),
            (np.ones(8000, dtype=bool), 16000),
            (np.ones(8000, dtype=np.float32), 0),
            (np.ones(8000, dtype=np.float32), -16000),
            (np.ones(8000, dtype=np.float32), True),
        )
        for bad_wav, bad_sr in bad_cases:
            res_bad = asr.transcribe_audio(bad_wav, sample_rate=bad_sr)  # type: ignore[arg-type]
            assert res_bad.status == "FAILED"
            assert res_bad.has_speech is False
            assert res_bad.transcript == ""
    assert len(caught) == 0


def test_offline_fallback_and_mocked_whisper_contracts() -> None:
    # 1. Explicit offline init and simulated WhisperModel failure
    asr_none = ASRService(model_size_or_path=None)
    assert asr_none.using_fallback is True

    with mock.patch(
        "backend.app.services.asr_service.WhisperModel",
        side_effect=OSError("Offline mode: weights not cached"),
    ):
        asr_err = ASRService(model_size_or_path="small")
    assert asr_err.using_fallback is True

    audio, sr = sf.read("tests/benchmark_data/audio/authentic_audio_1.wav")
    res_fb = asr_err.transcribe_audio(audio, sample_rate=sr)
    assert res_fb.status == "OK"
    assert res_fb.has_speech is True
    assert len(res_fb.transcript) > 0
    assert res_fb.language_probability > 0.0

    # Fallback must never emit panic/CTA keywords that would skew downstream PVI
    lower_fb = res_fb.transcript.lower()
    for token in ("curfew", "bomb", "emergency", "blast", "riot", "police"):
        assert token not in lower_fb

    # 2. Mocked WhisperModel verifying transcribe() kwargs & single-pass language ID
    captured_calls: list[dict[str, object]] = []

    class _FakeWhisper:
        def transcribe(self, audio_arr, **kwargs):
            captured_calls.append({"len": len(audio_arr), **kwargs})
            segs = iter(
                [
                    SimpleNamespace(text="vanakkam"),
                    SimpleNamespace(text="chennai news"),
                ]
            )
            info = SimpleNamespace(language="ta", language_probability=0.94)
            return segs, info

    with mock.patch(
        "backend.app.services.asr_service.WhisperModel",
        return_value=_FakeWhisper(),
    ) as wm_cls:
        asr_mock = ASRService()
    wm_cls.assert_called_once_with(
        "small", device="cpu", compute_type="int8", cpu_threads=4
    )
    assert asr_mock.using_fallback is False

    res_ta = asr_mock.transcribe_audio(audio, sample_rate=sr)
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["task"] == "transcribe"
    assert call["initial_prompt"] == NEUTRAL_INITIAL_PROMPT
    assert call["vad_filter"] is True
    assert call["vad_parameters"] == {"min_silence_duration_ms": 500}
    assert res_ta.detected_language == "ta"
    assert res_ta.language_probability == pytest.approx(0.94)
    assert res_ta.transcript == "vanakkam chennai news"
    assert res_ta.english_translation == ""
    assert res_ta.has_speech is True

    # 3. Empty VAD segments returned by transcribe() -> has_speech=False
    empty_info = SimpleNamespace(language="en", language_probability=0.4)
    with mock.patch.object(
        asr_mock.model,
        "transcribe",
        return_value=(iter([]), empty_info),
    ):
        res_empty_seg = asr_mock.transcribe_audio(audio, sample_rate=sr)
    assert res_empty_seg.has_speech is False
    assert res_empty_seg.transcript == ""
    assert res_empty_seg.language_probability == 0.0

    # 4. Out-of-range / NaN language_probability clamped cleanly; error -> FAILED
    with mock.patch.object(
        asr_mock.model,
        "transcribe",
        return_value=(
            iter([SimpleNamespace(text="hello")]),
            SimpleNamespace(language="en", language_probability=float("nan")),
        ),
    ):
        res_nan_prob = asr_mock.transcribe_audio(audio, sample_rate=sr)
    assert res_nan_prob.language_probability == 0.0
    assert res_nan_prob.english_translation == "hello"

    with mock.patch.object(
        asr_mock.model,
        "transcribe",
        side_effect=RuntimeError("CTranslate2 failure"),
    ):
        res_fail = asr_mock.transcribe_audio(audio, sample_rate=sr)
    assert res_fail.status == "FAILED"
    assert res_fail.has_speech is False


def test_resampling_formats_benchmark_sweep_and_concurrency(asr: ASRService) -> None:
    # 1. All 5 authentic speech files transcribe cleanly
    auth_files = sorted(glob.glob("tests/benchmark_data/audio/authentic_audio_*.wav"))
    assert len(auth_files) == 5
    for p in auth_files:
        audio, sr = sf.read(p)
        res = asr.transcribe_audio(audio, sample_rate=sr)
        assert res.status == "OK", p
        assert res.has_speech is True, p
        assert len(res.transcript) > 0, p
        assert res.language_probability > 0.5, p

    # 2. 48 kHz, int16 PCM, stereo downmix, read-only inputs
    audio_1, _ = sf.read(
        "tests/benchmark_data/audio/authentic_audio_1.wav", dtype="float32"
    )
    pcm16 = np.clip(audio_1 * 32767.0, -32768, 32767).astype(np.int16)
    res_i16 = asr.transcribe_audio(pcm16, sample_rate=16000)
    assert res_i16.status == "OK" and res_i16.has_speech is True

    stereo = np.column_stack([audio_1, audio_1])
    res_stereo = asr.transcribe_audio(stereo, sample_rate=16000)
    assert res_stereo.status == "OK" and res_stereo.has_speech is True

    ro_arr = audio_1.copy()
    ro_arr.setflags(write=False)
    assert asr.transcribe_audio(ro_arr, sample_rate=16000).has_speech is True

    # Upsample to 48 kHz -> ASRService resamples back to 16 kHz cleanly
    audio_48k = np.repeat(audio_1, 3)
    res_48k = asr.transcribe_audio(audio_48k, sample_rate=48000)
    assert res_48k.status == "OK"
    assert res_48k.duration_seconds == pytest.approx(len(audio_1) / 16000.0, abs=0.05)

    # Coprime 44101 Hz + uint8 / float16 waveforms (offline fallback check)
    asr_fb = ASRService(model_size_or_path=None)
    t_cop = np.linspace(0.0, 1.5, int(1.5 * 44101), endpoint=False, dtype=np.float32)
    wave_cop = (0.2 * np.sin(2.0 * np.pi * 220.0 * t_cop)).astype(np.float32)
    res_cop = asr_fb.transcribe_audio(wave_cop, sample_rate=44101)
    assert res_cop.status == "OK" and res_cop.has_speech is True
    assert res_cop.duration_seconds == pytest.approx(1.5, abs=0.02)

    u8_sig = np.clip(
        128.0 + 40.0 * np.sin(2.0 * np.pi * 220.0 * t_cop[:16000]), 0, 255
    ).astype(np.uint8)
    assert asr_fb.transcribe_audio(u8_sig, sample_rate=16000).has_speech is True
    f16_sig = audio_1.astype(np.float16)
    assert asr_fb.transcribe_audio(f16_sig, sample_rate=16000).has_speech is True

    # > 30s multi-window speech audio through real WhisperModel
    long_35s = np.tile(audio_1, 11)[: 35 * 16000]
    res_35s = asr.transcribe_audio(long_35s, sample_rate=16000)
    assert res_35s.status == "OK" and res_35s.has_speech is True
    assert res_35s.duration_seconds == pytest.approx(35.0, abs=0.05)
    assert len(res_35s.transcript) > 0

    # 3. Phase 1 Preprocessor -> ASRService integration
    with open("tests/benchmark_data/audio/authentic_audio_2.wav", "rb") as f:
        prep_aud = preprocess_media(f.read(), filename="voice.wav")
    res_prep = asr.transcribe_audio(prep_aud.audio_samples_16k, sample_rate=16000)
    assert res_prep.status == "OK" and res_prep.has_speech is True

    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        prep_vid = preprocess_media(f.read(), filename="silent.mp4")
    res_silent_vid = asr.transcribe_audio(prep_vid.audio_samples_16k, sample_rate=16000)
    assert res_silent_vid.has_speech is False and res_silent_vid.transcript == ""

    # 4. Concurrent multi-threaded execution (no tokenizer/CTranslate2 races)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: asr.transcribe_audio(audio_1, sample_rate=16000), range(6)
            )
        )
    assert all(
        r.status == "OK" and r.has_speech and len(r.transcript) > 0 for r in results
    )

    # 5. Instance-level mock.patch.object(asr.model, "transcribe") is respected
    if not asr.using_fallback and asr.model is not None:
        with mock.patch.object(
            asr.model,
            "transcribe",
            return_value=(
                iter([SimpleNamespace(text="patched speech")]),
                SimpleNamespace(language="hi", language_probability=0.91),
            ),
        ):
            res_patched = asr.transcribe_audio(audio_1, sample_rate=16000)
        assert res_patched.detected_language == "hi"
        assert res_patched.transcript == "patched speech"
        assert res_patched.english_translation == ""


def test_language_hint_normalization_and_zero_frame_guard(asr: ASRService) -> None:
    audio_1, sr_1 = sf.read(
        "tests/benchmark_data/audio/authentic_audio_1.wav", dtype="float32"
    )
    for hint, expected_lang in (
        ("EN", "en"),
        ("en-US", "en"),
        ("English", "en"),
        ("hi-IN", "hi"),
        ("Hindi", "hi"),
        ("ta_IN", "ta"),
    ):
        res = asr.transcribe_audio(audio_1, sample_rate=sr_1, language=hint)
        assert res.status == "OK", hint
        assert res.has_speech is True, hint
        assert res.detected_language == expected_lang, hint
        assert len(res.transcript) > 0, hint

    # Unsupported language hint gracefully falls back to automatic language ID
    res_unknown = asr.transcribe_audio(
        audio_1, sample_rate=sr_1, language="klingon_xx"
    )
    assert res_unknown.status == "OK"
    assert res_unknown.has_speech is True
    assert res_unknown.detected_language == "en"

    # Zero-content-frame guard (features.shape[-1] == 1) skips encode()
    if not asr.using_fallback and asr.model is not None:
        with (
            mock.patch(
                "backend.app.services.asr_service.get_speech_timestamps",
                return_value=[{"start": 0, "end": 100}],
            ),
            mock.patch.object(asr.model, "encode") as enc_mock,
        ):
            res_tiny_vad = asr.transcribe_audio(audio_1[:100], sample_rate=16000)
        assert res_tiny_vad.status == "OK"
        assert res_tiny_vad.has_speech is False
        assert res_tiny_vad.transcript == ""
        enc_mock.assert_not_called()


def test_offline_language_validation_tiny_samples_detect_guard_and_memory_error(
    asr: ASRService,
) -> None:
    # 1. Offline fallback validates hints against Whisper's 99 language codes
    asr_fb = ASRService(model_size_or_path=None)
    wav_1s = np.full(16000, 0.25, dtype=np.float32)

    for iso_hint, expected in (
        ("eng", "en"),
        ("hin", "hi"),
        ("tam", "ta"),
        ("tel", "te"),
        ("ben", "bn"),
        ("mar", "mr"),
        ("kan", "kn"),
    ):
        res_iso = asr_fb.transcribe_audio(wav_1s, 16000, language=iso_hint)
        assert res_iso.detected_language == expected

    for bad_hint in ("klingon_xx", "", "   ", "auto", "unknown", 123, True):
        res_bad = asr_fb.transcribe_audio(
            wav_1s, 16000, language=bad_hint  # type: ignore[arg-type]
        )
        assert res_bad.status == "OK"
        assert res_bad.detected_language == "en"

    # 2. Ultra-tiny non-silent sample lengths never crash Silero VAD or feature extractor
    for n in (1, 2, 16, 64, 159, 160, 161, 511, 512, 513):
        tiny = np.full(n, 0.3, dtype=np.float32)
        res_tiny = asr.transcribe_audio(tiny, sample_rate=16000)
        assert res_tiny.status == "OK"
        assert res_tiny.has_speech is False
        assert res_tiny.duration_seconds == pytest.approx(n / 16000.0, abs=1e-5)

    # 3. Empty or invalid detect_language() result & is_multilingual=False in single-encode
    if not asr.using_fallback and asr.model is not None:
        audio_1, _ = sf.read(
            "tests/benchmark_data/audio/authentic_audio_1.wav", dtype="float32"
        )
        fake_asr = ASRService(model_size_or_path=None)

        class _FakeCt2Model:
            def __init__(self, multilingual: bool, lang_out: list[list[tuple[str, float]]]):
                self.is_multilingual = multilingual
                self._lang_out = lang_out

            def detect_language(self, _enc):
                return self._lang_out

        class _FakeWhisperWrapper:
            def __init__(self, real_wm, ct2_model):
                self.feature_extractor = real_wm.feature_extractor
                self.hf_tokenizer = real_wm.hf_tokenizer
                self.model = ct2_model

            def encode(self, seg):
                return "FAKE_ENC"

            def generate_segments(self, *args, **kwargs):
                return iter([SimpleNamespace(text="english only transcript", start=0.0, end=1.0, words=None)])

        fake_asr.model = _FakeWhisperWrapper(asr.model, _FakeCt2Model(True, [[]]))
        with mock.patch.object(fake_asr.model, "generate_segments") as gen_mock:
            res_no_lang = fake_asr._transcribe_single_encode(audio_1, 3.33, None)
        assert res_no_lang.status == "OK"
        assert res_no_lang.has_speech is False
        assert res_no_lang.detected_language == "unknown"
        gen_mock.assert_not_called()

        fake_asr.model = _FakeWhisperWrapper(
            asr.model, _FakeCt2Model(True, [[("<|zz_invalid|>", 0.99)]])
        )
        res_bad_tok = fake_asr._transcribe_single_encode(audio_1, 3.33, None)
        assert res_bad_tok.status == "OK"
        assert res_bad_tok.has_speech is False
        assert res_bad_tok.detected_language == "unknown"

        fake_asr.model = _FakeWhisperWrapper(asr.model, _FakeCt2Model(False, []))
        res_mono = fake_asr._transcribe_single_encode(audio_1, 3.33, "hi")
        assert res_mono.status == "OK"
        assert res_mono.detected_language == "en"
        assert res_mono.language_probability == 1.0
        assert res_mono.english_translation == "english only transcript"

    # 4. MemoryError propagates instead of being swallowed
    with (
        mock.patch(
            "backend.app.services.asr_service.WhisperModel",
            side_effect=MemoryError("OOM init"),
        ),
        pytest.raises(MemoryError),
    ):
        ASRService()

    with (
        mock.patch(
            "backend.app.services.asr_service._normalize_waveform",
            side_effect=MemoryError("OOM norm"),
        ),
        pytest.raises(MemoryError),
    ):
        asr_fb.transcribe_audio(wav_1s, 16000)


def test_whatsapp_opus_and_phase1_to_phase3_audio_pipeline(
    asr: ASRService, tmp_path
) -> None:
    """Verify WhatsApp-style 16 kHz Opus .ogg and muxed .mp4 flow cleanly across Phases 1->2->3."""
    ogg_path = tmp_path / "whatsapp_voice.ogg"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            "tests/benchmark_data/audio/authentic_audio_1.wav",
            "-c:a",
            "libopus",
            "-b:a",
            "24k",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(ogg_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    before_shm = {
        n for n in os.listdir(SHM_DIR) if n.startswith(("panic_shield_", "ps_", "tmp"))
    }
    media_ogg = preprocess_media(
        ogg_path.read_bytes(), filename="whatsapp_voice.ogg", client_language="auto"
    )
    assert media_ogg.has_audio is True
    assert media_ogg.audio_samples_16k is not None

    clf = AudioClassifier()
    spoof_res = clf.classify_waveform(media_ogg.audio_samples_16k, sample_rate=16000)
    assert spoof_res.status == "OK"
    assert spoof_res.is_synthetic is False

    asr_res = asr.transcribe_audio(
        media_ogg.audio_samples_16k,
        sample_rate=16000,
        language=media_ogg.client_language,
    )
    assert asr_res.status == "OK"
    assert asr_res.has_speech is True
    assert asr_res.detected_language == "en"
    assert "quiet" in asr_res.transcript.lower()
    assert asr_res.english_translation == asr_res.transcript

    # Also verify synthetic voice_clone_* sweep ends cleanly without error
    for p in sorted(glob.glob("tests/benchmark_data/audio/voice_clone_*.wav")):
        aud, sr = sf.read(p, dtype="float32")
        res_vc = asr.transcribe_audio(aud, sample_rate=sr)
        assert res_vc.status == "OK", p

    after_shm = {
        n for n in os.listdir(SHM_DIR) if n.startswith(("panic_shield_", "ps_", "tmp"))
    }
    assert after_shm == before_shm
