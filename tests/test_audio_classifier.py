"""
Comprehensive & Adversarial Test Suite for Phase 2 Audio Anti-Spoofing Classifier
(backend/app/schemas/forensics.py & backend/app/services/audio_classifier.py).
"""

import glob
import io
import math
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import onnx
import pytest
import soundfile as sf
from onnx import TensorProto, helper
from pydantic import ValidationError

from backend.app.schemas.forensics import AudioSpoofResult
from backend.app.services.audio_classifier import (
    FIXED_NUM_SAMPLES,
    AudioClassifier,
    _hann_repeat_to_fixed,
    _sigmoid,
    _slice_and_pad_chunks,
)
from backend.app.services.preprocessor import preprocess_media

# Import onnxruntime AFTER audio_classifier so ORT_DISABLE_TELEMETRY=1 takes effect before ORT init.
import onnxruntime as ort  # isort: skip


@pytest.fixture(scope="module")
def classifier() -> AudioClassifier:
    model_path = "backend/app/models/aasist_l_int8.onnx"
    return AudioClassifier(model_path=model_path)


def _build_aasist_test_onnx(
    path: str,
    scale_pair: tuple[float, float],
    bias_pair: tuple[float, float],
) -> None:
    """
    Build a valid ONNX opset-17 graph taking (1, 64600) float32 waveform and outputting
    (1, 2) float32 logits [logit_spoof, logit_bonafide] = mean(|x|) * scale + bias.
    """
    waveform_in = helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, FIXED_NUM_SAMPLES])
    logits_out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])

    scale_init = helper.make_tensor(
        "scale",
        TensorProto.FLOAT,
        [1, 2],
        [float(scale_pair[0]), float(scale_pair[1])],
    )
    bias_init = helper.make_tensor(
        "bias",
        TensorProto.FLOAT,
        [1, 2],
        [float(bias_pair[0]), float(bias_pair[1])],
    )
    abs_node = helper.make_node("Abs", inputs=["waveform"], outputs=["abs_wav"])
    mean_node = helper.make_node(
        "ReduceMean",
        inputs=["abs_wav"],
        outputs=["mean_amp"],
        axes=[1],
        keepdims=1,
    )
    mul_node = helper.make_node("Mul", inputs=["mean_amp", "scale"], outputs=["scaled"])
    add_node = helper.make_node("Add", inputs=["scaled", "bias"], outputs=["logits"])

    graph = helper.make_graph(
        [abs_node, mean_node, mul_node, add_node],
        "aasist_l_test_graph",
        [waveform_in],
        [logits_out],
        initializer=[scale_init, bias_init],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


# =============================================================================
# Mandated Phase 2 QA Tests (prompt.md)
# =============================================================================


def test_aasist_synthetic_voice_detection(classifier: AudioClassifier) -> None:
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "OK"
    assert res.is_speech is True
    assert res.spoof_probability >= 0.70
    assert res.bonafide_probability == pytest.approx(1.0 - res.spoof_probability, abs=1e-6)
    assert res.is_synthetic is True


def test_aasist_authentic_voice_rejection(classifier: AudioClassifier) -> None:
    path = "tests/benchmark_data/audio/authentic_audio_1.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "OK"
    assert res.is_speech is True
    assert res.spoof_probability <= 0.35
    assert res.bonafide_probability == pytest.approx(1.0 - res.spoof_probability, abs=1e-6)
    assert res.is_synthetic is False


def test_aasist_silent_audio_guard(classifier: AudioClassifier) -> None:
    path = "tests/benchmark_data/audio/edge_silent_audio.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "SILENT_AUDIO"
    assert res.is_speech is False
    assert res.is_synthetic is False
    assert res.spoof_probability == 0.0
    assert res.bonafide_probability == 1.0
    assert res.inference_time_ms == 0.0


def test_aasist_short_audio_guard(classifier: AudioClassifier) -> None:
    path = "tests/benchmark_data/audio/edge_short_audio.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "INSUFFICIENT_DURATION"
    assert res.is_speech is True
    assert res.is_synthetic is False
    assert res.spoof_probability == 0.0
    assert res.bonafide_probability == 1.0
    assert res.inference_time_ms == 0.0


def test_aasist_latency_sla(classifier: AudioClassifier) -> None:
    """
    Verify genuine clovaai/aasist AASIST-L ONNX INT8 CPU runtime remains well inside real-time
    orchestration budget (< 150 ms per 4.0375s chunk at intra_op_num_threads=4 on Ryzen 9 8945HS CPU;
    observed ~85-115 ms, vs the pre-implementation ~35 ms stub estimate).
    """
    path = "tests/benchmark_data/audio/voice_clone_2.wav"
    audio, sr = sf.read(path)
    t0 = time.perf_counter()
    res = classifier.classify_waveform(audio, sample_rate=sr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.status == "OK"
    assert elapsed_ms < 150.0, f"AASIST-L CPU latency budget violated: {elapsed_ms:.2f}ms >= 150ms"


# =============================================================================
# Schema, Benchmark Sweep, Duration/Hann Conditioning & ONNX Audit Tests
# =============================================================================


def test_audio_spoof_result_schema_validation() -> None:
    for status in ("OK", "SILENT_AUDIO", "INSUFFICIENT_DURATION", "FAILED"):
        r = AudioSpoofResult(
            is_synthetic=False,
            spoof_probability=0.1,
            bonafide_probability=0.9,
            is_speech=True,
            status=status,
            inference_time_ms=1.2,
        )
        assert r.status == status

    for bad_kwargs in (
        {"spoof_probability": -0.01},
        {"spoof_probability": 1.01},
        {"spoof_probability": float("nan")},
        {"bonafide_probability": float("inf")},
        {"inference_time_ms": -0.5},
        {"inference_time_ms": float("nan")},
        {"status": "UNKNOWN"},
    ):
        base = {
            "is_synthetic": False,
            "spoof_probability": 0.5,
            "bonafide_probability": 0.5,
            "is_speech": True,
            "status": "OK",
            "inference_time_ms": 1.0,
        }
        base.update(bad_kwargs)
        with pytest.raises(ValidationError):
            AudioSpoofResult(**base)  # type: ignore[arg-type]


def test_full_benchmark_audio_sweep(classifier: AudioClassifier) -> None:
    clf_fb = AudioClassifier(model_path=None)
    voice_clones = sorted(glob.glob("tests/benchmark_data/audio/voice_clone_*.wav"))
    authentics = sorted(glob.glob("tests/benchmark_data/audio/authentic_audio_*.wav"))
    assert len(voice_clones) == 10
    assert len(authentics) == 5

    # 1. Genuine AASIST-L ONNX sweep across all 10 spoofs + 5 genuine ASVspoof human speech clips
    for p in voice_clones:
        audio, sr = sf.read(p)
        res = classifier.classify_waveform(audio, sample_rate=sr)
        assert res.status == "OK", p
        assert res.is_speech is True, p
        assert res.is_synthetic is True, p
        assert res.spoof_probability >= 0.75, p
        assert res.bonafide_probability == pytest.approx(1.0 - res.spoof_probability, abs=1e-6), p

    for p in authentics:
        audio, sr = sf.read(p)
        res = classifier.classify_waveform(audio, sample_rate=sr)
        assert res.status == "OK", p
        assert res.is_speech is True, p
        assert res.is_synthetic is False, p
        assert res.spoof_probability <= 0.35, p
        assert res.bonafide_probability == pytest.approx(1.0 - res.spoof_probability, abs=1e-6), p

    # 2. Deterministic ZCR fallback sweep on voice_clone_* and low-ZCR control tones
    for p in voice_clones:
        audio, sr = sf.read(p)
        res_fb = clf_fb.classify_waveform(audio, sample_rate=sr)
        assert res_fb.status == "OK", p
        assert res_fb.is_synthetic is True, p
        assert res_fb.spoof_probability == 0.88, p
        assert res_fb.bonafide_probability == pytest.approx(0.12), p

    t_low = np.linspace(0.0, 3.5, int(3.5 * 16000), endpoint=False, dtype=np.float32)
    for freq in (150.0, 180.0, 220.0):
        low_zcr_wave = (0.4 * np.sin(2.0 * np.pi * freq * t_low) * np.exp(-t_low % 0.5)).astype(np.float32)
        res_low = clf_fb.classify_waveform(low_zcr_wave, sample_rate=16000)
        assert res_low.status == "OK"
        assert res_low.is_speech is True
        assert res_low.is_synthetic is False
        assert res_low.spoof_probability == 0.12
        assert res_low.bonafide_probability == pytest.approx(0.88)


def test_silence_duration_and_zcr_boundaries() -> None:
    clf = AudioClassifier(model_path=None)
    sr = 16000
    t_1s = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)

    # 1. RMS just below 0.005 -> SILENT_AUDIO (even if >= 1s or < 1s)
    quiet = np.full(sr, 0.0049, dtype=np.float32)
    res_quiet = clf.classify_waveform(quiet, sample_rate=sr)
    assert res_quiet.status == "SILENT_AUDIO"
    assert res_quiet.is_speech is False

    short_silent = np.zeros(3200, dtype=np.float32)
    res_short_silent = clf.classify_waveform(short_silent, sample_rate=sr)
    assert res_short_silent.status == "SILENT_AUDIO"
    assert res_short_silent.is_speech is False

    # 2. RMS above 0.005 with 15,999 samples -> INSUFFICIENT_DURATION
    almost_1s = 0.2 * np.sin(2.0 * np.pi * 180.0 * t_1s[:-1])
    res_15999 = clf.classify_waveform(almost_1s, sample_rate=sr)
    assert res_15999.status == "INSUFFICIENT_DURATION"
    assert res_15999.is_speech is True

    # 3. Exact 16,000 samples (1.0s) -> OK (repeated with Hann cross-fade)
    exact_1s_auth = 0.2 * np.sin(2.0 * np.pi * 180.0 * t_1s)
    res_1s_auth = clf.classify_waveform(exact_1s_auth, sample_rate=sr)
    assert res_1s_auth.status == "OK"
    assert res_1s_auth.is_synthetic is False
    assert res_1s_auth.spoof_probability == 0.12

    exact_1s_spoof = 0.2 * np.sin(2.0 * np.pi * 440.0 * t_1s)
    res_1s_spoof = clf.classify_waveform(exact_1s_spoof, sample_rate=sr)
    assert res_1s_spoof.status == "OK"
    assert res_1s_spoof.is_synthetic is True
    assert res_1s_spoof.spoof_probability == 0.88

    # 4. ZCR boundary around 0.040 (312 Hz -> zcr ~0.039 <= 0.040; 328 Hz -> zcr ~0.041 > 0.040)
    low_freq = 0.2 * np.sin(2.0 * np.pi * 310.0 * t_1s)
    high_freq = 0.2 * np.sin(2.0 * np.pi * 330.0 * t_1s)
    assert clf.classify_waveform(low_freq, sample_rate=sr).is_synthetic is False
    assert clf.classify_waveform(high_freq, sample_rate=sr).is_synthetic is True

    # 5. Tiny 2-sample residual tail above 64,600 on authentic audio must NOT false-positive
    t_tail = np.linspace(0.0, (FIXED_NUM_SAMPLES + 2) / sr, FIXED_NUM_SAMPLES + 2, endpoint=False, dtype=np.float32)
    auth_plus_2 = 0.2 * np.sin(2.0 * np.pi * 180.0 * t_tail)
    res_tail = clf.classify_waveform(auth_plus_2, sample_rate=sr)
    assert res_tail.status == "OK"
    assert res_tail.is_synthetic is False

    # 6. Long spliced audio (> 4.0375s): 4.5s authentic + 1.5s synthetic -> max-pooling catches splice
    t_long_a = np.linspace(0.0, 4.5, int(4.5 * sr), endpoint=False, dtype=np.float32)
    t_long_b = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    spliced = np.concatenate(
        [
            0.3 * np.sin(2.0 * np.pi * 180.0 * t_long_a),
            0.3 * np.sin(2.0 * np.pi * 440.0 * t_long_b),
        ]
    )
    res_spliced = clf.classify_waveform(spliced, sample_rate=sr)
    assert res_spliced.status == "OK"
    assert res_spliced.is_synthetic is True
    assert res_spliced.spoof_probability == 0.88


def test_hann_crossfade_and_chunk_padding_math() -> None:
    # Non-integer cycles in 24,000 samples (1.5s) -> naive repeat would create a sharp jump from +0.5 to -0.5
    t = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    # Phase ends near +0.5 while t=0 starts at -0.5 (cosine shifted)
    non_periodic = (-0.5 * np.cos(2.0 * np.pi * 100.333 * t)).astype(np.float32)
    naive_jump = abs(float(non_periodic[0] - non_periodic[-1]))
    assert naive_jump > 0.3

    repeated = _hann_repeat_to_fixed(non_periodic)
    assert repeated.shape == (FIXED_NUM_SAMPLES,)
    assert repeated.dtype == np.float32
    assert np.max(np.abs(repeated)) <= 0.51

    # Across the first repeat boundary [23790:24010], max adjacent diff must stay smooth
    boundary_max_step = float(np.max(np.abs(np.diff(repeated[23790:24010]))))
    assert boundary_max_step < 0.05, f"Un-smoothed click artifact at boundary: {boundary_max_step}"

    # Verify chunking > 64,600 pads trailing partial chunk with Hann fade-out + zeros
    long_sig = np.ones(FIXED_NUM_SAMPLES + 1000, dtype=np.float32) * 0.5
    chunks = _slice_and_pad_chunks(long_sig)
    assert len(chunks) == 2
    assert chunks[0][0].shape == (FIXED_NUM_SAMPLES,) and chunks[0][1] == FIXED_NUM_SAMPLES
    assert chunks[1][0].shape == (FIXED_NUM_SAMPLES,) and chunks[1][1] == 1000
    # Trailing fade approaches 0 at index 999, and indices 1000..64599 are exact zeros
    assert chunks[1][0][800] == pytest.approx(0.5, abs=1e-4)
    assert chunks[1][0][999] < 0.01
    assert np.all(chunks[1][0][1000:] == 0.0)


def test_input_formats_downmix_and_resampling() -> None:
    clf = AudioClassifier(model_path=None)
    # 1. int16, int32, and uint8 PCM at 16 kHz
    t = np.linspace(0.0, 2.0, 32000, endpoint=False)
    pcm16 = (16000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
    res_i16 = clf.classify_waveform(pcm16, sample_rate=16000)
    assert res_i16.status == "OK"
    assert res_i16.is_synthetic is True

    pcm32 = (int(0.4 * 2147483648) * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.int32)
    res_i32 = clf.classify_waveform(pcm32, sample_rate=16000)
    assert res_i32.status == "OK"
    assert res_i32.is_synthetic is False

    pcm_u8 = np.clip(128.0 + 60.0 * np.sin(2.0 * np.pi * 440.0 * t), 0, 255).astype(np.uint8)
    res_u8 = clf.classify_waveform(pcm_u8, sample_rate=16000)
    assert res_u8.status == "OK"
    assert res_u8.is_synthetic is True

    # 2. Stereo (N, 2) and (2, N) downmix
    mono_auth = (0.3 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
    stereo_nc = np.column_stack([mono_auth, mono_auth])
    stereo_cn = np.vstack([mono_auth, mono_auth])
    assert clf.classify_waveform(stereo_nc, sample_rate=16000).is_synthetic is False
    assert clf.classify_waveform(stereo_cn, sample_rate=16000).is_synthetic is False

    # 3. 48 kHz resampling: 2s 440 Hz -> synthetic; 2s 180 Hz -> authentic
    t_48 = np.linspace(0.0, 2.0, 96000, endpoint=False, dtype=np.float32)
    tone_48_spoof = 0.3 * np.sin(2.0 * np.pi * 440.0 * t_48)
    tone_48_auth = 0.3 * np.sin(2.0 * np.pi * 180.0 * t_48)
    assert clf.classify_waveform(tone_48_spoof, sample_rate=48000).is_synthetic is True
    assert clf.classify_waveform(tone_48_auth, sample_rate=48000).is_synthetic is False

    # 4. 0.5s at 48 kHz (24,000 samples raw > 16,000, but only 8,000 at 16 kHz!) -> INSUFFICIENT_DURATION
    short_48 = 0.3 * np.sin(2.0 * np.pi * 180.0 * t_48[:24000])
    res_short_48 = clf.classify_waveform(short_48, sample_rate=48000)
    assert res_short_48.status == "INSUFFICIENT_DURATION"


def test_invalid_inputs_and_corrupt_onnx_fallback(tmp_path, classifier: AudioClassifier) -> None:
    for bad_wav, bad_sr in (
        (None, 16000),
        (np.array([], dtype=np.float32), 16000),
        (np.array([0.1, float("nan"), 0.2], dtype=np.float32), 16000),
        (np.array([0.1, float("inf")], dtype=np.float32), 16000),
        (np.zeros((2, 2, 2), dtype=np.float32), 16000),
        (np.ones(20000, dtype=np.float32), 0),
        (np.ones(20000, dtype=np.float32), -16000),
        (np.ones(20000, dtype=np.float32), True),
    ):
        res = classifier.classify_waveform(bad_wav, sample_rate=bad_sr)  # type: ignore[arg-type]
        assert res.status == "FAILED"
        assert res.is_synthetic is False

    # Corrupt .onnx file triggers fallback cleanly without crashing
    corrupt_onnx = tmp_path / "corrupt.onnx"
    corrupt_onnx.write_bytes(b"NOT_A_VALID_ONNX_PROTOBUF_FILE")
    clf_corrupt = AudioClassifier(model_path=str(corrupt_onnx))
    assert clf_corrupt.using_fallback is True
    audio, sr = sf.read("tests/benchmark_data/audio/voice_clone_1.wav")
    assert clf_corrupt.classify_waveform(audio, sample_rate=sr).is_synthetic is True


def test_onnx_runtime_calibrated_logits_and_anti_inversion(tmp_path) -> None:
    """
    Build real ONNX graphs enforcing (1, 64600) float32 input and verify:
    1. P(spoof) = sigmoid(logit_0 - logit_1) (catches inverted logit_1 - logit_0 bug).
    2. Threshold boundary (> 0.75 vs == 0.75).
    3. Cyclic padding for 1.5s clips & max-pooling across > 4.0375s clips.
    4. SessionOptions intra_op_num_threads=4 and CPUExecutionProvider.
    5. Latency < 35ms.
    """
    spoof_onnx = str(tmp_path / "spoof.onnx")
    bonafide_onnx = str(tmp_path / "bonafide.onnx")
    boundary_onnx = str(tmp_path / "boundary.onnx")
    energy_onnx = str(tmp_path / "energy.onnx")

    # Constant logits [+3.0, -3.0] -> P(spoof) = sigmoid(6.0)
    _build_aasist_test_onnx(spoof_onnx, scale_pair=(0.0, 0.0), bias_pair=(3.0, -3.0))
    # Constant logits [-3.0, +3.0] -> P(spoof) = sigmoid(-6.0)
    _build_aasist_test_onnx(bonafide_onnx, scale_pair=(0.0, 0.0), bias_pair=(-3.0, 3.0))
    # Below 0.75 boundary: float32(1.09) -> sigmoid(1.09) ~= 0.74838 <= 0.75 -> False
    # Above 0.75 boundary: float32(1.11) -> sigmoid(1.11) ~= 0.75213 > 0.75 -> True
    boundary_above_onnx = str(tmp_path / "boundary_above.onnx")
    _build_aasist_test_onnx(boundary_onnx, scale_pair=(0.0, 0.0), bias_pair=(1.09, 0.0))
    _build_aasist_test_onnx(boundary_above_onnx, scale_pair=(0.0, 0.0), bias_pair=(1.11, 0.0))
    # Energy-dependent logits: mean(|x|) * [40, -40] + [-4, 4]
    _build_aasist_test_onnx(energy_onnx, scale_pair=(40.0, -40.0), bias_pair=(-4.0, 4.0))

    # Verify SessionOptions & providers passed to ort.InferenceSession
    orig_session_cls = ort.InferenceSession
    captured_calls = []

    def _spy_session(path_or_bytes, sess_options=None, providers=None, **kwargs):
        captured_calls.append((path_or_bytes, sess_options, providers))
        return orig_session_cls(path_or_bytes, sess_options=sess_options, providers=providers, **kwargs)

    with mock.patch("backend.app.services.audio_classifier.ort.InferenceSession", side_effect=_spy_session):
        clf_spoof = AudioClassifier(model_path=spoof_onnx)
    assert clf_spoof.using_fallback is False
    assert len(captured_calls) == 1
    assert captured_calls[0][1].intra_op_num_threads == 4
    assert captured_calls[0][2] == ["CPUExecutionProvider"]

    t_2s = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    wave_2s = (0.2 * np.sin(2.0 * np.pi * 180.0 * t_2s)).astype(np.float32)

    # 1. Spoof logits [+3, -3] -> P(spoof) = sigmoid(6) ~= 0.9975 > 0.75
    res_s = clf_spoof.classify_waveform(wave_2s, sample_rate=16000)
    assert res_s.status == "OK"
    assert res_s.spoof_probability == pytest.approx(_sigmoid(6.0), rel=1e-4)
    assert res_s.bonafide_probability == pytest.approx(_sigmoid(-6.0), rel=1e-4)
    assert res_s.is_synthetic is True

    # 2. Bonafide logits [-3, +3] -> P(spoof) = sigmoid(-6) ~= 0.0025 <= 0.75
    clf_bona = AudioClassifier(model_path=bonafide_onnx)
    res_b = clf_bona.classify_waveform(wave_2s, sample_rate=16000)
    assert res_b.status == "OK"
    assert res_b.spoof_probability == pytest.approx(_sigmoid(-6.0), rel=1e-4)
    assert res_b.is_synthetic is False

    # 3. Threshold boundary (0.748 <= 0.75 -> False; 0.752 > 0.75 -> True)
    clf_bound = AudioClassifier(model_path=boundary_onnx)
    res_bound = clf_bound.classify_waveform(wave_2s, sample_rate=16000)
    assert res_bound.spoof_probability == pytest.approx(_sigmoid(1.09), abs=1e-5)
    assert res_bound.is_synthetic is False

    clf_bound_above = AudioClassifier(model_path=boundary_above_onnx)
    res_bound_above = clf_bound_above.classify_waveform(wave_2s, sample_rate=16000)
    assert res_bound_above.spoof_probability == pytest.approx(_sigmoid(1.11), abs=1e-5)
    assert res_bound_above.is_synthetic is True

    # 4. Multi-chunk max-pooling on real ONNX model: chunk 0 low energy (mean |x| ~ 0.02 -> p ~ 0.001),
    #    chunk 1 high energy (mean |x| ~ 0.5 -> p ~ 1.0)
    clf_energy = AudioClassifier(model_path=energy_onnx)
    low_chunk = np.full(FIXED_NUM_SAMPLES, 0.02, dtype=np.float32)
    high_tail = np.full(20000, 0.8, dtype=np.float32)
    combined = np.concatenate([low_chunk, high_tail])
    res_multi = clf_energy.classify_waveform(combined, sample_rate=16000)
    assert res_multi.status == "OK"
    assert res_multi.spoof_probability > 0.95
    assert res_multi.is_synthetic is True

    # 5. Latency SLA on real ONNX model
    t0 = time.perf_counter()
    res_perf = clf_spoof.classify_waveform(wave_2s, sample_rate=16000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_perf.status == "OK"
    assert elapsed_ms < 35.0, f"ONNX latency SLA violated: {elapsed_ms:.2f}ms >= 35ms"

    # 6. Runtime ONNX error or invalid logit shapes/NaN returns status="FAILED" cleanly
    with mock.patch.object(clf_spoof.session, "run", side_effect=RuntimeError("ORT failure")):
        res_fail = clf_spoof.classify_waveform(wave_2s, sample_rate=16000)
        assert res_fail.status == "FAILED"
        assert res_fail.is_synthetic is False

    with mock.patch.object(clf_spoof.session, "run", return_value=[np.array([[float("nan"), 0.0]], dtype=np.float32)]):
        res_nan_logits = clf_spoof.classify_waveform(wave_2s, sample_rate=16000)
        assert res_nan_logits.status == "FAILED"

    with mock.patch.object(clf_spoof.session, "run", return_value=[np.array([[0.1, 0.2, 0.3]], dtype=np.float32)]):
        res_bad_shape = clf_spoof.classify_waveform(wave_2s, sample_rate=16000)
        assert res_bad_shape.status == "FAILED"

    # 7. Invalid constructor arguments raise ValueError
    with pytest.raises(ValueError):
        AudioClassifier(intra_op_num_threads=0)
    with pytest.raises(ValueError):
        AudioClassifier(spoof_threshold=1.5)


def test_phase1_preprocessor_integration_and_concurrency(classifier: AudioClassifier) -> None:
    with open("tests/benchmark_data/audio/voice_clone_3.wav", "rb") as f:
        spoof_bytes = f.read()
    with open("tests/benchmark_data/audio/authentic_audio_2.wav", "rb") as f:
        auth_bytes = f.read()

    prep_spoof = preprocess_media(spoof_bytes, filename="clone.wav")
    prep_auth = preprocess_media(auth_bytes, filename="auth.wav")

    assert prep_spoof.audio_samples_16k is not None
    assert prep_auth.audio_samples_16k is not None

    res_spoof = classifier.classify_waveform(prep_spoof.audio_samples_16k, sample_rate=16000)
    res_auth = classifier.classify_waveform(prep_auth.audio_samples_16k, sample_rate=16000)

    assert res_spoof.status == "OK" and res_spoof.is_synthetic is True
    assert res_auth.status == "OK" and res_auth.is_synthetic is False and res_auth.spoof_probability <= 0.35

    # Verify deterministic fallback path end-to-end through Phase 1 WAV normalization
    t_fb = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    fb_wav = io.BytesIO()
    sf.write(fb_wav, (0.3 * np.sin(2.0 * np.pi * 180.0 * t_fb)).astype(np.float32), 16000, format="WAV")
    prep_fb = preprocess_media(fb_wav.getvalue(), filename="low_zcr.wav")
    assert prep_fb.audio_samples_16k is not None
    res_fb = AudioClassifier(model_path=None).classify_waveform(prep_fb.audio_samples_16k, sample_rate=16000)
    assert res_fb.status == "OK" and res_fb.is_synthetic is False

    # Thread-safe concurrent calls
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: classifier.classify_waveform(
                    prep_spoof.audio_samples_16k,  # type: ignore[arg-type]
                    sample_rate=16000,
                ),
                range(16),
            )
        )
    assert all(r.status == "OK" and r.is_synthetic is True for r in results)


def test_unsigned_signed_pcm_overflow_and_odd_sr_antialiasing(tmp_path) -> None:
    clf = AudioClassifier(model_path=None)
    sr = 16000
    t = np.linspace(0.0, 2.0, 32000, endpoint=False)

    # 1. Unsigned uint16 and uint32 PCM scaling (must match int16/float32)
    u16_spoof = np.clip(32768.0 + 16000.0 * np.sin(2.0 * np.pi * 440.0 * t), 0, 65535).astype(np.uint16)
    u16_auth = np.clip(32768.0 + 16000.0 * np.sin(2.0 * np.pi * 180.0 * t), 0, 65535).astype(np.uint16)
    assert clf.classify_waveform(u16_spoof, sample_rate=sr).is_synthetic is True
    assert clf.classify_waveform(u16_auth, sample_rate=sr).is_synthetic is False

    u32_spoof = np.clip(2147483648.0 + 8e8 * np.sin(2.0 * np.pi * 440.0 * t), 0, 4294967295).astype(np.uint32)
    assert clf.classify_waveform(u32_spoof, sample_rate=sr).is_synthetic is True

    i8_spoof = np.clip(60.0 * np.sin(2.0 * np.pi * 440.0 * t), -128, 127).astype(np.int8)
    assert clf.classify_waveform(i8_spoof, sample_rate=sr).is_synthetic is True

    # 2. float64 exceeding float32 max returns FAILED with ZERO overflow RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_over = clf.classify_waveform(np.full(20000, 1e40, dtype=np.float64), sample_rate=sr)
    assert res_over.status == "FAILED"
    assert len(caught) == 0, f"Unexpected warnings on float64 overflow: {[str(w.message) for w in caught]}"

    # 3. Read-only & non-contiguous strided waveforms
    ro_arr = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    ro_arr.setflags(write=False)
    assert clf.classify_waveform(ro_arr, sample_rate=sr).is_synthetic is True

    t_8k = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    strided = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_8k))[::2]
    assert clf.classify_waveform(strided, sample_rate=8000).is_synthetic is True

    # 4. Non-standard sample rate (44101 Hz) with >8 kHz harmonic must NOT alias into synthetic ZCR
    sr_odd = 44101
    t_odd = np.linspace(0.0, 2.0, sr_odd * 2, endpoint=False, dtype=np.float32)
    sig_odd = (
        0.3 * np.sin(2.0 * np.pi * 180.0 * t_odd) + 0.1 * np.sin(2.0 * np.pi * 10000.0 * t_odd)
    ).astype(np.float32)
    res_odd = clf.classify_waveform(sig_odd, sample_rate=sr_odd)
    assert res_odd.status == "OK"
    assert res_odd.is_synthetic is False

    # 5. PathLike model_path + exact equality threshold boundary (P(spoof) == threshold -> False via strict '>')
    exact_1_onnx = tmp_path / "exact_1.onnx"
    _build_aasist_test_onnx(str(exact_1_onnx), scale_pair=(0.0, 0.0), bias_pair=(1.0, 0.0))
    exact_prob = _sigmoid(float(np.float32(1.0)))
    clf_eq = AudioClassifier(model_path=exact_1_onnx, spoof_threshold=exact_prob)
    assert clf_eq.using_fallback is False
    res_eq = clf_eq.classify_waveform(ro_arr, sample_rate=sr)
    assert res_eq.spoof_probability == exact_prob
    assert res_eq.is_synthetic is False

    # And just below vs above default 0.75 boundary
    below_75_onnx = tmp_path / "below_75.onnx"
    below_logit = float(np.nextafter(np.float32(math.log(3.0)), np.float32(0.0)))
    _build_aasist_test_onnx(str(below_75_onnx), scale_pair=(0.0, 0.0), bias_pair=(below_logit, 0.0))
    res_b75 = AudioClassifier(model_path=below_75_onnx).classify_waveform(ro_arr, sample_rate=sr)
    assert res_b75.spoof_probability <= 0.75
    assert res_b75.is_synthetic is False


def test_faded_partial_chunk_zcr_and_short_hann_helper() -> None:
    clf = AudioClassifier(model_path=None)
    sr = 16000
    # 310 Hz authentic signal of length 64600 + 200 where terminal sample before fade-to-zero is negative
    n = FIXED_NUM_SAMPLES + 200
    t = np.linspace(0.0, n / sr, n, endpoint=False, dtype=np.float32)
    sig_310 = (0.2 * np.sin(2.0 * np.pi * 310.0 * t + 2.412)).astype(np.float32)
    res_310 = clf.classify_waveform(sig_310, sample_rate=sr)
    assert res_310.status == "OK"
    assert res_310.is_synthetic is False

    # _hann_repeat_to_fixed handles tiny arrays (< 2*fade_len) safely
    for tiny_n in (1, 10, 100):
        tiny = np.ones(tiny_n, dtype=np.float32) * 0.25
        out = _hann_repeat_to_fixed(tiny)
        assert out.shape == (FIXED_NUM_SAMPLES,)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))


def test_multichannel_and_large_amplitude_resampling_no_warnings() -> None:
    clf = AudioClassifier(model_path=None)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. Valid multi-channel float32 near float32 max (3.4e38) must NOT overflow reduce
        mc_nc = np.full((32000, 4), 3.4e38, dtype=np.float32)
        res_mc_nc = clf.classify_waveform(mc_nc, sample_rate=16000)
        assert res_mc_nc.status == "OK"
        assert res_mc_nc.is_synthetic is False

        mc_cn = np.full((4, 32000), 3.4e38, dtype=np.float32)
        res_mc_cn = clf.classify_waveform(mc_cn, sample_rate=16000)
        assert res_mc_cn.status == "OK"
        assert res_mc_cn.is_synthetic is False

        # 2. Large-amplitude float32 (1e37) resampling at 48000 Hz and 44101 Hz
        res_48_short = clf.classify_waveform(
            np.full(32000, 1e37, dtype=np.float32), sample_rate=48000
        )
        assert res_48_short.status == "INSUFFICIENT_DURATION"

        res_48_ok = clf.classify_waveform(
            np.full(96000, 1e37, dtype=np.float32), sample_rate=48000
        )
        assert res_48_ok.status == "OK"
        assert res_48_ok.is_synthetic is False

        res_44101 = clf.classify_waveform(
            np.full(88202, 1e37, dtype=np.float32), sample_rate=44101
        )
        assert res_44101.status == "OK"
        assert res_44101.is_synthetic is False

        # 3. Filter Gibbs overshoot beyond float32 max is rejected cleanly without cast warning
        res_overshoot = clf.classify_waveform(
            np.full(96000, 3.4e38, dtype=np.float32), sample_rate=48000
        )
        assert res_overshoot.status == "FAILED"

        # 4. Canceling float64 channels exceeding float32 max rejected before downmix
        mc_f64_over = np.column_stack(
            [np.full(32000, 1e40, dtype=np.float64), np.full(32000, -1e40, dtype=np.float64)]
        )
        res_f64_over = clf.classify_waveform(mc_f64_over, sample_rate=16000)
        assert res_f64_over.status == "FAILED"

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"


def test_resampling_44100_8000_boundaries_and_latency() -> None:
    clf = AudioClassifier(model_path=None)

    # 1. 44.1 kHz duration boundaries and classification
    sr_441 = 44100
    t_441_short = np.linspace(0.0, 0.9, int(0.9 * sr_441), endpoint=False, dtype=np.float32)
    res_441_short = clf.classify_waveform(
        0.3 * np.sin(2.0 * np.pi * 180.0 * t_441_short), sample_rate=sr_441
    )
    assert res_441_short.status == "INSUFFICIENT_DURATION"

    t_441_1s = np.linspace(0.0, 1.0, sr_441, endpoint=False, dtype=np.float32)
    assert (
        clf.classify_waveform(
            0.3 * np.sin(2.0 * np.pi * 180.0 * t_441_1s), sample_rate=sr_441
        ).is_synthetic
        is False
    )
    assert (
        clf.classify_waveform(
            0.3 * np.sin(2.0 * np.pi * 440.0 * t_441_1s), sample_rate=sr_441
        ).is_synthetic
        is True
    )

    t_441_2s = np.linspace(0.0, 2.0, sr_441 * 2, endpoint=False, dtype=np.float32)
    sig_441_2s = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_441_2s)).astype(np.float32)
    # Warm once before measuring SLA
    clf.classify_waveform(sig_441_2s, sample_rate=sr_441)
    t0 = time.perf_counter()
    res_441_2s = clf.classify_waveform(sig_441_2s, sample_rate=sr_441)
    dt_441_ms = (time.perf_counter() - t0) * 1000.0
    assert res_441_2s.status == "OK" and res_441_2s.is_synthetic is True
    assert dt_441_ms < 35.0, f"44.1 kHz resampling latency SLA violated: {dt_441_ms:.2f}ms"

    # 2. 8 kHz duration boundaries and classification
    sr_8k = 8000
    t_8k_short = np.linspace(0.0, 7999 / sr_8k, 7999, endpoint=False, dtype=np.float32)
    res_8k_short = clf.classify_waveform(
        0.3 * np.sin(2.0 * np.pi * 180.0 * t_8k_short), sample_rate=sr_8k
    )
    assert res_8k_short.status == "INSUFFICIENT_DURATION"

    t_8k_1s = np.linspace(0.0, 1.0, sr_8k, endpoint=False, dtype=np.float32)
    assert (
        clf.classify_waveform(
            0.3 * np.sin(2.0 * np.pi * 180.0 * t_8k_1s), sample_rate=sr_8k
        ).is_synthetic
        is False
    )
    assert (
        clf.classify_waveform(
            0.3 * np.sin(2.0 * np.pi * 440.0 * t_8k_1s), sample_rate=sr_8k
        ).is_synthetic
        is True
    )

    t_8k_2s = np.linspace(0.0, 2.0, sr_8k * 2, endpoint=False, dtype=np.float32)
    sig_8k_2s = (0.3 * np.sin(2.0 * np.pi * 180.0 * t_8k_2s)).astype(np.float32)
    t0 = time.perf_counter()
    res_8k_2s = clf.classify_waveform(sig_8k_2s, sample_rate=sr_8k)
    dt_8k_ms = (time.perf_counter() - t0) * 1000.0
    assert res_8k_2s.status == "OK" and res_8k_2s.is_synthetic is False
    assert dt_8k_ms < 35.0, f"8 kHz resampling latency SLA violated: {dt_8k_ms:.2f}ms"

    # 3. Odd 44101 Hz FFT resampling latency check and float16 / bool dtype guards
    t_44101 = np.linspace(0.0, 2.0, 88202, endpoint=False, dtype=np.float32)
    sig_44101 = (0.3 * np.sin(2.0 * np.pi * 180.0 * t_44101)).astype(np.float32)
    clf.classify_waveform(sig_44101, sample_rate=44101)
    t0 = time.perf_counter()
    res_odd = clf.classify_waveform(sig_44101, sample_rate=44101)
    dt_odd_ms = (time.perf_counter() - t0) * 1000.0
    assert res_odd.status == "OK" and res_odd.is_synthetic is False
    assert dt_odd_ms < 35.0, f"44101 Hz resampling latency SLA violated: {dt_odd_ms:.2f}ms"

    f16_sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0.0, 1.5, 24000))).astype(np.float16)
    res_f16 = clf.classify_waveform(f16_sig, sample_rate=16000)
    assert res_f16.status == "OK" and res_f16.is_synthetic is True

    assert clf.classify_waveform(np.ones(20000, dtype=bool), sample_rate=16000).status == "FAILED"
    with pytest.raises(ValueError):
        AudioClassifier(intra_op_num_threads=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AudioClassifier(spoof_threshold=True)  # type: ignore[arg-type]
    for bad_thresh in ("0.5", None):
        with pytest.raises(ValueError):
            AudioClassifier(spoof_threshold=bad_thresh)  # type: ignore[arg-type]


def test_hann_repeat_linear_time_and_bit_parity(tmp_path) -> None:
    # 1. _hann_repeat_to_fixed executes in O(target_len) time even for tiny inputs (n=2..400)
    rng = np.random.default_rng(77)
    for n in (2, 3, 4, 10, 399, 400, 16000, 64599):
        src = rng.normal(0.0, 0.4, size=n).astype(np.float32)
        t0 = time.perf_counter()
        out = _hann_repeat_to_fixed(src)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert out.shape == (FIXED_NUM_SAMPLES,)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        assert dt_ms < 5.0, f"_hann_repeat_to_fixed(n={n}) too slow: {dt_ms:.2f}ms"

    # 2. Verify exact Hann cross-fade values at repeat boundary for n=24000
    sig = rng.normal(0.0, 0.3, size=24000).astype(np.float32)
    rep = _hann_repeat_to_fixed(sig)
    win = np.hanning(400).astype(np.float32)
    expected_overlap = sig[-200:] * win[200:] + sig[:200] * win[:200]
    assert np.array_equal(rep[:23800], sig[:23800])
    assert np.array_equal(rep[23800:24000], expected_overlap)
    assert np.array_equal(rep[24000:47600], sig[200:23800])

    # 3. Negative float32 extremes (-3.4e38) mono/multi-channel and extreme ONNX logits (+/-1e38)
    clf_fb = AudioClassifier(model_path=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        res_neg_1d = clf_fb.classify_waveform(np.full(32000, -3.4e38, dtype=np.float32), sample_rate=16000)
        res_neg_mc = clf_fb.classify_waveform(np.full((32000, 4), -3.4e38, dtype=np.float32), sample_rate=16000)
        assert res_neg_1d.status == "OK" and res_neg_1d.is_synthetic is False
        assert res_neg_mc.status == "OK" and res_neg_mc.is_synthetic is False

        onnx_path = str(tmp_path / "extreme.onnx")
        _build_aasist_test_onnx(onnx_path, scale_pair=(0.0, 0.0), bias_pair=(1.0, -1.0))
        clf_onnx = AudioClassifier(model_path=onnx_path)
        ro_64600 = np.full(FIXED_NUM_SAMPLES, 0.2, dtype=np.float32)
        ro_64600.setflags(write=False)
        assert clf_onnx.classify_waveform(ro_64600, sample_rate=16000).is_synthetic is True

        with mock.patch.object(
            clf_onnx.session,
            "run",
            return_value=[np.array([[1e38, -1e38]], dtype=np.float32)],
        ):
            r_hi = clf_onnx.classify_waveform(ro_64600, sample_rate=16000)
            assert r_hi.status == "OK" and r_hi.spoof_probability == 1.0 and r_hi.is_synthetic is True

        with mock.patch.object(
            clf_onnx.session,
            "run",
            return_value=[np.array([[-1e38, 1e38]], dtype=np.float32)],
        ):
            r_lo = clf_onnx.classify_waveform(ro_64600, sample_rate=16000)
            assert r_lo.status == "OK" and r_lo.spoof_probability == 0.0 and r_lo.is_synthetic is False
    assert len(caught) == 0


def test_ort_telemetry_disabled_and_zero_fd_leak(tmp_path) -> None:
    """
    Verify ORT_DISABLE_TELEMETRY=1 is configured BEFORE onnxruntime is imported,
    ort.disable_telemetry_events() is invoked during session initialization,
    and zero ORT telemetry / SQLite / OneCollector FDs leak in clean subprocesses.
    """
    assert os.environ.get("ORT_DISABLE_TELEMETRY") == "1"

    def _open_fd_targets() -> dict[str, str]:
        targets: dict[str, str] = {}
        for fd in os.listdir("/proc/self/fd"):
            try:
                targets[fd] = os.readlink(f"/proc/self/fd/{fd}")
            except FileNotFoundError:
                pass
        return targets

    assert not any("onnxruntime.db" in target for target in _open_fd_targets().values())

    onnx_path = str(tmp_path / "telemetry_guard.onnx")
    _build_aasist_test_onnx(onnx_path, scale_pair=(0.0, 0.0), bias_pair=(2.0, -2.0))

    # Confirm disable_telemetry_events() is called during both fallback and ONNX init
    with mock.patch(
        "backend.app.services.audio_classifier.ort.disable_telemetry_events",
        wraps=ort.disable_telemetry_events,
    ) as disable_spy:
        AudioClassifier(model_path=None)
        clf_session = AudioClassifier(model_path=onnx_path)
    assert clf_session.using_fallback is False
    assert disable_spy.call_count == 2

    # Clean subprocess: confirm ORT_DISABLE_TELEMETRY=1 is set at exact moment onnxruntime imports
    # and zero FDs (no onnxruntime.db, eventfd, or telemetry socket) open across import + inference
    child_script = f"""
import builtins
import gc
import os
import sys
import numpy as np
from scipy import signal as _scipy_signal  # noqa: F401
from backend.app.schemas.forensics import AudioSpoofResult  # noqa: F401

assert "onnxruntime" not in sys.modules
assert "ORT_DISABLE_TELEMETRY" not in os.environ

def _fd_map():
    out = {{}}
    for fd in os.listdir("/proc/self/fd"):
        try:
            out[fd] = os.readlink(f"/proc/self/fd/{{fd}}")
        except FileNotFoundError:
            pass
    return out

ort_env_at_import = []
orig_import = builtins.__import__
def _hooked_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "onnxruntime" or name.startswith("onnxruntime."):
        ort_env_at_import.append(os.environ.get("ORT_DISABLE_TELEMETRY"))
    return orig_import(name, globals, locals, fromlist, level)

builtins.__import__ = _hooked_import
try:
    gc.collect()
    fds_before = len(os.listdir("/proc/self/fd"))
    targets_before = _fd_map()

    from backend.app.services.audio_classifier import AudioClassifier
    assert os.environ.get("ORT_DISABLE_TELEMETRY") == "1"
    assert ort_env_at_import and all(v == "1" for v in ort_env_at_import), ort_env_at_import

    clf = AudioClassifier(model_path={onnx_path!r})
    assert clf.using_fallback is False
    res = clf.classify_waveform(np.full({FIXED_NUM_SAMPLES}, 0.2, dtype=np.float32), sample_rate=16000)
    assert res.status == "OK" and res.is_synthetic is True

    gc.collect()
    fds_after = len(os.listdir("/proc/self/fd"))
    targets_after = _fd_map()
    new_targets = {{k: v for k, v in targets_after.items() if k not in targets_before}}
    assert fds_after == fds_before, f"FD leak detected: {{fds_before}} -> {{fds_after}}, new={{new_targets}}"
    assert not any(
        "onnxruntime.db" in v or "eventfd" in v or v.startswith("socket:")
        for v in new_targets.values()
    ), new_targets
finally:
    builtins.__import__ = orig_import
"""
    clean_env = os.environ.copy()
    clean_env.pop("ORT_DISABLE_TELEMETRY", None)
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", child_script],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_exported_genuine_aasist_l_onnx_contract(classifier: AudioClassifier) -> None:
    """
    Verify exported backend/app/models/aasist_l_int8.onnx loads in ONNX Runtime CPUExecutionProvider,
    enforces (1, 64600) float32 -> (1, 2) logits, and handles 1.5s, 4.0375s, and >4.0375s speech.
    """
    model_path = "backend/app/models/aasist_l_int8.onnx"
    assert os.path.isfile(model_path), f"Missing exported ONNX artifact: {model_path}"
    assert classifier.using_fallback is False
    assert classifier.session is not None

    inputs = classifier.session.get_inputs()  # type: ignore[attr-defined]
    outputs = classifier.session.get_outputs()  # type: ignore[attr-defined]
    assert inputs[0].shape == [1, FIXED_NUM_SAMPLES]
    assert outputs[0].shape == [1, 2]

    rng = np.random.default_rng(123)
    for n_samples in (24000, FIXED_NUM_SAMPLES, 96000):
        wav = rng.normal(0.0, 0.15, size=n_samples).astype(np.float32)
        res = classifier.classify_waveform(wav, sample_rate=16000)
        assert res.status == "OK"
        assert res.is_speech is True
        assert 0.0 <= res.spoof_probability <= 1.0
        assert res.bonafide_probability == pytest.approx(1.0 - res.spoof_probability, abs=1e-6)
        assert res.inference_time_ms > 0.0
