#!/usr/bin/env python3
"""
Diagnostic experiment suite: Why does AASIST-L flag real Indic speech as spoofed?

Experiments only — does NOT modify backend/app, thresholds, or models.
Reads exclusively from eval_data/ (no downloads), records seeds/versions/hashes,
computes 95% Wilson CIs for every rate and 95% percentile bootstrap CIs for
every mean and paired delta, prints structured tables, and writes full results
to eval_data/diagnosis_results.json.

Usage:
    ./.venv/bin/python tools/diagnose_aasist_domain.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is importable when invoked as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import av
import numpy as np
import onnxruntime as ort
import scipy
from av.audio.resampler import AudioResampler
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats
import soundfile as sf

from backend.app.services.audio_classifier import (
    DEFAULT_MODEL_PATH,
    FIXED_NUM_SAMPLES,
    HANN_FADE_SAMPLES,
    MIN_SPEECH_SAMPLES,
    SILENCE_RMS_THRESHOLD,
    SPOOF_DECISION_THRESHOLD,
    TARGET_SAMPLE_RATE,
    AudioClassifier,
    _compute_rms,
    _compute_zcr,
    _hann_repeat_to_fixed,
    _normalize_waveform,
    _sigmoid,
    _slice_and_pad_chunks,
)

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------
SEED: int = 42
BOOTSTRAP_ITERS: int = 10000
WILSON_Z: float = 1.959963984540054  # 95% two-sided normal quantile
MANIFEST_PATH: Path = REPO_ROOT / "eval_data" / "MANIFEST.json"
OUTPUT_JSON_PATH: Path = REPO_ROOT / "eval_data" / "diagnosis_results.json"
THRESHOLD: float = SPOOF_DECISION_THRESHOLD  # 0.75 (read-only from backend)


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int, z: float = WILSON_Z) -> list[float]:
    """95% Wilson score confidence interval for a binomial proportion k/n."""
    if n <= 0:
        return [float("nan"), float("nan")]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def bootstrap_mean_ci_95(
    values: list[float] | np.ndarray,
    seed: int = SEED,
    iters: int = BOOTSTRAP_ITERS,
) -> list[float]:
    """95% percentile bootstrap CI for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return [float("nan"), float("nan")]
    if n == 1:
        v = float(arr[0])
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap_rate_ci_95(
    flags: list[int] | np.ndarray,
    seed: int = SEED,
    iters: int = BOOTSTRAP_ITERS,
) -> list[float]:
    """95% percentile bootstrap CI for a binary rate."""
    return bootstrap_mean_ci_95(flags, seed=seed, iters=iters)


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact rank-based AUROC (Mann-Whitney U), handling ties."""
    if not pos_scores or not neg_scores:
        return None
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    res = scipy_stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(res.statistic / (pos.size * neg.size))


def wilcoxon_pvalue(deltas: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank test p-value if non-zero deltas exist."""
    arr = np.asarray(deltas, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2 or np.allclose(arr, 0.0):
        return None
    try:
        res = scipy_stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        return float(res.pvalue)
    except ValueError:
        return None


def summarize_scores(
    records: list[dict[str, Any]],
    *,
    condition: str,
    seed: int,
    threshold: float = THRESHOLD,
    baseline_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute summary stats, Wilson CI for FPR, bootstrap CIs for mean/delta."""
    ok_recs = [r for r in records if r["status"] == "OK"]
    skipped = Counter(r["status"] for r in records if r["status"] != "OK")
    n_total = len(records)
    n_ok = len(ok_recs)
    probs = [float(r["p_spoof"]) for r in ok_recs]
    logits = [float(r["logit_diff"]) for r in ok_recs]
    flags = [1 if p > threshold else 0 for p in probs]
    k_flag = int(sum(flags))

    # Note: for SILENT_AUDIO/INSUFFICIENT_DURATION, backend returns p_spoof=0.0, is_synthetic=False.
    # Report rate over evaluated OK clips AND also over total clips when they differ.
    rate_ok = (k_flag / n_ok) if n_ok > 0 else float("nan")
    out: dict[str, Any] = {
        "condition": condition,
        "n_total": n_total,
        "n_ok": n_ok,
        "n_skipped": dict(skipped),
        "n_flagged": k_flag,
        "mean_p_spoof": float(np.mean(probs)) if probs else float("nan"),
        "mean_p_spoof_ci95_boot": bootstrap_mean_ci_95(probs, seed=seed),
        "std_p_spoof": float(np.std(probs, ddof=1)) if len(probs) >= 2 else 0.0,
        "median_p_spoof": float(np.median(probs)) if probs else float("nan"),
        "min_p_spoof": float(np.min(probs)) if probs else float("nan"),
        "max_p_spoof": float(np.max(probs)) if probs else float("nan"),
        "mean_logit_diff": float(np.mean(logits)) if logits else float("nan"),
        "median_logit_diff": float(np.median(logits)) if logits else float("nan"),
        "rate_at_075": rate_ok,
        "rate_at_075_ci95_wilson": wilson_ci_95(k_flag, n_ok),
        "rate_at_075_ci95_boot": bootstrap_rate_ci_95(flags, seed=seed + 1),
    }

    if n_ok != n_total and n_total > 0:
        out["rate_at_075_all_clips"] = k_flag / n_total
        out["rate_at_075_all_clips_ci95_wilson"] = wilson_ci_95(k_flag, n_total)

    if baseline_map is not None:
        deltas: list[float] = []
        flipped_to_bona = 0
        flipped_to_spoof = 0
        for r in ok_recs:
            cid = r["clip_id"]
            if cid not in baseline_map:
                continue
            bp = baseline_map[cid]
            cp = float(r["p_spoof"])
            deltas.append(cp - bp)
            b_flag = bp > threshold
            c_flag = cp > threshold
            if b_flag and not c_flag:
                flipped_to_bona += 1
            elif not b_flag and c_flag:
                flipped_to_spoof += 1
        if deltas:
            out["paired_n"] = len(deltas)
            out["mean_delta_p_spoof"] = float(np.mean(deltas))
            out["mean_delta_ci95_boot"] = bootstrap_mean_ci_95(deltas, seed=seed + 2)
            out["median_delta_p_spoof"] = float(np.median(deltas))
            out["max_abs_delta_p_spoof"] = float(np.max(np.abs(deltas)))
            out["flipped_to_bonafide"] = flipped_to_bona
            out["flipped_to_spoof"] = flipped_to_spoof
            out["wilcoxon_p"] = wilcoxon_pvalue(deltas)
            base_rate = sum(1 for r in ok_recs if r["clip_id"] in baseline_map and baseline_map[r["clip_id"]] > threshold) / len(deltas)
            out["delta_rate_at_075"] = (
                sum(1 for r in ok_recs if r["clip_id"] in baseline_map and float(r["p_spoof"]) > threshold) / len(deltas)
                - base_rate
            )
    return out


# ---------------------------------------------------------------------------
# Audio I/O and inference helpers (read-only wrapper around AudioClassifier)
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_native_audio(path: Path) -> tuple[np.ndarray, int]:
    """Load audio file preserving native sample rate and channel count as float32."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)


def to_mono_f32(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            return np.ascontiguousarray(arr[0], dtype=np.float32)
        if arr.shape[1] == 1:
            return np.ascontiguousarray(arr[:, 0], dtype=np.float32)
        if arr.shape[1] <= 8 and arr.shape[0] >= arr.shape[1]:
            return np.ascontiguousarray(arr.mean(axis=1, dtype=np.float64), dtype=np.float32)
        return np.ascontiguousarray(arr.mean(axis=0, dtype=np.float64), dtype=np.float32)
    raise ValueError(f"Unsupported shape: {arr.shape}")


def _infer_chunk_with_logits(clf: AudioClassifier, chunk_1d: np.ndarray) -> tuple[float, float, float, float]:
    """Return (p_spoof, logit_spoof, logit_bonafide, logit_diff) using loaded ONNX session."""
    assert clf.session is not None
    input_tensor = np.ascontiguousarray(chunk_1d.reshape(1, FIXED_NUM_SAMPLES), dtype=np.float32)
    with clf._run_lock:  # noqa: SLF001
        outputs = clf.session.run([clf._output_name], {clf._input_name: input_tensor})  # type: ignore[attr-defined]  # noqa: SLF001
    logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
    l0, l1 = float(logits[0]), float(logits[1])
    ld = l0 - l1
    p = max(0.0, min(1.0, _sigmoid(ld)))
    return p, l0, l1, ld


def _pad_or_tile_to_fixed(samples_16k: np.ndarray, mode: str) -> list[tuple[np.ndarray, int]]:
    """
    Build 64,600-sample chunks for a given padding mode:
      - 'hann_repeat' (backend default): Hann crossfade repeat (<64600) or Hann fade-out + zero-pad chunks (>64600)
      - 'zero_pad': trailing zeros (<64600) or raw zero-pad final partial chunk (>64600)
      - 'tile_repeat': hard np.tile (<64600) or hard tile final partial chunk (>64600)
    """
    n = int(samples_16k.size)
    if mode == "hann_repeat":
        if n < FIXED_NUM_SAMPLES:
            return [(_hann_repeat_to_fixed(samples_16k, FIXED_NUM_SAMPLES, HANN_FADE_SAMPLES), FIXED_NUM_SAMPLES)]
        if n == FIXED_NUM_SAMPLES:
            return [(np.ascontiguousarray(samples_16k, dtype=np.float32), FIXED_NUM_SAMPLES)]
        return _slice_and_pad_chunks(samples_16k, FIXED_NUM_SAMPLES, HANN_FADE_SAMPLES)

    if mode == "zero_pad":
        chunks: list[tuple[np.ndarray, int]] = []
        for start in range(0, n, FIXED_NUM_SAMPLES):
            raw = samples_16k[start : start + FIXED_NUM_SAMPLES]
            rem = int(raw.size)
            if rem == FIXED_NUM_SAMPLES:
                chunks.append((np.ascontiguousarray(raw, dtype=np.float32), FIXED_NUM_SAMPLES))
            else:
                padded = np.zeros(FIXED_NUM_SAMPLES, dtype=np.float32)
                padded[:rem] = raw
                chunks.append((padded, rem))
        return chunks

    if mode == "tile_repeat":
        chunks = []
        for start in range(0, n, FIXED_NUM_SAMPLES):
            raw = samples_16k[start : start + FIXED_NUM_SAMPLES]
            rem = int(raw.size)
            if rem == FIXED_NUM_SAMPLES:
                chunks.append((np.ascontiguousarray(raw, dtype=np.float32), FIXED_NUM_SAMPLES))
            else:
                reps = math.ceil(FIXED_NUM_SAMPLES / rem)
                tiled = np.tile(raw, reps)[:FIXED_NUM_SAMPLES]
                chunks.append((np.ascontiguousarray(tiled, dtype=np.float32), rem))
        return chunks

    raise ValueError(f"Unknown padding mode: {mode}")


def score_waveform_16k(
    clf: AudioClassifier,
    clip_id: str,
    samples_16k: np.ndarray,
    *,
    padding_mode: str = "hann_repeat",
    pooling: str = "max",
    verify_against_backend: bool = False,
) -> dict[str, Any]:
    """Score a 16 kHz mono float32 waveform using exact AASIST-L guards & logits."""
    arr = np.ascontiguousarray(samples_16k, dtype=np.float32)
    rms = _compute_rms(arr)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {"clip_id": clip_id, "status": "FAILED", "p_spoof": 0.0, "logit_diff": float("nan"), "rms": rms, "num_samples": int(arr.size)}
    if rms < SILENCE_RMS_THRESHOLD:
        return {"clip_id": clip_id, "status": "SILENT_AUDIO", "p_spoof": 0.0, "logit_diff": float("nan"), "rms": rms, "num_samples": int(arr.size)}
    if arr.size < MIN_SPEECH_SAMPLES:
        return {"clip_id": clip_id, "status": "INSUFFICIENT_DURATION", "p_spoof": 0.0, "logit_diff": float("nan"), "rms": rms, "num_samples": int(arr.size)}

    chunks = _pad_or_tile_to_fixed(arr, padding_mode)
    chunk_results = [_infer_chunk_with_logits(clf, c) for c, _ in chunks]
    ps = [x[0] for x in chunk_results]
    l0s = [x[1] for x in chunk_results]
    l1s = [x[2] for x in chunk_results]
    lds = [x[3] for x in chunk_results]

    if pooling == "max":
        best_idx = int(np.argmax(ps))
        p_spoof = ps[best_idx]
        l0, l1, ld = l0s[best_idx], l1s[best_idx], lds[best_idx]
    elif pooling == "mean":
        p_spoof = float(np.mean(ps))
        l0 = float(np.mean(l0s))
        l1 = float(np.mean(l1s))
        ld = float(np.mean(lds))
    else:
        raise ValueError(f"Unknown pooling mode: {pooling}")

    if verify_against_backend and padding_mode == "hann_repeat" and pooling == "max":
        ref = clf.classify_waveform(arr, TARGET_SAMPLE_RATE)
        assert ref.status == "OK", f"Expected OK got {ref.status} for {clip_id}"
        assert abs(ref.spoof_probability - p_spoof) < 1e-6, (
            f"Mismatch vs AudioClassifier for {clip_id}: {ref.spoof_probability} vs {p_spoof}"
        )

    return {
        "clip_id": clip_id,
        "status": "OK",
        "p_spoof": float(p_spoof),
        "logit_spoof": float(l0),
        "logit_bonafide": float(l1),
        "logit_diff": float(ld),
        "is_synthetic": bool(p_spoof > THRESHOLD),
        "n_chunks": len(chunks),
        "chunk_p_spoof": [float(x) for x in ps],
        "num_samples": int(arr.size),
        "duration_s": float(arr.size / TARGET_SAMPLE_RATE),
        "rms": float(rms),
    }


# ---------------------------------------------------------------------------
# FFmpeg / PyAV transforms (via temp files, float32 PCM intermediates)
# ---------------------------------------------------------------------------
def _run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({' '.join(cmd)}): {proc.stderr.strip()}")


def ffmpeg_resample_array(
    samples: np.ndarray,
    in_sr: int,
    out_sr: int,
    *,
    engine: str = "swr",
    soxr_precision: int = 28,
    cheby: bool = False,
    tmpdir: Path,
) -> np.ndarray:
    """Resample float32 audio array via FFmpeg aresample (swr or soxr) using float32 WAV."""
    in_path = tmpdir / "in.wav"
    out_path = tmpdir / "out.wav"
    sf.write(str(in_path), np.ascontiguousarray(samples, dtype=np.float32), in_sr, subtype="FLOAT")
    if engine == "swr":
        af = f"aresample={out_sr}:resampler=swr"
    elif engine == "soxr":
        af = f"aresample={out_sr}:resampler=soxr:precision={soxr_precision}"
        if cheby:
            af += ":cheby=1"
    else:
        raise ValueError(f"Unknown ffmpeg resample engine: {engine}")
    _run_ffmpeg(["-i", str(in_path), "-af", af, "-c:a", "pcm_f32le", str(out_path)])
    out, got_sr = sf.read(str(out_path), dtype="float32", always_2d=False)
    assert int(got_sr) == out_sr
    return np.ascontiguousarray(out, dtype=np.float32)


def ffmpeg_roundtrip_sr(
    samples_16k: np.ndarray,
    mid_sr: int,
    *,
    engine: str = "swr",
    tmpdir: Path,
) -> np.ndarray:
    """Round-trip 16 kHz -> mid_sr -> 16 kHz in float32 PCM using FFmpeg."""
    mid = ffmpeg_resample_array(samples_16k, 16000, mid_sr, engine=engine, tmpdir=tmpdir)
    back = ffmpeg_resample_array(mid, mid_sr, 16000, engine=engine, tmpdir=tmpdir)
    return to_mono_f32(back)


def pyav_decode_to_16k_mono(path: Path) -> np.ndarray:
    """Exact match to backend/app/services/preprocessor.py PyAV AudioResampler path."""
    resampler = AudioResampler(format="fltp", layout="mono", rate=TARGET_SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()
                mono = arr[0] if arr.ndim == 2 and arr.shape[0] == 1 else (arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1))
                chunks.append(np.ascontiguousarray(mono, dtype=np.float32))
        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            mono = arr[0] if arr.ndim == 2 and arr.shape[0] == 1 else (arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1))
            chunks.append(np.ascontiguousarray(mono, dtype=np.float32))
    out = np.concatenate(chunks)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def ffmpeg_file_resample_16k_mono(
    path: Path,
    *,
    engine: str = "swr",
    soxr_precision: int = 28,
    cheby: bool = False,
    tmpdir: Path,
) -> np.ndarray:
    out_path = tmpdir / "file_out.wav"
    if engine == "swr":
        af = "aresample=16000:resampler=swr"
    elif engine == "soxr":
        af = f"aresample=16000:resampler=soxr:precision={soxr_precision}"
        if cheby:
            af += ":cheby=1"
    else:
        raise ValueError(f"Unknown engine: {engine}")
    _run_ffmpeg(["-i", str(path), "-ac", "1", "-af", af, "-c:a", "pcm_f32le", str(out_path)])
    out, got_sr = sf.read(str(out_path), dtype="float32", always_2d=False)
    assert int(got_sr) == 16000
    return to_mono_f32(out)


def ffmpeg_flac_pcm16_chain(path: Path, tmpdir: Path) -> np.ndarray:
    """Match modern_ood/fake format chain: 44.1k stereo -> 16k mono 16-bit FLAC -> decode."""
    flac_path = tmpdir / "matched.flac"
    _run_ffmpeg([
        "-i", str(path),
        "-ac", "1",
        "-af", "aresample=16000:resampler=soxr:precision=28",
        "-sample_fmt", "s16",
        "-c:a", "flac",
        str(flac_path),
    ])
    out, sr = sf.read(str(flac_path), dtype="float32", always_2d=False)
    assert int(sr) == 16000
    return to_mono_f32(out)


def ffmpeg_codec_roundtrip(
    samples_16k: np.ndarray,
    codec: str,
    tmpdir: Path,
) -> np.ndarray:
    """Encode 16 kHz mono audio with Opus 16k or MP3 32k, then decode back to 16 kHz float32."""
    in_wav = tmpdir / "codec_in.wav"
    dec_wav = tmpdir / "codec_dec.wav"
    sf.write(str(in_wav), np.ascontiguousarray(samples_16k, dtype=np.float32), 16000, subtype="FLOAT")

    if codec == "opus_16k":
        enc_path = tmpdir / "enc.ogg"
        _run_ffmpeg([
            "-i", str(in_wav),
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "libopus",
            "-b:a", "16k",
            str(enc_path),
        ])
    elif codec == "mp3_32k":
        enc_path = tmpdir / "enc.mp3"
        _run_ffmpeg([
            "-i", str(in_wav),
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "libmp3lame",
            "-b:a", "32k",
            str(enc_path),
        ])
    else:
        raise ValueError(f"Unknown codec: {codec}")

    _run_ffmpeg([
        "-i", str(enc_path),
        "-ac", "1",
        "-af", "aresample=16000:resampler=soxr:precision=28",
        "-c:a", "pcm_f32le",
        str(dec_wav),
    ])
    out, sr = sf.read(str(dec_wav), dtype="float32", always_2d=False)
    assert int(sr) == 16000
    return to_mono_f32(out)


# ---------------------------------------------------------------------------
# Signal transforms & acoustic feature extraction
# ---------------------------------------------------------------------------
def crop_or_loop_duration(samples_16k: np.ndarray, target_s: float, crop_mode: str = "start") -> np.ndarray:
    target_n = int(round(target_s * TARGET_SAMPLE_RATE))
    n = int(samples_16k.size)
    if n >= target_n:
        if crop_mode == "start":
            return np.ascontiguousarray(samples_16k[:target_n], dtype=np.float32)
        if crop_mode == "center":
            start = (n - target_n) // 2
            return np.ascontiguousarray(samples_16k[start : start + target_n], dtype=np.float32)
        raise ValueError(f"Unknown crop_mode: {crop_mode}")
    return _hann_repeat_to_fixed(samples_16k, target_len=target_n, fade_len=HANN_FADE_SAMPLES)


def trim_silence_energy(samples_16k: np.ndarray, threshold_db: float = -40.0, min_keep_s: float = 1.0) -> tuple[np.ndarray, float, float]:
    """Trim leading and trailing silence below threshold_db relative to clip peak."""
    arr = np.asarray(samples_16k, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak <= 0.0:
        return arr, 0.0, 0.0
    win = 320  # 20 ms at 16 kHz
    hop = 160  # 10 ms at 16 kHz
    if arr.size < win:
        return arr, 0.0, 0.0
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    n_frames = 1 + (arr.size - win) // hop
    frames = np.lib.stride_tricks.sliding_window_view(arr, win)[::hop][:n_frames]
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    active = np.nonzero(frame_rms >= thresh)[0]
    if active.size == 0:
        return arr, 0.0, 0.0
    start = int(active[0] * hop)
    end = int(min(arr.size, active[-1] * hop + win))
    min_keep = int(min_keep_s * TARGET_SAMPLE_RATE)
    if end - start < min_keep:
        # Keep symmetric context around active center if trimming would drop below 1.0s guard.
        center = (start + end) // 2
        start = max(0, min(arr.size - min_keep, center - min_keep // 2))
        end = min(arr.size, start + min_keep)
    lead_s = start / TARGET_SAMPLE_RATE
    trail_s = (arr.size - end) / TARGET_SAMPLE_RATE
    return np.ascontiguousarray(arr[start:end], dtype=np.float32), lead_s, trail_s


def highpass_filter(samples_16k: np.ndarray, cutoff_hz: float = 50.0, order: int = 4) -> np.ndarray:
    sos = scipy_signal.butter(order, cutoff_hz, btype="highpass", fs=TARGET_SAMPLE_RATE, output="sos")
    out = scipy_signal.sosfiltfilt(sos, np.asarray(samples_16k, dtype=np.float64))
    return np.ascontiguousarray(out, dtype=np.float32)


def peak_normalize(samples_16k: np.ndarray, target_dbfs: float) -> np.ndarray:
    peak = float(np.max(np.abs(samples_16k)))
    if peak <= 0.0:
        return samples_16k
    target_amp = 10.0 ** (target_dbfs / 20.0)
    return np.ascontiguousarray(samples_16k * (target_amp / peak), dtype=np.float32)


def rms_normalize(samples_16k: np.ndarray, target_rms: float) -> tuple[np.ndarray, float]:
    rms = _compute_rms(samples_16k)
    if rms <= 0.0:
        return samples_16k, 0.0
    scaled = np.asarray(samples_16k, dtype=np.float64) * (target_rms / rms)
    clipped_frac = float(np.mean(np.abs(scaled) > 1.0))
    return np.ascontiguousarray(np.clip(scaled, -1.0, 1.0), dtype=np.float32), clipped_frac


def extract_acoustic_features(samples_16k: np.ndarray, orig_sr: int, orig_ch: int) -> dict[str, Any]:
    arr = np.asarray(samples_16k, dtype=np.float64)
    n = arr.size
    dur_s = n / TARGET_SAMPLE_RATE
    rms = math.sqrt(max(0.0, float(np.mean(arr * arr))))
    peak = float(np.max(np.abs(arr))) if n else 0.0
    dc = float(np.mean(arr)) if n else 0.0
    crest_db = float(20.0 * math.log10(peak / rms)) if (rms > 0 and peak > 0) else 0.0
    clip_frac = float(np.mean(np.abs(arr) >= 0.999))
    zcr = _compute_zcr(arr.astype(np.float32))
    _, lead40, trail40 = trim_silence_energy(arr.astype(np.float32), threshold_db=-40.0, min_keep_s=0.0)

    # Power spectrum metrics (Hann-windowed rFFT)
    win = np.hanning(n) if n > 1 else np.ones(n)
    spec = np.abs(np.fft.rfft(arr * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / TARGET_SAMPLE_RATE)
    total_e = float(np.sum(spec)) + 1e-18
    cum = np.cumsum(spec) / total_e
    rolloff_95_hz = float(freqs[min(len(freqs) - 1, int(np.searchsorted(cum, 0.95)))])
    low_50_ratio = float(np.sum(spec[freqs < 50.0]) / total_e)
    hf_4k_8k_ratio = float(np.sum(spec[freqs >= 4000.0]) / total_e)
    hf_6k_8k_ratio = float(np.sum(spec[freqs >= 6000.0]) / total_e)

    return {
        "orig_sr": int(orig_sr),
        "orig_ch": int(orig_ch),
        "duration_s": dur_s,
        "rms": rms,
        "peak": peak,
        "dc_offset": dc,
        "crest_db": crest_db,
        "clip_frac": clip_frac,
        "zcr": zcr,
        "lead_silence_40db_s": lead40,
        "trail_silence_40db_s": trail40,
        "total_silence_40db_s": lead40 + trail40,
        "rolloff_95_hz": rolloff_95_hz,
        "energy_ratio_lt50hz": low_50_ratio,
        "energy_ratio_4k_8k": hf_4k_8k_ratio,
        "energy_ratio_6k_8k": hf_6k_8k_ratio,
    }


def waveform_diff_snr_db(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
    n = min(ref.size, test.size)
    if n == 0:
        return {"rms_diff": float("nan"), "max_abs_diff": float("nan"), "snr_db": float("nan")}
    a = ref[:n].astype(np.float64)
    b = test[:n].astype(np.float64)
    diff = a - b
    rms_d = float(np.sqrt(np.mean(diff * diff)))
    rms_a = float(np.sqrt(np.mean(a * a)))
    snr = float(20.0 * math.log10(rms_a / rms_d)) if (rms_d > 0 and rms_a > 0) else float("inf")
    return {"rms_diff": rms_d, "max_abs_diff": float(np.max(np.abs(diff))), "snr_db": snr}


# ---------------------------------------------------------------------------
# Pretty table printing
# ---------------------------------------------------------------------------
def _fmt_ci(ci: list[float]) -> str:
    if any(math.isnan(x) for x in ci):
        return "[nan, nan]"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _fmt_f(x: float | None, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def print_table(title: str, rows: list[dict[str, Any]], show_delta: bool = False) -> None:
    print(f"\n{'=' * 108}")
    print(f"  {title}")
    print(f"{'=' * 108}")
    if show_delta:
        hdr = f"{'Condition':<34} {'n':>3} {'mean p':>7} {'95% boot CI':>16} {'FPR@.75':>7} {'95% Wilson CI':>16} {'Δp':>8} {'Δ CI':>16} {'flipB/S':>7}"
    else:
        hdr = f"{'Condition':<34} {'n':>3} {'mean p':>7} {'95% boot CI':>16} {'FPR@.75':>7} {'95% Wilson CI':>16} {'med p':>7} {'logitΔ':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cond = r["condition"][:34]
        n = r["n_ok"]
        mp = _fmt_f(r["mean_p_spoof"], 4)
        mp_ci = _fmt_ci(r["mean_p_spoof_ci95_boot"])
        rate = _fmt_f(r["rate_at_075"], 3)
        wci = _fmt_ci(r["rate_at_075_ci95_wilson"])
        if show_delta:
            dp = _fmt_f(r.get("mean_delta_p_spoof"), 4)
            dci = _fmt_ci(r.get("mean_delta_ci95_boot", [float("nan"), float("nan")]))
            fb = r.get("flipped_to_bonafide", 0)
            fs = r.get("flipped_to_spoof", 0)
            fl = f"{fb}/{fs}"
            print(f"{cond:<34} {n:>3} {mp:>7} {mp_ci:>16} {rate:>7} {wci:>16} {dp:>8} {dci:>16} {fl:>7}")
        else:
            medp = _fmt_f(r["median_p_spoof"], 4)
            ld = _fmt_f(r["mean_logit_diff"], 3)
            print(f"{cond:<34} {n:>3} {mp:>7} {mp_ci:>16} {rate:>7} {wci:>16} {medp:>7} {ld:>7}")


def make_histogram(values: list[float], bins: np.ndarray) -> dict[str, Any]:
    counts, edges = np.histogram(values, bins=bins)
    arr = np.asarray(values, dtype=np.float64)
    qs = np.percentile(arr, [0, 10, 25, 50, 75, 90, 100]) if arr.size else [float("nan")] * 7
    return {
        "n": int(arr.size),
        "edges": [round(float(e), 3) for e in edges],
        "counts": [int(c) for c in counts],
        "quantiles": {
            k: float(v) for k, v in zip(["min", "p10", "p25", "median", "p75", "p90", "max"], qs, strict=True)
        },
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std(ddof=1)) if arr.size >= 2 else 0.0,
    }


def _verdict_text(verdict: str, reason: str) -> dict[str, str]:
    return {"verdict": verdict, "reason": reason}


def _get_cmd_version(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception as exc:
        return f"error: {exc}"


# ---------------------------------------------------------------------------
# Main diagnostic runner
# ---------------------------------------------------------------------------
def main() -> int:
    t_start = time.perf_counter()
    np.random.seed(SEED)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")

    manifest = json.loads(MANIFEST_PATH.read_text())
    model_path = REPO_ROOT / DEFAULT_MODEL_PATH
    clf = AudioClassifier(model_path=str(model_path), spoof_threshold=THRESHOLD)
    if clf.using_fallback or clf.session is None:
        raise RuntimeError("AASIST-L ONNX model failed to load; refusing to run on fallback.")

    # Load audio entries (exclude real_photos).
    audio_cats = {"indic", "english_librispeech", "english_repo_benchmark", "asvspoof_2019_la", "modern_ood"}
    clips: list[dict[str, Any]] = []
    for entry in manifest["files"]:
        cat = entry["category"]
        if cat not in audio_cats:
            continue
        p = REPO_ROOT / entry["path"]
        raw_wav, native_sr = load_native_audio(p)
        native_ch = 1 if raw_wav.ndim == 1 else int(raw_wav.shape[1])
        # Exact backend baseline 16 kHz mono waveform (scipy_signal.resample_poly via _normalize_waveform).
        wav_16k = _normalize_waveform(raw_wav, native_sr)
        clip_id = entry["path"]
        feats = extract_acoustic_features(wav_16k, native_sr, native_ch)
        clips.append({
            "clip_id": clip_id,
            "name": p.name,
            "path": p,
            "category": cat,
            "label": entry["label"],
            "language": entry.get("language", ""),
            "system_id": entry.get("system_id", ""),
            "raw_wav": raw_wav,
            "native_sr": native_sr,
            "native_ch": native_ch,
            "wav_16k": wav_16k,
            "features": feats,
        })

    # Subset index helpers
    indic = [c for c in clips if c["category"] == "indic"]
    indic_high_sr = [c for c in indic if c["native_sr"] > 16000]
    indic_16k_native = [c for c in indic if c["native_sr"] == 16000]
    indic_short = [c for c in indic if c["wav_16k"].size < FIXED_NUM_SAMPLES]
    indic_long = [c for c in indic if c["wav_16k"].size > FIXED_NUM_SAMPLES]

    en_ls = [c for c in clips if c["category"] == "english_librispeech"]
    en_repo = [c for c in clips if c["category"] == "english_repo_benchmark"]
    asv_bona = [c for c in clips if c["category"] == "asvspoof_2019_la" and c["label"] == "bonafide"]
    asv_spoof = [c for c in clips if c["category"] == "asvspoof_2019_la" and c["label"] == "spoof"]
    en_bona = en_ls + en_repo + asv_bona

    ood_real = [c for c in clips if c["category"] == "modern_ood" and c["label"] == "real"]
    ood_fake = [c for c in clips if c["category"] == "modern_ood" and c["label"] == "fake"]

    # Reference medians for RMS / duration matching
    asv_bona_med_rms = float(np.median([c["features"]["rms"] for c in asv_bona]))
    ood_fake_med_rms = float(np.median([c["features"]["rms"] for c in ood_fake]))
    ood_fake_med_dur = float(np.median([c["features"]["duration_s"] for c in ood_fake]))

    print(f"Loaded {len(clips)} audio clips from eval_data/ | Model: {DEFAULT_MODEL_PATH} | Threshold: {THRESHOLD} | Seed: {SEED}")
    print(f"  indic={len(indic)} (native 16k={len(indic_16k_native)}, 44.1/48k={len(indic_high_sr)}, <4.04s={len(indic_short)}, >4.04s={len(indic_long)})")
    print(f"  english_bonafide={len(en_bona)} (ls={len(en_ls)}, repo={len(en_repo)}, asv_bona={len(asv_bona)}) | asv_spoof={len(asv_spoof)}")
    print(f"  modern_ood_real={len(ood_real)} (44.1k stereo) | modern_ood_fake={len(ood_fake)} (16k mono)")
    print(f"  ASVspoof bonafide median RMS={asv_bona_med_rms:.5f} | modern_ood fake median RMS={ood_fake_med_rms:.5f}, median dur={ood_fake_med_dur:.3f}s")

    # -----------------------------------------------------------------------
    # Baseline scoring (verified identically against AudioClassifier.classify_waveform)
    # -----------------------------------------------------------------------
    baseline_by_id: dict[str, dict[str, Any]] = {}
    for c in clips:
        # Verify exact match with backend AudioClassifier on raw waveform + native SR for all clips!
        res = score_waveform_16k(clf, c["clip_id"], c["wav_16k"], verify_against_backend=True)
        # Double-check AudioClassifier(raw_wav, native_sr) matches too.
        ref_raw = clf.classify_waveform(c["raw_wav"], c["native_sr"])
        assert ref_raw.status == res["status"] and abs(ref_raw.spoof_probability - res["p_spoof"]) < 1e-6
        res["category"] = c["category"]
        res["label"] = c["label"]
        res["language"] = c["language"]
        res["native_sr"] = c["native_sr"]
        res["native_ch"] = c["native_ch"]
        res["features"] = c["features"]
        baseline_by_id[c["clip_id"]] = res

    base_map = {cid: r["p_spoof"] for cid, r in baseline_by_id.items()}

    def _subset_base(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [baseline_by_id[c["clip_id"]] for c in subset]

    baseline_tables = [
        summarize_scores(_subset_base(indic), condition="indic_all", seed=SEED + 10),
        summarize_scores(_subset_base([c for c in indic if c["language"] == "hi"]), condition="indic_hi", seed=SEED + 11),
        summarize_scores(_subset_base([c for c in indic if c["language"] == "ta"]), condition="indic_ta", seed=SEED + 12),
        summarize_scores(_subset_base([c for c in indic if c["language"] == "te"]), condition="indic_te", seed=SEED + 13),
        summarize_scores(_subset_base(indic_high_sr), condition="indic_44k1_48k_only", seed=SEED + 14),
        summarize_scores(_subset_base(indic_16k_native), condition="indic_16k_native_only", seed=SEED + 15),
        summarize_scores(_subset_base(en_ls), condition="english_librispeech", seed=SEED + 16),
        summarize_scores(_subset_base(en_repo), condition="english_repo_benchmark", seed=SEED + 17),
        summarize_scores(_subset_base(asv_bona), condition="asvspoof_bonafide", seed=SEED + 18),
        summarize_scores(_subset_base(en_bona), condition="english_bonafide_all", seed=SEED + 19),
        summarize_scores(_subset_base(asv_spoof), condition="asvspoof_spoof (TPR)", seed=SEED + 20),
        summarize_scores(_subset_base(ood_real), condition="modern_ood_real", seed=SEED + 21),
        summarize_scores(_subset_base(ood_fake), condition="modern_ood_fake (TPR)", seed=SEED + 22),
    ]
    print_table("BASELINE SCORES (Exact AudioClassifier, threshold=0.75)", baseline_tables)

    # Per-clip acoustic summary by group
    acoustic_summary: dict[str, dict[str, Any]] = {}
    for gname, gclips in [
        ("indic", indic),
        ("indic_high_sr", indic_high_sr),
        ("english_librispeech", en_ls),
        ("english_repo_benchmark", en_repo),
        ("asvspoof_bonafide", asv_bona),
        ("asvspoof_spoof", asv_spoof),
        ("modern_ood_real", ood_real),
        ("modern_ood_fake", ood_fake),
    ]:
        fkeys = ["duration_s", "rms", "peak", "dc_offset", "crest_db", "zcr", "total_silence_40db_s", "rolloff_95_hz", "energy_ratio_lt50hz", "energy_ratio_4k_8k", "energy_ratio_6k_8k"]
        acoustic_summary[gname] = {
            k: {
                "mean": float(np.mean([c["features"][k] for c in gclips])),
                "median": float(np.median([c["features"][k] for c in gclips])),
                "min": float(np.min([c["features"][k] for c in gclips])),
                "max": float(np.max([c["features"][k] for c in gclips])),
            }
            for k in fkeys
        }

    # Factor ranking accumulator (single-factor Indic interventions ONLY)
    factor_ranking_candidates: list[dict[str, Any]] = []

    def _register_indic_factor(hypothesis: str, factor_name: str, summary: dict[str, Any], scope: str = "indic_all (n=12)") -> None:
        if "mean_delta_p_spoof" not in summary:
            return
        factor_ranking_candidates.append({
            "hypothesis": hypothesis,
            "factor": factor_name,
            "scope": scope,
            "paired_n": summary["paired_n"],
            "mean_delta_p_spoof": summary["mean_delta_p_spoof"],
            "abs_mean_delta_p_spoof": abs(summary["mean_delta_p_spoof"]),
            "mean_delta_ci95_boot": summary["mean_delta_ci95_boot"],
            "median_delta_p_spoof": summary["median_delta_p_spoof"],
            "max_abs_delta_p_spoof": summary["max_abs_delta_p_spoof"],
            "delta_rate_at_075": summary["delta_rate_at_075"],
            "flipped_to_bonafide": summary["flipped_to_bonafide"],
            "flipped_to_spoof": summary["flipped_to_spoof"],
            "wilcoxon_p": summary["wilcoxon_p"],
        })

    # Pre-cache transformed Indic waveforms needed for cross-hypothesis checks (H5)
    indic_soxr_16k: dict[str, np.ndarray] = {}

    with tempfile.TemporaryDirectory(prefix="aasist_diag_") as tmp_str:
        tmpdir = Path(tmp_str)

        # ===================================================================
        # H1: Sample rate / resampling chain
        # ===================================================================
        h1_en_conditions: list[tuple[str, Callable[[dict[str, Any]], np.ndarray]]] = [
            ("en_baseline_16k", lambda c: c["wav_16k"]),
            ("en_16k_44k1_16k_swr", lambda c: ffmpeg_roundtrip_sr(c["wav_16k"], 44100, engine="swr", tmpdir=tmpdir)),
            ("en_16k_44k1_16k_soxr", lambda c: ffmpeg_roundtrip_sr(c["wav_16k"], 44100, engine="soxr", tmpdir=tmpdir)),
            ("en_16k_48k_16k_soxr", lambda c: ffmpeg_roundtrip_sr(c["wav_16k"], 48000, engine="soxr", tmpdir=tmpdir)),
            ("en_16k_22k05_16k_swr", lambda c: ffmpeg_roundtrip_sr(c["wav_16k"], 22050, engine="swr", tmpdir=tmpdir)),
            ("en_16k_22k05_16k_soxr", lambda c: ffmpeg_roundtrip_sr(c["wav_16k"], 22050, engine="soxr", tmpdir=tmpdir)),
            ("en_16k_8k_16k_swr", lambda c: ffmpeg_roundtrip_sr(c["wav_16k"], 8000, engine="swr", tmpdir=tmpdir)),
            ("en_16k_8k_16k_soxr", lambda c: ffmpeg_roundtrip_sr(c["wav_16k"], 8000, engine="soxr", tmpdir=tmpdir)),
        ]
        h1_en_rows: list[dict[str, Any]] = []
        h1_en_by_subset: dict[str, list[dict[str, Any]]] = {"librispeech": [], "repo": [], "asvspoof_bonafide": []}
        h1_en_raw: dict[str, list[dict[str, Any]]] = {}
        for idx, (cond, fn) in enumerate(h1_en_conditions):
            recs = [score_waveform_16k(clf, c["clip_id"], fn(c)) for c in en_bona]
            h1_en_raw[cond] = recs
            h1_en_rows.append(summarize_scores(recs, condition=cond, seed=SEED + 100 + idx * 10, baseline_map=base_map if cond != "en_baseline_16k" else None))
            for sub_name, sub_cat in [("librispeech", "english_librispeech"), ("repo", "english_repo_benchmark"), ("asvspoof_bonafide", "asvspoof_2019_la")]:
                sub_recs = [r for r, c in zip(recs, en_bona, strict=True) if c["category"] == sub_cat]
                h1_en_by_subset[sub_name].append(summarize_scores(sub_recs, condition=cond, seed=SEED + 1000 + idx * 10, baseline_map=base_map if cond != "en_baseline_16k" else None))

        # Indic resampler comparison (native 44.1/48 kHz clips, n=11)
        h1_indic_rows: list[dict[str, Any]] = []
        h1_indic_raw: dict[str, list[dict[str, Any]]] = {}
        h1_indic_resampler_diffs: dict[str, dict[str, float]] = {}

        def _indic_resample(c: dict[str, Any], method: str) -> np.ndarray:
            if method == "scipy_resample_poly":
                return c["wav_16k"]
            if method == "ffmpeg_swr_default":
                return ffmpeg_file_resample_16k_mono(c["path"], engine="swr", tmpdir=tmpdir)
            if method == "pyav_swr":
                return pyav_decode_to_16k_mono(c["path"])
            if method == "ffmpeg_soxr_hq":
                arr = ffmpeg_file_resample_16k_mono(c["path"], engine="soxr", soxr_precision=28, tmpdir=tmpdir)
                indic_soxr_16k[c["clip_id"]] = arr
                return arr
            if method == "ffmpeg_soxr_cheby":
                return ffmpeg_file_resample_16k_mono(c["path"], engine="soxr", soxr_precision=28, cheby=True, tmpdir=tmpdir)
            raise ValueError(method)

        for idx, method in enumerate(["scipy_resample_poly", "ffmpeg_swr_default", "pyav_swr", "ffmpeg_soxr_hq", "ffmpeg_soxr_cheby"]):
            recs = []
            snrs = []
            rms_diffs = []
            for c in indic_high_sr:
                wav = _indic_resample(c, method)
                if method != "scipy_resample_poly":
                    d = waveform_diff_snr_db(c["wav_16k"], wav)
                    snrs.append(d["snr_db"])
                    rms_diffs.append(d["rms_diff"])
                recs.append(score_waveform_16k(clf, c["clip_id"], wav))
            h1_indic_raw[method] = recs
            summ = summarize_scores(recs, condition=f"indic_hsr_{method}", seed=SEED + 200 + idx * 10, baseline_map=base_map if method != "scipy_resample_poly" else None)
            h1_indic_rows.append(summ)
            if method != "scipy_resample_poly":
                h1_indic_resampler_diffs[method] = {
                    "median_snr_db_vs_scipy": float(np.median(snrs)),
                    "median_rms_diff_vs_scipy": float(np.median(rms_diffs)),
                }
                _register_indic_factor("H1", f"resampler:{method}", summ, scope=f"indic_44k1_48k (n={len(indic_high_sr)})")

        # Also cache soxr_16k for hi_01_exact (16k native)
        for c in indic_16k_native:
            indic_soxr_16k[c["clip_id"]] = c["wav_16k"]

        # H1 verdict logic
        rt44_delta = abs(h1_en_rows[2]["mean_delta_p_spoof"])  # soxr 16->44.1->16
        rt22_delta = abs(h1_en_rows[5]["mean_delta_p_spoof"])  # soxr 16->22.05->16
        rt8_delta = abs(h1_en_rows[7]["mean_delta_p_spoof"])   # soxr 16->8->16
        max_indic_resamp_delta = max(abs(r["mean_delta_p_spoof"]) for r in h1_indic_rows[1:])
        h1_en_fpr_max = max(r["rate_at_075"] for r in h1_en_rows[1:])
        if rt8_delta > 0.15 or rt44_delta > 0.15 or max_indic_resamp_delta > 0.10:
            h1_verdict = _verdict_text(
                "supported",
                f"Sample-rate/bandwidth chain shifts scores substantially (max |Δp| EN 8k={rt8_delta:.3f}, 44.1k={rt44_delta:.3f}, 22.05k={rt22_delta:.3f}; max Indic resampler |Δp|={max_indic_resamp_delta:.3f}).",
            )
        elif rt44_delta < 0.05 and rt22_delta < 0.05 and max_indic_resamp_delta < 0.05 and h1_en_fpr_max < 0.10:
            h1_verdict = _verdict_text(
                "not supported",
                f"Neither resampling round-trips on English (16->44.1->16 |Δp|={rt44_delta:.3f}, 16->22.05->16 |Δp|={rt22_delta:.3f}, 16->8->16 |Δp|={rt8_delta:.3f}, max FPR={h1_en_fpr_max:.3f}) nor switching Indic resamplers (max |Δp|={max_indic_resamp_delta:.3f}) explains the Indic FPR.",
            )
        else:
            h1_verdict = _verdict_text(
                "inconclusive",
                f"Small/moderate shifts observed (EN 44.1k |Δp|={rt44_delta:.3f}, 22.05k |Δp|={rt22_delta:.3f}, 8k |Δp|={rt8_delta:.3f}; Indic resampler max |Δp|={max_indic_resamp_delta:.3f}), insufficient on its own to fully explain Indic FPR.",
            )

        print_table("H1a: ENGLISH BONAFIDE SR ROUND-TRIPS (n=35)", h1_en_rows, show_delta=True)
        print_table("H1b: INDIC 44.1/48 kHz RESAMPLER COMPARISON (n=11)", h1_indic_rows, show_delta=True)
        print(f"  H1 Verdict: {h1_verdict['verdict'].upper()} — {h1_verdict['reason']}")

        # ===================================================================
        # H2: Clip length and padding
        # ===================================================================
        h2_en_rows: list[dict[str, Any]] = [summarize_scores(_subset_base(en_bona), condition="en_baseline_full", seed=SEED + 300)]
        h2_en_raw: dict[str, list[dict[str, Any]]] = {}
        row_seed = SEED + 310
        for dur_s in [1.5, 2.5, 4.0]:
            for crop_mode in ["start", "center"]:
                cond = f"en_{dur_s:.1f}s_{crop_mode}_hann"
                recs = [score_waveform_16k(clf, c["clip_id"], crop_or_loop_duration(c["wav_16k"], dur_s, crop_mode), padding_mode="hann_repeat") for c in en_bona]
                h2_en_raw[cond] = recs
                h2_en_rows.append(summarize_scores(recs, condition=cond, seed=row_seed, baseline_map=base_map))
                row_seed += 10
            # Also zero-pad and hard tile for start-crop at each duration
            for pmode in ["zero_pad", "tile_repeat"]:
                cond = f"en_{dur_s:.1f}s_start_{pmode}"
                recs = [score_waveform_16k(clf, c["clip_id"], crop_or_loop_duration(c["wav_16k"], dur_s, "start"), padding_mode=pmode) for c in en_bona]
                h2_en_raw[cond] = recs
                h2_en_rows.append(summarize_scores(recs, condition=cond, seed=row_seed, baseline_map=base_map))
                row_seed += 10

        # Indic padding modes (all 12, plus short subset <4.0375s n=10, plus long >4.0375s n=2)
        h2_indic_rows: list[dict[str, Any]] = []
        h2_indic_raw: dict[str, list[dict[str, Any]]] = {}
        h2_indic_dur_rows: list[dict[str, Any]] = []
        for idx, (cond, pmode, pool) in enumerate([
            ("indic_all_hann_max (base)", "hann_repeat", "max"),
            ("indic_all_zero_pad_max", "zero_pad", "max"),
            ("indic_all_tile_repeat_max", "tile_repeat", "max"),
            ("indic_all_hann_mean_pool", "hann_repeat", "mean"),
        ]):
            recs = [score_waveform_16k(clf, c["clip_id"], c["wav_16k"], padding_mode=pmode, pooling=pool) for c in indic]
            h2_indic_raw[cond] = recs
            summ = summarize_scores(recs, condition=cond, seed=SEED + 500 + idx * 10, baseline_map=base_map if idx > 0 else None)
            h2_indic_rows.append(summ)
            if idx in (1, 2):
                _register_indic_factor("H2", f"padding:{pmode}", summ, scope=f"indic_all (n={len(indic)})")
            elif idx == 3:
                _register_indic_factor("H2", "pooling:mean_vs_max", summ, scope=f"indic_all (n={len(indic)})")

        # Short-only (< 4.0375s) Indic padding comparison (where padding actually fires!)
        for idx, pmode in enumerate(["hann_repeat", "zero_pad", "tile_repeat"]):
            recs = [score_waveform_16k(clf, c["clip_id"], c["wav_16k"], padding_mode=pmode) for c in indic_short]
            summ = summarize_scores(recs, condition=f"indic_short(<4.04s)_{pmode}", seed=SEED + 550 + idx * 10, baseline_map=base_map if idx > 0 else None)
            h2_indic_rows.append(summ)

        # Indic duration-matched curve (1.5s, 2.5s, 4.0s)
        for idx, dur_s in enumerate([1.5, 2.5, 4.0]):
            cond = f"indic_{dur_s:.1f}s_start_hann"
            recs = [score_waveform_16k(clf, c["clip_id"], crop_or_loop_duration(c["wav_16k"], dur_s, "start"), padding_mode="hann_repeat") for c in indic]
            summ = summarize_scores(recs, condition=cond, seed=SEED + 580 + idx * 10, baseline_map=base_map)
            h2_indic_dur_rows.append(summ)
            _register_indic_factor("H2", f"duration_crop_loop:{dur_s:.1f}s", summ, scope=f"indic_all (n={len(indic)})")

        # Natural duration buckets (baseline)
        dur_buckets = [
            ("<2.0s", 0.0, 2.0),
            ("2.0-3.0s", 2.0, 3.0),
            ("3.0-4.04s", 3.0, FIXED_NUM_SAMPLES / TARGET_SAMPLE_RATE),
            (">4.04s", FIXED_NUM_SAMPLES / TARGET_SAMPLE_RATE, 999.0),
        ]
        h2_dur_bucket_rows: list[dict[str, Any]] = []
        for bname, lo, hi in dur_buckets:
            for gname, gclips in [("indic", indic), ("en_bona", en_bona)]:
                sub = [baseline_by_id[c["clip_id"]] for c in gclips if lo <= c["features"]["duration_s"] < hi]
                if sub:
                    h2_dur_bucket_rows.append(summarize_scores(sub, condition=f"bucket_{gname}_{bname}", seed=SEED + 620))

        # H2 verdict logic
        pad_zero_d = abs(h2_indic_rows[1]["mean_delta_p_spoof"])
        pad_tile_d = abs(h2_indic_rows[2]["mean_delta_p_spoof"])
        en_dur_deltas = [abs(r["mean_delta_p_spoof"]) for r in h2_en_rows[1:] if "mean_delta_p_spoof" in r]
        max_en_dur_d = max(en_dur_deltas) if en_dur_deltas else 0.0
        if max(pad_zero_d, pad_tile_d) > 0.10 or max_en_dur_d > 0.15:
            h2_verdict = _verdict_text(
                "supported",
                f"Duration/padding substantially shifts scores (Indic zero_pad |Δp|={pad_zero_d:.3f}, tile |Δp|={pad_tile_d:.3f}; max English duration/pad |Δp|={max_en_dur_d:.3f}).",
            )
        elif max(pad_zero_d, pad_tile_d) < 0.05 and max_en_dur_d < 0.05:
            h2_verdict = _verdict_text(
                "not supported",
                f"Padding mode (Indic zero_pad |Δp|={pad_zero_d:.3f}, tile |Δp|={pad_tile_d:.3f}) and clip duration (max EN |Δp|={max_en_dur_d:.3f}) have negligible effect.",
            )
        else:
            h2_verdict = _verdict_text(
                "inconclusive",
                f"Moderate duration/padding shifts observed (Indic zero_pad |Δp|={pad_zero_d:.3f}, tile |Δp|={pad_tile_d:.3f}; max EN |Δp|={max_en_dur_d:.3f}); cannot alone explain the full Indic-vs-English gap.",
            )

        print_table("H2a: ENGLISH BONAFIDE DURATION & PADDING (n=35)", h2_en_rows, show_delta=True)
        print_table("H2b: INDIC PADDING & POOLING MODES", h2_indic_rows, show_delta=True)
        print_table("H2c: INDIC FIXED DURATION CROP/LOOP (n=12)", h2_indic_dur_rows, show_delta=True)
        print_table("H2d: BASELINE p_spoof BY NATURAL DURATION BUCKET", h2_dur_bucket_rows, show_delta=False)
        print(f"  H2 Verdict: {h2_verdict['verdict'].upper()} — {h2_verdict['reason']}")

        # ===================================================================
        # H3: Loudness / DC / silence
        # ===================================================================
        clip_stats_rms: dict[str, dict[str, float]] = {}

        def _h3_transforms(name: str, wav: np.ndarray, cid: str) -> np.ndarray:
            if name == "baseline":
                return wav
            if name == "dc_remove":
                return np.ascontiguousarray(wav - float(np.mean(wav)), dtype=np.float32)
            if name == "peak_norm_-1dBFS":
                return peak_normalize(wav, -1.0)
            if name == "peak_norm_-3dBFS":
                return peak_normalize(wav, -3.0)
            if name == "rms_norm_0.05":
                out, cf = rms_normalize(wav, 0.05)
                clip_stats_rms.setdefault(name, {})[cid] = cf
                return out
            if name == "rms_norm_0.10":
                out, cf = rms_normalize(wav, 0.10)
                clip_stats_rms.setdefault(name, {})[cid] = cf
                return out
            if name == "rms_match_asv_med":
                out, cf = rms_normalize(wav, asv_bona_med_rms)
                clip_stats_rms.setdefault(name, {})[cid] = cf
                return out
            if name == "trim_silence_-40dB":
                out, _, _ = trim_silence_energy(wav, -40.0, min_keep_s=1.0)
                return out
            if name == "trim_silence_-30dB":
                out, _, _ = trim_silence_energy(wav, -30.0, min_keep_s=1.0)
                return out
            if name == "highpass_50Hz":
                return highpass_filter(wav, 50.0, order=4)
            if name == "combo_dc_hp50_trim30_rms":
                w = np.ascontiguousarray(wav - float(np.mean(wav)), dtype=np.float32)
                w = highpass_filter(w, 50.0, order=4)
                w, _, _ = trim_silence_energy(w, -30.0, min_keep_s=1.0)
                w, cf = rms_normalize(w, asv_bona_med_rms)
                clip_stats_rms.setdefault(name, {})[cid] = cf
                return w
            raise ValueError(name)

        h3_names = [
            "baseline",
            "dc_remove",
            "peak_norm_-1dBFS",
            "peak_norm_-3dBFS",
            "rms_norm_0.05",
            "rms_norm_0.10",
            "rms_match_asv_med",
            "trim_silence_-40dB",
            "trim_silence_-30dB",
            "highpass_50Hz",
            "combo_dc_hp50_trim30_rms",
        ]
        h3_indic_rows: list[dict[str, Any]] = []
        h3_en_rows: list[dict[str, Any]] = []
        h3_indic_raw: dict[str, list[dict[str, Any]]] = {}
        h3_en_raw: dict[str, list[dict[str, Any]]] = {}
        for idx, tname in enumerate(h3_names):
            irecs = [score_waveform_16k(clf, c["clip_id"], _h3_transforms(tname, c["wav_16k"], c["clip_id"])) for c in indic]
            erecs = [score_waveform_16k(clf, c["clip_id"], _h3_transforms(tname, c["wav_16k"], c["clip_id"])) for c in en_bona]
            h3_indic_raw[tname] = irecs
            h3_en_raw[tname] = erecs
            isum = summarize_scores(irecs, condition=f"indic_{tname}", seed=SEED + 700 + idx * 10, baseline_map=base_map if tname != "baseline" else None)
            esum = summarize_scores(erecs, condition=f"en_{tname}", seed=SEED + 850 + idx * 10, baseline_map=base_map if tname != "baseline" else None)
            h3_indic_rows.append(isum)
            h3_en_rows.append(esum)
            if tname not in ("baseline", "combo_dc_hp50_trim30_rms"):
                _register_indic_factor("H3", tname, isum, scope=f"indic_all (n={len(indic)})")

        single_h3_deltas = [abs(r["mean_delta_p_spoof"]) for r in h3_indic_rows[1:-1]]
        best_h3_idx = 1 + int(np.argmax(single_h3_deltas))
        best_h3 = h3_indic_rows[best_h3_idx]
        if max(single_h3_deltas) > 0.10:
            h3_verdict = _verdict_text(
                "supported",
                f"Largest single-factor gain/energy/silence effect on Indic is {best_h3['condition']} (Δp={best_h3['mean_delta_p_spoof']:+.3f}, CI {_fmt_ci(best_h3['mean_delta_ci95_boot'])}, FPR change {best_h3['delta_rate_at_075']:+.3f}).",
            )
        elif max(single_h3_deltas) < 0.05:
            h3_verdict = _verdict_text(
                "not supported",
                f"All single-factor loudness/DC/silence/HP50 transforms move Indic mean p_spoof by < 0.05 (largest: {best_h3['condition']} Δp={best_h3['mean_delta_p_spoof']:+.3f}).",
            )
        else:
            h3_verdict = _verdict_text(
                "inconclusive",
                f"Largest single-factor effect is moderate ({best_h3['condition']} Δp={best_h3['mean_delta_p_spoof']:+.3f}, CI {_fmt_ci(best_h3['mean_delta_ci95_boot'])}); check CI overlap with zero and small n=12.",
            )

        print_table("H3a: INDIC LOUDNESS / DC / SILENCE / HP50 (n=12)", h3_indic_rows, show_delta=True)
        print_table("H3b: ENGLISH BONAFIDE LOUDNESS / DC / SILENCE / HP50 (n=35)", h3_en_rows, show_delta=True)
        print(f"  H3 Verdict: {h3_verdict['verdict'].upper()} — {h3_verdict['reason']}")

        # ===================================================================
        # H4: Channel / codec (Opus 16k, MP3 32k)
        # ===================================================================
        h4_indic_rows: list[dict[str, Any]] = [summarize_scores(_subset_base(indic), condition="indic_baseline", seed=SEED + 1000)]
        h4_en_rows: list[dict[str, Any]] = [summarize_scores(_subset_base(en_bona), condition="en_baseline", seed=SEED + 1010)]
        h4_spoof_rows: list[dict[str, Any]] = [summarize_scores(_subset_base(asv_spoof), condition="asv_spoof_baseline (TPR)", seed=SEED + 1020)]
        h4_raw: dict[str, list[dict[str, Any]]] = {}

        for idx, codec in enumerate(["opus_16k", "mp3_32k"]):
            irecs = [score_waveform_16k(clf, c["clip_id"], ffmpeg_codec_roundtrip(c["wav_16k"], codec, tmpdir)) for c in indic]
            erecs = [score_waveform_16k(clf, c["clip_id"], ffmpeg_codec_roundtrip(c["wav_16k"], codec, tmpdir)) for c in en_bona]
            srecs = [score_waveform_16k(clf, c["clip_id"], ffmpeg_codec_roundtrip(c["wav_16k"], codec, tmpdir)) for c in asv_spoof]
            h4_raw[f"indic_{codec}"] = irecs
            h4_raw[f"en_{codec}"] = erecs
            h4_raw[f"asv_spoof_{codec}"] = srecs
            isum = summarize_scores(irecs, condition=f"indic_{codec}", seed=SEED + 1030 + idx * 10, baseline_map=base_map)
            esum = summarize_scores(erecs, condition=f"en_{codec}", seed=SEED + 1060 + idx * 10, baseline_map=base_map)
            ssum = summarize_scores(srecs, condition=f"asv_spoof_{codec} (TPR)", seed=SEED + 1090 + idx * 10, baseline_map=base_map)
            h4_indic_rows.append(isum)
            h4_en_rows.append(esum)
            h4_spoof_rows.append(ssum)
            _register_indic_factor("H4", f"codec:{codec}", isum, scope=f"indic_all (n={len(indic)})")

        h4_deltas = [r["mean_delta_p_spoof"] for r in h4_indic_rows[1:]]
        if max(abs(d) for d in h4_deltas) > 0.10:
            direction = "shifts"
            opus_s = h4_spoof_rows[1]["mean_delta_p_spoof"]
            mp3_s = h4_spoof_rows[2]["mean_delta_p_spoof"]
            h4_verdict = _verdict_text(
                "supported",
                f"Lossy codec strongly moves Indic p_spoof (Opus 16k Δp={h4_indic_rows[1]['mean_delta_p_spoof']:+.3f}, MP3 32k Δp={h4_indic_rows[2]['mean_delta_p_spoof']:+.3f}); spoof-control Δp: Opus={opus_s:+.3f}, MP3={mp3_s:+.3f}.",
            )
        elif max(abs(d) for d in h4_deltas) < 0.05:
            h4_verdict = _verdict_text(
                "not supported",
                f"Neither Opus 16k (Δp={h4_indic_rows[1]['mean_delta_p_spoof']:+.3f}) nor MP3 32k (Δp={h4_indic_rows[2]['mean_delta_p_spoof']:+.3f}) meaningfully changes Indic p_spoof.",
            )
        else:
            h4_verdict = _verdict_text(
                "inconclusive",
                f"Moderate codec shifts on Indic (Opus 16k Δp={h4_indic_rows[1]['mean_delta_p_spoof']:+.3f}, MP3 32k Δp={h4_indic_rows[2]['mean_delta_p_spoof']:+.3f}); check CIs and spoof-control TPR shift.",
            )

        print_table("H4a: INDIC CHANNEL / CODEC (n=12)", h4_indic_rows, show_delta=True)
        print_table("H4b: ENGLISH BONAFIDE CHANNEL / CODEC (n=35)", h4_en_rows, show_delta=True)
        print_table("H4c: ASVSPOOF SPOOF CONTROL — CODEC IMPACT ON TPR (n=20)", h4_spoof_rows, show_delta=True)
        print(f"  H4 Verdict: {h4_verdict['verdict'].upper()} — {h4_verdict['reason']}")

        # ===================================================================
        # H5: Language / content itself (factor-controlled comparison)
        # ===================================================================
        indic_native_16k_ge3 = [c for c in indic if c["native_sr"] == 16000 and c["features"]["duration_s"] >= 3.0]
        en_native_16k_ge3 = [c for c in en_bona if c["native_sr"] == 16000 and c["features"]["duration_s"] >= 3.0]
        en_ls_ge3 = [c for c in en_ls if c["features"]["duration_s"] >= 3.0]
        en_repo_ge3 = [c for c in en_repo if c["features"]["duration_s"] >= 3.0]
        asv_bona_ge3 = [c for c in asv_bona if c["features"]["duration_s"] >= 3.0]
        indic_resamp_ge3 = [c for c in indic if c["features"]["duration_s"] >= 3.0]

        h5_rows = [
            summarize_scores(_subset_base(indic_native_16k_ge3), condition="indic_NATIVE_16k_ge3s", seed=SEED + 1200),
            summarize_scores(_subset_base(en_native_16k_ge3), condition="en_all_NATIVE_16k_ge3s", seed=SEED + 1210),
            summarize_scores(_subset_base(en_ls_ge3), condition="en_librispeech_16k_ge3s", seed=SEED + 1220),
            summarize_scores(_subset_base(en_repo_ge3), condition="en_repo_16k_ge3s", seed=SEED + 1230),
            summarize_scores(_subset_base(asv_bona_ge3), condition="asvspoof_bona_16k_ge3s", seed=SEED + 1240),
            summarize_scores(_subset_base(indic_resamp_ge3), condition="indic_RESAMPLED_16k_ge3s", seed=SEED + 1250),
        ]
        # Secondary strictly matched subset: resampled Indic >=3s vs English >=3s, ALL cropped center 3.0s, HP50, DC-removed, RMS-matched to ASVspoof median
        def _strict_ctrl(wav: np.ndarray) -> np.ndarray:
            w = crop_or_loop_duration(wav, 3.0, "center")
            w = np.ascontiguousarray(w - float(np.mean(w)), dtype=np.float32)
            w = highpass_filter(w, 50.0, order=4)
            w, _ = rms_normalize(w, asv_bona_med_rms)
            return w

        h5_indic_ctrl_recs = [score_waveform_16k(clf, c["clip_id"], _strict_ctrl(indic_soxr_16k[c["clip_id"]])) for c in indic_resamp_ge3]
        h5_en_ctrl_recs = [score_waveform_16k(clf, c["clip_id"], _strict_ctrl(c["wav_16k"])) for c in en_native_16k_ge3]
        h5_rows.append(summarize_scores(h5_indic_ctrl_recs, condition="indic_ge3s_strict_ctrl(soxr)", seed=SEED + 1260))
        h5_rows.append(summarize_scores(h5_en_ctrl_recs, condition="en_ge3s_strict_ctrl(16k)", seed=SEED + 1270))

        gap_ctrl = h5_rows[-2]["mean_p_spoof"] - h5_rows[-1]["mean_p_spoof"]
        h5_verdict = _verdict_text(
            "inconclusive",
            (
                f"Only n={len(indic_native_16k_ge3)} Indic clip is natively 16 kHz and >=3 s "
                f"({', '.join(c['name'] for c in indic_native_16k_ge3) or 'none'}, lossy Vorbis 48 kbps), "
                f"versus n={len(en_native_16k_ge3)} English clips. Too small to prove language causality. "
                f"With resampled Indic >=3 s (n={len(indic_resamp_ge3)}) under strict duration/DC/HP50/RMS matching, "
                f"residual gap is Δp={gap_ctrl:+.3f}, but recording chain, mic, room acoustics, and speaker remain confounded."
            ),
        )

        print_table("H5: LANGUAGE / CONTENT FACTOR-CONTROLLED COMPARISON", h5_rows, show_delta=False)
        print(f"  H5 Verdict: {h5_verdict['verdict'].upper()} — {h5_verdict['reason']}")

        # ===================================================================
        # H6: Out-of-domain 'real' audio generally (modern_ood)
        # ===================================================================
        h6_real_conditions: list[tuple[str, Callable[[dict[str, Any]], np.ndarray]]] = [
            ("ood_real_base_scipy_poly", lambda c: c["wav_16k"]),
            ("ood_real_pyav_swr_mono", lambda c: pyav_decode_to_16k_mono(c["path"])),
            ("ood_real_ffmpeg_swr_mono", lambda c: ffmpeg_file_resample_16k_mono(c["path"], engine="swr", tmpdir=tmpdir)),
            ("ood_real_ffmpeg_soxr_mono", lambda c: ffmpeg_file_resample_16k_mono(c["path"], engine="soxr", tmpdir=tmpdir)),
            ("ood_real_left_ch_soxr", lambda c: ffmpeg_resample_array(c["raw_wav"][:, 0], c["native_sr"], 16000, engine="soxr", tmpdir=tmpdir)),
            ("ood_real_right_ch_soxr", lambda c: ffmpeg_resample_array(c["raw_wav"][:, 1], c["native_sr"], 16000, engine="soxr", tmpdir=tmpdir)),
            ("ood_real_match_flac16_soxr", lambda c: ffmpeg_flac_pcm16_chain(c["path"], tmpdir=tmpdir)),
            ("ood_real_crop_fake_med_dur", lambda c: crop_or_loop_duration(ffmpeg_file_resample_16k_mono(c["path"], engine="soxr", tmpdir=tmpdir), ood_fake_med_dur, "center")),
            ("ood_real_rms_match_fake_med", lambda c: rms_normalize(ffmpeg_file_resample_16k_mono(c["path"], engine="soxr", tmpdir=tmpdir), ood_fake_med_rms)[0]),
            ("ood_real_opus_16k", lambda c: ffmpeg_codec_roundtrip(c["wav_16k"], "opus_16k", tmpdir)),
            ("ood_real_mp3_32k", lambda c: ffmpeg_codec_roundtrip(c["wav_16k"], "mp3_32k", tmpdir)),
        ]
        h6_real_rows: list[dict[str, Any]] = []
        h6_real_raw: dict[str, list[dict[str, Any]]] = {}
        ood_fake_base_probs = [baseline_by_id[c["clip_id"]]["p_spoof"] for c in ood_fake]
        h6_aurocs: dict[str, float | None] = {}
        for idx, (cond, fn) in enumerate(h6_real_conditions):
            recs = [score_waveform_16k(clf, c["clip_id"], fn(c)) for c in ood_real]
            h6_real_raw[cond] = recs
            summ = summarize_scores(recs, condition=cond, seed=SEED + 1400 + idx * 10, baseline_map=base_map if idx > 0 else None)
            auroc = compute_auroc(ood_fake_base_probs, [r["p_spoof"] for r in recs if r["status"] == "OK"])
            summ["auroc_vs_fake_base"] = auroc
            h6_aurocs[cond] = auroc
            h6_real_rows.append(summ)

        h6_fake_rows: list[dict[str, Any]] = [
            summarize_scores(_subset_base(ood_fake), condition="ood_fake_base_16k_mono", seed=SEED + 1550),
            summarize_scores(
                [score_waveform_16k(clf, c["clip_id"], ffmpeg_codec_roundtrip(c["wav_16k"], "opus_16k", tmpdir)) for c in ood_fake],
                condition="ood_fake_opus_16k",
                seed=SEED + 1560,
                baseline_map=base_map,
            ),
            summarize_scores(
                [score_waveform_16k(clf, c["clip_id"], ffmpeg_codec_roundtrip(c["wav_16k"], "mp3_32k", tmpdir)) for c in ood_fake],
                condition="ood_fake_mp3_32k",
                seed=SEED + 1570,
                baseline_map=base_map,
            ),
        ]

        chain_match_delta = abs(h6_real_rows[6]["mean_delta_p_spoof"])  # flac16_soxr
        soxr_delta = abs(h6_real_rows[3]["mean_delta_p_spoof"])
        rms_delta_ood = abs(h6_real_rows[8]["mean_delta_p_spoof"])
        if max(chain_match_delta, soxr_delta) > 0.10:
            h6_verdict = _verdict_text(
                "supported",
                f"Downsampling/matching real modern_ood to fake's 16 kHz mono 16-bit FLAC chain shifts real p_spoof substantially (flac16_soxr Δp={h6_real_rows[6]['mean_delta_p_spoof']:+.3f}, soxr Δp={h6_real_rows[3]['mean_delta_p_spoof']:+.3f}).",
            )
        elif max(chain_match_delta, soxr_delta) < 0.05:
            h6_verdict = _verdict_text(
                "not supported",
                f"Matching modern_ood/real to fake's 16 kHz mono 16-bit FLAC chain barely moves p_spoof (flac16_soxr Δp={h6_real_rows[6]['mean_delta_p_spoof']:+.3f}, soxr Δp={h6_real_rows[3]['mean_delta_p_spoof']:+.3f}; RMS-match Δp={h6_real_rows[8]['mean_delta_p_spoof']:+.3f}). The high real FPR persists independent of resampling chain.",
            )
        else:
            h6_verdict = _verdict_text(
                "inconclusive",
                f"Moderate shifts on modern_ood/real (flac16_soxr Δp={h6_real_rows[6]['mean_delta_p_spoof']:+.3f}, soxr Δp={h6_real_rows[3]['mean_delta_p_spoof']:+.3f}, RMS-match Δp={h6_real_rows[8]['mean_delta_p_spoof']:+.3f}).",
            )

        print_table("H6a: MODERN_OOD REAL (44.1k stereo -> 16k mono variants, n=15)", h6_real_rows, show_delta=True)
        print_table("H6b: MODERN_OOD FAKE CONTROL (16k mono, n=15)", h6_fake_rows, show_delta=True)
        print(f"  OOD baseline AUROC (fake vs real) = {_fmt_f(h6_aurocs['ood_real_base_scipy_poly'], 3)} | flac16_soxr AUROC = {_fmt_f(h6_aurocs['ood_real_match_flac16_soxr'], 3)}")
        print(f"  H6 Verdict: {h6_verdict['verdict'].upper()} — {h6_verdict['reason']}")

    # =======================================================================
    # Score-calibration histograms: ASVspoof bonafide vs Indic bonafide (+refs)
    # =======================================================================
    p_bins = np.linspace(0.0, 1.0, 11)
    logit_bins = np.array([-15.0, -10.0, -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 10.0, 15.0])
    calib_groups = {
        "asvspoof_bonafide": _subset_base(asv_bona),
        "asvspoof_spoof": _subset_base(asv_spoof),
        "indic_bonafide": _subset_base(indic),
        "english_bonafide_all": _subset_base(en_bona),
        "english_librispeech": _subset_base(en_ls),
        "english_repo_benchmark": _subset_base(en_repo),
        "modern_ood_real": _subset_base(ood_real),
        "modern_ood_fake": _subset_base(ood_fake),
    }
    calibration: dict[str, Any] = {
        "prob_histograms": {},
        "logit_diff_histograms": {},
        "aurocs": {
            "asv_spoof_vs_asv_bonafide": compute_auroc(
                [r["p_spoof"] for r in calib_groups["asvspoof_spoof"]],
                [r["p_spoof"] for r in calib_groups["asvspoof_bonafide"]],
            ),
            "asv_spoof_vs_indic_bonafide": compute_auroc(
                [r["p_spoof"] for r in calib_groups["asvspoof_spoof"]],
                [r["p_spoof"] for r in calib_groups["indic_bonafide"]],
            ),
            "asv_spoof_vs_en_bonafide": compute_auroc(
                [r["p_spoof"] for r in calib_groups["asvspoof_spoof"]],
                [r["p_spoof"] for r in calib_groups["english_bonafide_all"]],
            ),
            "modern_ood_fake_vs_real": compute_auroc(
                [r["p_spoof"] for r in calib_groups["modern_ood_fake"]],
                [r["p_spoof"] for r in calib_groups["modern_ood_real"]],
            ),
        },
    }
    for gname, grecs in calib_groups.items():
        calibration["prob_histograms"][gname] = make_histogram([r["p_spoof"] for r in grecs], p_bins)
        calibration["logit_diff_histograms"][gname] = make_histogram([r["logit_diff"] for r in grecs], logit_bins)

    # Print score calibration histograms
    print(f"\n{'=' * 108}")
    print("  SCORE CALIBRATION: p_spoof HISTOGRAMS (bins of width 0.1)")
    print(f"{'=' * 108}")
    bin_labels = [f"{p_bins[i]:.1f}-{p_bins[i+1]:.1f}" for i in range(len(p_bins) - 1)]
    print(f"{'Group':<24} {'n':>3}  " + " ".join(f"{bl:>7}" for bl in bin_labels))
    for gname in ["asvspoof_bonafide", "indic_bonafide", "asvspoof_spoof", "english_librispeech", "english_repo_benchmark", "modern_ood_real", "modern_ood_fake"]:
        h = calibration["prob_histograms"][gname]
        print(f"{gname:<24} {h['n']:>3}  " + " ".join(f"{c:>7}" for c in h["counts"]))

    print(f"\n{'=' * 108}")
    print("  SCORE CALIBRATION: RAW LOGIT DIFFERENCE (logit_spoof - logit_bonafide) HISTOGRAMS")
    print(f"{'=' * 108}")
    l_labels = [f"{logit_bins[i]:.0f}..{logit_bins[i+1]:.0f}" for i in range(len(logit_bins) - 1)]
    print(f"{'Group':<24} {'n':>3}  " + " ".join(f"{lbl:>6}" for lbl in l_labels))
    for gname in ["asvspoof_bonafide", "indic_bonafide", "asvspoof_spoof", "english_bonafide_all", "modern_ood_real", "modern_ood_fake"]:
        h = calibration["logit_diff_histograms"][gname]
        print(f"{gname:<24} {h['n']:>3}  " + " ".join(f"{c:>6}" for c in h["counts"]))

    print("\n  Separability (AUROC):")
    for k, v in calibration["aurocs"].items():
        print(f"    {k:<32}: {_fmt_f(v, 4)}")

    # =======================================================================
    # Factor ranking (sorted by |mean_delta_p_spoof| on Indic)
    # =======================================================================
    factor_ranking = sorted(factor_ranking_candidates, key=lambda x: x["abs_mean_delta_p_spoof"], reverse=True)
    print(f"\n{'=' * 108}")
    print("  FACTOR RANKING BY |Δ mean Indic p_spoof| (SINGLE-FACTOR INTERVENTIONS ONLY)")
    print(f"{'=' * 108}")
    print(f"{'Rank':>4} {'Hyp':<4} {'Factor':<30} {'Scope':<22} {'Δp':>8} {'95% boot CI':>16} {'ΔFPR':>7} {'flipB/S':>7}")
    print("-" * 108)
    for rank, fr in enumerate(factor_ranking, start=1):
        fl = f"{fr['flipped_to_bonafide']}/{fr['flipped_to_spoof']}"
        print(
            f"{rank:>4} {fr['hypothesis']:<4} {fr['factor']:<30} {fr['scope']:<22} "
            f"{fr['mean_delta_p_spoof']:>+8.4f} {_fmt_ci(fr['mean_delta_ci95_boot']):>16} "
            f"{fr['delta_rate_at_075']:>+7.3f} {fl:>7}"
        )

    # Exploratory per-clip Indic table
    print(f"\n{'=' * 108}")
    print("  PER-CLIP INDIC BASELINE DETAIL (n=12)")
    print(f"{'=' * 108}")
    print(f"{'Clip':<20} {'lang':>4} {'SR':>6} {'dur_s':>6} {'rms':>7} {'zcr':>6} {'roll95':>6} {'p_spoof':>8} {'logitΔ':>8} {'flag':>5}")
    for c in indic:
        r = baseline_by_id[c["clip_id"]]
        f = c["features"]
        print(
            f"{c['name']:<20} {c['language']:>4} {c['native_sr']:>6} {f['duration_s']:>6.2f} "
            f"{f['rms']:>7.4f} {f['zcr']:>6.3f} {f['rolloff_95_hz']:>6.0f} "
            f"{r['p_spoof']:>8.4f} {r['logit_diff']:>+8.3f} {'SPOOF' if r['is_synthetic'] else 'bona':>5}"
        )

    # Spearman correlations across Indic clips (exploratory, n=12)
    indic_p = [baseline_by_id[c["clip_id"]]["p_spoof"] for c in indic]
    indic_corrs: dict[str, dict[str, float]] = {}
    for fk in ["orig_sr", "duration_s", "rms", "peak", "dc_offset", "crest_db", "zcr", "total_silence_40db_s", "rolloff_95_hz", "energy_ratio_lt50hz", "energy_ratio_4k_8k", "energy_ratio_6k_8k"]:
        vals = [c["features"][fk] for c in indic]
        rho, pval = scipy_stats.spearmanr(vals, indic_p)
        indic_corrs[fk] = {"spearman_rho": float(rho), "p_value": float(pval)}

    # Assemble JSON output
    elapsed_s = time.perf_counter() - t_start
    output: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "bootstrap_iters": BOOTSTRAP_ITERS,
            "wilson_z": WILSON_Z,
            "threshold": THRESHOLD,
            "model_path": DEFAULT_MODEL_PATH,
            "model_sha256": sha256_file(model_path),
            "manifest_path": str(MANIFEST_PATH.relative_to(REPO_ROOT)),
            "manifest_seed": manifest.get("seed"),
            "git_commit": _get_cmd_version(["git", "rev-parse", "HEAD"]),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "onnxruntime_version": ort.__version__,
            "av_version": av.__version__,
            "soundfile_version": sf.__version__,
            "ffmpeg_version": _get_cmd_version(["ffmpeg", "-version"]),
            "elapsed_seconds": elapsed_s,
            "reference_medians": {
                "asvspoof_bonafide_median_rms": asv_bona_med_rms,
                "modern_ood_fake_median_rms": ood_fake_med_rms,
                "modern_ood_fake_median_duration_s": ood_fake_med_dur,
            },
        },
        "counts": {
            "total_audio_clips": len(clips),
            "indic": len(indic),
            "indic_hi": sum(1 for c in indic if c["language"] == "hi"),
            "indic_ta": sum(1 for c in indic if c["language"] == "ta"),
            "indic_te": sum(1 for c in indic if c["language"] == "te"),
            "indic_native_16k": len(indic_16k_native),
            "indic_native_16k_ge3s": len(indic_native_16k_ge3),
            "indic_resampled_ge3s": len(indic_resamp_ge3),
            "indic_high_sr_44k1_48k": len(indic_high_sr),
            "indic_short_lt_64600": len(indic_short),
            "indic_long_gt_64600": len(indic_long),
            "english_librispeech": len(en_ls),
            "english_repo_benchmark": len(en_repo),
            "asvspoof_bonafide": len(asv_bona),
            "asvspoof_spoof": len(asv_spoof),
            "english_bonafide_all": len(en_bona),
            "english_native_16k_ge3s": len(en_native_16k_ge3),
            "modern_ood_real": len(ood_real),
            "modern_ood_fake": len(ood_fake),
        },
        "baseline": {
            "summaries": baseline_tables,
            "acoustic_summary": acoustic_summary,
            "indic_spearman_correlations_exploratory": indic_corrs,
            "per_clip": list(baseline_by_id.values()),
        },
        "hypotheses": {
            "H1_sample_rate_resampling": {
                "verdict": h1_verdict,
                "english_roundtrips": h1_en_rows,
                "english_roundtrips_by_subset": h1_en_by_subset,
                "indic_resamplers_n11": h1_indic_rows,
                "indic_resampler_waveform_diffs_vs_scipy": h1_indic_resampler_diffs,
                "english_raw": h1_en_raw,
                "indic_raw": h1_indic_raw,
            },
            "H2_clip_length_padding": {
                "verdict": h2_verdict,
                "english_duration_and_padding": h2_en_rows,
                "indic_padding_and_pooling": h2_indic_rows,
                "indic_duration_crop_loop": h2_indic_dur_rows,
                "natural_duration_buckets": h2_dur_bucket_rows,
                "english_raw": h2_en_raw,
                "indic_raw": h2_indic_raw,
            },
            "H3_loudness_dc_silence": {
                "verdict": h3_verdict,
                "indic": h3_indic_rows,
                "english_bonafide": h3_en_rows,
                "rms_norm_clipped_fractions": {
                    k: {
                        "n_clipped_clips": sum(1 for v in d.values() if v > 0.0),
                        "max_clip_frac": max(d.values()) if d else 0.0,
                    }
                    for k, d in clip_stats_rms.items()
                },
                "indic_raw": h3_indic_raw,
                "english_raw": h3_en_raw,
            },
            "H4_channel_codec": {
                "verdict": h4_verdict,
                "indic": h4_indic_rows,
                "english_bonafide": h4_en_rows,
                "asvspoof_spoof_control": h4_spoof_rows,
                "raw": h4_raw,
            },
            "H5_language_content": {
                "verdict": h5_verdict,
                "summaries": h5_rows,
                "indic_native_16k_ge3s_files": [c["clip_id"] for c in indic_native_16k_ge3],
                "indic_resampled_ge3s_files": [c["clip_id"] for c in indic_resamp_ge3],
                "indic_strict_ctrl_raw": h5_indic_ctrl_recs,
                "english_strict_ctrl_raw": h5_en_ctrl_recs,
            },
            "H6_modern_ood_real_vs_fake": {
                "verdict": h6_verdict,
                "modern_ood_real": h6_real_rows,
                "modern_ood_fake_control": h6_fake_rows,
                "aurocs": h6_aurocs,
                "real_raw": h6_real_raw,
            },
        },
        "factor_ranking_indic_single_factor": factor_ranking,
        "score_calibration": calibration,
    }

    OUTPUT_JSON_PATH.write_text(json.dumps(output, indent=2) + "\n")
    print(f"\nWrote full results to {OUTPUT_JSON_PATH.relative_to(REPO_ROOT)} ({elapsed_s:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
