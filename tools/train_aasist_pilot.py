#!/usr/bin/env python3
"""
Stage 0 pilot trainer & evaluator for official clovaai/aasist AASIST-L.

Tests whether silence-robust augmentation fixes AASIST-L's leading-silence shortcut
across three runs with IDENTICAL data, seeds, epochs, and hyperparameters:
  (a) baseline     - no silence or channel augmentation
  (b) silence_aug  - symmetric random trim (-30..-45 dB), random lead/trail pad (0..1.5 s),
                     random active-speech crops (1.5..4.04 s) on BOTH classes
  (c) full_aug     - (b) + symmetric RMS gain (0.02..0.15), noise (SNR 5..25 dB),
                     SR round-trips (8/16/22.05/44.1/48 kHz), Opus/MP3 codecs

Does NOT modify backend/app, thresholds, or the deployed model.
All outputs (checkpoints, logs, results JSON) are written under --output-dir (gitignored runs/).

Usage:
    # Full 3-run ablation (recommended on Colab T4 GPU):
    python tools/train_aasist_pilot.py --config tools/stage0_pilot_config.json --device cuda

    # Tiny local smoke test (pipeline verification only, NOT scientific evaluation):
    python tools/train_aasist_pilot.py --config tools/stage0_pilot_config.json --device cpu \
        --epochs 1 --max-train 32 --max-val 24 --batch-size 4 --num-workers 0 \
        --output-dir runs/smoke_test --disable-codec-aug
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import scipy
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats
from torch.utils.data import DataLoader, Dataset

from tools.export_aasist_onnx import AASIST_L_CONFIG, AASISTLModel

TARGET_SR: int = 16000
FIXED_LEN: int = 64600  # ~4.0375 s at 16 kHz
HANN_FADE: int = 200
MIN_SPEECH_LEN: int = 16000  # 1.0 s
WILSON_Z: float = 1.959963984540054


# ---------------------------------------------------------------------------
# Reproducibility & utilities
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_cmd_line(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception as exc:
        return f"error: {exc}"


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def hann_repeat_to_len(wav: np.ndarray, target_len: int = FIXED_LEN, fade_len: int = HANN_FADE) -> np.ndarray:
    if wav.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if wav.size >= target_len:
        return np.ascontiguousarray(wav[:target_len], dtype=np.float32)
    eff_fade = min(fade_len, int(wav.size) // 2)
    if eff_fade < 1:
        reps = math.ceil(target_len / wav.size)
        return np.ascontiguousarray(np.tile(wav, reps)[:target_len], dtype=np.float32)
    src = np.asarray(wav, dtype=np.float32)
    n = int(src.size)
    window = np.hanning(eff_fade * 2).astype(np.float32)
    step = n - eff_fade
    overlap = src[-eff_fade:] * window[eff_fade:] + src[:eff_fade] * window[:eff_fade]
    unit = np.concatenate((overlap, src[eff_fade:step]))
    k = ((target_len - n) + step - 1) // step
    total_before_tail = step + k * step
    tail_needed = target_len - total_before_tail
    out = np.empty(target_len, dtype=np.float32)
    out[:step] = src[:step]
    if tail_needed > 0:
        out[step:total_before_tail] = np.tile(unit, k)
        out[total_before_tail:] = src[step : step + tail_needed]
    else:
        out[step:] = np.tile(unit, k)[: target_len - step]
    return out


def slice_chunks_with_weights(wav: np.ndarray, chunk_len: int = FIXED_LEN, fade_len: int = HANN_FADE) -> list[tuple[np.ndarray, int]]:
    """Return [(chunk_64600, active_sample_count), ...] matching backend inference."""
    total = int(wav.size)
    if total < chunk_len:
        return [(hann_repeat_to_len(wav, chunk_len, fade_len), total)]
    if total == chunk_len:
        return [(np.ascontiguousarray(wav, dtype=np.float32), chunk_len)]
    chunks: list[tuple[np.ndarray, int]] = []
    for start in range(0, total, chunk_len):
        raw = wav[start : start + chunk_len]
        rem = int(raw.size)
        if rem == chunk_len:
            chunks.append((np.ascontiguousarray(raw, dtype=np.float32), chunk_len))
        else:
            faded = raw.astype(np.float32, copy=True)
            actual_fade = min(fade_len, rem)
            if actual_fade >= 2:
                faded[-actual_fade:] *= np.hanning(actual_fade * 2)[actual_fade:].astype(np.float32)
            padded = np.zeros(chunk_len, dtype=np.float32)
            padded[:rem] = faded
            chunks.append((padded, rem))
    return chunks


def load_mono_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float64).astype(np.float32)
    sr_i = int(sr)
    if sr_i != TARGET_SR:
        g = math.gcd(TARGET_SR, sr_i)
        arr = scipy_signal.resample_poly(arr.astype(np.float64), TARGET_SR // g, sr_i // g).astype(np.float32)
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Signal augmentations (symmetric across bonafide and spoof!)
# ---------------------------------------------------------------------------
def trim_silence_db(wav: np.ndarray, threshold_db: float, min_keep_s: float = 1.0) -> np.ndarray:
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    win, hop = 320, 160
    if peak <= 0.0 or wav.size < win:
        return wav
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    n_frames = 1 + (wav.size - win) // hop
    frames = np.lib.stride_tricks.sliding_window_view(wav, win)[::hop][:n_frames]
    frms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    active = np.nonzero(frms >= thresh)[0]
    if active.size == 0:
        return wav
    start = int(active[0] * hop)
    end = int(min(wav.size, active[-1] * hop + win))
    min_keep = int(min_keep_s * TARGET_SR)
    if end - start < min_keep:
        center = (start + end) // 2
        start = max(0, min(wav.size - min_keep, center - min_keep // 2))
        end = min(wav.size, start + min_keep)
    return np.ascontiguousarray(wav[start:end], dtype=np.float32)


def resample_roundtrip(wav: np.ndarray, mid_sr: int) -> np.ndarray:
    if mid_sr == TARGET_SR:
        return wav
    g1 = math.gcd(mid_sr, TARGET_SR)
    mid = scipy_signal.resample_poly(wav.astype(np.float64), mid_sr // g1, TARGET_SR // g1)
    g2 = math.gcd(TARGET_SR, mid_sr)
    back = scipy_signal.resample_poly(mid, TARGET_SR // g2, mid_sr // g2)
    return np.ascontiguousarray(np.clip(back, -1.0, 1.0), dtype=np.float32)


def apply_ffmpeg_codec(wav: np.ndarray, codec: str, bitrate: str, ext: str) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="aasist_aug_") as td:
        tp = Path(td)
        in_p = tp / "in.wav"
        enc_p = tp / f"enc{ext}"
        out_p = tp / "out.wav"
        sf.write(str(in_p), np.ascontiguousarray(wav, dtype=np.float32), TARGET_SR, subtype="FLOAT")
        c1 = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_p), "-ac", "1", "-ar", str(TARGET_SR), "-c:a", codec, "-b:a", bitrate, str(enc_p)]
        c2 = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(enc_p), "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_f32le", str(out_p)]
        if subprocess.run(c1, capture_output=True).returncode != 0 or subprocess.run(c2, capture_output=True).returncode != 0:
            return wav
        out, _ = sf.read(str(out_p), dtype="float32", always_2d=False)
        return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def augment_waveform(
    wav: np.ndarray,
    mode: str,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
    *,
    disable_codec_aug: bool = False,
) -> np.ndarray:
    out = np.ascontiguousarray(wav, dtype=np.float32)
    if mode == "baseline":
        return hann_repeat_to_len(out, FIXED_LEN, HANN_FADE)

    sil = aug_cfg["silence"]
    # 1. Random leading/trailing silence trim (-30 to -45 dB)
    if rng.random() < float(sil["trim_prob"]):
        db = float(rng.uniform(*sil["trim_db_range"]))
        out = trim_silence_db(out, db, min_keep_s=1.0)

    # 2. Random active-speech window crop (1.5 to 4.04 s)
    if rng.random() < float(sil["active_crop_prob"]):
        crop_s = float(rng.uniform(*sil["crop_duration_s_range"]))
        crop_n = max(MIN_SPEECH_LEN, min(FIXED_LEN, int(round(crop_s * TARGET_SR))))
        if out.size > crop_n:
            start = int(rng.integers(0, out.size - crop_n + 1))
            out = np.ascontiguousarray(out[start : start + crop_n], dtype=np.float32)

    # 3. Random leading/trailing silence padding (0 to 1.5 s)
    if rng.random() < float(sil["pad_prob"]):
        lead_n = int(round(float(rng.uniform(*sil["lead_pad_s_range"])) * TARGET_SR))
        trail_n = int(round(float(rng.uniform(*sil["trail_pad_s_range"])) * TARGET_SR))
        # Use zeros or very faint room floor (-60 dBFS) so silence is realistic.
        if rng.random() < 0.5:
            lead = np.zeros(lead_n, dtype=np.float32)
            trail = np.zeros(trail_n, dtype=np.float32)
        else:
            floor = float(10.0 ** (rng.uniform(-70.0, -50.0) / 20.0))
            lead = (rng.standard_normal(lead_n) * floor).astype(np.float32)
            trail = (rng.standard_normal(trail_n) * floor).astype(np.float32)
        out = np.concatenate([lead, out, trail])

    if mode == "full_aug":
        ch = aug_cfg["channel_and_acoustic"]
        # 4. Symmetric RMS gain normalization (0.02 - 0.15)
        if rng.random() < float(ch["gain_prob"]):
            cur_rms = float(np.sqrt(np.mean(np.square(out, dtype=np.float64))))
            if cur_rms > 1e-6:
                tgt_rms = float(rng.uniform(*ch["target_rms_range"]))
                out = np.clip(out * (tgt_rms / cur_rms), -1.0, 1.0).astype(np.float32)

        # 5. Additive Gaussian/pink-like background noise (SNR 5 - 25 dB)
        if rng.random() < float(ch["noise_prob"]):
            sig_rms = float(np.sqrt(np.mean(np.square(out, dtype=np.float64))))
            if sig_rms > 1e-6:
                snr_db = float(rng.uniform(*ch["snr_db_range"]))
                noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                noise = rng.standard_normal(out.size).astype(np.float32)
                if rng.random() < 0.5:
                    # Simple 1-pole low-pass coloration for realistic ambient noise.
                    b, a = scipy_signal.butter(2, float(rng.uniform(400.0, 3500.0)), btype="low", fs=TARGET_SR)
                    noise = scipy_signal.lfilter(b, a, noise).astype(np.float32)
                n_cur = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64)))) + 1e-9
                out = np.clip(out + noise * (noise_rms / n_cur), -1.0, 1.0).astype(np.float32)

        # 6. Sample-rate / bandwidth round-trips (8/16/22.05/44.1/48 kHz)
        if rng.random() < float(ch["sr_roundtrip_prob"]):
            mid_sr = int(rng.choice(ch["sr_candidates"]))
            out = resample_roundtrip(out, mid_sr)

        # 7. Real Opus / MP3 codec round-trip (symmetric across classes)
        if (not disable_codec_aug) and (rng.random() < float(ch["codec_prob"])):
            cinfo = ch["codec_candidates"][int(rng.integers(0, len(ch["codec_candidates"])))]
            out = apply_ffmpeg_codec(out, cinfo["codec"], cinfo["bitrate"], cinfo["ext"])

    # Final fit to 64,600 samples: random window if longer, Hann repeat/zero-pad mix if shorter.
    if out.size > FIXED_LEN:
        start = int(rng.integers(0, out.size - FIXED_LEN + 1))
        out = np.ascontiguousarray(out[start : start + FIXED_LEN], dtype=np.float32)
    elif out.size < FIXED_LEN:
        if rng.random() < 0.5:
            out = hann_repeat_to_len(out, FIXED_LEN, HANN_FADE)
        else:
            pad_total = FIXED_LEN - out.size
            p_lead = int(rng.integers(0, pad_total + 1))
            padded = np.zeros(FIXED_LEN, dtype=np.float32)
            padded[p_lead : p_lead + out.size] = out
            out = padded
    return np.ascontiguousarray(out, dtype=np.float32)


class PilotAudioDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        mode: str,
        aug_cfg: dict[str, Any],
        base_seed: int,
        *,
        disable_codec_aug: bool = False,
    ) -> None:
        self.records = records
        self.mode = mode
        self.aug_cfg = aug_cfg
        self.base_seed = base_seed
        self.disable_codec_aug = disable_codec_aug
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        p = REPO_ROOT / rec["path"]
        wav = load_mono_16k(p)
        # Deterministic per-(seed, epoch, idx) RNG so (a)/(b)/(c) stay perfectly reproducible.
        rng = np.random.default_rng(self.base_seed + self.epoch * 1_000_003 + idx * 7919)
        x = augment_waveform(wav, self.mode, self.aug_cfg, rng, disable_codec_aug=self.disable_codec_aug)
        return torch.from_numpy(x), int(rec["label_int"])


# ---------------------------------------------------------------------------
# Metrics, CIs, acceptance gate & paired significance
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    p = k / n
    z2 = WILSON_Z * WILSON_Z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (WILSON_Z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def compute_eer(spoof_scores: list[float], bona_scores: list[float]) -> tuple[float | None, float]:
    """Compute EER and corresponding score threshold (higher score = more spoof)."""
    if not spoof_scores or not bona_scores:
        return None, 0.5
    pos = np.asarray(spoof_scores, dtype=np.float64)
    neg = np.asarray(bona_scores, dtype=np.float64)
    thresholds = np.unique(np.concatenate([pos, neg, [0.0, 1.0]]))
    best_diff = 1e9
    best_eer = 1.0
    best_thr = 0.5
    for thr in thresholds:
        fpr = float(np.mean(neg > thr))
        fnr = float(np.mean(pos <= thr))
        diff = abs(fpr - fnr)
        if diff < best_diff:
            best_diff = diff
            best_eer = 0.5 * (fpr + fnr)
            best_thr = float(thr)
    return float(best_eer), float(best_thr)


def compute_auroc(spoof_scores: list[float], bona_scores: list[float]) -> float | None:
    if not spoof_scores or not bona_scores:
        return None
    res = scipy_stats.mannwhitneyu(spoof_scores, bona_scores, alternative="greater")
    return float(res.statistic / (len(spoof_scores) * len(bona_scores)))


def bootstrap_binary_metric_ci(
    spoof_scores: list[float],
    bona_scores: list[float],
    metric_fn,
    seed: int,
    iters: int,
) -> list[float]:
    if not spoof_scores or not bona_scores:
        return [float("nan"), float("nan")]
    pos = np.asarray(spoof_scores, dtype=np.float64)
    neg = np.asarray(bona_scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(iters):
        ps = pos[rng.integers(0, pos.size, size=pos.size)]
        ns = neg[rng.integers(0, neg.size, size=neg.size)]
        v = metric_fn(ps.tolist(), ns.tolist())
        if v is not None and math.isfinite(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap_mean_ci(values: list[float], seed: int, iters: int) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [float("nan"), float("nan")]
    if arr.size == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(iters, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def exact_mcnemar_p(flags_a: list[int], flags_b: list[int]) -> float | None:
    b = sum(1 for a, c in zip(flags_a, flags_b, strict=True) if a == 1 and c == 0)
    c = sum(1 for a, c in zip(flags_a, flags_b, strict=True) if a == 0 and c == 1)
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    res = scipy_stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided")
    return float(res.pvalue)


@torch.no_grad()
def predict_waveform(model: nn.Module, wav: np.ndarray, device: torch.device, pool_mode: str) -> float:
    model.eval()
    chunks = slice_chunks_with_weights(wav, FIXED_LEN, HANN_FADE)
    xs = torch.from_numpy(np.stack([c for c, _ in chunks], axis=0)).to(device)
    logits = model(xs).detach().cpu().numpy().astype(np.float64)
    probs = [sigmoid(float(l[0] - l[1])) for l in logits]
    if pool_mode == "max":
        return float(max(probs))
    if pool_mode == "weighted_mean":
        ws = np.asarray([max(1, w) for _, w in chunks], dtype=np.float64)
        return float(np.sum(np.asarray(probs) * ws) / np.sum(ws))
    raise ValueError(f"Unknown pool_mode: {pool_mode}")


def load_eval_sets(eval_manifest_path: Path) -> dict[str, list[dict[str, Any]]]:
    m = json.loads(eval_manifest_path.read_text())
    sets: dict[str, list[dict[str, Any]]] = {
        "asvspoof_2019_la": [],
        "english_bonafide": [],
        "indic_bonafide": [],
        "modern_ood": [],
    }
    audio_cats = {"asvspoof_2019_la", "english_librispeech", "english_repo_benchmark", "indic", "modern_ood"}
    for entry in m["files"]:
        cat = entry["category"]
        if cat not in audio_cats:
            continue
        rec = {
            "clip_id": entry["path"],
            "path": REPO_ROOT / entry["path"],
            "label": entry["label"],
            "language": entry.get("language", ""),
            "category": cat,
        }
        if cat == "asvspoof_2019_la":
            sets["asvspoof_2019_la"].append(rec)
            if entry["label"] == "bonafide":
                sets["english_bonafide"].append(rec)
        elif cat in ("english_librispeech", "english_repo_benchmark"):
            sets["english_bonafide"].append(rec)
        elif cat == "indic":
            sets["indic_bonafide"].append(rec)
        elif cat == "modern_ood":
            sets["modern_ood"].append(rec)
    return sets


def evaluate_model_all(
    model: nn.Module,
    val_records: list[dict[str, Any]],
    eval_sets: dict[str, list[dict[str, Any]]],
    device: torch.device,
    pool_mode: str,
    seed: int,
    boot_iters: int,
    gate_max_delta_fpr: float,
) -> dict[str, Any]:
    """Run all 5 required evaluations + acceptance gate for one checkpoint + pooling mode."""
    # (i) Held-out ASVspoof val
    val_preds = []
    for r in val_records:
        wav = load_mono_16k(REPO_ROOT / r["path"])
        p = predict_waveform(model, wav, device, pool_mode)
        val_preds.append({"clip_id": r["path"], "label": r["label"], "p_spoof": p})
    val_spoof = [x["p_spoof"] for x in val_preds if x["label"] == "spoof"]
    val_bona = [x["p_spoof"] for x in val_preds if x["label"] == "bonafide"]
    val_eer, val_thr = compute_eer(val_spoof, val_bona)
    val_auroc = compute_auroc(val_spoof, val_bona)
    val_fpr_k = sum(1 for p in val_bona if p > val_thr)
    val_tpr_k = sum(1 for p in val_spoof if p > val_thr)

    def _eval_binary(recs: list[dict[str, Any]], pos_lbl: str, neg_lbl: str, s_off: int) -> dict[str, Any]:
        preds = []
        for r in recs:
            wav = load_mono_16k(r["path"])
            p = predict_waveform(model, wav, device, pool_mode)
            preds.append({"clip_id": r["clip_id"], "label": r["label"], "p_spoof": p})
        pos = [x["p_spoof"] for x in preds if x["label"] == pos_lbl]
        neg = [x["p_spoof"] for x in preds if x["label"] == neg_lbl]
        eer, _ = compute_eer(pos, neg)
        auroc = compute_auroc(pos, neg)
        fk = sum(1 for p in neg if p > val_thr)
        tk = sum(1 for p in pos if p > val_thr)
        return {
            "n_pos": len(pos),
            "n_neg": len(neg),
            "eer": eer,
            "eer_ci95_boot": bootstrap_binary_metric_ci(pos, neg, lambda a, b: compute_eer(a, b)[0], seed + s_off, min(boot_iters, 1000)),
            "auroc": auroc,
            "auroc_ci95_boot": bootstrap_binary_metric_ci(pos, neg, compute_auroc, seed + s_off + 1, min(boot_iters, 2000)),
            "fpr_at_val_thr": fk / len(neg) if neg else float("nan"),
            "fpr_ci95_wilson": wilson_ci_95(fk, len(neg)),
            "tpr_at_val_thr": tk / len(pos) if pos else float("nan"),
            "tpr_ci95_wilson": wilson_ci_95(tk, len(pos)),
            "mean_p_spoof_neg": float(np.mean(neg)) if neg else float("nan"),
            "mean_p_spoof_pos": float(np.mean(pos)) if pos else float("nan"),
            "preds": preds,
        }

    # (ii) eval_data/asvspoof_2019_la
    res_asv_eval = _eval_binary(eval_sets["asvspoof_2019_la"], "spoof", "bonafide", 100)

    # (iii) Silence-trim stress test on ALL English bonafide in eval_data
    en_base_preds, en_trim_preds, en_crop_preds = [], [], []
    for r in eval_sets["english_bonafide"]:
        wav = load_mono_16k(r["path"])
        p_b = predict_waveform(model, wav, device, pool_mode)
        wav_t = trim_silence_db(wav, -30.0, min_keep_s=1.0)
        p_t = predict_waveform(model, wav_t, device, pool_mode)
        crop_n = int(round(1.5 * TARGET_SR))
        if wav.size >= crop_n:
            st = (wav.size - crop_n) // 2
            wav_c = wav[st : st + crop_n]
        else:
            wav_c = hann_repeat_to_len(wav, crop_n, HANN_FADE)
        p_c = predict_waveform(model, wav_c, device, pool_mode)
        en_base_preds.append({"clip_id": r["clip_id"], "p_spoof": p_b})
        en_trim_preds.append({"clip_id": r["clip_id"], "p_spoof": p_t})
        en_crop_preds.append({"clip_id": r["clip_id"], "p_spoof": p_c})

    def _bonafide_block(preds: list[dict[str, Any]], s_off: int) -> dict[str, Any]:
        ps = [x["p_spoof"] for x in preds]
        k = sum(1 for p in ps if p > val_thr)
        return {
            "n": len(ps),
            "mean_p_spoof": float(np.mean(ps)),
            "mean_p_ci95_boot": bootstrap_mean_ci(ps, seed + s_off, boot_iters),
            "fpr_at_val_thr": k / len(ps) if ps else float("nan"),
            "fpr_ci95_wilson": wilson_ci_95(k, len(ps)),
            "n_flagged": k,
            "preds": preds,
        }

    en_base = _bonafide_block(en_base_preds, 200)
    en_trim = _bonafide_block(en_trim_preds, 210)
    en_crop = _bonafide_block(en_crop_preds, 220)
    delta_fpr_trim = en_trim["fpr_at_val_thr"] - en_base["fpr_at_val_thr"]
    delta_fpr_crop = en_crop["fpr_at_val_thr"] - en_base["fpr_at_val_thr"]
    gate_pass_trim = abs(delta_fpr_trim) < gate_max_delta_fpr

    # (iv) eval_data/indic bonafide (NO Indic spoofs exist in eval_data yet)
    indic_preds = []
    for r in eval_sets["indic_bonafide"]:
        wav = load_mono_16k(r["path"])
        p = predict_waveform(model, wav, device, pool_mode)
        indic_preds.append({"clip_id": r["clip_id"], "language": r["language"], "p_spoof": p})
    indic_res = _bonafide_block(indic_preds, 300)
    indic_res["n_spoof"] = 0
    indic_res["note"] = "No Indic spoof clips exist in eval_data/ yet; FPR only (no EER/AUROC)."

    # (v) eval_data/modern_ood
    res_ood = _eval_binary(eval_sets["modern_ood"], "fake", "real", 400)

    return {
        "pool_mode": pool_mode,
        "val_eer_threshold": val_thr,
        "asvspoof_val": {
            "n_spoof": len(val_spoof),
            "n_bonafide": len(val_bona),
            "eer": val_eer,
            "eer_ci95_boot": bootstrap_binary_metric_ci(val_spoof, val_bona, lambda a, b: compute_eer(a, b)[0], seed + 10, min(boot_iters, 1000)),
            "auroc": val_auroc,
            "auroc_ci95_boot": bootstrap_binary_metric_ci(val_spoof, val_bona, compute_auroc, seed + 11, min(boot_iters, 2000)),
            "fpr_at_val_thr": val_fpr_k / len(val_bona),
            "fpr_ci95_wilson": wilson_ci_95(val_fpr_k, len(val_bona)),
            "tpr_at_val_thr": val_tpr_k / len(val_spoof),
            "tpr_ci95_wilson": wilson_ci_95(val_tpr_k, len(val_spoof)),
            "preds": val_preds,
        },
        "eval_asvspoof_2019_la": res_asv_eval,
        "silence_stress_en_bonafide": {
            "baseline": en_base,
            "trim_minus_30db": en_trim,
            "center_crop_1_5s": en_crop,
            "delta_fpr_trim_30db": float(delta_fpr_trim),
            "delta_fpr_crop_1_5s": float(delta_fpr_crop),
            "gate_max_delta_fpr": gate_max_delta_fpr,
            "gate_pass_trim_30db": bool(gate_pass_trim),
            "gate_pass_crop_1_5s": bool(abs(delta_fpr_crop) < gate_max_delta_fpr),
        },
        "eval_indic_bonafide": indic_res,
        "eval_modern_ood": res_ood,
    }


def compare_runs_paired(res_a: dict[str, Any], res_b: dict[str, Any], label: str, seed: int, boot_iters: int) -> dict[str, Any]:
    """Compare two runs on paired evaluation predictions (paired bootstrap + exact McNemar)."""
    out: dict[str, Any] = {"pair": label}
    comparisons = [
        ("indic_bonafide", res_a["eval_indic_bonafide"]["preds"], res_b["eval_indic_bonafide"]["preds"], res_a["val_eer_threshold"], res_b["val_eer_threshold"]),
        ("en_trim_30db", res_a["silence_stress_en_bonafide"]["trim_minus_30db"]["preds"], res_b["silence_stress_en_bonafide"]["trim_minus_30db"]["preds"], res_a["val_eer_threshold"], res_b["val_eer_threshold"]),
        ("en_crop_1_5s", res_a["silence_stress_en_bonafide"]["center_crop_1_5s"]["preds"], res_b["silence_stress_en_bonafide"]["center_crop_1_5s"]["preds"], res_a["val_eer_threshold"], res_b["val_eer_threshold"]),
    ]
    for name, pa, pb, ta, tb in comparisons:
        ma = {x["clip_id"]: x["p_spoof"] for x in pa}
        mb = {x["clip_id"]: x["p_spoof"] for x in pb}
        ids = sorted(set(ma) & set(mb))
        deltas = [mb[i] - ma[i] for i in ids]
        fa = [1 if ma[i] > ta else 0 for i in ids]
        fb = [1 if mb[i] > tb else 0 for i in ids]
        out[name] = {
            "n": len(ids),
            "mean_delta_p_spoof": float(np.mean(deltas)),
            "delta_p_ci95_boot": bootstrap_mean_ci(deltas, seed, boot_iters),
            "delta_fpr": float(np.mean(fb) - np.mean(fa)),
            "mcnemar_p": exact_mcnemar_p(fa, fb),
            "flips_a1_b0": sum(1 for a, b in zip(fa, fb, strict=True) if a == 1 and b == 0),
            "flips_a0_b1": sum(1 for a, b in zip(fa, fb, strict=True) if a == 0 and b == 1),
        }
    return out


# ---------------------------------------------------------------------------
# Training loop for one recipe
# ---------------------------------------------------------------------------
def train_one_run(
    run_cfg: dict[str, Any],
    cfg: dict[str, Any],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    eval_sets: dict[str, list[dict[str, Any]]],
    device: torch.device,
    out_dir: Path,
    *,
    epochs_override: int | None,
    batch_size_override: int | None,
    num_workers_override: int | None,
    disable_codec_aug: bool,
) -> dict[str, Any]:
    run_id = run_cfg["id"]
    mode = run_cfg["mode"]
    seed = int(cfg["seed"])
    seed_everything(seed)

    tr_cfg = cfg["training"]
    epochs = int(epochs_override if epochs_override is not None else tr_cfg["epochs"])
    batch_size = int(batch_size_override if batch_size_override is not None else tr_cfg["batch_size"])
    num_workers = int(num_workers_override if num_workers_override is not None else tr_cfg["num_workers"])
    lr = float(tr_cfg["learning_rate"])
    wd = float(tr_cfg["weight_decay"])
    grad_clip = float(tr_cfg["grad_clip_norm"])
    boot_iters = int(cfg["evaluation"]["bootstrap_iters"])
    gate_max = float(cfg["evaluation"]["acceptance_gate_max_delta_fpr"])

    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"

    ds_train = PilotAudioDataset(train_records, mode, cfg["augmentations"], seed, disable_codec_aug=disable_codec_aug)
    dl_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = AASISTLModel(AASIST_L_CONFIG, sample_rate=TARGET_SR).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    weights = torch.tensor(tr_cfg["class_weights"], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(tr_cfg["min_lr"]))

    print(f"\n{'=' * 96}\n  RUN {run_id} (mode={mode}) | params={n_params:,} | device={device} | epochs={epochs} | bs={batch_size}\n{'=' * 96}")
    t_start = time.perf_counter()
    best_eer = 2.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        ds_train.set_epoch(ep)
        model.train()
        total_loss = 0.0
        n_seen = 0
        for bx, by in dl_train:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * int(by.size(0))
            n_seen += int(by.size(0))
        scheduler.step()

        # Quick val EER check using weighted_mean pooling
        model.eval()
        v_spoof, v_bona = [], []
        for vr in val_records:
            p = predict_waveform(model, load_mono_16k(REPO_ROOT / vr["path"]), device, "weighted_mean")
            (v_spoof if vr["label"] == "spoof" else v_bona).append(p)
        val_eer, val_thr = compute_eer(v_spoof, v_bona)
        val_auroc = compute_auroc(v_spoof, v_bona)
        ep_s = time.perf_counter() - ep_t0
        avg_loss = total_loss / max(1, n_seen)
        history.append({
            "epoch": ep,
            "train_loss": avg_loss,
            "val_eer_weighted_mean": val_eer,
            "val_auroc_weighted_mean": val_auroc,
            "val_thr": val_thr,
            "lr": float(scheduler.get_last_lr()[0]),
            "seconds": ep_s,
        })
        print(f"  ep {ep:>2}/{epochs} | loss={avg_loss:.4f} | val_EER={val_eer:.4f} | val_AUROC={val_auroc:.4f} | {ep_s:.1f}s")
        if val_eer is not None and val_eer <= best_eer:
            best_eer = val_eer
            best_epoch = ep
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_eer": val_eer, "val_thr": val_thr, "mode": mode, "seed": seed}, str(ckpt_path))

    train_elapsed_s = time.perf_counter() - t_start
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    evals_by_pool: dict[str, Any] = {}
    for pool_mode in cfg["evaluation"]["chunk_pooling_modes"]:
        evals_by_pool[pool_mode] = evaluate_model_all(
            model, val_records, eval_sets, device, pool_mode, seed, boot_iters, gate_max
        )

    res = {
        "run_id": run_id,
        "mode": mode,
        "seed": seed,
        "params": n_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_val_eer_during_train": best_eer,
        "train_elapsed_seconds": train_elapsed_s,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "history": history,
        "evaluations": evals_by_pool,
    }
    (run_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def _f(x: float | None, d: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def _ci(ci: list[float]) -> str:
    if any(math.isnan(v) for v in ci):
        return "[nan, nan]"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def print_ablation_tables(results: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 116}")
    print("  STAGE 0 PILOT — THREE-WAY ABLATION SUMMARY (both chunk pooling policies)")
    print(f"{'=' * 116}")
    hdr = (
        f"{'Run':<15} {'Pool':<13} {'ValThr':>6} {'ValEER':>6} {'ValAUC':>6} "
        f"{'EvalAUC':>7} {'IndFPR':>6} {'OODAUC':>6} {'OODFPR':>6} "
        f"{'EN_Base':>7} {'EN_Trim':>7} {'ΔTrim':>7} {'Gate':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        for pm in ("max", "weighted_mean"):
            ev = r["evaluations"][pm]
            ss = ev["silence_stress_en_bonafide"]
            gate = "PASS" if ss["gate_pass_trim_30db"] else "FAIL"
            print(
                f"{r['run_id']:<15} {pm:<13} {ev['val_eer_threshold']:>6.3f} "
                f"{_f(ev['asvspoof_val']['eer']):>6} {_f(ev['asvspoof_val']['auroc']):>6} "
                f"{_f(ev['eval_asvspoof_2019_la']['auroc']):>7} "
                f"{_f(ev['eval_indic_bonafide']['fpr_at_val_thr']):>6} "
                f"{_f(ev['eval_modern_ood']['auroc']):>6} {_f(ev['eval_modern_ood']['fpr_at_val_thr']):>6} "
                f"{_f(ss['baseline']['fpr_at_val_thr']):>7} {_f(ss['trim_minus_30db']['fpr_at_val_thr']):>7} "
                f"{ss['delta_fpr_trim_30db']:>+7.3f} {gate:>5}"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "tools/stage0_pilot_config.json")
    ap.add_argument("--data-manifest", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs/stage0_pilot")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--disable-codec-aug", action="store_true")
    ap.add_argument("--only-run", type=str, default=None)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    manifest_path = args.data_manifest or (REPO_ROOT / cfg["data"]["data_dir"] / "pilot_manifest.json")
    eval_manifest_path = REPO_ROOT / cfg["data"]["eval_manifest"]
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing pilot manifest: {manifest_path}. Run tools/prepare_asvspoof_pilot.py first.")
    if not eval_manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen eval manifest: {eval_manifest_path}")

    pman = json.loads(manifest_path.read_text())
    train_records = [r for r in pman["files"] if r["split"] == "train"]
    val_records = [r for r in pman["files"] if r["split"] == "val"]

    # Deterministic balanced subsampling when --max-train / --max-val are used (smoke test).
    rng = np.random.default_rng(int(cfg["seed"]))
    def _cap_balanced(recs: list[dict[str, Any]], cap: int | None) -> list[dict[str, Any]]:
        if cap is None or len(recs) <= cap:
            return recs
        bona = [r for r in recs if r["label"] == "bonafide"]
        spoof = [r for r in recs if r["label"] == "spoof"]
        rng.shuffle(bona)
        rng.shuffle(spoof)
        half = cap // 2
        return sorted(bona[:half] + spoof[: cap - half], key=lambda r: r["path"])

    train_records = _cap_balanced(train_records, args.max_train)
    val_records = _cap_balanced(val_records, args.max_val)
    eval_sets = load_eval_sets(eval_manifest_path)

    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    runs_to_do = [r for r in cfg["runs"] if args.only_run is None or r["id"] == args.only_run]
    results = []
    for run_cfg in runs_to_do:
        res = train_one_run(
            run_cfg, cfg, train_records, val_records, eval_sets, device, args.output_dir,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            num_workers_override=args.num_workers,
            disable_codec_aug=args.disable_codec_aug,
        )
        results.append(res)

    print_ablation_tables(results)

    # Paired comparisons across (a), (b), (c)
    paired_tests: dict[str, Any] = {}
    if len(results) >= 2:
        by_id = {r["run_id"]: r for r in results}
        pairs = [("a_baseline", "b_silence_aug"), ("a_baseline", "c_full_aug"), ("b_silence_aug", "c_full_aug")]
        for id1, id2 in pairs:
            if id1 in by_id and id2 in by_id:
                for pm in cfg["evaluation"]["chunk_pooling_modes"]:
                    key = f"{id1}_vs_{id2}__{pm}"
                    paired_tests[key] = compare_runs_paired(
                        by_id[id1]["evaluations"][pm],
                        by_id[id2]["evaluations"][pm],
                        key,
                        int(cfg["seed"]),
                        int(cfg["evaluation"]["bootstrap_iters"]),
                    )

    summary_out = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_cmd_line(["git", "rev-parse", "HEAD"]),
            "config_path": str(args.config),
            "config_sha256": sha256_file(args.config),
            "pilot_manifest_sha256": sha256_file(manifest_path),
            "eval_manifest_sha256": sha256_file(eval_manifest_path),
            "train_files_txt_sha256": pman.get("train_files_txt_sha256"),
            "val_files_txt_sha256": pman.get("val_files_txt_sha256"),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "ffmpeg_version": get_cmd_line(["ffmpeg", "-version"]),
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "seed": int(cfg["seed"]),
            "n_train_used": len(train_records),
            "n_val_used": len(val_records),
            "disable_codec_aug": bool(args.disable_codec_aug),
        },
        "runs": results,
        "paired_significance": paired_tests,
    }
    out_json = args.output_dir / "stage0_results.json"
    out_json.write_text(json.dumps(summary_out, indent=2) + "\n")
    print(f"\nWrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
