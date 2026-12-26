#!/usr/bin/env python3
"""
Stage 0.5 fast, resume-safe, multi-seed, multi-GPU trainer & profiler for AASIST-L.

Reuses model & core signal helpers from tools/export_aasist_onnx.py and
tools/train_aasist_pilot.py, and evaluation protocol from tools/stage05_eval.py.
Does NOT modify backend/app/, thresholds, or deployed models.

Features:
  - Verifies exact Stage 0 split hashes (train_files.txt & val_files.txt SHA-256).
  - Speed-ups without changing the science:
      1. RAM cache of decoded 16 kHz mono float32 waveforms (~320 MB for 5,000 clips).
      2. Multi-worker DataLoader (auto-tuned from CPU count) with persistent_workers.
      3. Offline codec cache (--build-codec-cache) for Opus 12/16/24/32k, MP3 32/64k,
         and AMR-NB 12.2k (if ffmpeg encoder is available). Eliminates inline ffmpeg
         subprocess bottlenecks (~123 s/epoch overhead in Stage 0 c_full_aug).
      4. Batched validation inference on val_union (3,000 items, bs=64 vs 1,000x bs=1).
      5. Optional FP16 AMP (--amp), gated behind --verify-amp 2-epoch equivalence test.
  - Profiling (--profile-only --profile-mode <mode>): breaks down epoch time into
    data/aug wait, H2D transfer, fwd/bwd/step, and val_union evaluation.
  - Strict resume safety: saves last.pt after every epoch, best.pt on val_union EER
    improvement, summary.json on completion, and atomically updates stage05_results.json
    after EVERY completed run.
  - Parallel T4 x2 support (--parallel-gpus): runs 1 job per visible GPU in strict
    priority order (A -> B -> C -> D) within --max-wall-hours.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import threading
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
from scipy import signal as scipy_signal
from torch.utils.data import DataLoader, Dataset

from tools.export_aasist_onnx import AASIST_L_CONFIG, AASISTLModel
from tools.stage05_eval import (
    ALL_POOL_MODES,
    build_val_union_items,
    evaluate_model_stage05,
    evaluate_val_union,
    load_eval_sets_v05,
    sha256_file,
)
from tools.train_aasist_pilot import (
    FIXED_LEN,
    HANN_FADE,
    MIN_SPEECH_LEN,
    TARGET_SR,
    get_cmd_line,
    hann_repeat_to_len,
    load_mono_16k,
    resample_roundtrip,
    seed_everything,
    trim_silence_db,
)


# ---------------------------------------------------------------------------
# Environment / ffmpeg codec detection & offline codec cache
# ---------------------------------------------------------------------------
def get_available_ffmpeg_encoders() -> set[str]:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return set()
    encs: set[str] = set()
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].startswith("A"):
            encs.add(parts[1])
    return encs


def resolve_codec_candidates(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split configured codec candidates into (available, unavailable)."""
    encs = get_available_ffmpeg_encoders()
    available: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    for c in cfg["augmentations"]["channel_and_acoustic"]["codec_candidates"]:
        if c["codec"] in encs:
            available.append(c)
        else:
            unavailable.append(c)
    return available, unavailable


def _encode_one_codec_job(args: tuple[str, str, str, str, str, int]) -> tuple[str, bool, str]:
    src_path_s, dst_path_s, codec, bitrate, ext, ar = args
    dst = Path(dst_path_s)
    if dst.is_file() and dst.stat().st_size > 44:
        return dst_path_s, True, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s05_codec_") as td:
        tp = Path(td)
        enc_p = tp / f"enc{ext}"
        out_p = tp / "out.wav"
        c1 = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", src_path_s, "-ac", "1", "-ar", str(ar),
            "-c:a", codec, "-b:a", bitrate, str(enc_p),
        ]
        c2 = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(enc_p), "-ac", "1", "-ar", str(TARGET_SR),
            "-c:a", "pcm_s16le", str(out_p),
        ]
        r1 = subprocess.run(c1, capture_output=True)
        if r1.returncode != 0:
            return dst_path_s, False, r1.stderr.decode("utf-8", errors="ignore")[:200]
        r2 = subprocess.run(c2, capture_output=True)
        if r2.returncode != 0:
            return dst_path_s, False, r2.stderr.decode("utf-8", errors="ignore")[:200]
        # Atomic move into cache path
        tmp_dst = dst.with_suffix(".tmp.wav")
        shutil.copyfile(out_p, tmp_dst)
        os.replace(tmp_dst, dst)
    return dst_path_s, True, "encoded"


def codec_cache_path(cache_dir: Path, codec_name: str, rel_path: str) -> Path:
    stem = Path(rel_path).stem
    label = Path(rel_path).parent.name
    return cache_dir / codec_name / f"{label}__{stem}.wav"


def build_offline_codec_cache(cfg: dict[str, Any], manifest_path: Path, cache_dir: Path, max_workers: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    pman = json.loads(manifest_path.read_text())
    train_recs = [r for r in pman["files"] if r["split"] == "train"]
    available, unavailable = resolve_codec_candidates(cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building offline codec cache in {cache_dir}")
    print(f"  Available codecs ({len(available)}): {[c['name'] for c in available]}")
    if unavailable:
        print(f"  Skipped unavailable codecs ({len(unavailable)}): {[c['name'] + ' (' + c['codec'] + ')' for c in unavailable]}")

    n_workers = max_workers or max(1, min(8, (os.cpu_count() or 2)))
    jobs: list[tuple[str, str, str, str, str, int]] = []
    for c in available:
        ar = int(c.get("ar", TARGET_SR))
        for r in train_recs:
            src = REPO_ROOT / r["path"]
            dst = codec_cache_path(cache_dir, c["name"], r["path"])
            jobs.append((str(src), str(dst), c["codec"], str(c["bitrate"]), c["ext"], ar))

    n_ok = 0
    n_fail = 0
    n_reused = 0
    errors: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, (dst_s, ok, status) in enumerate(ex.map(_encode_one_codec_job, jobs, chunksize=16), start=1):
            if ok:
                n_ok += 1
                if status == "cached":
                    n_reused += 1
            else:
                n_fail += 1
                if len(errors) < 10:
                    errors.append(f"{dst_s}: {status}")
            if i % 4000 == 0 or i == len(jobs):
                print(f"  Progress: {i}/{len(jobs)} (ok={n_ok}, reused={n_reused}, fail={n_fail})")

    elapsed_s = time.perf_counter() - t0
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_files_txt_sha256": pman.get("train_files_txt_sha256"),
        "available_codecs": available,
        "skipped_unavailable_codecs": unavailable,
        "n_train_clips": len(train_recs),
        "n_jobs": len(jobs),
        "n_ok": n_ok,
        "n_reused": n_reused,
        "n_fail": n_fail,
        "sample_errors": errors,
        "workers": n_workers,
        "elapsed_seconds": elapsed_s,
    }
    out_m = cache_dir / "cache_manifest.json"
    out_m.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Codec cache complete in {elapsed_s:.1f}s -> {out_m}")
    return manifest


# ---------------------------------------------------------------------------
# Fast cached dataset & augmentation
# ---------------------------------------------------------------------------
def load_waveforms_into_ram(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    cache: dict[str, np.ndarray] = {}
    total_bytes = 0
    for r in records:
        p = r["path"]
        wav = load_mono_16k(REPO_ROOT / p)
        cache[p] = wav
        total_bytes += wav.nbytes
    dt = time.perf_counter() - t0
    print(f"  RAM-cached {len(cache)} waveforms ({total_bytes / (1024 * 1024):.1f} MiB) in {dt:.2f}s")
    return cache


def augment_waveform_fast(
    wav: np.ndarray,
    mode: str,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
    *,
    rel_path: str = "",
    codec_cache_dir: Path | None = None,
    available_codecs: list[dict[str, Any]] | None = None,
    disable_codec_aug: bool = False,
) -> np.ndarray:
    """Symmetric waveform augmentation using offline codec cache when available.

    When mode == 'full_aug' and codec_cache_dir is provided, the codec-encoded
    source clip is selected BEFORE silence/gain/noise/SR augmentation to avoid
    per-sample ffmpeg subprocess overhead.
    """
    out = np.ascontiguousarray(wav, dtype=np.float32)
    if mode == "baseline":
        return hann_repeat_to_len(out, FIXED_LEN, HANN_FADE)

    # For full_aug with offline codec cache: swap in cached codec round-trip variant FIRST
    if mode == "full_aug" and (not disable_codec_aug) and codec_cache_dir is not None and available_codecs:
        ch = aug_cfg["channel_and_acoustic"]
        if rng.random() < float(ch["codec_prob"]):
            cinfo = available_codecs[int(rng.integers(0, len(available_codecs)))]
            cp = codec_cache_path(codec_cache_dir, cinfo["name"], rel_path)
            if cp.is_file():
                out = load_mono_16k(cp)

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
        # 4. Symmetric RMS gain normalization
        if rng.random() < float(ch["gain_prob"]):
            cur_rms = float(np.sqrt(np.mean(np.square(out, dtype=np.float64))))
            if cur_rms > 1e-6:
                tgt_rms = float(rng.uniform(*ch["target_rms_range"]))
                out = np.clip(out * (tgt_rms / cur_rms), -1.0, 1.0).astype(np.float32)

        # 5. Additive Gaussian/colored background noise
        if rng.random() < float(ch["noise_prob"]):
            sig_rms = float(np.sqrt(np.mean(np.square(out, dtype=np.float64))))
            if sig_rms > 1e-6:
                snr_db = float(rng.uniform(*ch["snr_db_range"]))
                noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                noise = rng.standard_normal(out.size).astype(np.float32)
                if rng.random() < 0.5:
                    b, a = scipy_signal.butter(2, float(rng.uniform(400.0, 3500.0)), btype="low", fs=TARGET_SR)
                    noise = scipy_signal.lfilter(b, a, noise).astype(np.float32)
                n_cur = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64)))) + 1e-9
                out = np.clip(out + noise * (noise_rms / n_cur), -1.0, 1.0).astype(np.float32)

        # 6. Sample-rate round-trip
        if rng.random() < float(ch["sr_roundtrip_prob"]):
            mid_sr = int(rng.choice(ch["sr_candidates"]))
            out = resample_roundtrip(out, mid_sr)

    # Final fit to 64,600 samples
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


AUGMENTATION_PROTOCOL = "shared_epoch_v1"


def check_augmentation_protocol(record: dict[str, Any], path: Path) -> None:
    if record.get("augmentation_protocol") != AUGMENTATION_PROTOCOL:
        raise ValueError(
            f"Incompatible augmentation protocol in {path}. Use a fresh --output-dir "
            "to keep legacy Stage 0.5 runs separate."
        )


class FastPilotDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        mode: str,
        aug_cfg: dict[str, Any],
        base_seed: int,
        *,
        wav_cache: dict[str, np.ndarray] | None = None,
        codec_cache_dir: Path | None = None,
        available_codecs: list[dict[str, Any]] | None = None,
        disable_codec_aug: bool = False,
    ) -> None:
        self.records = records
        self.mode = mode
        self.aug_cfg = aug_cfg
        self.base_seed = base_seed
        self.wav_cache = wav_cache
        self.codec_cache_dir = codec_cache_dir
        self.available_codecs = available_codecs or []
        self.disable_codec_aug = disable_codec_aug
        # Persistent workers retain their own dataset copies. Share the epoch
        # and update it only between fully consumed DataLoader iterations.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        rel_p = rec["path"]
        if self.wav_cache is not None and rel_p in self.wav_cache:
            wav = self.wav_cache[rel_p]
        else:
            wav = load_mono_16k(REPO_ROOT / rel_p)
        epoch = int(self._epoch.item())
        rng = np.random.default_rng(self.base_seed + epoch * 1_000_003 + idx * 7919)
        x = augment_waveform_fast(
            wav,
            self.mode,
            self.aug_cfg,
            rng,
            rel_path=rel_p,
            codec_cache_dir=self.codec_cache_dir,
            available_codecs=self.available_codecs,
            disable_codec_aug=self.disable_codec_aug,
        )
        return torch.from_numpy(x), int(rec["label_int"])


def resolve_num_workers(cfg_val: Any, device: torch.device) -> int:
    if isinstance(cfg_val, int):
        return max(0, cfg_val)
    cpus = os.cpu_count() or 2
    if device.type == "cuda":
        return max(2, min(8, cpus))
    return 0


def load_active_codec_cache(cfg: dict[str, Any], cache_dir: Path | None) -> tuple[Path | None, list[dict[str, Any]]]:
    if cache_dir is None:
        cache_dir = REPO_ROOT / cfg["data"]["codec_cache_dir"]
    mf = cache_dir / "cache_manifest.json"
    if not mf.is_file():
        return None, []
    info = json.loads(mf.read_text())
    avail = info.get("available_codecs", [])
    if not avail:
        return None, []
    return cache_dir, avail


def verify_stage0_hashes(pman: dict[str, Any], cfg: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    exp = cfg.get("expected_stage0_hashes", {})
    checks: dict[str, Any] = {}
    all_ok = True
    for k in ("train_files_txt_sha256", "val_files_txt_sha256"):
        if k not in exp:
            continue
        actual = pman.get(k)
        ok = actual == exp[k]
        checks[k] = {"expected": exp[k], "actual": actual, "match": ok}
        if not ok:
            all_ok = False
    if strict and not all_ok:
        raise RuntimeError(f"Stage 0 split hash mismatch! {json.dumps(checks, indent=2)}")
    return {"all_match": all_ok, "checks": checks}


# ---------------------------------------------------------------------------
# Profiler & AMP equivalence verification
# ---------------------------------------------------------------------------
def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_one_profiled_epoch(
    model: nn.Module,
    dl_train: DataLoader,
    ds_train: FastPilotDataset,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    val_union_cache: tuple[list[np.ndarray], list[str], list[str], list[str]],
    device: torch.device,
    *,
    epoch_idx: int,
    grad_clip: float,
    use_amp: bool,
    scaler: torch.amp.GradScaler | None,
    eval_batch_size: int,
) -> dict[str, Any]:
    ds_train.set_epoch(epoch_idx)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    amp_enabled = bool(use_amp and device.type == "cuda")
    data_wait_s = 0.0
    transfer_s = 0.0
    fwd_bwd_s = 0.0
    total_loss = 0.0
    n_seen = 0

    t_ep0 = time.perf_counter()
    it = iter(dl_train)
    while True:
        t0 = time.perf_counter()
        try:
            bx, by = next(it)
        except StopIteration:
            break
        t1 = time.perf_counter()
        data_wait_s += t1 - t0

        _sync_cuda(device)
        t2 = time.perf_counter()
        bx = bx.to(device, non_blocking=(device.type == "cuda"))
        by = by.to(device, non_blocking=(device.type == "cuda"))
        _sync_cuda(device)
        t3 = time.perf_counter()
        transfer_s += t3 - t2

        optimizer.zero_grad(set_to_none=True)
        if amp_enabled and scaler is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        _sync_cuda(device)
        t4 = time.perf_counter()
        fwd_bwd_s += t4 - t3

        total_loss += float(loss.item()) * int(by.size(0))
        n_seen += int(by.size(0))

    train_loop_s = time.perf_counter() - t_ep0
    t_val0 = time.perf_counter()
    vw, vl, vv, _ = val_union_cache
    val_res = evaluate_val_union(model, vw, vl, vv, device, pool_modes=ALL_POOL_MODES, batch_size=eval_batch_size, use_amp=amp_enabled)
    _sync_cuda(device)
    val_eval_s = time.perf_counter() - t_val0
    total_ep_s = time.perf_counter() - t_ep0

    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    return {
        "epoch": epoch_idx,
        "train_loss": total_loss / max(1, n_seen),
        "val_union_selected_pool": val_res["selected_pool_mode"],
        "val_union_eer": val_res["selected_eer"],
        "val_union_auroc": val_res["selected_auroc"],
        "val_union_thr": val_res["selected_threshold"],
        "timing": {
            "data_and_aug_wait_s": data_wait_s,
            "h2d_transfer_s": transfer_s,
            "fwd_bwd_step_s": fwd_bwd_s,
            "train_loop_total_s": train_loop_s,
            "val_union_eval_s": val_eval_s,
            "total_epoch_s": total_ep_s,
        },
        "peak_gpu_mem_mb": peak_mb,
        "n_train": n_seen,
        "n_val_union": len(vw),
    }


def run_profile_only(
    cfg: dict[str, Any],
    mode: str,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    device: torch.device,
    out_dir: Path,
    *,
    num_workers: int,
    use_amp: bool,
    disable_codec_aug: bool,
) -> dict[str, Any]:
    seed_everything(42)
    tr_cfg = cfg["training"]
    bs = int(tr_cfg["batch_size"])
    eval_bs = int(tr_cfg["eval_batch_size"])

    train_wav_cache = load_waveforms_into_ram(train_records) if tr_cfg.get("cache_waveforms_in_ram", True) else None
    val_wav_cache = load_waveforms_into_ram(val_records) if tr_cfg.get("cache_waveforms_in_ram", True) else None
    val_union_cache = build_val_union_items(val_records, val_wav_cache, cfg["selection_protocol"]["val_union_variants"])
    codec_dir, avail_codecs = load_active_codec_cache(cfg, None)

    ds = FastPilotDataset(
        train_records, mode, cfg["augmentations"], 42,
        wav_cache=train_wav_cache,
        codec_cache_dir=codec_dir,
        available_codecs=avail_codecs,
        disable_codec_aug=disable_codec_aug,
    )
    dl = DataLoader(
        ds, batch_size=bs, shuffle=True, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=(num_workers > 0),
    )
    model = AASISTLModel(AASIST_L_CONFIG, sample_rate=TARGET_SR).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(tr_cfg["class_weights"], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["learning_rate"]), weight_decay=float(tr_cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    print(f"\nProfiling 1 epoch | mode={mode} | device={device} | workers={num_workers} | amp={use_amp} | codec_cache={bool(codec_dir)}")
    prof = run_one_profiled_epoch(
        model, dl, ds, criterion, optimizer, val_union_cache, device,
        epoch_idx=1, grad_clip=float(tr_cfg["grad_clip_norm"]),
        use_amp=use_amp, scaler=scaler, eval_batch_size=eval_bs,
    )
    prof.update({
        "mode": mode,
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "num_workers": num_workers,
        "use_amp": use_amp,
        "codec_cache_used": bool(codec_dir and mode == "full_aug" and not disable_codec_aug),
        "n_available_codecs": len(avail_codecs),
        "ram_cache_used": train_wav_cache is not None,
    })
    out_p = out_dir / f"profile_{mode}_amp{int(use_amp)}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(prof, indent=2) + "\n")
    t = prof["timing"]
    print(
        f"  total={t['total_epoch_s']:.1f}s | data_wait={t['data_and_aug_wait_s']:.1f}s | "
        f"h2d={t['h2d_transfer_s']:.1f}s | fwd_bwd={t['fwd_bwd_step_s']:.1f}s | "
        f"val_union={t['val_union_eval_s']:.1f}s | peak_mem={prof['peak_gpu_mem_mb']:.0f}MB"
    )
    print(f"Wrote {out_p}")
    return prof


def run_verify_amp(
    cfg: dict[str, Any],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    device: torch.device,
    out_dir: Path,
    *,
    num_workers: int,
) -> dict[str, Any]:
    if device.type != "cuda":
        res = {
            "skipped": True,
            "reason": "CUDA device unavailable; AMP verification requires CUDA.",
            "amp_recommended_safe": False,
            "speedup_ratio": 1.0,
            "final_loss_abs_diff": float("nan"),
            "final_val_union_eer_abs_diff": float("nan"),
        }
        out_p = out_dir / "amp_verification.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        return res

    tr_cfg = cfg["training"]
    bs = int(tr_cfg["batch_size"])
    eval_bs = int(tr_cfg["eval_batch_size"])
    train_wav_cache = load_waveforms_into_ram(train_records)
    val_wav_cache = load_waveforms_into_ram(val_records)
    val_union_cache = build_val_union_items(val_records, val_wav_cache, cfg["selection_protocol"]["val_union_variants"])

    def _run_2ep(use_amp: bool) -> list[dict[str, Any]]:
        seed_everything(42)
        ds = FastPilotDataset(train_records, "silence_aug", cfg["augmentations"], 42, wav_cache=train_wav_cache)
        gen = torch.Generator().manual_seed(42)
        dl = DataLoader(
            ds, batch_size=bs, shuffle=True, generator=gen,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )
        model = AASISTLModel(AASIST_L_CONFIG, sample_rate=TARGET_SR).to(device)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(tr_cfg["class_weights"], dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["learning_rate"]), weight_decay=float(tr_cfg["weight_decay"]))
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        eps = []
        for ep in (1, 2):
            eps.append(run_one_profiled_epoch(
                model, dl, ds, criterion, optimizer, val_union_cache, device,
                epoch_idx=ep, grad_clip=float(tr_cfg["grad_clip_norm"]),
                use_amp=use_amp, scaler=scaler, eval_batch_size=eval_bs,
            ))
        return eps

    print("\n=== AMP 2-epoch equivalence check (b_silence_aug, seed=42) ===")
    print("  [1/2] FP32 ...")
    fp32 = _run_2ep(False)
    print("  [2/2] FP16 AMP ...")
    fp16 = _run_2ep(True)

    loss_diffs = [abs(a["train_loss"] - b["train_loss"]) for a, b in zip(fp32, fp16, strict=True)]
    eer_diffs = [abs(a["val_union_eer"] - b["val_union_eer"]) for a, b in zip(fp32, fp16, strict=True)]
    t32 = sum(e["timing"]["total_epoch_s"] for e in fp32)
    t16 = sum(e["timing"]["total_epoch_s"] for e in fp16)
    finite_ok = all(math.isfinite(e["train_loss"]) and math.isfinite(e["val_union_eer"]) for e in fp16)
    loss_tol = float(tr_cfg.get("amp_verify_loss_tol", 0.05))
    eer_tol = float(tr_cfg.get("amp_verify_eer_tol", 0.015))
    safe = bool(finite_ok and max(loss_diffs) <= loss_tol and max(eer_diffs) <= eer_tol)

    res = {
        "skipped": False,
        "cuda_device": torch.cuda.get_device_name(device),
        "fp32_epochs": fp32,
        "fp16_epochs": fp16,
        "fp32_total_s": t32,
        "fp16_total_s": t16,
        "speedup_ratio": (t32 / t16) if t16 > 0 else 1.0,
        "loss_abs_diffs": loss_diffs,
        "eer_abs_diffs": eer_diffs,
        "final_loss_abs_diff": loss_diffs[-1],
        "final_val_union_eer_abs_diff": eer_diffs[-1],
        "loss_tol": loss_tol,
        "eer_tol": eer_tol,
        "finite_ok": finite_ok,
        "amp_recommended_safe": safe,
    }
    out_p = out_dir / "amp_verification.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"  speedup={res['speedup_ratio']:.2f}x | loss_diffs={[round(x, 4) for x in loss_diffs]} | eer_diffs={[round(x, 4) for x in eer_diffs]} | safe={safe}")
    print(f"Wrote {out_p}")
    return res


# ---------------------------------------------------------------------------
# Resume-safe single-run trainer
# ---------------------------------------------------------------------------
def train_single_job(
    job: dict[str, Any],
    cfg: dict[str, Any],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    eval_sets: dict[str, list[dict[str, Any]]],
    device: torch.device,
    out_dir: Path,
    *,
    train_wav_cache: dict[str, np.ndarray] | None,
    val_union_cache: tuple[list[np.ndarray], list[str], list[str], list[str]],
    codec_cache_dir: Path | None,
    available_codecs: list[dict[str, Any]],
    num_workers: int,
    use_amp: bool,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    disable_codec_aug: bool = False,
) -> dict[str, Any]:
    run_id = job["id"]
    mode = job["mode"]
    recipe = job["recipe"]
    seed = int(job["seed"])
    epochs = int(epochs_override if epochs_override is not None else job["epochs"])
    tr_cfg = cfg["training"]
    batch_size = int(batch_size_override if batch_size_override is not None else tr_cfg["batch_size"])
    eval_bs = int(tr_cfg["eval_batch_size"])
    grad_clip = float(tr_cfg["grad_clip_norm"])
    amp_enabled = bool(use_amp and device.type == "cuda")

    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"

    if summary_path.is_file():
        existing = json.loads(summary_path.read_text())
        if existing.get("completed") and int(existing.get("epochs", -1)) == epochs:
            print(f"[SKIP] {run_id} already completed (best_ep={existing.get('best_epoch')}, best_val_union_eer={existing.get('best_val_union_eer'):.4f})")
            return existing

    seed_everything(seed)
    ds_train = FastPilotDataset(
        train_records, mode, cfg["augmentations"], seed,
        wav_cache=train_wav_cache,
        codec_cache_dir=codec_cache_dir,
        available_codecs=available_codecs,
        disable_codec_aug=disable_codec_aug,
    )
    dl_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    model = AASISTLModel(AASIST_L_CONFIG, sample_rate=TARGET_SR).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    weights = torch.tensor(tr_cfg["class_weights"], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["learning_rate"]), weight_decay=float(tr_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(tr_cfg["min_lr"]))
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    start_epoch = 1
    best_eer = 2.0
    best_auroc = -1.0
    best_epoch = 0
    best_pool = "weighted_mean"
    history: list[dict[str, Any]] = []
    elapsed_prior = 0.0

    if last_path.is_file():
        ckpt = torch.load(str(last_path), map_location=device, weights_only=True)
        check_augmentation_protocol(ckpt, last_path)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_eer = float(ckpt["best_eer"])
        best_auroc = float(ckpt.get("best_auroc", -1.0))
        best_epoch = int(ckpt["best_epoch"])
        best_pool = str(ckpt.get("best_pool", "weighted_mean"))
        history = list(ckpt.get("history", []))
        elapsed_prior = float(ckpt.get("elapsed_seconds", 0.0))
        print(f"[RESUME] {run_id} from epoch {start_epoch}/{epochs} (best_ep={best_epoch}, best_val_union_eer={best_eer:.4f})")

    print(
        f"\n{'=' * 96}\n  RUN {run_id} (recipe={recipe}, mode={mode}, seed={seed}, prio={job.get('priority','?')}) "
        f"| device={device} | epochs={epochs} | bs={batch_size} | workers={num_workers} | amp={amp_enabled} "
        f"| codec_cache={bool(codec_cache_dir and mode == 'full_aug' and not disable_codec_aug)}\n{'=' * 96}"
    )
    t_run0 = time.perf_counter()
    vw, vl, vv, _ = val_union_cache

    for ep in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        ds_train.set_epoch(ep)
        model.train()
        total_loss = 0.0
        n_seen = 0
        for bx, by in dl_train:
            bx = bx.to(device, non_blocking=(device.type == "cuda"))
            by = by.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            if amp_enabled and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(bx)
                    loss = criterion(logits, by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += float(loss.item()) * int(by.size(0))
            n_seen += int(by.size(0))
        scheduler.step()

        val_res = evaluate_val_union(model, vw, vl, vv, device, pool_modes=ALL_POOL_MODES, batch_size=eval_bs, use_amp=amp_enabled)
        ep_s = time.perf_counter() - ep_t0
        avg_loss = total_loss / max(1, n_seen)
        sel_eer = float(val_res["selected_eer"]) if val_res["selected_eer"] is not None else 2.0
        sel_auc = float(val_res["selected_auroc"]) if val_res["selected_auroc"] is not None else -1.0
        sel_pm = str(val_res["selected_pool_mode"])
        sel_thr = float(val_res["selected_threshold"])
        clean_eer_wm = val_res["by_pool"]["weighted_mean"]["by_variant"].get("clean", {}).get("eer")

        history.append({
            "epoch": ep,
            "train_loss": avg_loss,
            "val_union_eer": sel_eer,
            "val_union_auroc": sel_auc,
            "val_union_pool": sel_pm,
            "val_union_thr": sel_thr,
            "val_clean_eer_weighted_mean": clean_eer_wm,
            "val_union_by_pool": {
                pm: {
                    "eer": val_res["by_pool"][pm]["eer"],
                    "auroc": val_res["by_pool"][pm]["auroc"],
                    "thr": val_res["by_pool"][pm]["threshold"],
                }
                for pm in ALL_POOL_MODES
            },
            "lr": float(scheduler.get_last_lr()[0]),
            "seconds": ep_s,
        })

        improved = (sel_eer < best_eer) or (sel_eer == best_eer and sel_auc > best_auroc)
        if improved or best_epoch == 0:
            best_eer = sel_eer
            best_auroc = sel_auc
            best_epoch = ep
            best_pool = sel_pm
            torch.save({
                "augmentation_protocol": AUGMENTATION_PROTOCOL,
                "model_state_dict": model.state_dict(),
                "epoch": ep,
                "val_union_eer": sel_eer,
                "val_union_auroc": sel_auc,
                "val_union_pool": sel_pm,
                "val_union_thr": sel_thr,
                "mode": mode,
                "recipe": recipe,
                "seed": seed,
                "epochs": epochs,
            }, str(best_path))

        # Save resume checkpoint atomically every epoch
        elapsed_now = elapsed_prior + (time.perf_counter() - t_run0)
        tmp_last = last_path.with_suffix(".tmp.pt")
        torch.save({
            "augmentation_protocol": AUGMENTATION_PROTOCOL,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "epoch": ep,
            "best_eer": best_eer,
            "best_auroc": best_auroc,
            "best_epoch": best_epoch,
            "best_pool": best_pool,
            "history": history,
            "elapsed_seconds": elapsed_now,
        }, str(tmp_last))
        os.replace(tmp_last, last_path)

        mark = " *BEST*" if improved else ""
        print(
            f"  [{run_id}] ep {ep:>2}/{epochs} | loss={avg_loss:.4f} | "
            f"union_EER={sel_eer:.4f}({sel_pm[:4]}) | clean_EER={clean_eer_wm:.4f} | "
            f"thr={sel_thr:.3f} | {ep_s:.1f}s{mark}",
            flush=True,
        )

    train_elapsed_s = elapsed_prior + (time.perf_counter() - t_run0)
    # Full Stage 0.5 evaluation strictly on best.pt (selected by val_union only)
    best_ckpt = torch.load(str(best_path), map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    eval_res = evaluate_model_stage05(
        model, val_records, val_union_cache, eval_sets, device, cfg,
        seed=seed, batch_size=eval_bs, use_amp=amp_enabled,
    )

    res = {
        "completed": True,
        "augmentation_protocol": AUGMENTATION_PROTOCOL,
        "run_id": run_id,
        "recipe": recipe,
        "mode": mode,
        "priority": job.get("priority", "?"),
        "seed": seed,
        "params": n_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "use_amp": amp_enabled,
        "codec_cache_used": bool(codec_cache_dir and mode == "full_aug" and not disable_codec_aug),
        "codec_cache_applied_before_waveform_aug": bool(codec_cache_dir and mode == "full_aug" and not disable_codec_aug),
        "n_available_codecs": len(available_codecs) if mode == "full_aug" else 0,
        "best_epoch": best_epoch,
        "best_val_union_eer": best_eer,
        "best_val_union_auroc": best_auroc,
        "best_val_union_pool": best_pool,
        "train_elapsed_seconds": train_elapsed_s,
        "mean_epoch_seconds": float(np.mean([h["seconds"] for h in history])) if history else 0.0,
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "checkpoint_path": str(best_path),
        "checkpoint_sha256": sha256_file(best_path),
        "history": history,
        "stage05_eval": eval_res,
    }
    tmp_sum = summary_path.with_suffix(".tmp.json")
    tmp_sum.write_text(json.dumps(res, indent=2) + "\n")
    os.replace(tmp_sum, summary_path)

    sel_pm = eval_res["selected_pool_mode"]
    ev = eval_res["evaluations_by_pool"][sel_pm]
    ss = ev["silence_stress_en_bonafide"]
    print(
        f"[DONE] {run_id} | best_ep={best_epoch}/{epochs} | sel_pool={sel_pm} | thr={ev['threshold']:.3f} | "
        f"evalAUC={ev['eval_asvspoof_2019_la']['auroc']:.3f} | "
        f"dTrim={ss['gate_trim_30db']['delta_fpr_signed']:+.3f}({'PASS' if ss['gate_trim_30db']['gate_pass_point'] else 'FAIL'}) | "
        f"dCrop={ss['gate_crop_1_5s']['delta_fpr_signed']:+.3f}({'PASS' if ss['gate_crop_1_5s']['gate_pass_point'] else 'FAIL'}) | "
        f"total={train_elapsed_s / 60:.1f} min",
        flush=True,
    )
    return res


def merge_stage05_results(
    out_dir: Path,
    cfg: dict[str, Any],
    manifest_path: Path,
    hash_check: dict[str, Any],
    eval_manifest_path: Path,
    *,
    use_amp: bool,
    disable_codec_aug: bool,
    n_train: int,
    n_val: int,
) -> Path:
    runs: list[dict[str, Any]] = []
    for job in cfg["experiment_queue"]:
        sp = out_dir / job["id"] / "summary.json"
        if sp.is_file():
            data = json.loads(sp.read_text())
            if data.get("completed"):
                runs.append(data)
    # Include any custom/extra run dirs present (e.g. smoke tests)
    seen = {r["run_id"] for r in runs}
    for sp in sorted(out_dir.glob("*/summary.json")):
        data = json.loads(sp.read_text())
        if data.get("completed") and data.get("run_id") not in seen:
            runs.append(data)

    payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_cmd_line(["git", "rev-parse", "HEAD"]),
            "config_path": "tools/stage05_config.json",
            "config_sha256": sha256_file(REPO_ROOT / "tools/stage05_config.json"),
            "pilot_manifest_sha256": sha256_file(manifest_path),
            "eval_manifest_sha256": sha256_file(eval_manifest_path),
            "stage0_hash_verification": hash_check,
            "selection_protocol": cfg["selection_protocol"],
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "ffmpeg_version": get_cmd_line(["ffmpeg", "-version"]),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "n_train_used": n_train,
            "n_val_used": n_val,
            "use_amp": use_amp,
            "disable_codec_aug": disable_codec_aug,
            "total_completed_runs": len(runs),
            "total_gpu_hours": sum(r.get("train_elapsed_seconds", 0.0) for r in runs) / 3600.0,
        },
        "runs": runs,
    }
    out_p = out_dir / "stage05_results.json"
    tmp_p = out_p.with_suffix(".tmp.json")
    tmp_p.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp_p, out_p)
    return out_p


def run_parallel_gpu_queue(
    jobs: list[dict[str, Any]],
    args: argparse.Namespace,
    cfg: dict[str, Any],
    manifest_path: Path,
    hash_check: dict[str, Any],
    eval_manifest_path: Path,
    n_train: int,
    n_val: int,
) -> int:
    n_gpus = torch.cuda.device_count()
    pending = [j for j in jobs if not (args.output_dir / j["id"] / "summary.json").is_file()]
    print(f"Parallel GPU orchestrator: {n_gpus} GPUs | {len(jobs) - len(pending)} already done | {len(pending)} pending")

    t0 = time.perf_counter()
    max_s = float(args.max_wall_hours) * 3600.0
    lock = threading.Lock()
    failed: list[str] = []

    def _worker(gpu_idx: int) -> None:
        while True:
            if (time.perf_counter() - t0) >= max_s:
                print(f"[GPU {gpu_idx}] Wall-time budget ({args.max_wall_hours}h) reached; stopping cleanly.", flush=True)
                return
            with lock:
                if not pending:
                    return
                job = pending.pop(0)
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--config", str(args.config),
                "--data-manifest", str(manifest_path),
                "--output-dir", str(args.output_dir),
                "--device", "cuda:0",
                "--only-job", job["id"],
            ]
            if args.amp:
                cmd.append("--amp")
            if args.disable_codec_aug:
                cmd.append("--disable-codec-aug")
            if args.epochs is not None:
                cmd.extend(["--epochs", str(args.epochs)])
            if args.batch_size is not None:
                cmd.extend(["--batch-size", str(args.batch_size)])
            if args.num_workers is not None:
                cmd.extend(["--num-workers", str(args.num_workers)])
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            print(f"[GPU {gpu_idx}] Launching {job['id']} ...", flush=True)
            rc = subprocess.run(cmd, env=env).returncode
            with lock:
                merge_stage05_results(
                    args.output_dir, cfg, manifest_path, hash_check, eval_manifest_path,
                    use_amp=bool(args.amp), disable_codec_aug=bool(args.disable_codec_aug),
                    n_train=n_train, n_val=n_val,
                )
                if rc != 0:
                    print(f"[GPU {gpu_idx}] FAILED {job['id']} (exit={rc})", flush=True)
                    failed.append(job["id"])

    threads = [threading.Thread(target=_worker, args=(g,), daemon=False) for g in range(n_gpus)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    out_p = merge_stage05_results(
        args.output_dir, cfg, manifest_path, hash_check, eval_manifest_path,
        use_amp=bool(args.amp), disable_codec_aug=bool(args.disable_codec_aug),
        n_train=n_train, n_val=n_val,
    )
    print(f"Merged results -> {out_p} (failed={failed})")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 0.5 AASIST-L fast multi-seed trainer & profiler.")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "tools/stage05_config.json")
    ap.add_argument("--data-manifest", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs/stage05")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--priorities", type=str, default="A,B,C,D")
    ap.add_argument("--only-job", type=str, default=None)
    ap.add_argument("--parallel-gpus", action="store_true")
    ap.add_argument("--max-wall-hours", type=float, default=8.5)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--disable-codec-aug", action="store_true")
    ap.add_argument("--strict-hashes", action="store_true")
    ap.add_argument("--build-codec-cache", action="store_true")
    ap.add_argument("--codec-cache-dir", type=Path, default=None)
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--profile-mode", type=str, default="silence_aug", choices=["baseline", "silence_aug", "full_aug"])
    ap.add_argument("--verify-amp", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    manifest_path = args.data_manifest or (REPO_ROOT / cfg["data"]["data_dir"] / "pilot_manifest.json")
    eval_manifest_path = REPO_ROOT / cfg["data"]["eval_manifest"]
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing pilot manifest: {manifest_path}. Run tools/prepare_asvspoof_pilot.py first.")

    if args.build_codec_cache:
        cdir = args.codec_cache_dir or (REPO_ROOT / cfg["data"]["codec_cache_dir"])
        build_offline_codec_cache(cfg, manifest_path, cdir)
        return 0

    pman = json.loads(manifest_path.read_text())
    hash_check = verify_stage0_hashes(pman, cfg, strict=args.strict_hashes)
    if hash_check["all_match"]:
        print("Stage 0 split hash verification: EXACT MATCH")
    else:
        print("WARNING: Stage 0 split hash check mismatch:", json.dumps(hash_check["checks"], indent=2))

    train_records = [r for r in pman["files"] if r["split"] == "train"]
    val_records = [r for r in pman["files"] if r["split"] == "val"]

    # Balanced subsampling only when --max-train / --max-val are used (smoke tests)
    rng = np.random.default_rng(42)
    def _cap(recs: list[dict[str, Any]], cap: int | None) -> list[dict[str, Any]]:
        if cap is None or len(recs) <= cap:
            return recs
        b = [r for r in recs if r["label"] == "bonafide"]
        s = [r for r in recs if r["label"] == "spoof"]
        rng.shuffle(b)
        rng.shuffle(s)
        h = cap // 2
        return sorted(b[:h] + s[: cap - h], key=lambda r: r["path"])

    train_records = _cap(train_records, args.max_train)
    val_records = _cap(val_records, args.max_val)

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    num_workers = int(args.num_workers) if args.num_workers is not None else resolve_num_workers(cfg["training"].get("num_workers", "auto"), device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.profile_only:
        run_profile_only(
            cfg, args.profile_mode, train_records, val_records, device, args.output_dir,
            num_workers=num_workers, use_amp=bool(args.amp), disable_codec_aug=bool(args.disable_codec_aug),
        )
        return 0

    if args.verify_amp:
        run_verify_amp(cfg, train_records, val_records, device, args.output_dir, num_workers=num_workers)
        return 0

    # The parallel queue skips existing summaries, and the merger includes
    # extra jobs. Validate the entire output directory before either happens.
    for summary in args.output_dir.glob("*/summary.json"):
        check_augmentation_protocol(json.loads(summary.read_text()), summary)

    prio_set = {p.strip().upper() for p in args.priorities.split(",") if p.strip()}
    jobs = [
        j for j in cfg["experiment_queue"]
        if (args.only_job is not None and j["id"] == args.only_job)
        or (args.only_job is None and str(j.get("priority", "")).upper() in prio_set)
    ]
    if not jobs:
        print("No matching jobs selected.")
        return 0

    if args.parallel_gpus and args.only_job is None and device.type == "cuda" and torch.cuda.device_count() >= 2:
        return run_parallel_gpu_queue(jobs, args, cfg, manifest_path, hash_check, eval_manifest_path, len(train_records), len(val_records))

    # Sequential execution (single GPU, CPU, or worker subprocess)
    eval_sets = load_eval_sets_v05(eval_manifest_path)
    use_ram = bool(cfg["training"].get("cache_waveforms_in_ram", True))
    train_wav_cache = load_waveforms_into_ram(train_records) if use_ram else None
    val_wav_cache = load_waveforms_into_ram(val_records) if use_ram else None
    val_union_cache = build_val_union_items(val_records, val_wav_cache, cfg["selection_protocol"]["val_union_variants"])
    codec_dir, avail_codecs = load_active_codec_cache(cfg, args.codec_cache_dir)

    t0 = time.perf_counter()
    max_s = float(args.max_wall_hours) * 3600.0
    for job in jobs:
        if (time.perf_counter() - t0) >= max_s:
            print(f"Wall-time budget ({args.max_wall_hours}h) reached; stopping cleanly before {job['id']}.")
            break
        train_single_job(
            job, cfg, train_records, val_records, eval_sets, device, args.output_dir,
            train_wav_cache=train_wav_cache,
            val_union_cache=val_union_cache,
            codec_cache_dir=codec_dir,
            available_codecs=avail_codecs,
            num_workers=num_workers,
            use_amp=bool(args.amp),
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            disable_codec_aug=bool(args.disable_codec_aug),
        )
        # Update merged stage05_results.json after EVERY run (only when not a parallel worker)
        if args.only_job is None:
            merge_stage05_results(
                args.output_dir, cfg, manifest_path, hash_check, eval_manifest_path,
                use_amp=bool(args.amp), disable_codec_aug=bool(args.disable_codec_aug),
                n_train=len(train_records), n_val=len(val_records),
            )

    if args.only_job is None:
        out_p = merge_stage05_results(
            args.output_dir, cfg, manifest_path, hash_check, eval_manifest_path,
            use_amp=bool(args.amp), disable_codec_aug=bool(args.disable_codec_aug),
            n_train=len(train_records), n_val=len(val_records),
        )
        print(f"\nMerged results -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
