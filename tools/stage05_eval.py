#!/usr/bin/env python3
"""
Stage 0.5 evaluation protocol module & Stage 0 checkpoint re-evaluator.

Fixes all protocol flaws identified in Stage 0:
  1. One-sided silence gate: FAIL only if FPR(perturbed) - FPR(clean) > 0.05 (5 pp).
     Always reports the signed delta, paired bootstrap 95% CI, exact McNemar p-value,
     AND the gate decision at the 95% upper confidence bound (UCB).
  2. Strict validation-only model/pooling/threshold selection (NEVER touches eval_data/):
     Builds val_union from the existing 500+500 ASVspoof val clips containing:
       - clean clips (1000)
       - silence-trimmed copies (-30 dB, min_keep=1.0 s) (1000)
       - seeded jittered-center 1.5 s crops (1000)
     Selects pooling mode in [max, weighted_mean, top2_mean] and decision threshold
     by the pre-declared rule: minimize EER on val_union.
  3. Adds missing evaluation metrics with 95% CIs (bootstrap / Wilson):
       - TPR @ FPR=5% and TPR @ FPR=10% on eval40 and modern_ood
       - Per-attack TPR on eval40 (A08-A18)
       - Indic bonafide per-language FPR (hi, ta, te)

CLI usage (re-evaluate existing Stage 0 checkpoints like-for-like):
    ./.venv/bin/python tools/stage05_eval.py \
        --config tools/stage05_config.json \
        --stage0-results runs/stage0_archive/runs/stage0_pilot/stage0_results.json \
        --checkpoint a_baseline=runs/stage0_archive/runs/stage0_pilot/a_baseline/best.pt \
        --checkpoint b_silence_aug=runs/stage0_archive/runs/stage0_pilot/b_silence_aug/best.pt \
        --checkpoint c_full_aug=runs/stage0_archive/runs/stage0_pilot/c_full_aug/best.pt \
        --device cpu --output runs/stage05/stage0_reeval_local.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from scipy import stats as scipy_stats

from tools.export_aasist_onnx import AASIST_L_CONFIG, AASISTLModel
from tools.train_aasist_pilot import (
    FIXED_LEN,
    HANN_FADE,
    TARGET_SR,
    WILSON_Z,
    compute_auroc,
    compute_eer,
    exact_mcnemar_p,
    hann_repeat_to_len,
    load_mono_16k,
    sigmoid,
    slice_chunks_with_weights,
    trim_silence_db,
    wilson_ci_95,
)

ALL_POOL_MODES: tuple[str, ...] = ("max", "weighted_mean", "top2_mean")
POOL_TIE_PREF: dict[str, int] = {"weighted_mean": 0, "top2_mean": 1, "max": 2}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pooling & fast batched inference
# ---------------------------------------------------------------------------
def pool_chunk_probs(probs: list[float], weights: list[int], pool_mode: str) -> float:
    if not probs:
        return 0.5
    if pool_mode == "max":
        return float(max(probs))
    if pool_mode == "weighted_mean":
        ws = np.asarray([max(1, w) for w in weights], dtype=np.float64)
        return float(np.sum(np.asarray(probs, dtype=np.float64) * ws) / np.sum(ws))
    if pool_mode == "top2_mean":
        if len(probs) == 1:
            return float(probs[0])
        top2 = sorted(probs, reverse=True)[:2]
        return float(0.5 * (top2[0] + top2[1]))
    raise ValueError(f"Unknown pool_mode: {pool_mode}")


@torch.no_grad()
def predict_chunk_probs_batch(
    model: nn.Module,
    waveforms: list[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
    use_amp: bool = False,
) -> list[tuple[list[float], list[int]]]:
    """Compute per-chunk spoof probabilities & sample weights for many waveforms in batches."""
    model.eval()
    flat_chunks: list[np.ndarray] = []
    meta: list[tuple[int, int, list[int]]] = []
    for wav in waveforms:
        chunks = slice_chunks_with_weights(wav, FIXED_LEN, HANN_FADE)
        start = len(flat_chunks)
        ws: list[int] = []
        for c, w in chunks:
            flat_chunks.append(c)
            ws.append(int(w))
        meta.append((start, len(chunks), ws))

    if not flat_chunks:
        return []

    all_probs: list[float] = []
    amp_enabled = bool(use_amp and device.type == "cuda")
    for i in range(0, len(flat_chunks), batch_size):
        batch_np = np.stack(flat_chunks[i : i + batch_size], axis=0)
        bx = torch.from_numpy(batch_np).to(device, non_blocking=(device.type == "cuda"))
        if amp_enabled:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(bx)
        else:
            logits = model(bx)
        logits_np = logits.float().detach().cpu().numpy().astype(np.float64)
        for row in logits_np:
            all_probs.append(sigmoid(float(row[0] - row[1])))

    out: list[tuple[list[float], list[int]]] = []
    for start, count, ws in meta:
        out.append((all_probs[start : start + count], ws))
    return out


def pool_all_modes(
    chunk_results: list[tuple[list[float], list[int]]],
    pool_modes: tuple[str, ...] = ALL_POOL_MODES,
) -> dict[str, list[float]]:
    return {
        pm: [pool_chunk_probs(probs, ws, pm) for probs, ws in chunk_results]
        for pm in pool_modes
    }


# ---------------------------------------------------------------------------
# Metrics: TPR@FPR, bootstrap CIs, paired delta FPR & one-sided gate
# ---------------------------------------------------------------------------
def compute_tpr_at_fpr(
    spoof_scores: list[float] | np.ndarray,
    bona_scores: list[float] | np.ndarray,
    target_fpr: float,
) -> float | None:
    """Empirical ROC TPR at FPR <= target_fpr (higher score = more spoof).

    Threshold is chosen on negative (bonafide) scores as the smallest value t
    such that fraction(neg > t) <= target_fpr (equivalently the (1 - target_fpr)
    order statistic, matching standard strict `>` flagging convention).
    """
    pos = np.asarray(spoof_scores, dtype=np.float64)
    neg = np.asarray(bona_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return None
    # Max allowed false positives so that k / n <= target_fpr
    max_fp = int(math.floor(target_fpr * neg.size + 1e-12))
    neg_sorted = np.sort(neg)
    if max_fp >= neg.size:
        return 1.0
    # Picking thr = neg_sorted[neg.size - 1 - max_fp] gives at most max_fp negatives strictly > thr.
    # For ties at thr, even fewer negatives are strictly > thr.
    thr = float(neg_sorted[neg.size - 1 - max_fp])
    return float(np.mean(pos > thr))


def bootstrap_binary_metric_ci(
    pos_scores: list[float],
    neg_scores: list[float],
    metric_fn,
    seed: int,
    iters: int,
) -> list[float]:
    if not pos_scores or not neg_scores:
        return [float("nan"), float("nan")]
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(iters):
        ps = pos[rng.integers(0, pos.size, size=pos.size)]
        ns = neg[rng.integers(0, neg.size, size=neg.size)]
        v = metric_fn(ps, ns)
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    if not vals:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap_paired_delta_fpr_ci(
    flags_base: list[int],
    flags_pert: list[int],
    seed: int,
    iters: int = 5000,
) -> dict[str, Any]:
    """Paired bootstrap 95% two-sided CI and 95% one-sided UCB for FPR(pert) - FPR(base)."""
    a = np.asarray(flags_base, dtype=np.float64)
    b = np.asarray(flags_pert, dtype=np.float64)
    assert a.size == b.size
    n = int(a.size)
    if n == 0:
        return {
            "delta": float("nan"),
            "ci95_two_sided": [float("nan"), float("nan")],
            "ucb_95_one_sided": float("nan"),
            "ucb_97_5_from_two_sided": float("nan"),
            "method": "paired_bootstrap",
        }
    diffs = b - a
    point = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    ucb_95 = float(np.percentile(boot_means, 95.0))
    return {
        "delta": point,
        "ci95_two_sided": [float(lo), float(hi)],
        "ucb_95_one_sided": ucb_95,
        "ucb_97_5_from_two_sided": float(hi),
        "method": "paired_bootstrap",
    }


def newcombe_paired_ucb_95(flags_base: list[int], flags_pert: list[int], one_sided_z: float = 1.6448536269514722) -> float:
    """One-sided Wald/Wilson-style paired upper confidence bound backup for degenerate (0-variance) samples."""
    a = np.asarray(flags_base, dtype=np.int64)
    b = np.asarray(flags_pert, dtype=np.int64)
    n = int(a.size)
    if n == 0:
        return float("nan")
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    p_diff = (n01 - n10) / n
    var = ((n01 + n10) - ((n01 - n10) ** 2) / n) / (n * n)
    if var <= 0.0:
        # Exact Clopper-Pearson one-sided upper bound on discordants being 0->1 when n01 == 0
        # P(0 successes in n trials at p=p_max) = 0.05 => p_max = 1 - 0.05^(1/n)
        if n01 == 0 and n10 == 0:
            return float(1.0 - (0.05 ** (1.0 / n)))
        se = 0.0
    else:
        se = math.sqrt(var)
    return float(min(1.0, p_diff + one_sided_z * se))


def bootstrap_mean_ci(values: list[float], seed: int, iters: int = 5000) -> list[float]:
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


def compute_one_sided_gate(
    base_preds: list[dict[str, Any]],
    pert_preds: list[dict[str, Any]],
    threshold: float,
    max_delta_fpr: float,
    seed: int,
    boot_iters: int,
) -> dict[str, Any]:
    """One-sided silence gate: FAIL iff FPR(pert) - FPR(base) > max_delta_fpr."""
    mb = {x["clip_id"]: x["p_spoof"] for x in base_preds}
    mp = {x["clip_id"]: x["p_spoof"] for x in pert_preds}
    ids = sorted(set(mb) & set(mp))
    flags_b = [1 if mb[i] > threshold else 0 for i in ids]
    flags_p = [1 if mp[i] > threshold else 0 for i in ids]
    score_deltas = [mp[i] - mb[i] for i in ids]
    n = len(ids)
    fpr_b = sum(flags_b) / n if n else float("nan")
    fpr_p = sum(flags_p) / n if n else float("nan")
    delta_fpr = fpr_p - fpr_b

    boot = bootstrap_paired_delta_fpr_ci(flags_b, flags_p, seed=seed, iters=boot_iters)
    # Report exact one-sided McNemar p-value for H1: FPR(pert) > FPR(base) AND two-sided
    n_b1_p0 = sum(1 for a, c in zip(flags_b, flags_p, strict=True) if a == 1 and c == 0)
    n_b0_p1 = sum(1 for a, c in zip(flags_b, flags_p, strict=True) if a == 0 and c == 1)
    n_disc = n_b1_p0 + n_b0_p1
    if n_disc == 0:
        mcnemar_two = 1.0
        mcnemar_greater = 1.0
    else:
        mcnemar_two = float(scipy_stats.binomtest(min(n_b1_p0, n_b0_p1), n_disc, 0.5, alternative="two-sided").pvalue)
        mcnemar_greater = float(scipy_stats.binomtest(n_b0_p1, n_disc, 0.5, alternative="greater").pvalue)

    ucb_95 = boot["ucb_95_one_sided"]
    ucb_cp_backup = newcombe_paired_ucb_95(flags_b, flags_p)
    # Use the conservative UCB (max of paired bootstrap 95% one-sided UCB and analytic backup if degenerate)
    ucb_95_conservative = max(ucb_95, ucb_cp_backup) if (n_disc == 0) else ucb_95

    # One-sided gate: PASS iff signed delta <= max_delta_fpr (e.g. +0.05)
    # A negative delta (decrease in FPR) PASSES.
    return {
        "n": n,
        "fpr_clean": float(fpr_b),
        "fpr_perturbed": float(fpr_p),
        "delta_fpr_signed": float(delta_fpr),
        "delta_fpr_ci95_two_sided_boot": boot["ci95_two_sided"],
        "delta_fpr_ucb_95_boot": float(ucb_95),
        "delta_fpr_ucb_95_conservative": float(ucb_95_conservative),
        "delta_fpr_ucb_97_5_boot": float(boot["ucb_97_5_from_two_sided"]),
        "delta_fpr_ucb_95_analytic_backup": float(ucb_cp_backup),
        "mean_delta_p_spoof": float(np.mean(score_deltas)) if score_deltas else float("nan"),
        "mean_delta_p_ci95_boot": bootstrap_mean_ci(score_deltas, seed=seed + 1, iters=boot_iters),
        "flips_clean1_pert0": n_b1_p0,
        "flips_clean0_pert1": n_b0_p1,
        "mcnemar_p_two_sided": mcnemar_two,
        "mcnemar_p_one_sided_worse": mcnemar_greater,
        "gate_direction": "one_sided",
        "gate_max_delta_fpr": float(max_delta_fpr),
        "gate_pass_point": bool(delta_fpr <= max_delta_fpr),
        "gate_pass_ucb95": bool(ucb_95_conservative <= max_delta_fpr),
        "gate_pass_two_sided_legacy": bool(abs(delta_fpr) < max_delta_fpr),
    }


# ---------------------------------------------------------------------------
# Validation union builder (STRICTLY from ASVspoof val split, NEVER eval_data/)
# ---------------------------------------------------------------------------
def build_val_union_items(
    val_records: list[dict[str, Any]],
    wav_cache: dict[str, np.ndarray] | None,
    union_cfg: dict[str, Any],
) -> tuple[list[np.ndarray], list[str], list[str], list[str]]:
    """Build clean + trim(-30 dB) + seeded jittered-center 1.5 s crop from val clips.

    Returns parallel lists: (waveforms, labels, variants, clip_ids).
    """
    trim_db = float(union_cfg.get("trim_db", -30.0))
    trim_min_keep = float(union_cfg.get("trim_min_keep_s", 1.0))
    crop_s = float(union_cfg.get("crop_duration_s", 1.5))
    crop_jitter_s = float(union_cfg.get("crop_jitter_s", 0.25))
    crop_seed = int(union_cfg.get("crop_seed", 202605))
    crop_n = int(round(crop_s * TARGET_SR))
    jitter_n = int(round(crop_jitter_s * TARGET_SR))

    rng = np.random.default_rng(crop_seed)
    waveforms: list[np.ndarray] = []
    labels: list[str] = []
    variants: list[str] = []
    clip_ids: list[str] = []

    for r in val_records:
        key = r["path"]
        if wav_cache is not None and key in wav_cache:
            wav = wav_cache[key]
        else:
            wav = load_mono_16k(REPO_ROOT / key)
        lbl = str(r["label"])

        # 1. Clean
        waveforms.append(wav)
        labels.append(lbl)
        variants.append("clean")
        clip_ids.append(f"{key}::clean")

        # 2. Silence-trimmed (-30 dB)
        wav_t = trim_silence_db(wav, trim_db, min_keep_s=trim_min_keep)
        waveforms.append(wav_t)
        labels.append(lbl)
        variants.append("trim_30db")
        clip_ids.append(f"{key}::trim_30db")

        # 3. Seeded jittered-center 1.5 s crop
        if wav.size > crop_n:
            center_st = (wav.size - crop_n) // 2
            jitter = int(rng.integers(-jitter_n, jitter_n + 1)) if jitter_n > 0 else 0
            st = max(0, min(wav.size - crop_n, center_st + jitter))
            wav_c = np.ascontiguousarray(wav[st : st + crop_n], dtype=np.float32)
        else:
            wav_c = hann_repeat_to_len(wav, crop_n, HANN_FADE)
        waveforms.append(wav_c)
        labels.append(lbl)
        variants.append("center_crop_1_5s")
        clip_ids.append(f"{key}::center_crop_1_5s")

    return waveforms, labels, variants, clip_ids


def evaluate_val_union(
    model: nn.Module,
    val_waveforms: list[np.ndarray],
    val_labels: list[str],
    val_variants: list[str],
    device: torch.device,
    pool_modes: tuple[str, ...] = ALL_POOL_MODES,
    batch_size: int = 64,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Evaluate model across all pool modes on val_union and select best by min EER."""
    chunk_results = predict_chunk_probs_batch(model, val_waveforms, device, batch_size=batch_size, use_amp=use_amp)
    pooled = pool_all_modes(chunk_results, pool_modes)

    by_pool: dict[str, Any] = {}
    for pm in pool_modes:
        scores = pooled[pm]
        spoof_all = [s for s, l in zip(scores, val_labels, strict=True) if l == "spoof"]
        bona_all = [s for s, l in zip(scores, val_labels, strict=True) if l == "bonafide"]
        eer, thr = compute_eer(spoof_all, bona_all)
        auroc = compute_auroc(spoof_all, bona_all)

        by_var: dict[str, Any] = {}
        for var in ("clean", "trim_30db", "center_crop_1_5s"):
            vs = [s for s, l, v in zip(scores, val_labels, val_variants, strict=True) if v == var and l == "spoof"]
            vb = [s for s, l, v in zip(scores, val_labels, val_variants, strict=True) if v == var and l == "bonafide"]
            if vs and vb:
                v_eer, v_thr = compute_eer(vs, vb)
                v_auc = compute_auroc(vs, vb)
                v_fpr = float(np.mean(np.asarray(vb) > thr))
                v_tpr = float(np.mean(np.asarray(vs) > thr))
                by_var[var] = {
                    "n_spoof": len(vs),
                    "n_bonafide": len(vb),
                    "eer": v_eer,
                    "own_eer_thr": v_thr,
                    "auroc": v_auc,
                    "fpr_at_union_thr": v_fpr,
                    "tpr_at_union_thr": v_tpr,
                }

        by_pool[pm] = {
            "pool_mode": pm,
            "n_total": len(scores),
            "n_spoof": len(spoof_all),
            "n_bonafide": len(bona_all),
            "eer": eer,
            "auroc": auroc,
            "threshold": thr,
            "fpr_at_thr": float(np.mean(np.asarray(bona_all) > thr)),
            "tpr_at_thr": float(np.mean(np.asarray(spoof_all) > thr)),
            "by_variant": by_var,
        }

    # Pre-declared rule: minimize val_union EER, tie-break by higher AUROC, then POOL_TIE_PREF
    best_pm = min(
        pool_modes,
        key=lambda pm: (
            by_pool[pm]["eer"] if by_pool[pm]["eer"] is not None else 2.0,
            -(by_pool[pm]["auroc"] if by_pool[pm]["auroc"] is not None else -1.0),
            POOL_TIE_PREF.get(pm, 99),
        ),
    )
    return {
        "selection_rule": "min_val_union_eer",
        "selected_pool_mode": best_pm,
        "selected_eer": by_pool[best_pm]["eer"],
        "selected_auroc": by_pool[best_pm]["auroc"],
        "selected_threshold": by_pool[best_pm]["threshold"],
        "by_pool": by_pool,
    }


# ---------------------------------------------------------------------------
# Frozen eval_data/ loader (preserves system_id for A08-A18 & Indic language)
# ---------------------------------------------------------------------------
def load_eval_sets_v05(eval_manifest_path: Path) -> dict[str, list[dict[str, Any]]]:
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
            "system_id": entry.get("system_id", ""),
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


def _eval_binary_block(
    preds: list[dict[str, Any]],
    pos_lbl: str,
    neg_lbl: str,
    threshold: float,
    seed: int,
    boot_iters: int,
    auroc_boot_iters: int,
    eer_boot_iters: int,
    fpr_targets: list[float],
) -> dict[str, Any]:
    pos = [x["p_spoof"] for x in preds if x["label"] == pos_lbl]
    neg = [x["p_spoof"] for x in preds if x["label"] == neg_lbl]
    eer, own_thr = compute_eer(pos, neg)
    auroc = compute_auroc(pos, neg)
    fk = sum(1 for p in neg if p > threshold)
    tk = sum(1 for p in pos if p > threshold)

    tpr_at_fpr: dict[str, Any] = {}
    for tgt in fpr_targets:
        key = f"fpr_{int(round(tgt * 100)):02d}pct"
        val = compute_tpr_at_fpr(pos, neg, tgt)
        ci = bootstrap_binary_metric_ci(
            pos,
            neg,
            lambda a, b, t=tgt: compute_tpr_at_fpr(a, b, t),
            seed=seed + int(round(tgt * 1000)),
            iters=min(boot_iters, 2000),
        )
        tpr_at_fpr[key] = {"target_fpr": tgt, "tpr": val, "ci95_boot": ci}

    return {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "eer": eer,
        "own_eer_thr": own_thr,
        "eer_ci95_boot": bootstrap_binary_metric_ci(pos, neg, lambda a, b: compute_eer(a.tolist(), b.tolist())[0], seed + 1, eer_boot_iters),
        "auroc": auroc,
        "auroc_ci95_boot": bootstrap_binary_metric_ci(pos, neg, lambda a, b: compute_auroc(a.tolist(), b.tolist()), seed + 2, auroc_boot_iters),
        "fpr_at_thr": fk / len(neg) if neg else float("nan"),
        "fpr_ci95_wilson": wilson_ci_95(fk, len(neg)),
        "n_fp": fk,
        "tpr_at_thr": tk / len(pos) if pos else float("nan"),
        "tpr_ci95_wilson": wilson_ci_95(tk, len(pos)),
        "n_tp": tk,
        "tpr_at_fixed_fpr": tpr_at_fpr,
        "mean_p_spoof_neg": float(np.mean(neg)) if neg else float("nan"),
        "mean_p_spoof_pos": float(np.mean(pos)) if pos else float("nan"),
        "preds": preds,
    }


def _eval_bonafide_block(
    preds: list[dict[str, Any]],
    threshold: float,
    seed: int,
    boot_iters: int,
) -> dict[str, Any]:
    ps = [x["p_spoof"] for x in preds]
    k = sum(1 for p in ps if p > threshold)
    return {
        "n": len(ps),
        "n_flagged": k,
        "fpr_at_thr": k / len(ps) if ps else float("nan"),
        "fpr_ci95_wilson": wilson_ci_95(k, len(ps)),
        "mean_p_spoof": float(np.mean(ps)) if ps else float("nan"),
        "mean_p_ci95_boot": bootstrap_mean_ci(ps, seed, boot_iters),
        "preds": preds,
    }


def evaluate_model_stage05(
    model: nn.Module,
    val_records: list[dict[str, Any]] | None,
    val_union_cache: tuple[list[np.ndarray], list[str], list[str], list[str]] | None,
    eval_sets: dict[str, list[dict[str, Any]]],
    device: torch.device,
    cfg: dict[str, Any],
    seed: int,
    *,
    batch_size: int = 64,
    use_amp: bool = False,
    fallback_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run full Stage 0.5 evaluation protocol across all pooling modes.

    Never uses eval_data/ to choose pooling or thresholds.
    If val_records/val_union_cache are provided, builds/uses val_union and selects
    pooling mode and decision threshold strictly on val_union.
    If val WAVs are unavailable (e.g. local re-eval of Kaggle checkpoints), requires
    fallback_thresholds from the original Stage 0 val_eer_threshold and flags it explicitly.
    """
    ev_cfg = cfg["evaluation"]
    pool_modes = tuple(ev_cfg["chunk_pooling_modes"])
    boot_iters = int(ev_cfg["bootstrap_iters"])
    auroc_boot = int(ev_cfg.get("auroc_bootstrap_iters", 2000))
    eer_boot = int(ev_cfg.get("eer_bootstrap_iters", 1000))
    gate_max = float(ev_cfg["acceptance_gate_max_delta_fpr"])
    fpr_targets = [float(x) for x in ev_cfg.get("fixed_fpr_targets", [0.05, 0.10])]

    # 1. Validation-only selection (strictly NO eval_data/)
    val_union_res: dict[str, Any] | None = None
    thresholds_by_pool: dict[str, float] = {}
    thr_sources: dict[str, str] = {}

    if val_union_cache is not None:
        vw, vl, vv, _ = val_union_cache
        val_union_res = evaluate_val_union(model, vw, vl, vv, device, pool_modes=pool_modes, batch_size=batch_size, use_amp=use_amp)
        for pm in pool_modes:
            thresholds_by_pool[pm] = float(val_union_res["by_pool"][pm]["threshold"])
            thr_sources[pm] = "val_union_eer_threshold"
        selected_pool = val_union_res["selected_pool_mode"]
    elif val_records is not None and len(val_records) > 0:
        vw, vl, vv, _ = build_val_union_items(val_records, None, cfg["selection_protocol"]["val_union_variants"])
        val_union_res = evaluate_val_union(model, vw, vl, vv, device, pool_modes=pool_modes, batch_size=batch_size, use_amp=use_amp)
        for pm in pool_modes:
            thresholds_by_pool[pm] = float(val_union_res["by_pool"][pm]["threshold"])
            thr_sources[pm] = "val_union_eer_threshold"
        selected_pool = val_union_res["selected_pool_mode"]
    else:
        if not fallback_thresholds:
            raise ValueError("Neither val WAVs nor fallback_thresholds were provided.")
        for pm in pool_modes:
            if pm in fallback_thresholds:
                thresholds_by_pool[pm] = float(fallback_thresholds[pm])
                thr_sources[pm] = "stage0_clean_val_eer_threshold (val WAVs absent locally)"
            else:
                # For top2_mean when only Stage 0 max/weighted_mean val thresholds exist
                fb = fallback_thresholds.get("weighted_mean", fallback_thresholds.get("max", 0.5))
                thresholds_by_pool[pm] = float(fb)
                thr_sources[pm] = "stage0_weighted_mean_val_eer_threshold (fallback; val WAVs absent locally)"
        selected_pool = "weighted_mean"  # deterministic pre-declared fallback when val WAVs absent

    # 2. Preload frozen eval_data waveforms once & run single batched forward pass per split
    def _load_recs(recs: list[dict[str, Any]]) -> list[np.ndarray]:
        return [load_mono_16k(r["path"]) for r in recs]

    asv_wavs = _load_recs(eval_sets["asvspoof_2019_la"])
    en_base_wavs = _load_recs(eval_sets["english_bonafide"])
    en_trim_wavs = [trim_silence_db(w, -30.0, min_keep_s=1.0) for w in en_base_wavs]
    crop_n = int(round(1.5 * TARGET_SR))
    en_crop_wavs = [
        (np.ascontiguousarray(w[(w.size - crop_n) // 2 : (w.size - crop_n) // 2 + crop_n], dtype=np.float32) if w.size >= crop_n else hann_repeat_to_len(w, crop_n, HANN_FADE))
        for w in en_base_wavs
    ]
    indic_wavs = _load_recs(eval_sets["indic_bonafide"])
    ood_wavs = _load_recs(eval_sets["modern_ood"])

    asv_chunks = predict_chunk_probs_batch(model, asv_wavs, device, batch_size=batch_size, use_amp=use_amp)
    en_base_chunks = predict_chunk_probs_batch(model, en_base_wavs, device, batch_size=batch_size, use_amp=use_amp)
    en_trim_chunks = predict_chunk_probs_batch(model, en_trim_wavs, device, batch_size=batch_size, use_amp=use_amp)
    en_crop_chunks = predict_chunk_probs_batch(model, en_crop_wavs, device, batch_size=batch_size, use_amp=use_amp)
    indic_chunks = predict_chunk_probs_batch(model, indic_wavs, device, batch_size=batch_size, use_amp=use_amp)
    ood_chunks = predict_chunk_probs_batch(model, ood_wavs, device, batch_size=batch_size, use_amp=use_amp)

    asv_pooled = pool_all_modes(asv_chunks, pool_modes)
    en_base_pooled = pool_all_modes(en_base_chunks, pool_modes)
    en_trim_pooled = pool_all_modes(en_trim_chunks, pool_modes)
    en_crop_pooled = pool_all_modes(en_crop_chunks, pool_modes)
    indic_pooled = pool_all_modes(indic_chunks, pool_modes)
    ood_pooled = pool_all_modes(ood_chunks, pool_modes)

    evaluations_by_pool: dict[str, Any] = {}
    for pm in pool_modes:
        thr = thresholds_by_pool[pm]
        # eval40
        asv_preds = [
            {"clip_id": r["clip_id"], "label": r["label"], "system_id": r["system_id"], "p_spoof": p}
            for r, p in zip(eval_sets["asvspoof_2019_la"], asv_pooled[pm], strict=True)
        ]
        res_asv = _eval_binary_block(asv_preds, "spoof", "bonafide", thr, seed + 100, boot_iters, auroc_boot, eer_boot, fpr_targets)

        # Per-attack TPR on eval40 (A08-A18)
        per_attack: dict[str, Any] = {}
        for att in sorted({r["system_id"] for r in eval_sets["asvspoof_2019_la"] if r["label"] == "spoof"}):
            sub = [x for x in asv_preds if x["label"] == "spoof" and x["system_id"] == att]
            tp = sum(1 for x in sub if x["p_spoof"] > thr)
            per_attack[att] = {
                "n": len(sub),
                "n_tp": tp,
                "tpr_at_thr": tp / len(sub) if sub else float("nan"),
                "tpr_ci95_wilson": wilson_ci_95(tp, len(sub)),
                "mean_p_spoof": float(np.mean([x["p_spoof"] for x in sub])) if sub else float("nan"),
            }
        res_asv["per_attack_tpr"] = per_attack

        # Silence stress test on all English bonafide in eval_data
        en_base_preds = [{"clip_id": r["clip_id"], "p_spoof": p} for r, p in zip(eval_sets["english_bonafide"], en_base_pooled[pm], strict=True)]
        en_trim_preds = [{"clip_id": r["clip_id"], "p_spoof": p} for r, p in zip(eval_sets["english_bonafide"], en_trim_pooled[pm], strict=True)]
        en_crop_preds = [{"clip_id": r["clip_id"], "p_spoof": p} for r, p in zip(eval_sets["english_bonafide"], en_crop_pooled[pm], strict=True)]

        en_base_blk = _eval_bonafide_block(en_base_preds, thr, seed + 200, boot_iters)
        en_trim_blk = _eval_bonafide_block(en_trim_preds, thr, seed + 210, boot_iters)
        en_crop_blk = _eval_bonafide_block(en_crop_preds, thr, seed + 220, boot_iters)

        gate_trim = compute_one_sided_gate(en_base_preds, en_trim_preds, thr, gate_max, seed + 230, boot_iters)
        gate_crop = compute_one_sided_gate(en_base_preds, en_crop_preds, thr, gate_max, seed + 240, boot_iters)

        # Indic bonafide overall + per-language (hi/ta/te)
        indic_preds = [
            {"clip_id": r["clip_id"], "language": r["language"], "p_spoof": p}
            for r, p in zip(eval_sets["indic_bonafide"], indic_pooled[pm], strict=True)
        ]
        indic_res = _eval_bonafide_block(indic_preds, thr, seed + 300, boot_iters)
        indic_res["n_spoof"] = 0
        indic_res["note"] = "No Indic spoof clips exist in eval_data/ yet; FPR only (no EER/AUROC)."
        per_lang: dict[str, Any] = {}
        for lang in sorted({r["language"] for r in eval_sets["indic_bonafide"] if r["language"]}):
            sub = [x for x in indic_preds if x["language"] == lang]
            fp = sum(1 for x in sub if x["p_spoof"] > thr)
            per_lang[lang] = {
                "n": len(sub),
                "n_flagged": fp,
                "fpr_at_thr": fp / len(sub) if sub else float("nan"),
                "fpr_ci95_wilson": wilson_ci_95(fp, len(sub)),
                "mean_p_spoof": float(np.mean([x["p_spoof"] for x in sub])) if sub else float("nan"),
            }
        indic_res["per_language"] = per_lang

        # modern_ood
        ood_preds = [
            {"clip_id": r["clip_id"], "label": r["label"], "p_spoof": p}
            for r, p in zip(eval_sets["modern_ood"], ood_pooled[pm], strict=True)
        ]
        res_ood = _eval_binary_block(ood_preds, "fake", "real", thr, seed + 400, boot_iters, auroc_boot, eer_boot, fpr_targets)

        evaluations_by_pool[pm] = {
            "pool_mode": pm,
            "threshold": thr,
            "threshold_source": thr_sources[pm],
            "val_union_pool": val_union_res["by_pool"][pm] if val_union_res is not None else None,
            "eval_asvspoof_2019_la": res_asv,
            "silence_stress_en_bonafide": {
                "baseline": en_base_blk,
                "trim_minus_30db": en_trim_blk,
                "center_crop_1_5s": en_crop_blk,
                "gate_trim_30db": gate_trim,
                "gate_crop_1_5s": gate_crop,
                "gate_pass_both_point": bool(gate_trim["gate_pass_point"] and gate_crop["gate_pass_point"]),
                "gate_pass_both_ucb95": bool(gate_trim["gate_pass_ucb95"] and gate_crop["gate_pass_ucb95"]),
            },
            "eval_indic_bonafide": indic_res,
            "eval_modern_ood": res_ood,
        }

    return {
        "selection_rule": cfg["selection_protocol"]["rule_id"],
        "selection_used_eval_data": False,
        "selected_pool_mode": selected_pool,
        "selected_threshold": thresholds_by_pool[selected_pool],
        "selected_threshold_source": thr_sources[selected_pool],
        "val_union": val_union_res,
        "evaluations_by_pool": evaluations_by_pool,
    }


def _load_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model = AASISTLModel(AASIST_L_CONFIG, sample_rate=TARGET_SR).to(device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"} if isinstance(ckpt, dict) else {}
    return model, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-evaluate Stage 0 checkpoints under Stage 0.5 protocol.")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "tools/stage05_config.json")
    ap.add_argument("--data-manifest", type=Path, default=None, help="pilot_manifest.json (if val WAVs exist locally)")
    ap.add_argument("--stage0-results", type=Path, default=None, help="stage0_results.json for fallback thresholds when val WAVs are absent")
    ap.add_argument("--checkpoint", action="append", required=True, help="name=path/to/best.pt (repeatable)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    eval_manifest_path = REPO_ROOT / cfg["data"]["eval_manifest"]
    eval_sets = load_eval_sets_v05(eval_manifest_path)

    # Check whether val WAVs actually exist on disk
    val_records: list[dict[str, Any]] | None = None
    val_wavs_present = False
    if args.data_manifest is not None and args.data_manifest.is_file():
        pman = json.loads(args.data_manifest.read_text())
        cand_val = [r for r in pman["files"] if r["split"] == "val"]
        if cand_val and (REPO_ROOT / cand_val[0]["path"]).is_file():
            val_records = cand_val
            val_wavs_present = True
            print(f"Found {len(val_records)} val WAVs locally; building val_union strictly without eval_data/.")
        else:
            print("NOTE: pilot_manifest.json found, but val WAVs are NOT on disk; using Stage 0 val thresholds as fallback.")
    else:
        print("NOTE: No val WAV manifest supplied; using Stage 0 val thresholds as fallback.")

    s0_thresholds: dict[str, dict[str, float]] = {}
    if args.stage0_results is not None and args.stage0_results.is_file():
        s0_data = json.loads(args.stage0_results.read_text())
        for r in s0_data.get("runs", []):
            s0_thresholds[r["run_id"]] = {
                pm: float(ev["val_eer_threshold"])
                for pm, ev in r.get("evaluations", {}).items()
            }

    device = torch.device(args.device)
    if device.type == "cpu":
        import os
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    val_union_cache = None
    if val_wavs_present and val_records is not None:
        val_union_cache = build_val_union_items(val_records, None, cfg["selection_protocol"]["val_union_variants"])

    models_out: dict[str, Any] = {}
    for spec in args.checkpoint:
        if "=" not in spec:
            raise ValueError(f"--checkpoint must be name=path, got: {spec}")
        name, raw_p = spec.split("=", 1)
        ckpt_path = Path(raw_p)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        print(f"Evaluating {name} from {ckpt_path} on {device} ...")
        model, ckpt_meta = _load_checkpoint_model(ckpt_path, device)
        fb = s0_thresholds.get(name)
        res = evaluate_model_stage05(
            model,
            val_records,
            val_union_cache,
            eval_sets,
            device,
            cfg,
            seed=int(ckpt_meta.get("seed", 42)),
            batch_size=args.batch_size,
            fallback_thresholds=fb,
        )
        res["checkpoint_path"] = str(ckpt_path)
        res["checkpoint_sha256"] = sha256_file(ckpt_path)
        res["checkpoint_meta"] = ckpt_meta
        models_out[name] = res

        # Print concise table line per pool
        for pm in cfg["evaluation"]["chunk_pooling_modes"]:
            ev = res["evaluations_by_pool"][pm]
            ss = ev["silence_stress_en_bonafide"]
            gt = ss["gate_trim_30db"]
            gc = ss["gate_crop_1_5s"]
            mark = "*" if pm == res["selected_pool_mode"] else " "
            print(
                f"  {mark}[{pm:<13}] thr={ev['threshold']:.3f} "
                f"evalAUC={ev['eval_asvspoof_2019_la']['auroc']:.3f} "
                f"TPR@5%={ev['eval_asvspoof_2019_la']['tpr_at_fixed_fpr']['fpr_05pct']['tpr']:.3f} "
                f"indFPR={ev['eval_indic_bonafide']['fpr_at_thr']:.3f} "
                f"oodAUC={ev['eval_modern_ood']['auroc']:.3f} "
                f"dTrim={gt['delta_fpr_signed']:+.3f}({'P' if gt['gate_pass_point'] else 'F'}/u{'P' if gt['gate_pass_ucb95'] else 'F'}) "
                f"dCrop={gc['delta_fpr_signed']:+.3f}({'P' if gc['gate_pass_point'] else 'F'}/u{'P' if gc['gate_pass_ucb95'] else 'F'})"
            )

    out_payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(args.config),
            "config_sha256": sha256_file(args.config),
            "eval_manifest_sha256": sha256_file(eval_manifest_path),
            "val_wavs_present": val_wavs_present,
            "eval_only_with_stage0_thresholds": not val_wavs_present,
            "device": str(device),
        },
        "models": models_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
