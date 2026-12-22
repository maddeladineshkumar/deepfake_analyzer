"""
Generate publication-grade Viva benchmark visualizations from real local Phase 1-4
pipeline evaluation on tests/benchmark_data/manifest.json.

Outputs identical PNGs to both:
- docs/figures/
- frontend/public/figures/

Files generated:
1. latency_breakdown.png - Per-stage measured latency distribution
2. roc_curves.png        - Dual pure-NumPy ROC curves (AASIST-L & Cross-Modal)
3. confusion_matrix.png  - 4x4 verdict confusion matrix across evaluated samples
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure zero network calls / offline deterministic evaluation before importing app modules
os.environ["GEMINI_API_KEY"] = ""
os.environ["DEEPSEEK_API_KEY"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from backend.app.config import settings
from backend.app.core.errors import PanicShieldError
from backend.app.schemas.forensics import AudioSpoofResult, DebunkMatchResult
from backend.app.schemas.speech_vision import ASRResult, CrossModalResult
from backend.app.schemas.verdict import VerdictCategory
from backend.app.services.asr_service import ASRService
from backend.app.services.audio_classifier import AudioClassifier
from backend.app.services.cross_modal import CrossModalService
from backend.app.services.explainability import (
    compute_pvi,
    compute_vcs,
    decide_verdict,
    generate_offline_fact_card,
)
from backend.app.services.perceptual_matcher import PerceptualMatcher
from backend.app.services.preprocessor import preprocess_media

VERDICT_ORDER: list[VerdictCategory] = [
    "VERIFIED_AUTHENTIC",
    "SYNTHETIC_DEEPFAKE",
    "MISLEADING_OUT_OF_CONTEXT",
    "UNVERIFIED_RUMOR",
]

VERDICT_SHORT_LABELS: list[str] = [
    "Verified\nAuthentic",
    "Synthetic\nDeepfake",
    "Misleading /\nOOC",
    "Unverified\nRumor",
]

STAGE_ORDER: list[str] = [
    "Preprocessor",
    "PDQ+FAISS",
    "AASIST-L",
    "Whisper ASR",
    "SigLIP",
    "Fact Card",
]


def compute_roc_curve_numpy(
    y_true: np.ndarray, y_scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute ROC curve (FPR, TPR) and trapezoidal AUC using pure NumPy.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_scores: Continuous prediction scores where higher means more likely class 1.

    Returns:
        Tuple of (fpr, tpr, auc).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_scores = np.asarray(y_scores, dtype=np.float64)

    pos_total = int(np.sum(y_true == 1))
    neg_total = int(np.sum(y_true == 0))
    if pos_total == 0 or neg_total == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    desc_indices = np.argsort(y_scores)[::-1]
    scores_sorted = y_scores[desc_indices]
    labels_sorted = y_true[desc_indices]

    distinct_indices = np.where(np.diff(scores_sorted))[0]
    threshold_indices = np.r_[distinct_indices, labels_sorted.size - 1]

    tps = np.cumsum(labels_sorted)[threshold_indices]
    fps = (1 + threshold_indices) - tps

    tpr = np.r_[0.0, tps / pos_total]
    fpr = np.r_[0.0, fps / neg_total]

    # NumPy 2.x uses trapezoid; keep compatibility with NumPy 1.x trapz
    auc_fn = getattr(np, "trapezoid", None) or np.trapz
    auc = float(auc_fn(tpr, fpr))
    return fpr, tpr, auc


def _resolve_media_path(entry: dict[str, Any]) -> Path | None:
    """Resolve the relative media path for an entry if present."""
    for key in ("image_path", "audio_path", "video_path"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return REPO_ROOT / val.strip()
    return None


def _save_to_all_dirs(fig: plt.Figure, filename: str, output_dirs: list[Path]) -> None:
    """Save figure to every target output directory with high DPI."""
    for out_dir in output_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / filename, dpi=150, bbox_inches="tight", facecolor="white")


def evaluate_manifest(manifest_path: Path) -> dict[str, Any]:
    """Run local Phase 1-4 services over every entry in the benchmark manifest."""
    entries: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    matcher = PerceptualMatcher()
    matcher.populate_from_manifest(manifest_path, reset=True)
    audio_classifier = AudioClassifier(
        model_path=settings.AASIST_MODEL_PATH,
        spoof_threshold=settings.AASIST_SPOOF_THRESHOLD,
    )
    asr_service = ASRService(local_files_only=True)
    cross_modal_service = CrossModalService(
        local_files_only=True,
        ooc_threshold=settings.SIGLIP_OOC_THRESHOLD,
    )

    stage_latencies: dict[str, list[float]] = {stage: [] for stage in STAGE_ORDER}
    audio_labels: list[int] = []
    audio_scores: list[float] = []
    cross_modal_labels: list[int] = []
    cross_modal_scores: list[float] = []
    confusion = np.zeros((len(VERDICT_ORDER), len(VERDICT_ORDER)), dtype=np.int64)

    evaluated_count = 0
    corrupt_skipped = 0
    text_only_evaluated = 0
    total_latencies: list[float] = []

    for entry in entries:
        sample_type = str(entry.get("type", ""))
        caption = str(entry.get("caption") or "")
        ground_truth_raw = str(entry.get("ground_truth_verdict", "UNVERIFIED_RUMOR"))
        gt_idx = (
            VERDICT_ORDER.index(ground_truth_raw)  # type: ignore[arg-type]
            if ground_truth_raw in VERDICT_ORDER
            else VERDICT_ORDER.index("UNVERIFIED_RUMOR")
        )

        media_path = _resolve_media_path(entry)
        sample_start = time.perf_counter()

        # Text-only edge sample (no media file)
        if media_path is None:
            t_fc0 = time.perf_counter()
            pvi = compute_pvi(caption, is_forwarded=True)
            empty_match = DebunkMatchResult(matched=False)
            vcs = compute_vcs(pvi=pvi, debunk_match=empty_match)
            pred_verdict, auth_score, risk_level, debunk_url = decide_verdict(
                pvi=pvi,
                vcs=vcs,
                debunk_match=empty_match,
                audio_forensics=None,
                cross_modal=None,
            )
            generate_offline_fact_card(
                verdict_category=pred_verdict,
                language="en",
                pvi=pvi,
                authenticity_score=auth_score,
                risk_level=risk_level,
                debunk_url=debunk_url,
            )
            stage_latencies["Fact Card"].append((time.perf_counter() - t_fc0) * 1000.0)
            total_latencies.append((time.perf_counter() - sample_start) * 1000.0)
            confusion[gt_idx, VERDICT_ORDER.index(pred_verdict)] += 1
            text_only_evaluated += 1
            evaluated_count += 1
            continue

        if not media_path.exists():
            corrupt_skipped += 1
            continue

        file_bytes = media_path.read_bytes()

        # Stage 1: Preprocessor
        t0 = time.perf_counter()
        try:
            media = preprocess_media(file_bytes, media_path.name, "auto")
        except PanicShieldError:
            stage_latencies["Preprocessor"].append((time.perf_counter() - t0) * 1000.0)
            corrupt_skipped += 1
            # Corrupt uploads are safely rejected and map to UNVERIFIED_RUMOR handling
            confusion[gt_idx, VERDICT_ORDER.index("UNVERIFIED_RUMOR")] += 1
            continue
        stage_latencies["Preprocessor"].append((time.perf_counter() - t0) * 1000.0)

        # Stage 2: Tier 1 Meta PDQ + FAISS
        if media.has_visual:
            t1 = time.perf_counter()
            debunk_match = matcher.search_keyframes(
                media.keyframes, settings.HAMMING_THRESHOLD
            )
            stage_latencies["PDQ+FAISS"].append((time.perf_counter() - t1) * 1000.0)
        else:
            debunk_match = DebunkMatchResult(matched=False)

        # Stage 3 & 4: AASIST-L Audio Forensics & Faster-Whisper ASR
        audio_forensics: AudioSpoofResult | None = None
        asr_result: ASRResult | None = None
        if media.has_audio and media.audio_samples_16k is not None:
            t2 = time.perf_counter()
            audio_forensics = audio_classifier.classify_waveform(
                media.audio_samples_16k, 16000
            )
            stage_latencies["AASIST-L"].append((time.perf_counter() - t2) * 1000.0)

            t3 = time.perf_counter()
            asr_result = asr_service.transcribe_audio(
                media.audio_samples_16k, 16000, None
            )
            stage_latencies["Whisper ASR"].append((time.perf_counter() - t3) * 1000.0)

            if sample_type in {
                "SYNTHETIC_VOICE",
                "AUTHENTIC_AUDIO",
                "EDGE_ULTRA_SHORT_AUDIO",
                "EDGE_SILENT_AUDIO",
            }:
                audio_labels.append(1 if sample_type == "SYNTHETIC_VOICE" else 0)
                audio_scores.append(float(audio_forensics.spoof_probability))

        # Combine caption and speech transcript
        text_parts: list[str] = []
        if caption.strip():
            text_parts.append(caption.strip())
        if (
            asr_result is not None
            and asr_result.has_speech
            and asr_result.transcript.strip()
        ):
            text_parts.append(asr_result.transcript.strip())
        combined_text = " ".join(text_parts)

        # Stage 5: SigLIP Cross-Modal Alignment
        cross_modal_result: CrossModalResult | None = None
        if media.has_visual and combined_text:
            t4 = time.perf_counter()
            cross_modal_result = cross_modal_service.evaluate_alignment(
                media.keyframes, combined_text
            )
            stage_latencies["SigLIP"].append((time.perf_counter() - t4) * 1000.0)

            if (
                cross_modal_result.calibrated_similarity is not None
                and sample_type
                in {
                    "OUT_OF_CONTEXT_CHEAPFAKE",
                    "KNOWN_DEBUNK",
                    "AUTHENTIC_IMAGE",
                    "EDGE_SILENT_VIDEO",
                }
            ):
                is_ooc = 1 if sample_type in {"OUT_OF_CONTEXT_CHEAPFAKE", "KNOWN_DEBUNK"} else 0
                cross_modal_labels.append(is_ooc)
                cross_modal_scores.append(1.0 - float(cross_modal_result.calibrated_similarity))

        # Stage 6: Scoring + Verdict + Offline Fact Card
        t5 = time.perf_counter()
        pvi = compute_pvi(combined_text, is_forwarded=False)
        vcs = compute_vcs(
            pvi=pvi,
            debunk_match=debunk_match,
            audio_spoof_prob=(
                audio_forensics.spoof_probability if audio_forensics is not None else None
            ),
            cross_modal_sim=(
                cross_modal_result.calibrated_similarity
                if cross_modal_result is not None
                else None
            ),
            has_panic_keywords=(
                cross_modal_result.has_panic_keywords
                if cross_modal_result is not None
                else False
            ),
        )
        pred_verdict, auth_score, risk_level, debunk_url = decide_verdict(
            pvi=pvi,
            vcs=vcs,
            debunk_match=debunk_match,
            audio_forensics=audio_forensics,
            cross_modal=cross_modal_result,
        )
        generate_offline_fact_card(
            verdict_category=pred_verdict,
            language="en",
            pvi=pvi,
            authenticity_score=auth_score,
            risk_level=risk_level,
            debunk_url=debunk_url,
        )
        stage_latencies["Fact Card"].append((time.perf_counter() - t5) * 1000.0)
        total_latencies.append((time.perf_counter() - sample_start) * 1000.0)

        confusion[gt_idx, VERDICT_ORDER.index(pred_verdict)] += 1
        evaluated_count += 1

    return {
        "total_manifest": len(entries),
        "evaluated_count": evaluated_count,
        "corrupt_skipped": corrupt_skipped,
        "text_only_evaluated": text_only_evaluated,
        "stage_latencies": stage_latencies,
        "total_latencies": total_latencies,
        "audio_labels": np.array(audio_labels, dtype=np.int64),
        "audio_scores": np.array(audio_scores, dtype=np.float64),
        "cross_modal_labels": np.array(cross_modal_labels, dtype=np.int64),
        "cross_modal_scores": np.array(cross_modal_scores, dtype=np.float64),
        "confusion": confusion,
        "engine_modes": {
            "aasist_fallback": audio_classifier.using_fallback,
            "asr_fallback": asr_service.using_fallback,
            "cross_modal_fallback": cross_modal_service.using_fallback,
        },
    }


def plot_latency_breakdown(
    metrics: dict[str, Any], output_dirs: list[Path]
) -> dict[str, float]:
    """Render measured per-stage latency horizontal bar + jittered sample chart."""
    stage_latencies: dict[str, list[float]] = metrics["stage_latencies"]
    means: dict[str, float] = {}

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.6, 5.2))

    palette = ["#0F766E", "#0284C7", "#D97706", "#7C3AED", "#DC2626", "#2563EB"]
    y_positions = np.arange(len(STAGE_ORDER))
    mean_vals: list[float] = []
    p95_vals: list[float] = []

    max_vals: list[float] = []

    for idx, stage in enumerate(STAGE_ORDER):
        vals = np.array(stage_latencies[stage], dtype=np.float64)
        if vals.size == 0:
            mean_vals.append(0.0)
            p95_vals.append(0.0)
            max_vals.append(0.0)
            means[stage] = 0.0
            continue
        mean_ms = float(np.mean(vals))
        p95_ms = float(np.percentile(vals, 95))
        max_ms = float(np.max(vals))
        mean_vals.append(mean_ms)
        p95_vals.append(p95_ms)
        max_vals.append(max_ms)
        means[stage] = round(mean_ms, 2)

    bars = ax.barh(
        y_positions,
        mean_vals,
        color=palette,
        alpha=0.86,
        height=0.58,
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Mean Latency (ms)",
    )

    # Overlay individual measured samples (small jitter) and P95 tick markers
    rng = np.random.default_rng(42)
    for idx, stage in enumerate(STAGE_ORDER):
        vals = np.array(stage_latencies[stage], dtype=np.float64)
        if vals.size == 0:
            continue
        jitter = rng.uniform(-0.16, 0.16, size=vals.size)
        ax.scatter(
            vals,
            np.full_like(vals, idx, dtype=np.float64) + jitter,
            color="#0F172A",
            alpha=0.35,
            s=14,
            zorder=4,
            label="Measured Sample" if idx == 0 else None,
        )
        ax.plot(
            [p95_vals[idx], p95_vals[idx]],
            [idx - 0.28, idx + 0.28],
            color="#991B1B",
            linewidth=2.0,
            zorder=5,
            label="P95 Marker" if idx == 0 else None,
        )

    max_x = max(max(max_vals, default=1.0), max(p95_vals, default=1.0), max(mean_vals, default=1.0), 1.0)
    for bar, mean_ms, p95_ms, max_ms, stage in zip(
        bars, mean_vals, p95_vals, max_vals, STAGE_ORDER, strict=True
    ):
        n_samples = len(stage_latencies[stage])
        label_x = max(mean_ms, p95_ms, max_ms) + max_x * 0.022
        ax.text(
            label_x,
            bar.get_y() + bar.get_height() / 2.0,
            f"{mean_ms:.1f} ms mean | {p95_ms:.1f} ms p95 (n={n_samples})",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#0F172A",
            fontweight="semibold",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(STAGE_ORDER, fontsize=10, fontweight="semibold", color="#0F172A")
    ax.invert_yaxis()
    ax.set_xlim(0, max_x * 1.62)
    ax.set_xlabel("Measured CPU Inference Latency (milliseconds)", fontsize=10, fontweight="semibold")

    modes = metrics["engine_modes"]
    mode_summary = (
        f"ASR: {'fallback' if modes['asr_fallback'] else 'local Whisper'} | "
        f"SigLIP: {'fallback' if modes['cross_modal_fallback'] else 'local SigLIP'} | "
        f"AASIST-L: {'fallback' if modes['aasist_fallback'] else 'ONNX INT8'}"
    )
    ax.set_title(
        f"WhatsApp Panic Shield — Per-Stage CPU Latency Breakdown\n"
        f"(Manifest n={metrics['total_manifest']}, evaluated={metrics['evaluated_count']}, "
        f"corrupt rejected={metrics['corrupt_skipped']} | {mode_summary})",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    _save_to_all_dirs(fig, "latency_breakdown.png", output_dirs)
    plt.close(fig)
    return means


def plot_roc_curves(
    metrics: dict[str, Any], output_dirs: list[Path]
) -> dict[str, float]:
    """Render dual ROC curves using pure NumPy."""
    fpr_a, tpr_a, auc_a = compute_roc_curve_numpy(
        metrics["audio_labels"], metrics["audio_scores"]
    )
    fpr_c, tpr_c, auc_c = compute_roc_curve_numpy(
        metrics["cross_modal_labels"], metrics["cross_modal_scores"]
    )

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(8.6, 5.6))

    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="#64748B",
        linewidth=1.4,
        label="Random Classifier (AUC = 0.500)",
    )

    a_pos = int(np.sum(metrics["audio_labels"] == 1))
    a_neg = int(np.sum(metrics["audio_labels"] == 0))
    ax.plot(
        fpr_a,
        tpr_a,
        color="#DC2626",
        linewidth=2.6,
        marker="o",
        markersize=4.5,
        label=f"AASIST-L Audio Anti-Spoofing (AUC = {auc_a:.3f}, pos={a_pos}, neg={a_neg})",
    )

    c_pos = int(np.sum(metrics["cross_modal_labels"] == 1))
    c_neg = int(np.sum(metrics["cross_modal_labels"] == 0))
    ax.plot(
        fpr_c,
        tpr_c,
        color="#0284C7",
        linewidth=2.6,
        marker="s",
        markersize=4.5,
        label=f"Cross-Modal OOC Alignment (AUC = {auc_c:.3f}, pos={c_pos}, neg={c_neg})",
    )

    ax.fill_between(fpr_a, tpr_a, alpha=0.07, color="#DC2626")
    ax.fill_between(fpr_c, tpr_c, alpha=0.07, color="#0284C7")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("True Positive Rate (TPR)", fontsize=10.5, fontweight="semibold")
    modes = metrics["engine_modes"]
    aasist_note = "fallback" if modes["aasist_fallback"] else "AASIST-L ONNX INT8"
    siglip_note = "offline cosine fallback" if modes["cross_modal_fallback"] else "local SigLIP"
    ax.set_title(
        f"WhatsApp Panic Shield — Dual ROC Curves (Pure NumPy Evaluation)\n"
        f"Mock Benchmark Dataset | Audio: {aasist_note} | Vision-Text: {siglip_note}",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    _save_to_all_dirs(fig, "roc_curves.png", output_dirs)
    plt.close(fig)
    return {
        "aasist_auc": round(auc_a, 4) if np.isfinite(auc_a) else float("nan"),
        "cross_modal_auc": round(auc_c, 4) if np.isfinite(auc_c) else float("nan"),
    }


def plot_confusion_matrix(
    metrics: dict[str, Any], output_dirs: list[Path]
) -> float:
    """Render annotated 4x4 confusion matrix across the four verdict categories."""
    cm: np.ndarray = metrics["confusion"]
    total = int(np.sum(cm))
    correct = int(np.trace(cm))
    accuracy = (correct / total) * 100.0 if total > 0 else 0.0

    # Row-wise percentage labels alongside exact counts
    row_sums = cm.sum(axis=1, keepdims=True)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        denom = int(row_sums[i, 0])
        for j in range(cm.shape[1]):
            pct = (cm[i, j] / denom * 100.0) if denom > 0 else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.0f}%)"

    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        cbar=True,
        linewidths=1.0,
        linecolor="#CBD5E1",
        xticklabels=VERDICT_SHORT_LABELS,
        yticklabels=VERDICT_SHORT_LABELS,
        annot_kws={"size": 10, "weight": "semibold"},
        ax=ax,
    )
    ax.set_yticklabels(VERDICT_SHORT_LABELS, rotation=0, va="center")
    ax.set_xlabel("Predicted Verdict Category", fontsize=10.5, fontweight="semibold", labelpad=10)
    ax.set_ylabel("Ground-Truth Verdict Category", fontsize=10.5, fontweight="semibold", labelpad=10)
    evaluated = int(metrics["evaluated_count"])
    corrupt = int(metrics["corrupt_skipped"])
    ax.set_title(
        f"WhatsApp Panic Shield — 4-Class Verdict Confusion Matrix\n"
        f"Accuracy: {accuracy:.1f}% ({correct}/{total} mock manifest entries | "
        f"{evaluated} evaluated, {corrupt} corrupt rejected)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    plt.tight_layout()

    _save_to_all_dirs(fig, "confusion_matrix.png", output_dirs)
    plt.close(fig)
    return round(accuracy, 2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Viva benchmark visualizations.")
    parser.add_argument(
        "--output-dir",
        action="append",
        dest="output_dirs",
        type=Path,
        help="Output directory for generated PNGs (may be repeated).",
    )
    args = parser.parse_args(argv)

    manifest_path = REPO_ROOT / settings.BENCHMARK_MANIFEST_PATH
    if not manifest_path.exists():
        print(f"ERROR: Benchmark manifest not found at {manifest_path}", file=sys.stderr)
        return 1

    output_dirs = (
        list(args.output_dirs)
        if args.output_dirs
        else [
            REPO_ROOT / "docs" / "figures",
            REPO_ROOT / "frontend" / "public" / "figures",
        ]
    )

    metrics = evaluate_manifest(manifest_path)
    mean_latencies = plot_latency_breakdown(metrics, output_dirs)
    aucs = plot_roc_curves(metrics, output_dirs)
    accuracy = plot_confusion_matrix(metrics, output_dirs)

    def _display_dir(d: Path) -> str:
        try:
            return str(d.relative_to(REPO_ROOT))
        except ValueError:
            return str(d)

    summary = {
        "total_manifest": metrics["total_manifest"],
        "evaluated_count": metrics["evaluated_count"],
        "corrupt_skipped": metrics["corrupt_skipped"],
        "text_only_evaluated": metrics["text_only_evaluated"],
        "engine_modes": metrics["engine_modes"],
        "mean_stage_latency_ms": mean_latencies,
        "mean_total_latency_ms": round(float(np.mean(metrics["total_latencies"])), 2)
        if metrics["total_latencies"]
        else 0.0,
        "aucs": aucs,
        "confusion_matrix_accuracy_pct": accuracy,
        "confusion_matrix": metrics["confusion"].tolist(),
        "output_dirs": [_display_dir(d) for d in output_dirs],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
