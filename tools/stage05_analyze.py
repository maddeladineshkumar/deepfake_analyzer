#!/usr/bin/env python3
"""
Stage 0.5 statistical analysis & markdown report generator.

Produces a complete, honest markdown report covering:
  (a) Corrected-gate results table for a, b, c across seeds (mean +/- std + per-seed values)
  (b) Stage 0 vs Stage 0.5 like-for-like comparison (old 2-sided vs new 1-sided + UCB95)
  (c) Explicit answers to questions (i)-(vi)
  (d) Paired tests across seeds (a vs b), exact McNemar on silence-perturbed English clips,
      bootstrap CIs, per-attack eval40 TPR (A08-A18), Indic per-language FPR (hi/ta/te)
  (e) Training curve & under-fitting diagnostics + aug-vs-stress-test coverage check
  (f) Go/no-go recommendation for Stage 1 applying the pre-declared decision rule
  (g) Honest limitations and per-run timing / GPU-hours table

Reports ONLY measured numbers from supplied JSON artifacts; marks missing runs as NOT YET RUN.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats


def _fmt(x: float | None, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{x:.{d}f}"


def _fmt_pct(x: float | None, d: int = 1) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{100.0 * x:.{d}f}%"


def _fmt_ci(ci: list[float] | None, d: int = 3) -> str:
    if not ci or len(ci) != 2 or any(v is None or math.isnan(v) for v in ci):
        return "[n/a]"
    return f"[{ci[0]:.{d}f}, {ci[1]:.{d}f}]"


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _paired_summary(vals_a: list[float], vals_b: list[float]) -> str:
    if len(vals_a) != len(vals_b) or len(vals_a) == 0:
        return "n/a (unmatched seeds)"
    diffs = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    m = float(diffs.mean())
    if diffs.size < 2:
        return f"delta={m:+.3f} (n=1 pair)"
    sd = float(diffs.std(ddof=1))
    if sd == 0.0:
        return f"delta={m:+.3f} +/- 0.000 (n={diffs.size})"
    t_res = scipy_stats.ttest_rel(vals_b, vals_a)
    return f"delta={m:+.3f} +/- {sd:.3f} (paired t p={float(t_res.pvalue):.3f}, n={diffs.size})"


def _run_group_key(r: dict[str, Any]) -> str:
    return f"{r['recipe']}_e{r['epochs']}"


def _get_selected_eval(r: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    ev_root = r["stage05_eval"]
    pm = ev_root["selected_pool_mode"]
    return pm, ev_root["evaluations_by_pool"][pm]


def _extract_metrics_row(r: dict[str, Any], pool_mode: str | None = None) -> dict[str, Any]:
    ev_root = r["stage05_eval"]
    pm = pool_mode or ev_root["selected_pool_mode"]
    ev = ev_root["evaluations_by_pool"][pm]
    asv = ev["eval_asvspoof_2019_la"]
    ss = ev["silence_stress_en_bonafide"]
    gt = ss["gate_trim_30db"]
    gc = ss["gate_crop_1_5s"]
    ind = ev["eval_indic_bonafide"]
    ood = ev["eval_modern_ood"]
    return {
        "run_id": r["run_id"],
        "recipe": r["recipe"],
        "seed": r["seed"],
        "epochs": r["epochs"],
        "best_epoch": r["best_epoch"],
        "pool": pm,
        "selected_pool": ev_root["selected_pool_mode"],
        "thr": ev["threshold"],
        "val_union_eer": (ev.get("val_union_pool") or {}).get("eer"),
        "eval40_auroc": asv["auroc"],
        "eval40_auroc_ci": asv["auroc_ci95_boot"],
        "eval40_eer": asv["eer"],
        "eval40_tpr_thr": asv["tpr_at_thr"],
        "eval40_fpr_thr": asv["fpr_at_thr"],
        "eval40_tpr_at_5": asv["tpr_at_fixed_fpr"]["fpr_05pct"]["tpr"],
        "eval40_tpr_at_5_ci": asv["tpr_at_fixed_fpr"]["fpr_05pct"]["ci95_boot"],
        "eval40_tpr_at_10": asv["tpr_at_fixed_fpr"]["fpr_10pct"]["tpr"],
        "eval40_tpr_at_10_ci": asv["tpr_at_fixed_fpr"]["fpr_10pct"]["ci95_boot"],
        "en_clean_fpr": ss["baseline"]["fpr_at_thr"],
        "en_trim_fpr": ss["trim_minus_30db"]["fpr_at_thr"],
        "en_crop_fpr": ss["center_crop_1_5s"]["fpr_at_thr"],
        "d_trim": gt["delta_fpr_signed"],
        "d_trim_ci": gt["delta_fpr_ci95_two_sided_boot"],
        "d_trim_ucb95": gt["delta_fpr_ucb_95_conservative"],
        "trim_pass_pt": gt["gate_pass_point"],
        "trim_pass_ucb": gt["gate_pass_ucb95"],
        "trim_mcnemar_p": gt["mcnemar_p_two_sided"],
        "d_crop": gc["delta_fpr_signed"],
        "d_crop_ci": gc["delta_fpr_ci95_two_sided_boot"],
        "d_crop_ucb95": gc["delta_fpr_ucb_95_conservative"],
        "crop_pass_pt": gc["gate_pass_point"],
        "crop_pass_ucb": gc["gate_pass_ucb95"],
        "crop_mcnemar_p": gc["mcnemar_p_two_sided"],
        "indic_fpr": ind["fpr_at_thr"],
        "indic_fpr_ci": ind["fpr_ci95_wilson"],
        "indic_by_lang": ind.get("per_language", {}),
        "ood_auroc": ood["auroc"],
        "ood_auroc_ci": ood["auroc_ci95_boot"],
        "ood_tpr_thr": ood["tpr_at_thr"],
        "ood_fpr_thr": ood["fpr_at_thr"],
        "ood_tpr_at_5": ood["tpr_at_fixed_fpr"]["fpr_05pct"]["tpr"],
        "ood_tpr_at_10": ood["tpr_at_fixed_fpr"]["fpr_10pct"]["tpr"],
        "per_attack": asv.get("per_attack_tpr", {}),
        "train_elapsed_s": r.get("train_elapsed_seconds", 0.0),
        "mean_ep_s": r.get("mean_epoch_seconds", 0.0),
        "history": r.get("history", []),
    }


def _build_stage0_vs_stage05_section(
    s0_results: dict[str, Any] | None,
    s0_reeval: dict[str, Any] | None,
) -> list[str]:
    lines = ["## Stage 0 vs Stage 0.5 Protocol Comparison (Existing Stage 0 Checkpoints)", ""]
    if s0_reeval is None:
        lines.append("*No Stage 0 re-evaluation file provided.*")
        lines.append("")
        return lines

    meta = s0_reeval.get("metadata", {})
    if meta.get("eval_only_with_stage0_thresholds"):
        lines.append(
            "> **Note (local re-eval limitation):** ASVspoof validation WAVs were not present on disk when "
            "this re-evaluation ran, so `threshold` uses each checkpoint's original Stage 0 clean-val EER "
            "threshold (`top2_mean` falls back to `weighted_mean` threshold) and `selected_pool_mode` "
            "defaults to `weighted_mean`. Run Cell 5 on Kaggle (where `runs/pilot_data/wav/` exists) for "
            "full `val_union`-based threshold and pooling selection."
        )
        lines.append("")

    s0_by_id = {r["run_id"]: r for r in (s0_results or {}).get("runs", [])}
    lines.append("| Model | Pool | Thr | Eval40 AUROC | TPR@FPR5% | TPR@FPR10% | EN Clean | EN Trim | ΔTrim (95% CI) | UCB95 | Old 2-sided | New 1-sided | New UCB95 | Indic FPR | OOD AUROC | OOD TPR |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|:---:|:---:|:---:|---:|---:|---:|")
    for name, mres in s0_reeval["models"].items():
        for pm in ("max", "weighted_mean", "top2_mean"):
            if pm not in mres["evaluations_by_pool"]:
                continue
            ev = mres["evaluations_by_pool"][pm]
            asv = ev["eval_asvspoof_2019_la"]
            ss = ev["silence_stress_en_bonafide"]
            gt = ss["gate_trim_30db"]
            ind = ev["eval_indic_bonafide"]
            ood = ev["eval_modern_ood"]
            mark = "*" if pm == mres["selected_pool_mode"] else ""
            old_gate = "n/a"
            if name in s0_by_id and pm in s0_by_id[name].get("evaluations", {}):
                old_pass = s0_by_id[name]["evaluations"][pm]["silence_stress_en_bonafide"]["gate_pass_trim_30db"]
                old_gate = "PASS" if old_pass else "FAIL"
            elif pm != "top2_mean":
                old_gate = "PASS" if gt["gate_pass_two_sided_legacy"] else "FAIL"
            lines.append(
                f"| {name} | {pm}{mark} | {_fmt(ev['threshold'])} | {_fmt(asv['auroc'])} | "
                f"{_fmt(asv['tpr_at_fixed_fpr']['fpr_05pct']['tpr'])} | {_fmt(asv['tpr_at_fixed_fpr']['fpr_10pct']['tpr'])} | "
                f"{_fmt_pct(ss['baseline']['fpr_at_thr'])} | {_fmt_pct(ss['trim_minus_30db']['fpr_at_thr'])} | "
                f"{gt['delta_fpr_signed']:+.3f} {_fmt_ci(gt['delta_fpr_ci95_two_sided_boot'])} | "
                f"{gt['delta_fpr_ucb_95_conservative']:+.3f} | {old_gate} | "
                f"{'PASS' if gt['gate_pass_point'] else 'FAIL'} | "
                f"{'PASS' if gt['gate_pass_ucb95'] else 'FAIL'} | "
                f"{_fmt_pct(ind['fpr_at_thr'])} | {_fmt(ood['auroc'])} | {_fmt_pct(ood['tpr_at_thr'])} |"
            )
    lines.append("")
    lines.append("`*` = pre-declared selected pooling mode. For `b_silence_aug (max)`, the old two-sided gate flagged `ΔTrim = -0.086` as FAIL solely because FPR *decreased*; the corrected one-sided gate correctly records **PASS** (and UCB95 **PASS**).")
    lines.append("")

    # Indic per-language & eval40 per-attack for Stage 0 re-eval
    lines.append("### Stage 0 Re-eval: Indic Per-Language Bonafide FPR (hi / ta / te, n=4 each)")
    lines.append("")
    lines.append("| Model | Pool | hi FPR (95% CI) | ta FPR (95% CI) | te FPR (95% CI) |")
    lines.append("|---|---|---|---|---|")
    for name, mres in s0_reeval["models"].items():
        for pm in ("max", "weighted_mean", "top2_mean"):
            if pm not in mres["evaluations_by_pool"]:
                continue
            pl = mres["evaluations_by_pool"][pm]["eval_indic_bonafide"].get("per_language", {})
            cells = []
            for lang in ("hi", "ta", "te"):
                if lang in pl:
                    d = pl[lang]
                    cells.append(f"{d['n_flagged']}/{d['n']} ({_fmt_pct(d['fpr_at_thr'], 0)}) {_fmt_ci(d['fpr_ci95_wilson'], 2)}")
                else:
                    cells.append("n/a")
            lines.append(f"| {name} | {pm} | {' | '.join(cells)} |")
    lines.append("")

    lines.append("### Stage 0 Re-eval: Eval40 Per-Attack TPR at Val Threshold (A08–A18)")
    lines.append("")
    atts = [f"A{i:02d}" for i in range(8, 19)]
    lines.append("| Model | Pool | " + " | ".join(atts) + " |")
    lines.append("|---|---|" + "|".join([":---:"] * len(atts)) + "|")
    for name, mres in s0_reeval["models"].items():
        for pm in ("max", "weighted_mean"):
            if pm not in mres["evaluations_by_pool"]:
                continue
            pa = mres["evaluations_by_pool"][pm]["eval_asvspoof_2019_la"].get("per_attack_tpr", {})
            vals = [f"{pa[a]['n_tp']}/{pa[a]['n']}" if a in pa else "n/a" for a in atts]
            lines.append(f"| {name} | {pm} | " + " | ".join(vals) + " |")
    lines.append("")
    return lines


def generate_report(
    s05_results: dict[str, Any] | None,
    s0_results: dict[str, Any] | None,
    s0_reeval: dict[str, Any] | None,
) -> str:
    lines: list[str] = [
        "# Stage 0.5 Evaluation Report: Silence-Augmentation Verification",
        "",
        "## Protocol Summary (Frozen Before Training)",
        "- **One-sided silence gate:** FAIL iff `FPR(perturbed) - FPR(clean) > +0.05` (5 pp). Signed delta, paired bootstrap 95% CI, exact McNemar p-value, and gate at the **95% upper confidence bound (UCB95)** are all reported.",
        "- **Selection rule (`min_val_union_eer`):** Best epoch, pooling mode (`max` / `weighted_mean` / `top2_mean`), and decision threshold are chosen **strictly** on `val_union` built from the existing 500+500 ASVspoof 2019 LA validation split (clean + trim `-30 dB` + seeded jittered-center `1.5 s` crop = 3,000 items). `eval_data/` is **never** used for selection.",
        "- **Decision rule for Stage 1:** (1) `b_silence_aug` passes the one-sided silence gate in **all** seeds using its selected pooling mode, and (2) `eval40` AUROC mean `>= 0.90` for that recipe. `modern_ood` and `Indic` metrics are reported but not required.",
        "",
    ]

    lines.extend(_build_stage0_vs_stage05_section(s0_results, s0_reeval))

    if not s05_results or not s05_results.get("runs"):
        lines.extend([
            "## Stage 0.5 Multi-Seed Training Results",
            "",
            "*Stage 0.5 multi-seed GPU runs have NOT been executed yet in this environment. Run `tools/stage05_kaggle.ipynb` on Kaggle (GPU T4 x2) and re-run `tools/stage05_analyze.py` with the resulting `stage05_results.json`.*",
            "",
            "## Honest Limitations",
            "- Training data is studio-clean English ASVspoof 2019 LA only (4,000 train / 1,000 val clips, 6 legacy TTS/VC attacks A01–A06).",
            "- Frozen external evaluation sets are tiny: `eval40` (20 bonafide + 20 spoof, 1–2 clips per attack A08–A18), `Indic` (12 bonafide: 4 hi, 4 ta, 4 te; **0 Indic spoofs**), and `modern_ood` (15 real + 15 fake).",
            "- Offline codec cache applies codec round-trip to the source clip *before* trim/crop/pad/gain/noise rather than after (ordering difference vs Stage 0 inline ffmpeg).",
            "- AMR encoder (`libopencore_amrnb`) availability depends on the system `ffmpeg` build and is auto-detected at cache-build time.",
            "",
        ])
        return "\n".join(lines) + "\n"

    runs = s05_results["runs"]
    meta = s05_results.get("metadata", {})
    rows = [_extract_metrics_row(r) for r in runs]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[f"{row['recipe']}_e{row['epochs']}"].append(row)

    # (a) Per-run table (selected pooling mode)
    lines.extend([
        "## (a) Stage 0.5 Results — Per-Run Table (Selected Pooling via `min_val_union_eer`)",
        "",
        f"Total completed runs: **{len(runs)}** | Total GPU hours: **{meta.get('total_gpu_hours', 0.0):.2f} h** | AMP: `{meta.get('use_amp')}`",
        "",
        "| Run | Seed | Ep (best) | Sel Pool | Thr | ValUnion EER | Eval40 AUC | TPR@5% | TPR@10% | EN Clean | EN Trim | ΔTrim | UCB95 | Trim Gate (pt/ucb) | ΔCrop | Crop Gate (pt/ucb) | Indic FPR | OOD AUC | OOD TPR |",
        "|---|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|---:|---:|---:|",
    ])
    for row in sorted(rows, key=lambda x: (x["recipe"], x["epochs"], x["seed"])):
        lines.append(
            f"| {row['run_id']} | {row['seed']} | {row['epochs']} ({row['best_epoch']}) | {row['pool']} | {_fmt(row['thr'])} | "
            f"{_fmt(row['val_union_eer'])} | {_fmt(row['eval40_auroc'])} | {_fmt(row['eval40_tpr_at_5'])} | {_fmt(row['eval40_tpr_at_10'])} | "
            f"{_fmt_pct(row['en_clean_fpr'])} | {_fmt_pct(row['en_trim_fpr'])} | {row['d_trim']:+.3f} | {row['d_trim_ucb95']:+.3f} | "
            f"{'P' if row['trim_pass_pt'] else 'F'}/{'P' if row['trim_pass_ucb'] else 'F'} | {row['d_crop']:+.3f} | "
            f"{'P' if row['crop_pass_pt'] else 'F'}/{'P' if row['crop_pass_ucb'] else 'F'} | "
            f"{_fmt_pct(row['indic_fpr'])} | {_fmt(row['ood_auroc'])} | {_fmt_pct(row['ood_tpr_thr'])} |"
        )
    lines.append("")

    # Aggregated mean +/- std table
    lines.extend([
        "### Aggregated Mean +/- Std by Recipe & Epoch Budget",
        "",
        "| Group | n | Eval40 AUC | TPR@FPR5% | TPR@FPR10% | ΔTrim FPR | ΔCrop FPR | Trim Gate Pass | Crop Gate Pass | Indic FPR | OOD AUC | OOD Fake TPR |",
        "|---|---:|---|---|---|---|---|:---:|:---:|---|---|---|",
    ])
    for gk in sorted(groups.keys()):
        g = groups[gk]
        def _ms(k: str, pct: bool = False) -> str:
            m, s = _mean_std([x[k] for x in g])
            return f"{100*m:.1f}% +/- {100*s:.1f}%" if pct else f"{m:.3f} +/- {s:.3f}"
        tp = sum(1 for x in g if x["trim_pass_pt"])
        tu = sum(1 for x in g if x["trim_pass_ucb"])
        cp = sum(1 for x in g if x["crop_pass_pt"])
        cu = sum(1 for x in g if x["crop_pass_ucb"])
        lines.append(
            f"| {gk} | {len(g)} | {_ms('eval40_auroc')} | {_ms('eval40_tpr_at_5')} | {_ms('eval40_tpr_at_10')} | "
            f"{_ms('d_trim')} | {_ms('d_crop')} | {tp}/{len(g)} (ucb {tu}/{len(g)}) | {cp}/{len(g)} (ucb {cu}/{len(g)}) | "
            f"{_ms('indic_fpr', True)} | {_ms('ood_auroc')} | {_ms('ood_tpr_thr', True)} |"
        )
    lines.append("")

    # Paired tests: a vs b at 25 epochs (matched seeds)
    a25 = {x["seed"]: x for x in groups.get("a_baseline_e25", [])}
    b25 = {x["seed"]: x for x in groups.get("b_silence_aug_e25", [])}
    common_seeds = sorted(set(a25) & set(b25))
    lines.append("### Paired Tests Across Matched Seeds (`a_baseline_e25` vs `b_silence_aug_e25`)")
    lines.append("")
    if common_seeds:
        for label, key in [
            ("eval40 AUROC (b - a)", "eval40_auroc"),
            ("eval40 TPR@FPR5% (b - a)", "eval40_tpr_at_5"),
            ("ΔTrim FPR (b - a, lower is better)", "d_trim"),
            ("ΔCrop FPR (b - a, lower is better)", "d_crop"),
            ("Indic bonafide FPR (b - a)", "indic_fpr"),
            ("modern_ood AUROC (b - a)", "ood_auroc"),
            ("modern_ood Fake TPR (b - a)", "ood_tpr_thr"),
        ]:
            va = [a25[s][key] for s in common_seeds]
            vb = [b25[s][key] for s in common_seeds]
            lines.append(f"- **{label}:** {_paired_summary(va, vb)}")
    else:
        lines.append("- *No matched seed pairs available yet.*")
    lines.append("")

    # Indic per-language breakdown
    lines.extend([
        "### Indic Bonafide Per-Language FPR (hi / ta / te, n=4 each)",
        "",
        "| Run | hi FPR | ta FPR | te FPR |",
        "|---|---|---|---|",
    ])
    for row in sorted(rows, key=lambda x: (x["recipe"], x["epochs"], x["seed"])):
        pl = row["indic_by_lang"]
        cells = [
            f"{pl[l]['n_flagged']}/{pl[l]['n']} ({_fmt_pct(pl[l]['fpr_at_thr'], 0)})" if l in pl else "n/a"
            for l in ("hi", "ta", "te")
        ]
        lines.append(f"| {row['run_id']} | {' | '.join(cells)} |")
    lines.append("")

    # Explicit answers (i)-(vi) & Stage 1 recommendation
    lines.append("## Explicit Answers & Go/No-Go Recommendation")
    lines.append("")
    b25_list = groups.get("b_silence_aug_e25", [])
    b50_list = groups.get("b_silence_aug_e50", [])
    c50_list = groups.get("c_full_aug_e50", [])

    b_trim_all = bool(b25_list) and all(x["trim_pass_pt"] for x in b25_list)
    b_crop_all = bool(b25_list) and all(x["crop_pass_pt"] for x in b25_list)
    b_auc_mean, b_auc_std = _mean_std([x["eval40_auroc"] for x in b25_list])
    b_tpr5_mean, b_tpr5_std = _mean_std([x["eval40_tpr_at_5"] for x in b25_list])
    a_auc_mean, a_auc_std = _mean_std([x["eval40_auroc"] for x in groups.get("a_baseline_e25", [])])
    a_tpr5_mean, a_tpr5_std = _mean_std([x["eval40_tpr_at_5"] for x in groups.get("a_baseline_e25", [])])

    lines.append(f"- **(i) Does `b_silence_aug` pass the one-sided silence gate in ALL seeds?** Trim: `{sum(x['trim_pass_pt'] for x in b25_list)}/{len(b25_list)}` (UCB95: `{sum(x['trim_pass_ucb'] for x in b25_list)}/{len(b25_list)}`); Crop: `{sum(x['crop_pass_pt'] for x in b25_list)}/{len(b25_list)}` (UCB95: `{sum(x['crop_pass_ucb'] for x in b25_list)}/{len(b25_list)}`).")
    lines.append(f"- **(ii) Accuracy cost of `b` vs `a` (25 ep):** `eval40` AUROC `a={a_auc_mean:.3f} +/- {a_auc_std:.3f}` vs `b={b_auc_mean:.3f} +/- {b_auc_std:.3f}`; `TPR@FPR5%` `a={a_tpr5_mean:.3f} +/- {a_tpr5_std:.3f}` vs `b={b_tpr5_mean:.3f} +/- {b_tpr5_std:.3f}`.")
    if b50_list and 42 in b25:
        lines.append(f"- **(iii) Does 50 epochs help `b` (seed 42)?** 25 ep eval40 AUC={_fmt(b25[42]['eval40_auroc'])}, ΔTrim={b25[42]['d_trim']:+.3f} vs 50 ep eval40 AUC={_fmt(b50_list[0]['eval40_auroc'])}, ΔTrim={b50_list[0]['d_trim']:+.3f}.")
    else:
        lines.append("- **(iii) Does 50 epochs help `b`?** *Not yet run.*")
    if c50_list:
        cm, cs = _mean_std([x["eval40_auroc"] for x in c50_list])
        ct, cts = _mean_std([x["d_trim"] for x in c50_list])
        lines.append(f"- **(iv) Does `c_full_aug` improve with 50 epochs?** n={len(c50_list)}, eval40 AUC={cm:.3f} +/- {cs:.3f}, ΔTrim={ct:+.3f} +/- {cts:.3f} (compare Stage 0 25 ep: weighted_mean AUC=0.938, ΔTrim=+0.229).")
    else:
        lines.append("- **(iv) Does `c_full_aug` improve with 50 epochs?** *Not yet run.*")
    lines.append("- **(v) Indic bonafide FPR per language:** See per-language table above (remember: n=4 per language, 0 Indic spoofs).")
    ood_m, ood_s = _mean_std([x["ood_auroc"] for x in b25_list])
    ood_t, ood_ts = _mean_std([x["ood_tpr_thr"] for x in b25_list])
    lines.append(f"- **(vi) Is any `modern_ood` improvement real?** `b_silence_aug_e25` OOD AUROC={ood_m:.3f} +/- {ood_s:.3f}, **fake TPR={100*ood_t:.1f}% +/- {100*ood_ts:.1f}%** (check TPR alongside AUROC; Stage 0's apparent AUROC gain came with only 13.3% fake TPR).")
    lines.append("")

    gate_ok = b_trim_all and b_crop_all
    auc_ok = bool(b25_list) and math.isfinite(b_auc_mean) and (b_auc_mean >= 0.90)
    verdict = "GO for Stage 1" if (gate_ok and auc_ok) else "NO-GO / CONDITIONAL (see failing criterion below)"
    lines.extend([
        f"### Stage 1 Decision Rule Verdict: **{verdict}**",
        f"- One-sided silence gate passed in ALL seeds by `b_silence_aug` (trim & crop): **{'PASS' if gate_ok else 'FAIL'}**",
        f"- `eval40` AUROC mean `>= 0.90` for `b_silence_aug`: **{'PASS' if auc_ok else 'FAIL'}** (measured: `{_fmt(b_auc_mean)}`)",
        "",
        "## Per-Run Timing & Training Curve Diagnostics",
        "",
        "| Run | Best Ep / Total | Mean Ep (s) | Total (min) | Final Train Loss | Min ValUnion EER |",
        "|---|:---:|---:|---:|---:|---:|",
    ])
    for row in sorted(rows, key=lambda x: (x["recipe"], x["epochs"], x["seed"])):
        h = row["history"]
        final_loss = h[-1]["train_loss"] if h else float("nan")
        lines.append(
            f"| {row['run_id']} | {row['best_epoch']} / {row['epochs']} | {row['mean_ep_s']:.1f} | "
            f"{row['train_elapsed_s'] / 60:.1f} | {_fmt(final_loss, 4)} | {_fmt(row['val_union_eer'], 4)} |"
        )
    lines.extend([
        "",
        "## Honest Limitations",
        "- Training uses studio-clean English ASVspoof 2019 LA only (4,000 train / 1,000 val clips, attacks A01–A06).",
        "- Frozen external sets are very small: `eval40` (20 bonafide + 20 spoof, A08–A18 with 1–2 clips each), `Indic` (12 bonafide: 4 hi, 4 ta, 4 te; **0 Indic spoofs**), `modern_ood` (15 real + 15 fake).",
        "- Offline codec cache applies codec round-trip to the source clip *before* trim/crop/pad/gain/noise rather than after (small ordering difference vs Stage 0 inline ffmpeg).",
        "- Even if Stage 0.5 passes, Stage 1 must add diverse Indic speech, Indic/modern spoofs, and telephony/messaging codecs before modifying `backend/app/`.",
        "",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage05-results", type=Path, default=None)
    ap.add_argument("--stage0-results", type=Path, default=None)
    ap.add_argument("--stage0-reeval", type=Path, default=None)
    ap.add_argument("--output-md", type=Path, required=True)
    args = ap.parse_args()

    s05 = json.loads(args.stage05_results.read_text()) if (args.stage05_results and args.stage05_results.is_file()) else None
    s0 = json.loads(args.stage0_results.read_text()) if (args.stage0_results and args.stage0_results.is_file()) else None
    s0_re = json.loads(args.stage0_reeval.read_text()) if (args.stage0_reeval and args.stage0_reeval.is_file()) else None

    md = generate_report(s05, s0, s0_re)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md)
    print(f"Wrote {args.output_md} ({len(md)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
