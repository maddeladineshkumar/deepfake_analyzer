# Stage 0.5: Silence-Augmentation Verification Suite

Verifies whether symmetric silence augmentation fixes AASIST-L's leading-silence shortcut across multiple seeds, longer training schedules, and a corrected evaluation protocol — **without** modifying `backend/app/`, thresholds, or the deployed model (`backend/app/models/aasist_l_int8.onnx`).

[Eight-run results and audit](../docs/stage05/RESULTS.md) · [Kaggle rerun and research plan](../docs/stage05/RESEARCH_PLAN.md) · [Security criteria](../docs/stage05/SECURITY.md)

## Rerunning after the worker fix

The archived run at `0f3f7a5` predates the `shared_epoch_v1` augmentation protocol. Persistent workers now see the current epoch. Use a clean Kaggle session with **no old Stage 0.5 inputs** or a fresh `--output-dir`. Rebuild the pilot and repeat the AMP check. Legacy summaries and resume checkpoints are rejected by the new trainer. Use the original revision in a separate checkout only for historical replication with trusted inputs.

## Files (committed)
- `tools/stage05_config.json` — single source of truth for expected Stage 0 split hashes, pre-declared `min_val_union_eer` selection rule, one-sided silence gate (`<= +5 pp`), codec cache list (`opus_12k/16k/24k/32k`, `mp3_32k/64k`, optional `amr_nb_12k2`), and the Priority A→D experiment queue.
- `tools/stage05_eval.py` — corrected evaluation protocol & Stage 0 checkpoint re-evaluator:
  - One-sided silence gate (`FAIL iff FPR(perturbed) - FPR(clean) > +0.05`) + 95% upper confidence bound (UCB95) gate + signed delta + paired bootstrap 95% CI + exact McNemar p-values.
  - Validation-only `val_union` builder (existing 500+500 speaker-disjoint ASVspoof val clips: clean + `-30 dB` trim + seeded jittered-center `1.5 s` crop = 3,000 items). Selects best epoch, pooling mode (`max` / `weighted_mean` / `top2_mean`), and decision threshold strictly on `val_union` — **never** touching `eval_data/`.
  - Added metrics with 95% CIs: `TPR@FPR5%`, `TPR@FPR10%` (`eval40` & `modern_ood`), per-attack `eval40` TPR (`A08`–`A18`), and Indic per-language bonafide FPR (`hi`/`ta`/`te`).
- `tools/train_aasist_stage05.py` — fast, resume-safe, multi-seed, parallel T4 x2 trainer & profiler:
  - Reuses `AASISTLModel` from `tools/export_aasist_onnx.py` and core audio helpers from `tools/train_aasist_pilot.py`.
  - Speed-ups: RAM waveform cache (~320 MiB), multi-worker `DataLoader` (`persistent_workers=True`), offline codec cache (`--build-codec-cache`, auto-detecting AMR availability), batched `val_union` GPU inference (`bs=64`), and optional FP16 AMP (`--amp`, gated behind `--verify-amp` 2-epoch equivalence test).
  - Profiling (`--profile-only --profile-mode <mode>`): breaks down epoch time into data/aug wait, H2D transfer, fwd/bwd/step, and `val_union` eval.
  - Resume-safe: writes `last.pt` every epoch, `best.pt` on `val_union` EER improvement, `summary.json` per completed run, and atomically updates `stage05_results.json` after every run.
- `tools/stage05_analyze.py` — computes mean ± std, per-seed tables, paired tests (`a` vs `b`), Indic per-language & per-attack summaries, Stage 0 vs Stage 0.5 comparison, explicit answers (i)–(vi), and Stage 1 go/no-go verdict.
- `tools/stage05_kaggle.ipynb` — turnkey Kaggle **GPU T4 x2** notebook with plain-language instructions, auto-resume, auto re-evaluation of attached `stage0_pilot_results.zip`, profiling, AMP equivalence check, and compact output archive (`/kaggle/working/stage05_results.zip`).

## Speed-Up Transparency Note
- Stage 0's `c_full_aug` applied inline `ffmpeg` codec round-trips *after* trim/crop/pad/gain/noise (~123 s/epoch overhead on T4).
- Stage 0.5's offline codec cache pre-encodes each raw 16 kHz training clip once and swaps in the cached waveform *before* trim/crop/pad/gain/noise. This ordering difference is explicitly recorded in every `summary.json` (`codec_cache_applied_before_waveform_aug: true`).

## Re-Evaluate Existing Stage 0 Checkpoints Locally
```bash
./.venv/bin/python tools/stage05_eval.py \
  --config tools/stage05_config.json \
  --stage0-results runs/stage0_archive/runs/stage0_pilot/stage0_results.json \
  --checkpoint a_baseline=runs/stage0_archive/runs/stage0_pilot/a_baseline/best.pt \
  --checkpoint b_silence_aug=runs/stage0_archive/runs/stage0_pilot/b_silence_aug/best.pt \
  --checkpoint c_full_aug=runs/stage0_archive/runs/stage0_pilot/c_full_aug/best.pt \
  --device cpu --batch-size 32 \
  --output runs/stage05/stage0_reeval_local.json
```

## Run Full Stage 0.5 Experiments (Kaggle GPU T4 x2)
Open `tools/stage05_kaggle.ipynb` on Kaggle with **Accelerator: GPU T4 x2** and **Internet: On**, optionally attach `stage0_pilot_results.zip` as a Kaggle Dataset (**Add Input**), and click **Save Version -> Save & Run All (Commit)**.

## Rules
- Never commit `runs/`, `eval_data/`, `.env`, tokens, checkpoints, or raw datasets.
- `eval_data/` stays frozen and is never used for checkpoint, pooling, or threshold selection.
