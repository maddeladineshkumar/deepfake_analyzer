# Stage 0 Pilot: AASIST-L Silence-Robust Augmentation

Tests whether symmetric silence-robust and channel/acoustic augmentations remove the leading-silence shortcut discovered by `tools/diagnose_aasist_domain.py` — **without** touching `backend/app/`, thresholds, or the deployed model (`backend/app/models/aasist_l_int8.onnx`).

## Files (committed)
- `tools/stage0_pilot_config.json` — single source of truth for seed, data counts, attacks, augmentation ranges, training hyperparams, and `< 5 pp` acceptance gate.
- `tools/prepare_asvspoof_pilot.py` — extracts a balanced, speaker-disjoint 16 kHz mono WAV subset from `Bisher/ASVspoof_2019_LA` `train` parquet (`1,512.61 MiB`, under the ~6 GB cap), measures leading/trailing silence stats by class, and logs SHA-256 hashes of all files and split lists.
- `tools/train_aasist_pilot.py` — trains the official `clovaai/aasist` `AASISTLModel` (`85,306` params, imported from `tools/export_aasist_onnx.py`) across 3 identical-seed/hyperparam regimes:
  - `(a) a_baseline`: no silence or channel augmentation.
  - `(b) b_silence_aug`: symmetric random leading/trailing trim (`-30` to `-45 dB`), random pad (`0.0–1.5 s`), and random active-speech crops (`1.5–4.04 s`) on **both** classes.
  - `(c) c_full_aug`: `(b)` + symmetric RMS gain (`0.02–0.15`), additive noise (`SNR 5–25 dB`), SR round-trips (`8/16/22.05/44.1/48 kHz`), and `Opus`/`MP3` codecs via `ffmpeg`.
- `tools/stage0_pilot_colab.ipynb` — turnkey Colab T4 GPU notebook.

## Why Colab GPU for the 3 Full Runs?
Measured on local `AMD Ryzen 9 8945HS` (16 logical CPUs):
- `threads=8, bs=4`: `2.31 s/step` (`576.6 ms/sample`) → **~48.1 min/epoch** on 5,000 samples.
- `threads=16, bs=16`: `10.65 s/step` (`665.6 ms/sample`) → **~55.5 min/epoch** (`bs=32` OOM-killed).
- 3 runs × 25 epochs × 4,000 train samples would take **~48 hours** on CPU.

## Reproduce
### Full 3-run ablation (Colab T4 GPU)
Open `tools/stage0_pilot_colab.ipynb` on Colab with **T4 GPU**, or run:
```bash
python tools/prepare_asvspoof_pilot.py --config tools/stage0_pilot_config.json
python tools/train_aasist_pilot.py --config tools/stage0_pilot_config.json --device cuda --output-dir runs/stage0_pilot
```

### Tiny local CPU smoke test (pipeline check only)
```bash
./.venv/bin/python tools/train_aasist_pilot.py \
  --config tools/stage0_pilot_config.json --device cpu \
  --epochs 1 --max-train 32 --max-val 24 --batch-size 4 --num-workers 0 \
  --output-dir runs/smoke_test --disable-codec-aug
```

## Notes
- Data and checkpoints live exclusively under gitignored `runs/` (and frozen `eval_data/` is never modified).
- `eval_data/indic/` contains **0 Indic spoofs**; Indic evaluation reports FPR on bonafide clips only.
