# Real-Data Evaluation Set (`eval_data/`)

Audio clips, photos, and the generated `eval_data/MANIFEST.json` are **gitignored** and must never be committed. Only this README, `.gitignore`, and `tools/fetch_real_eval_data.py` are tracked in Git.

## Reproduce

```bash
./.venv/bin/python tools/fetch_real_eval_data.py
```

The script uses fixed random seed `42`, is idempotent (skips existing files), enforces a `1.5 GB` download cap, and records the source URL, license, original sample rate, duration, speaker/attack ID, and SHA-256 hash of every file in `eval_data/MANIFEST.json`.

## Contents & Licenses

- `asvspoof_2019_la/` (40 WAV, 16 kHz mono): 20 bonafide + 20 spoof (`A08`–`A18`) from `Bisher/ASVspoof_2019_LA` unseen `test` split via Hugging Face `datasets-server` `/rows` API (`ODC-By 1.0`, ASVspoof 2019 corpus; HF mirror card leaves license unset).
- `indic/{hi,ta,te}/` (12 original OGG/WAV): 4 Hindi, 4 Tamil, 4 Telugu human speech clips from Wikimedia Commons / Lingua Libre (`CC0` / `CC BY-SA 4.0`). Exact earlier clips were fetched first; `Kanninun Cirutampu.ogg` (270.25 s) was excluded by duration filter and `Naalayira Divya Prabandam` had no matching audio file under that title.
- `english/librispeech/` (10 WAV, 16 kHz mono): `openslr/librispeech_asr` `test.clean` (`CC-BY-4.0`).
- `english/benchmark_repo/` (5 WAV): copies of `tests/benchmark_data/audio/authentic_audio_1..5.wav` (originals untouched; local repo fixtures).
- `modern_ood/{real,fake}/` (30 FLAC): 15 real (`44.1 kHz`) + 15 fake (`16 kHz`) from `garystafford/deepfake-audio-detection` (`CC-BY-4.0`).
- `photos/` (12 JPG): copied from local `.pytest_cache/real_photos/` (Wikimedia Commons CC-licensed per `FINAL_PROJECT_REPORT.md`; exact per-file URLs/licenses not stored in repo).
