# What the eight Kaggle runs establish

**Decision · Keep the checkpoints for research. Do not promote a model or change the app threshold.** The 25-epoch silence recipe improved ranking on the 40-clip English test. At the threshold selected before external evaluation it caught just over half the English fakes and fewer than one in six modern fakes. Its largest practical failure was missing synthetic speech while also flagging genuine speech in the intended languages.

[Next experiment and research proposal](RESEARCH_PLAN.md) · [Security and release criteria](SECURITY.md) · [Training guide](../../tools/README_stage05.md)

## Read the scores as decisions

The repository calls this **Stage 0.5** (`stage05`). A = baseline, B = randomized trim, crop and padding, C = B plus channel and acoustic changes. Each row uses its own validation-selected checkpoint, pooling and strict `score > threshold` rule. TP/FP means fakes caught / genuine clips falsely flagged. Both accuracy columns use balanced sets, so they also equal balanced accuracy. AUC measures ranking across thresholds.

- **Eval40** has 20 fakes and 20 genuine clips. **Modern** has 15 of each.
- **English** counts false alarms on the same 35 genuine clips under three conditions. These include Eval40's 20 genuine clips. **Indic** has 12 genuine clips and no fakes.

| Run | Eval40 TP/FP | Acc | AUC | Modern TP/FP | Acc | AUC | English clean/trim/crop FP | Indic FP |
|---|---|---|---|---|---|---|---|---|
| a_baseline_s42_e25 | 9/0 | 72.5% | 0.912 | 1/7 | 30.0% | 0.324 | 0/15/11 | 3 |
| a_baseline_s43_e25 | 10/4 | 65.0% | 0.795 | 2/4 | 43.3% | 0.444 | 4/9/8 | 4 |
| a_baseline_s44_e25 | 10/0 | 75.0% | 0.975 | 4/9 | 33.3% | 0.373 | 0/18/12 | 2 |
| b_silence_aug_s42_e25 | 9/0 | 72.5% | 0.895 | 1/1 | 50.0% | 0.649 | 1/1/5 | 5 |
| b_silence_aug_s42_e50 | 9/0 | 72.5% | 0.855 | 1/1 | 50.0% | 0.671 | 0/1/2 | 3 |
| b_silence_aug_s43_e25 | 12/0 | 80.0% | 0.953 | 1/2 | 46.7% | 0.604 | 2/5/8 | 3 |
| b_silence_aug_s44_e25 | 11/0 | 77.5% | 0.943 | 5/5 | 50.0% | 0.604 | 2/8/13 | 5 |
| c_full_aug_s42_e50 | 10/2 | 70.0% | 0.830 | 7/9 | 43.3% | 0.391 | 10/9/9 | 5 |

At 25 epochs, averaging the same three seeds gives the following comparison. Repeated scoring of one clip does not create independent observations.

| Metric | A | B | Change |
|---|---:|---:|---:|
| Validation union equal error rate (EER) | 27.6% | 10.1% | −17.5 pp |
| Eval40 AUC | 0.894 | 0.930 | +0.036 |
| Eval40 accuracy | 70.8% | 76.7% | +5.8 pp |
| Eval40 fake recall | 48.3% | 53.3% | +5.0 pp |
| Modern AUC | 0.381 | 0.619 | +0.239 |
| Modern accuracy | 35.6% | 48.9% | +13.3 pp |
| Modern fake recall | 15.6% | 15.6% | 0.0 pp |
| Modern genuine false positive rate (FPR) | 44.4% | 17.8% | −26.7 pp |
| Indic genuine FPR | 25.0% | 36.1% | +11.1 pp |

Changes use unrounded values. The entire modern accuracy improvement came from fewer false alarms. Even a classifier that always chose genuine would score 50% on this particular balanced set.

### Why the report's 71.7% recall can mislead

[`compute_tpr_at_fpr`](../../tools/stage05_eval.py) uses the evaluation negatives themselves to locate an empirical ROC point. B's **71.7%** Eval40 recall at up to 5% FPR describes that curve. The frozen thresholds actually caught **9, 12 and 11 out of 20** with zero false alarms each. Even 0/20 has a two-sided Wilson 95% upper endpoint of 16.1% for independent trials.

On modern audio all three B25 empirical recalls at up to 5% FPR were **zero**. With 15 negatives a single error is already 6.7%. Nine of the 15 fakes escaped every B25 run, and none was caught by all three. A lower threshold could change the trade-off but cannot repair the weak ranking. Never fit one to these 30 clips.

### Where the errors concentrate

| B25 seed | Best epoch, pool, threshold | English trim FPR change (upper 95%) | English crop FPR change (upper 95%) | Hindi / Tamil / Telugu false alarms out of four each |
|---|---|---:|---:|---:|
| 42 | 23, max, 0.4729 | 0.0 (+5.7) pp | +11.4 (+22.9) pp | 3 / 2 / 0 |
| 43 | 24, weighted mean, 0.4195 | +8.6 (+17.1) pp | +17.1 (+28.6) pp | 2 / 1 / 0 |
| 44 | 25, weighted mean, 0.5615 | +17.1 (+28.6) pp | +31.4 (+45.7) pp | 3 / 2 / 0 |

- The [predeclared gate](../../tools/stage05_config.json) requires mean Eval40 AUC ≥ 0.90 and both signed increases ≤ 5 percentage points for every B25 seed. AUC passes. Trim passes 1/3 and crop 0/3. Both pass 0/3 using the one-sided paired bootstrap upper bounds. Seed 42's unchanged trim count hides one new alert and one cleared alert.
- The crop effect already appears on validation. B25 clean FPR averaged 1.9%, trim 11.3% and crop 17.1% using the common threshold within each seed. On the external crop, the 20 ASVspoof real clips contributed 2/3/4 alerts by seed, ten LibriSpeech clips 2/2/5 and five repository fixtures 1/3/4. Keep fixtures separate in future results.
- Both A10 clips and the single A18 clip were missed in all three runs. Both A08 and both A09 clips were always detected. These are investigation leads. One or two examples cannot characterize a generator.
- Two Hindi clips and one Tamil clip were always flagged. Zero flags on four Telugu clips cannot establish language robustness. Language, recording source, speaker and sample rate are entangled here. Indic fake recall is unknown.
- B50 seed 42 reduced validation EER from 8.53% to 4.60%, yet Eval40 AUC fell from 0.895 to 0.855 and modern recall stayed at 1/15. C50 passed both point gates partly because it already flagged 10/35 clean clips. It flagged 9/15 modern genuine clips and failed both upper-bound gates. One seed cannot isolate an effect of codecs, training duration or augmentation order.

The report's paired test for modern AUC gives p = 0.038 across three seeds among seven comparisons. This is exploratory. It does not account for sampling new speakers or for multiple comparisons. Prioritize matched, speaker-level intervals on fresh data.

## Two findings that change the next run

**Silence predicts labels without a neural network.** Median leading silence measured at −40 dB was 0.95 s genuine versus 0.42 s fake on training data. Ranking shorter leading silence as more suspicious gives 0.699 train and 0.648 validation AUC. Ranking smaller silence fraction gives 0.687 and **0.704**. Shorter total duration gives only 0.534 and 0.485. These are descriptive probes of the pilot manifest, not evidence of which features the network necessarily used. [Müller et al.](https://www.isca-archive.org/asvspoof_2021/muller21_asvspoof.html) reported this problem on ASVspoof.

**The original workers could replay the same augmentation.** At `0f3f7a5`, the parent updated a Python integer on its dataset while [persistent PyTorch workers](https://docs.pytorch.org/docs/stable/data.html) retained their copies. The seed depends on epoch and sample index. All eight summaries record four workers. A local reproduction with 12 synthetic waveforms and the archived configuration produced 12/12 identical waveforms across epochs 1 and 2 with persistence, versus 0/12 with workers restarted. Shuffling still changed ordering. The archive contains no per-epoch waveform hashes, so this is a reproduced mechanism, not a direct measurement on Kaggle.

The [trainer fix](../../tools/train_aasist_stage05.py) shares the epoch between workers. After the change 0/12 repeated across epochs and replaying epoch 1 matched exactly. [Regression tests](../../tests/test_stage05_augmentation.py) cover B and C. Old summaries and resume checkpoints cannot be combined with this protocol. The effect on detection accuracy is unmeasured.

## Archive and notebook audit

- Input was `stage05_results.zip` dated 24 December 2026, SHA-256 `54827ac41ef56b0c06ffcd3eb445e0e48b80db9250535e218fd28ec4d04fed03`. The recorded training revision is `0f3f7a50820837f9ee5ed1bf56e6334edd01cbb9`. The Stage 0.5 config digest matches. The [notebook](../../tools/stage05_kaggle.ipynb) pulls a moving branch. Its local Cell 7 differs from that revision in missing-file handling. The archive includes an AMP result, but no executed notebook or full console transcript.
- The eight summaries agree with the merged JSON and all eight best checkpoint digests match. The pilot manifest and checksum list match their recorded hashes. Source and split hashes recorded in the manifest match the config. Raw waveforms and the source parquet are absent from the ZIP. Hash agreement checks internal consistency only.
- ASVspoof 2019 LA training split, A01–A06, 4,000 balanced training clips from 16 speakers and 1,000 balanced validation clips from four others. No shared speaker ID, source row, filename ID or listed waveform hash across those partitions. Clean, trimmed and jittered 1.5 s validation variants yield 3,000 views of 1,000 originals. Selection minimized union EER across epochs and three pooling methods. The app uses max pooling, so two B25 seeds have a serving mismatch.
- The archived evaluation manifest hash starts `90ffd49e`, the local one `706a4fdb`. All 97 audio paths agree with the predictions. The ZIP omits that manifest, so byte identity is unverified. [Local provenance](../../eval_data/README.md) records modern genuine sources at 44.1 kHz and fakes at 16 kHz. This perfectly separates labels in local metadata. Resampling may leave bandwidth cues. Do not infer that the model read file metadata.
- No Stage 0 re-evaluation shipped in the ZIP. The local re-evaluation reports missing validation waveforms and uses old thresholds. The [earlier app report](../../FINAL_PROJECT_REPORT.md) concerns different weights and operating conditions. Its 97.5% Eval40 accuracy is not a Stage 0.5 result.
- Two T4s, FP32, 18.30 summed training GPU-hours. The two-epoch AMP probe was 2.04× faster but exceeded the EER tolerance (0.0207 versus 0.015). The cache built 24,000 variants in 44.3 minutes, covering four Opus and two MP3 rates, skipping AMR. C applies cached codecs before the other transforms. Only 8/10 configured jobs appear. Priority D C50 seeds 43 and 44 are absent. The 8.5-hour queue budget is checked between jobs. The ZIP does not establish why they stopped.

### Reproduce the counts

Run from the repository root with Python 3.10+ and the original trusted archive. The [audit tool](../../tools/stage05_archive_audit.py) reads JSON and hashes stored bytes without extracting the ZIP or deserializing weights. It checks the selected threshold, recalculates AUC with half credit for ties, and prints the first table. It does not run inference.

```bash
python tools/stage05_archive_audit.py "$HOME/Downloads/stage05_results.zip"
python -m pytest -q tests/test_stage05_augmentation.py tests/test_stage05_archive_audit.py
```
