# Can a voice-note detector tell compression damage from synthetic speech?

**Proposed study for WhatsApp Panic Shield** · [Evidence from Stage 0.5](RESULTS.md) · [Security and release tests](SECURITY.md)

The most useful paper would ask whether a small CPU detector can **catch a previously unseen generator after real messaging transmission without disproportionate false alarms on Hindi, Tamil or Telugu speech**. English is a control. A second question is whether testing the same message under small, content-preserving changes can tell the system when to withhold judgment.

The proposed contribution is a paired evaluation of the same utterances before and after actual delivery, with disjoint speakers and generators, plus a measured trade-off between false alarms, missed fakes and inconclusive results under a CPU budget. Release a reproducible protocol and aggregate results if audio rights prevent distribution. Novelty is a hypothesis. The reviewed work already covers silence bias, multilingual data, codec robustness, paired training and uncertainty separately.

## 1. The next Kaggle session

Repeat **A25 and B25, seeds 42–44**, with the worker fix. Hold the original sampler, augmentation probabilities, optimizer, schedule, validation union and selection rule fixed. This isolates whether redrawing augmentations helps. Do this before adding losses, an ensemble or more epochs. The full C50 recipe bundles several changes, and two additional seeds cannot disentangle them.

Use a fresh project directory in Kaggle, two T4s and no attached prior results. Run [notebook](../../tools/stage05_kaggle.ipynb) Cells 1–4, verifying the checkout contains `0b2d5ed` after Cell 2. Skip restore and codec caching. For this matched FP32 run, replace Cells 5–8 in the working session with the following cell. Cell 9 can generate the standard report and ZIP because the output directory is unchanged.

```python
import json, subprocess, sys
from pathlib import Path

subprocess.run(["git", "merge-base", "--is-ancestor", "0b2d5ed", "HEAD"], check=True)
out = Path("runs/stage05")
assert not out.exists() or not any(out.iterdir()), "Start with a fresh Stage 0.5 directory"
cfg = json.loads(Path("tools/stage05_config.json").read_text())
pilot = json.loads(Path("runs/pilot_data/pilot_manifest.json").read_text())
assert all(pilot[k] == v for k, v in cfg["expected_stage0_hashes"].items())
subprocess.run([
    sys.executable, "tools/train_aasist_stage05.py",
    "--config", "tools/stage05_config.json", "--output-dir", str(out),
    "--device", "cuda", "--parallel-gpus", "--priorities", "A",
    "--max-wall-hours", "8.5", "--strict-hashes",
], check=True)
jobs = json.loads((out / "stage05_results.json").read_text())["runs"]
assert {j["run_id"] for j in jobs} == {
    j["id"] for j in cfg["experiment_queue"] if j["priority"] == "A"
}
assert all(j["augmentation_protocol"] == "shared_epoch_v1" and not j["use_amp"] for j in jobs)
```

Estimate **11 summed GPU-hours or about 5.5 hours plus setup and evaluation on two T4s**, based on the old six runs. Timing may change. The wall-time check operates at job boundaries. Keep the output private. Save the executed notebook, dependency versions, git SHA, actual config, split and per-file evaluation digests, logs and any interruptions separately with the ZIP. The original Cell 9 omits the evaluation manifest. Strip private paths, signed URLs and identifiers before sharing.

For continuation, use only your own matching new run directory and remove the fresh-directory assertion after checking the job IDs, hashes and protocol. Checkpoint reload restores optimizer state but does not guarantee uninterrupted shuffle or dropout state. Before publication, save and restore Python, NumPy, CPU, CUDA and loader RNG state and verify resumed versus uninterrupted training. Treat interrupted jobs as such until verified.

**Decision after this run.** Report every seed against the archived A/B results, including the original +5 pp trim and crop gates. Preserve the historical rule even if it fails. For future development keep these exposed external clips as regression tests only. Start acquiring suitable data independently of this result. The next sections are proposed experiments and require new data and code.

## 2. What prior work changes here

| Evidence | Consequence for this study |
|---|---|
| [AASIST and AASIST-L, Jung et al.](https://arxiv.org/abs/2110.01200) and [silence bias, Müller et al.](https://www.isca-archive.org/asvspoof_2021/muller21_asvspoof.html) | Keep the 85,306-parameter model as the CPU control. Include silence-only baselines before interpreting learned artifacts. |
| [IndicSynth, ACL 2025](https://aclanthology.org/2025.acl-long.1070/) and [Indic-CodecFake](https://helixometry.github.io/IndicFake/) | Both already address Indic speech. Distinguish TTS and voice conversion from neural codec reconstructions. A codec reconstruction alone does not establish impersonation. |
| [XMAD-Bench, EACL 2026](https://aclanthology.org/2026.findings-eacl.162/) and [Deepfake-Eval-2024](https://arxiv.org/abs/2503.02857) | Report an unseen-source test as well as an unseen-generator test. A random clip split cannot establish either. Use independent in-the-wild material only if permissions and labels are adequate. |
| [RawBoost](https://arxiv.org/abs/2111.04433) and [ADD-C](https://arxiv.org/abs/2504.12423) | Include a conventional channel augmentation control. Distinguish simulated codecs from actual received files. Network packet loss in calls is a separate condition from stored voice messages. |
| [Wav2vec 2.0 anti-spoofing, Tak et al.](https://arxiv.org/abs/2202.12233) and [RAPTOR preprint](https://arxiv.org/abs/2603.06164) | Compare multilingual self-supervised speech features against the raw-waveform student. Perturbation-based uncertainty already has precedent. Measure its incremental value over a simple score margin. |
| [PCL-NET preprint](https://arxiv.org/abs/2610.07216) | Paired consistency for compressed and uncompressed speech is prior art. Test whether preserving the class margin across **measured delivery paths** improves the worst language under a tight CPU budget. |
| [ASVspoof 5 results](https://arxiv.org/abs/2601.03944) and [evaluation plan](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf) | Report both ranking and decisions at a frozen operating point. Use official scoring code and cost conventions for challenge claims. Keep the app's costs and label direction explicit. |

This is a targeted literature review. Recheck the nearest studies and publication status before submitting a paper. Do not claim a world first or transfer another paper's benchmark numbers to this app.

## 3. Build paired data before changing the backbone

1. **Development pool.** Keep ASVspoof as an English anchor. Match the [IndicSynth dataset card](https://huggingface.co/datasets/vdivyasharma/IndicSynth) to genuine [IndicSUPERB/Kathbath](https://github.com/AI4Bharat/IndicSUPERB) using the available source and target metadata. Check actual language-by-generator counts and failed generations. The card lists CC BY-NC 4.0. Check the terms for each source and model separately before training or redistributing. Segregate research-only assets. Indic-CodecFake also uses IndicSUPERB, so cross-dataset identity checks are essential.
2. **Feasible pilot.** Aim for 500 genuine and 500 synthetic originals per language across four languages for training, sampling distinct speakers first. Use separate development and calibration speakers. Count unique speakers, prompts and generator families before increasing utterances per person. If the available cells cannot be balanced, publish the gaps. The pilot sizes are planning targets, not a claim of statistical power.
3. **Independent test.** Reserve a generator family never used in training, development or calibration. For example, hold out FreeVC if available across the required languages and report the resulting TTS-to-VC shift explicitly. Add another held-out TTS family to distinguish unseen synthesis from unseen task. Obtain an independent corpus for both classes, with rights to process it. If only the source-matched split is available, restrict claims to it.
4. **Protect the split.** Build connected groups using speaker, reference/target speaker, original recording, recording session and derived variants. Split groups before augmentation. Use disjoint prompts for the final challenge where possible. Remove cross-partition exact decoded duplicates and review near-duplicates. If shared references join too many groups, quarantine the bridges or collect more data. Never split a group for balance. Check overlap with teacher training data where documented and record unknown pretraining exposure.
5. **Collect a delivery panel.** Use opted-in adults, non-sensitive scripts, test accounts and audio cleared for transmission. Capture matched genuine and synthetic samples on identical device paths. Record original, local Opus simulation, actual sent/received audio attachment, in-app voice note recorded through a controlled acoustic path, and a forwarded copy. Keep a same-room microphone control to separate re-recording from app effects. Check container, decoded PCM hash, duration, sample rate and effective bandwidth on receipt. Count identical forwards once. Hold out a device pair and an app version where possible. Without real delivery data, label results **simulated Opus**.
6. **Probe shortcuts.** Balance class within language, source, length, silence, loudness, bandwidth and channel strata. Use the same decoding pipeline on both classes. Train simple development probes on duration, silence fraction, RMS and bandwidth, separately and jointly. Measure source-rate and container predictiveness before decoding. Investigate nuisance-only AUC above 0.60 or a missing class in a stratum. Report unmatched and matched results separately.

Keep a private manifest with pseudonymous parent, speaker and reference group IDs, split, rights/consent status, language, source, generator family, independent label evidence, channel, device group, app version, transform order, rates, active seconds, hashes and rejection reason. Track both classes through every filter. Never treat a forwarded flag, speaker identity or panic vocabulary as a synthetic label.

## 4. A controlled experiment, one change at a time

After the historical rerun, use a fixed update count, seeds 42/43/44, matched preprocessing and identical development folds. For comparisons with more data, report both examples seen and unique originals. Fix pooling for each paired comparison. Start with per-message weighted mean and report max as a predeclared sensitivity analysis. Include the deployed INT8 detector unchanged on the same examples as a reference.

| Arm | Change relative to control | What would justify keeping it |
|---|---|---|
| B | Corrected silence recipe on English | Reference point for the domain gap |
| D | B with multilingual, source-matched training batches, balanced by class within language | Better unseen-generator recall at the same false-alarm budget |
| E | D with measured delivery variants or labeled simulation, one randomized view | Better received-message results, with little clean loss |
| F0 | E with two matched views, supervised on both | Separates additional exposure from consistency training |
| F1 | F0 plus paired consistency on aligned speech | Beats F0 on the primary endpoint without hiding missed fakes |
| G | Best development data recipe with frozen multilingual HuBERT or XLS-R features and a small classifier | Tests whether a stronger representation helps. Cache training features privately, scope by fold and license |
| H | Only if G helps, distill its logits into the compact model on training examples | Retain the gain after CPU export within latency and memory targets |

For E, start with one perturbation at a time. Compare speech-aware cropping, codec-only and noise-only against the bundled C recipe. The current trainer samples a random window without measuring active speech. Sample a shared speech interval first. Estimate active duration, record low-speech exclusions and evaluate short clips separately. Keep 1.5 s crops as stress tests. Avoid enforcing consistency when cropping could remove a manipulated segment.

For F1 use the same active speech in original and delivered views. Let `z` be the spoof logit minus the genuine logit and `p = sigmoid(z)`. The proposed loss is

```text
L = 0.5 × (BCEWithLogits(z_original, y) + BCEWithLogits(z_received, y))
    + λ × JS(Bernoulli(p_original), Bernoulli(p_received))
```

Use `y=1` for synthetic in this formula. The repository's two-logit class index for spoof is **0**, so convert explicitly or use its two-class cross entropy. Compare λ = 0 and 0.1 first. Cap tuning on development data. Match F0 and F1 by batch, input views, initialization and updates. Use microbatches and gradient accumulation if needed, recording batch-normalization effects. The old single-view profile already peaked near 12,123 MB. Reject a model that stabilizes scores by collapsing separation.

## 5. Decide what counts as an improvement before testing

**Primary comparison** · F1 versus F0 on received messages from unseen speakers and a held-out generator. For each seed, fit a single global threshold per model on independent calibration speakers to target ≤5% false alarms in each supported language. Use the smallest threshold satisfying the constraint using strict `>`. No language routing by ASR. Freeze it. The primary statistic is the difference in minimum fake recall across Hindi, Tamil and Telugu, averaged over matched seeds. Report each language and English separately. A threshold that misses the test false-alarm budget fails the constraint.

- **Separate selection from calibration.** Select checkpoint and pooling on development only using macro-language EER, breaking ties by worst-language EER and then earlier epoch. Fit an affine logit calibration on one calibration subset, choose operating thresholds on another. Report calibration prevalence, Brier score and reliability plots. Monotone calibration cannot improve AUC. Keep the old union rule only for the historical rerun.
- **Quantify uncertainty.** Resample speaker/reference groups within language 10,000 times, keeping both models, seeds and every delivery variant paired. Recompute the minimum within each replicate. Report a 95% interval for the paired gain, per-seed spread, group counts and leave-one-generator-out results. With few generators, claims remain conditional on those families. Treat secondary comparisons as exploratory.
- **Size the test.** Start with a feasibility panel of 30 independent speakers per language and measure paired discordance. Under independent trials with zero alerts the exact one-sided upper 95% limit is `1 − 0.05^(1/n)`. It takes 59 independent genuine trials to get below 5% and 299 to get below 1%. These are optimistic minima for one group. Plan at least 200 independent genuine and 200 fake source groups per language for the larger study, then simulate power for a 5 pp paired gain using pilot discordance and clustering. Increase the sample or narrow the claim if intervals stay wide. Never count derived views as independent.
- **Predeclare success.** Seek ≥5 pp gain with a paired lower 95% endpoint above zero, no more than 2 pp clean recall loss and ≤5 pp paired trim/crop FPR increases. Also require the [absolute safety and coverage checks](SECURITY.md). Report inconclusive results if underpowered. Once test scores have informed a change, retire that panel to development.
- **Secondary study.** Compare a score-only abstention band against adding disagreement across two speech-preserving views at matched coverage. Report errors, inconclusive rates by class and latency. If disagreement adds no value, keep the simpler policy. Test partial edits separately with timestamp labels, since pooling can hide short manipulated regions.

## 6. Deliverables in order

1. Archive the matched rerun and split audit. Publish the per-seed error table, including failures.
2. Freeze a data card, rights inventory, grouped splits and a signed-off protocol before opening the new test panel. Produce a source-by-language-by-generator support table.
3. Run D through F1 first. Spend GPU time on G and H only if the compact model still misses the target. Save paired evaluation rows privately for reproducible comparisons.
4. Report a clean-to-delivered transition table, worst-language recall with intervals, risk versus coverage and CPU cost. Include error examples only with consent. Publish a model card that limits supported languages, conditions and claims.

A useful negative result would show exactly when simulated Opus overestimates performance on delivered speech and whether the detector can recognize those failures. That remains informative even if F1 loses to F0.
