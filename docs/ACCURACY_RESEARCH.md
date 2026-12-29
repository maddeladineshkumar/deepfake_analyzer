# Maximizing accuracy on received WhatsApp forwards

Research decision for Panic Shield at `38201ae` · English, Hindi, Tamil and Telugu

**First spend on representative test messages and existing speech detectors.** Compare AntiDeepfake MMS-300M and AASIST4 on identical received speech, then adapt the strongest candidate. In parallel, correct the verdict policy and build a verified reference library. A new architecture is low priority. No available result identifies a universal winner for these four languages on WhatsApp.

## What failed locally

I tested the repository's INT8 AASIST-L directly, using the default strict score > 0.75 and two ONNX threads. These are new component measurements. The API, live configuration, ASR, UI and remote services were outside this test. No proposed replacement has been scored locally.

**Each audio cell gives fakes caught / genuine clips flagged**, except the two genuine-only columns, which count false alarms. AUC measures ranking with half credit for ties. All rows reuse the same 92 originals.

| Input | ASVspoof 2019 LA (20+20) | AUC | Modern (15+15) | AUC | Indic FP /12 | LibriSpeech FP /10 |
|---|---:|---:|---:|---:|---:|---:|
| Decoded | 18 / 0 | .988 | 12 / 14 | .200 | 11 | 1 |
| Opus 12 kb/s | 20 / 2 | .990 | 15 / 15 | .280 | 12 | 4 |
| Opus 24 kb/s | 19 / 0 | .995 | 14 / 14 | .222 | 12 | 3 |
| Opus 12 kb/s twice | 20 / 3 | .940 | 15 / 15 | .289 | 12 | 6 |
| First 2.5 s or shorter | 18 / 0* | .997 | 13 / 15 | .240 | 10 | 4 |
| 0.5 s zero padding on each side | 15 / 1 | .900 | 2 / 12 | .082 | 9 | 1 |

*One genuine ASVspoof excerpt triggered the silence guard. Its score is excluded from AUC and it receives no alert. A skipped file is unresolved. The other views all returned scores.*

- Clean accuracy is **38/40 (95%) versus 13/30 (43.3%)**. Modern genuine and synthetic originals have different source rates (44.1 versus 16 kHz). That alone predicts every label in the metadata. The model receives PCM. The measured reversal could reflect bandwidth, speakers or recording conditions. Never invert scores based on this sample.
- The first 12 kb/s pass added 12 alerts and cleared none across the 92 originals. Only five new alerts were correct. Silence padding cleared ten modern fake alerts. This intervention changes chunk boundaries and partial-window treatment as well as silence. Separate these mechanisms before changing preprocessing.
- Clean genuine flags by language were Hindi 4/4, Tamil 3/4 and Telugu 4/4. There are **no Indic fakes** here. Illustrative 95% Wilson intervals are 65–99% for 11/12 and 70–99% for 14/15, assuming independent clips. Repeated speakers weaken that assumption.
- Counts match the local diagnosis summary on originals. The [project report](../FINAL_PROJECT_REPORT.md) has different historical numbers and a perfect synthetic fixture score. Preserve each run's decoder, versions, input hashes, score file and thresholds. Use fixtures only for regressions.
- The [eight archived runs](stage05/RESULTS.md) already tested training longer and changing augmentation. Three matched B25 seeds averaged .930 English AUC but .619 modern AUC and just 15.6% modern fake recall. Worker augmentation repetition, four validation speakers and pooling differences complicate causal attribution. Repeating those runs is unlikely to settle model choice.

### Image copy retrieval

Each of 12 source photos was transformed and saved as JPEG quality 55. I compared the original PDQ hash against a bank of eight per reference (original and mirror, each with 0/5/10/15% removed per edge). Matching uses minimum Hamming distance ≤30 at source resolution. This isolates retrieval from API resizing and fact-check labels.

| Queries | Single hash | Eight hashes |
|---|---:|---:|
| JPEG only | 12/12 | 12/12 |
| Mirrored | 0/12 | 12/12 |
| 5% or 10% center crop, each | 0/12 | 12/12 |
| 7% center crop | 0/12 | 0/12 |
| Left 10% removed | 0/12 | 0/12 |
| 12% black bars top and bottom | 0/12 | 0/12 |

Both methods produced zero wrong matches among 132 ordered nonmatching pairs per condition. These reuse just 12 photos. The exact crop wins are by construction. Eight hashes increase index size and opportunities for a false match. Test screenshots, text overlays, similar scenes and unknown images at production gallery size before relying on them.

Reproduce with [local evaluation files](../eval_data/README.md) and [the probe](../tools/accuracy_probe.py). From the repository root run `.venv/bin/python -m tools.accuracy_probe`. FFmpeg 8.0.1 decoded float32 mono 16 kHz, then libopus VoIP encoded the specified simulations. These are controlled perturbations, **not captures from WhatsApp**. Double encoding does not establish what forwarding does. The shipped ONNX SHA-256 starts with `bfe3d225292788bc`. Five repository audio fixtures were excluded. Keep media and individual scores private.

## Which models deserve GPU time?

| Candidate | Evidence and limitations | Decision |
|---|---|---|
| [NII AntiDeepfake MMS-300M](https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake) | [Post-training study, Table II](https://arxiv.org/html/2506.21090v1) reports 2.90% In-the-Wild EER but 32.80% on Deepfake-Eval-2024 for the augmented model. The latter used 4 s segments. Its model card lists 74k hours total and CC BY-NC-SA 4.0. | First Indic candidate. Use the supplied classifier, waveform normalization and fake class index 0. Compare the unaugmented variant if errors cluster on clean speech. |
| [AASIST4](https://huggingface.co/lab260/AASIST4) | [Authors' technical report](https://arxiv.org/abs/2612.23279) reports 4.05% pooled EER on 15 sets. The card describes three evaluation languages, difficulties with commercial voices, and excludes partial edits and replay. CC BY-NC 4.0. | Test alongside MMS. W2V-BERT 2.0 plus ConvNeXt makes this a distinct candidate. Higher score means genuine. Reverse direction before fusion. Evaluate all windows. |
| [DF Arena 1B](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1) | Noncommercial. Broad training including MLAAD and SpoofCeleb. Training overlap rules out some easy comparisons. | Third comparator for difficult cases. Score the entire development panel to avoid selection bias. |
| [Stage 1 mHuBERT](../tools/stage1_multimodal_kaggle.ipynb) and current ONNX | Stage 1 learns a head over pooled frozen layers. Its active-centered 4 s crop can omit edits. It groups repeated content but lacks trustworthy speaker separation. Its external Indic test pairs FLEURS humans with IndicSynth fakes. | Keep both controls. Include the same received channels in development and calibration. Stage 1 currently adds short/Opus views to training and stress testing while selecting on clean data. |

The [DeepTrace benchmark table](https://colombo-hci-lab.github.io/deeptrace-bench/results/) motivates this ordering. It reports MMS AUC 1.000 rounded on IndicSynth Hindi, Tamil and Telugu, yet .698 on the quick AV-Deepfake1M audio subset. DF Arena 1B shows .999 to 1.000 on those IndicSynth columns and .668 on that subset. Check overlap flags, generator mix and subset sizes. This secondary leaderboard is a screening signal. AUC 1.000 does not imply 100% accuracy at a transferred threshold.

[XMAD-Bench](https://aclanthology.org/2026.findings-eacl.162/) documents near-chance cross-domain results despite strong matched evaluations. [Deepfake-Eval-2024](https://arxiv.org/html/2503.02857v1) reports .91 audio AASIST AUC after in-domain fine-tuning, while off-the-shelf open models across modalities peaked at .58 in its comparison. This supports spending on target data. It does not predict performance here. Compare commercial detectors only on cleared material with explicit upload permission, verified retention terms and the same sealed evaluation. Keep private forwards local. Check deployment rights independently for every checkpoint and corpus.

## A selection protocol that can reject every candidate

1. **Define the unit.** One received message, with separate labels for synthetic speech, edited face, generated image, reference identity and claim support. Record fully synthetic, partially edited, real replay, conventional editing and uncertain provenance separately. Preserve conflicting signals. Use generation logs and original recordings for speech labels, plus two native reviewers and adjudication for claims.
2. **Build matched development data.** Start with 500 genuine and 500 generated originals per language as a planning target. Pair speakers, scripts, devices and recording paths across classes. Use [IndicTTS](https://huggingface.co/datasets/SherryT997/IndicTTS-Deepfake-Challenge-Data) for warm-up, [IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth) with its corresponding human sources for TTS/voice conversion, and [Indic-CodecFake](https://aclanthology.org/2026.findings-acl.2159/) for neural resynthesis. Keep neural codec synthesis distinct from ordinary Opus compression. Include consented conversational and code-switched messages, contemporary clones, fast speech, elderly speakers, background TV, overlapping people and inexpensive microphones. Check rights and shared Kathbath sources first.
3. **Split before transforms.** Group by speaker, clone reference, session, parent recording, repeated script and near-duplicate content. Keep all derivatives together. Hold out entire TTS and conversion families, devices, a recording source and a later collection period. Separate train, selection, calibration and sealed test. Quarantine ambiguous overlap. Audit known checkpoint training sets. Unknown exposure remains a limitation.
4. **Measure transport.** For each class capture original, local codec, received attachment, actual in-app microphone recording, a same-room recorder control and forwarded copy with consent. Log decoded hashes, app builds, device pair, active duration, clipping, noise and bandwidth. Count identical deliveries once. Check whether simple duration, silence, rate or source probes predict class. Rebalance and retest if they do.
5. **Score whole messages.** Reproduce checkpoint direction on documented controls. Compare native preprocessing and a common decoder. Compare one crop with overlapping windows at half-window stride using speech-weighted mean logits, top-two mean and max. Maximum creates more false-alarm opportunities on long audio. Mean can bury short edits. Insert 0.5/1/2 s edits at the beginning, middle and end, with genuine splice controls. Report localization and message recall. See [PartialSpoof](https://arxiv.org/abs/2204.05177).
6. **Adapt the strongest candidates.** Compare frozen inference, head-only training, upper-block tuning and full fine-tuning. Try encoder learning rates 1e-5 and 1e-6 and new head 1e-4 as starting points. Stop on speaker-disjoint development. Balance language, generator and channel. Compare clean, matched delivery, then added noise/reverb with equivalent treatment of both labels. Retain clean examples. Repeat finalists with three seeds.
7. **Test fusion.** If the models miss different clips, fit regularized logistic regression to aligned out-of-fold development logits. Compare against equal averaging and the best single detector at equal false-alarm budgets. Calibrate the winner on fresh groups. Avoid text urgency or forwarding status as evidence of synthesis. Compare FP32 with the serving artifact including resampling and pooling. Prefer the more accurate version if memory permits.

### Choosing the winner

For forced classification maximize **macro balanced accuracy** (average sensitivity and specificity within each language, then average the four equally). Also report ordinary accuracy at the measured traffic mix. For automatic warnings I propose maximizing worst-language fake recall under a **1% genuine false-alert budget per language**. Compare 0.5%, 1% and 5% on development. These are proposed operating points. [ASVspoof 5](https://arxiv.org/abs/2601.03944) explains the importance of score calibration.

- Freeze one threshold using the strictest language calibration bound. Never use test to choose polarity, model or thresholds. Language-specific routing requires reliable language detection and code-switching tests.
- At hypothetical 1% fake prevalence and 90% recall, a 5% FPR produces 90 true and 495 false alerts per 10,000 messages (15.4% precision). At 1% FPR that becomes 90 and 99 (47.6%). At 0.1% it becomes 90 and about 10 (90.1%). Estimate prevalence independently from randomly sampled, adjudicated traffic.
- With zero false alerts, the one-sided 95% exact upper bound is 1 − 0.05^(1/n). At least 299 independent genuine cases are needed to bound FPR below 1% for one language. For four simultaneous claims use 437 per language with Bonferroni correction and zero errors. Aim for 1,000 independent genuine and 400 fake cases per language for a first sealed test, increasing for clustering. At 90% recall, 400 independent fakes give roughly ±3 percentage points. Calibration requires separate samples.
- Report confusion counts, precision, recall, specificity, PR-AUC, ROC-AUC, EER, Brier score and reliability plots by language, channel, length and generator. Estimate paired differences with 10,000 group bootstrap draws, resampling speakers or source events with all variants. Use exact independent-case bounds for zero counts. For abstention report coverage, errors among decided cases and misses among **all** fakes. Compare at matched coverage.
- If no model meets the budget with useful recall, keep automatic accusations disabled. Re-test on fresh speakers, app versions and generators before each promotion.

## Beyond voice detection

| Current behavior | Correction and test |
|---|---|
| [Verdict rules](../backend/app/services/explainability.py) prioritize visual matches over audio and default quiet cases to VERIFIED_AUTHENTIC. The score mixes rules, detector outputs and similarity. | Separate reference found, speech likely synthetic, claim contradicted, no evidence detected and insufficient evidence. Test a verified photo with cloned narration, old footage with a new date, a debunk quoted to correct it, silent clips and missing models. Track false reassurance and false accusations. |
| [API](../backend/app/api/v1/analyze.py) defaults to a benchmark manifest. [Audio](../backend/app/services/audio_classifier.py) and [alignment](../backend/app/services/cross_modal.py) can fall back to heuristics. | Isolate fixtures and fallbacks from live decisions. Require model health, provenance and data version. Build a rights-cleared multilingual gallery with original publication, source date, precise claim, context and corrections. A matching image alone cannot prove that its current caption is false. |
| PDQ misses transformed copies. | Keep PDQ for close matches. Benchmark [SSCD](https://openaccess.thecvf.com/content/CVPR2022/papers/Pizzi_A_Self-Supervised_Descriptor_for_Image_Copy_Detection_CVPR_2022_paper.pdf) top-20 retrieval followed by local keypoint matching and geometric verification. Include border removal, mirrors, screenshots, memes, logos and similar events. Measure recall@20, top-1 and false matches per unknown query. |
| SigLIP requires panic words to flag mismatch. Stage 1 trains on translated COCO swaps. | Evaluate native claims altering only date, location, person, quantity or negation. Include urgent true alerts and calm false ones. Retrieve trusted reports and original captions locally, extract OCR, align entities and dates and require corroboration or contradiction. Compare claim-only, image-only, similarity and retrieval models on unseen events. [NewsCLIPpings](https://aclanthology.org/2021.emnlp-main.545/) provides a control. [WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Papadopoulos_Similarity_over_Factuality_Are_we_Making_Progress_on_Multimodal_Out-of-Context_WACV_2025_paper.pdf) documents similarity shortcuts. |
| Caption and transcript are concatenated. | Keep them separate. Compare Whisper small, large-v3 and [IndicWhisper/Vistaar](https://github.com/AI4Bharat/vistaar) on received audio. Measure language confusion, word/character errors, place names, numbers, negation and verdict changes relative to human transcripts. |
| Sampled frames and text alignment cannot reliably identify face swaps, dubbing or generated images. | Benchmark tracked faces across shots with [GenD](https://github.com/yermandy/GenD), a temporal detector and separate lip-sync evidence. Test [MAVOS-DD](https://arxiv.org/abs/2505.11109) alongside dubbed, delayed, no-face and real-audio/fake-video cases. For generated images compare UFD and NPR on original-resolution patches before 512 px resizing. Match JPEG and resolution across classes per [Fake or JPEG?](https://arxiv.org/abs/2403.17608). |

**Order of work.** First remove unwarranted certainty and isolate demo paths. Collect the matched panel while screening released models. Then adapt, calibrate and test the full API including failures. Record model revisions, source provenance, failed decodes, latency, memory, rights and independent results with each release.
