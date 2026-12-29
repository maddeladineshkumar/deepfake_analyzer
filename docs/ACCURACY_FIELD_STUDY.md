# Four-language audio and image retrieval experiments

**Decision.** Withhold automatic voice-clone accusations. Prioritize a comparison of MMS-300M and DF Arena 1B. For images, use local feature matching to retrieve candidates, then verify the claim separately. This study expands the [first audit](ACCURACY_RESEARCH.md). No production weights or thresholds changed.

## What the shipped audio detector actually did

I scored 160 new [IndicTTS Challenge](https://huggingface.co/datasets/SherryT997/IndicTTS-Deepfake-Challenge-Data) recordings twice with the repository's ONNX model, once decoded and once after a simulated 12 kb/s libopus VoIP pass. The strict cutoff was 0.75. Each language has 20 human and 20 TTS clips. Each pair below counts fakes caught and genuine recordings flagged. There were no skips.

| Language | Decoded TP / FP | Accuracy | AUC | Opus TP / FP | Accuracy | Decisions changed |
|---|---:|---:|---:|---:|---:|---:|
| English | 17 / 18 | 47.5% | .427 | 19 / 20 | 47.5% | 4 |
| Hindi | 1 / 3 | 45% | .465 | 8 / 9 | 47.5% | 13 |
| Tamil | 13 / 19 | 35% | .153 | 15 / 17 | 45% | 4 |
| Telugu | 18 / 20 | 45% | .350 | 20 / 20 | 50% | 2 |
| All | 49 / 60 | 43.1% | .378 | 62 / 66 | 47.5% | 23 |

Compression changed 13 of 40 Hindi decisions while improving net correctness by just one. Every compressed Telugu recording was flagged. The current detector ranks fakes below genuine speech more often than the reverse in all four clean slices. Tuning a single cutoff cannot repair that ordering. Repeating the 92 original controls reproduced 12/15 modern fakes caught and 14/15 genuine clips flagged, rising to 15/15 for both after Opus.

**Sampling limitations.** The labeled portion is the public training split. The official test labels are hidden. The preview service delivered all 160 as 44.1 kHz mono PCM16, subsequently decoded at 16 kHz. This is neither untouched source audio nor measured WhatsApp delivery. One 100-row block per language was sampled. English IDs start en_m, Hindi hi_f, Telugu te_f and Tamil TAM_F. The ID prefixes do not establish speaker independence. No population inference follows from these clips.

## Evidence hidden by pooled results

I inspected [DeepTrace's per-language CSVs](https://github.com/Colombo-HCI-Lab/deeptrace-bench/tree/a292797cf2e9de6e1f2bda67bbe51819b98831be/results), [metric code](https://github.com/Colombo-HCI-Lab/deeptrace-bench/blob/a292797cf2e9de6e1f2bda67bbe51819b98831be/src/deeptrace_bench/eval/metrics.py) and [model adapter](https://github.com/Colombo-HCI-Lab/deeptrace-bench/blob/a292797cf2e9de6e1f2bda67bbe51819b98831be/src/deeptrace_bench/models/antideepfake.py). This table reports external **false alarm / miss percentages** at each detector's pooled IndicTTS EER cutoff across 16 languages. The cutoffs use evaluation labels. These are diagnostics, not prospective accuracy.

| System | English | Hindi | Tamil | Telugu |
|---|---:|---:|---:|---:|
| AntiDeepfake MMS-300M | 0 / 21.7 | 0 / 0 | 10.4 / 0.1 | 0 / 0.1 |
| DF Arena 1B | 0.3 / 5.4 | 0.2 / 0.8 | 3.9 / 1.6 | 1.2 / 2.4 |
| DF Arena 500M | 0.4 / 10.9 | 1.6 / 6.6 | 1.3 / 6.7 | 4.4 / 4.8 |
| AntiDeepfake W2V Small | 0 / 96.0 | 9.0 / 1.5 | 30.3 / 8.4 | 22.2 / 9.7 |
| XLS-R SLS | 0.2 / 39.2 | 0.8 / 37.0 | 33.7 / 2.1 | 8.4 / 5.4 |

**The preferred model depends on the operating rule.** [MMS results](https://github.com/Colombo-HCI-Lab/deeptrace-bench/blob/a292797cf2e9de6e1f2bda67bbe51819b98831be/results/antideepfake_mms_300m__indictts_challenge__3b65da51/by_language.csv) show at least 99.3% recall in each target language when selecting separate ROC points at 1% FPR. But DF Arena 1B has the smaller worst error at the shared benchmark cutoffs. Compare both under one frozen policy. Only test language-specific calibration after measuring routing errors on mixed speech. Never copy the published MMS threshold into this app. DeepTrace averages four-second windows and NII uses full utterances.

**Corpus dependence.** MMS reports 0.02% Tamil EER on IndicSynth versus 7.78% on SEA-Spoof. On SEA-Spoof Hindi/Tamil the same benchmark reports recall at 1% FPR of 85.9/83.9% for MMS and 62.0/74.4% for DF Arena 1B. Source overlap flags include Common Voice pretraining on SEA-Spoof and LJSpeech overlap between MMS training and IndicTTS. This is a warning about shared sources, not proof of exact duplicates. [NII's training inventory](https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake) also includes ASVspoof 2019. Exclude it from independent claims. Check noncommercial restrictions on [DF Arena](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1) and NII before deployment.

### What to collect next

- Pair actual received microphone notes, forwarded files and device playback with the same source and genuine controls. [ReplayDF](https://arxiv.org/abs/2505.14862) reports W2V2-AASIST EER rising from 4.7% to 18.2% after replay. Simulating room responses still left 11.0%.
- Mix clean and transmitted training examples. [RTCFake](https://arxiv.org/abs/2604.23742) reports offline-trained error rising from 5.42% to 13.79% online. [RealComm](https://arxiv.org/abs/2610.27459) found complementary gains from simulation and real calls. These studies motivate collection, but calls differ from stored notes.
- Include human speech enhanced by denoisers, accessibility tools and device processing. Track speech origin separately from processing per [What Counts as Real?](https://arxiv.org/abs/2603.14033). Test simple silence, duration and spectral predictors before celebrating high scores. [Shortcut audit](https://arxiv.org/abs/2612.07089).
- Freeze selection on development speakers. Test disjoint speakers, prompts, generator families, device routes and later dates. Require per-language precision, recall, false alarms, abstentions and confidence intervals. If no model meets the budget, show uncertainty. The earlier report quantifies sample sizes and base-rate effects.

## Image matching on unseen photos

I evaluated two separate panels of 100 [COCO photographs](https://huggingface.co/datasets/romrawinjp/multilingual-coco), each with 50 references and 50 unknown photos. Each photo produced eight quality-55 JPEG queries resized to at most 512 px. A hit requires a unique correct reference. Each panel contributes 400 positive and 400 unknown queries from only 100 originals.

| Method | Panel 1 correct /400 | False alerts /400 | Panel 2 correct /400 | False alerts /400 |
|---|---:|---:|---:|---:|
| PDQ distance ≤30 | 50 | 0 | 50 | 0 |
| SIFT + mirror + geometric verification | 395 | 6 | 400 | 0 |
| Plus agreement in half of textured tiles | 362 | 0 | 368 | 0 |

PDQ matched JPEG-only queries and missed every transformed variant. SIFT used up to 400 features, a 0.75 descriptor ratio, partial affine RANSAC at 3 px, at least eight distinct inlier destinations and 35% inliers. All six false alerts in the first panel occurred on views with one false hit each. Inspection of the JPEG case found COCO 438422 and 279108 show consecutive-looking shots of the same kitchen scene. Twenty geometric inliers survived. A different frame is an error for exact copy identity but can help retrieve the original event.

The additional check requires correlation ≥0.75 in half of eligible 24 px tiles. It removed those alerts but cut recall on the combined crop, mirror, text and border condition from 46 to 15 of 50 in panel 1 and from 50 to 19 in panel 2. **Use geometry to retrieve and agreement to prioritize review.** Do not silently discard every disagreement. Test at production gallery size with known same-event negatives. [DISC21](https://arxiv.org/abs/2106.09672) uses a million references. [D²LV](https://arxiv.org/abs/2111.07090) supports candidate retrieval followed by local verification. Even exact image identity cannot decide a new claim's date or location.

## Reproduction and scope

Use a private scratch directory outside Git. Run modules from the repo root in the research environment. The image experiment used opencv-python-headless 4.12.0.88. No media or model files are included.

1. Run `python -m tools.accuracy_samples ROOT` and repeat with `--photos`. The code pins preview revisions and uses deterministic row selection. Pilot folder fingerprint starts 1d33a2f156c6, image panels a70b76a982e6 and 23a39efbd0ad. The existing [evaluation files](../eval_data/README.md) are required for controls.
2. Run `python -m tools.accuracy_retrieval ROOT/photos` and repeat for photos2 and photos3. The quarter rule is exploratory after observing the half-rule failures.
3. Run `python -m tools.accuracy_challengers ROOT app` and again with `--holdout`. For challengers, place config.json and model.safetensors from [MMS](https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake/tree/7928e119e09f616b2ce698892e00ca22dbaa40bf) and [Small](https://huggingface.co/nii-yamagishilab/wav2vec-small-anti-deepfake/tree/9a13264b5dcc827a8d5a4f8e01fccefa392f886b) under ROOT using mms and small as the file stems. Repeat both scoring commands for each. The port checks hashes and encoder keys. Full numerical parity with Fairseq remains unverified.
4. Run `python -m tools.accuracy_shortcuts ROOT` and `python -m tools.accuracy_transfer ROOT app small mms`. The second sample has 40 examples per class per language from separate blocks. Selection maximizes balanced accuracy over paired pilot views with ties favoring fewer alerts. The bootstrap keeps both views together but cannot infer speaker independence. The reserved panel and local challenger scores are outside the completed results above.
