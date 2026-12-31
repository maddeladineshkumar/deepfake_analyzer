# WhatsApp Real-World Audio Deepfake Detection (EN / HI / TA / TE)
## Master Research, Forensic Diagnosis & Engineering Blueprint — **v2 Deep Edition**

- **Target Application:** WhatsApp Panic Shield / SignalTrace ([`deepfake_analyzer`](https://github.com/maddeladineshkumar/deepfake_analyzer), local `HEAD 1e2d282`, pre-existing unrelated dirty file `tools/stage05_kaggle.ipynb` left untouched)
- **Target Languages:** English (`en`, incl. Indian English), Hindi (`hi`), Tamil (`ta`), Telugu (`te`), plus code-switched Hinglish / Tanglish / Tenglish
- **Research Date:** 2026-12-31
- **Scope:** Research, forensic diagnosis, experimental design, and implementation-ready blueprints **only**. Zero GPU training started; zero production repository files modified; zero `.env` or secret files read.

---

> **Agent Handoff Note:** This file is a **100% self-contained research dossier** combining:
> 1. **Main Report (Chapters 1–14 + Plain-English Diagnosis + All 35 Explicit Q&A + Final Decisive Recommendation)**
> 2. **[Appendix A](#appendix-a--exact-local-repo-policyjson-shard-diagnosis--nisqa-p501-data):** Verbatim `policy.json`, Stage 2 shard stats, `eval_data/diagnosis_results.json` baselines + all 21 single-factor rankings, and all 12 untested `NISQA_TEST_P501` real WhatsApp CSV rows.
> 3. **[Appendix B](#appendix-b--verbatim-primary-extraction-aasist4-verispoof-plus-realcomm-v2--rtcfake):** Complete raw tables from `AASIST4`, `VeriSpoof-Plus`, `RealComm` v2, and `RTCFake` / `RTC-SDD`.
> 4. **[Appendix C](#appendix-c--verbatim-primary-extraction-deeptrace-bench-arena-v4-antideepfake-raptor--repo-audits):** Complete `DeepTrace-Bench` Indic + `SEA-Spoof` + shortcut probes, `SpeechAntiSpoofingArena` v4, `AntiDeepfake` YAML/RawBoost/PRs, `RAPTOR` Tables 1–4, and 5 upstream anti-spoofing repo audits.
> 5. **[Appendix D](#appendix-d--verbatim-primary-extraction-indic-datasets-leakage-matrix-indic-phonetics-meta-mlow--indian-telecom):** Pretrained model corpus & anchor-dataset leakage matrix, `IndicTTS`/`SEA-Spoof`/`IndicSynth`/`LRLspoof`/`MLAAD v12`/`SAS-CF`/`MSS`/`ICF`/`IndieFake` raw data, Indic phonetics, Meta MLow, WhatsApp Cloud API confirmation, and Indian VoLTE/EVS codecs.
> 6. **[Appendix E](#appendix-e--verbatim-t4-implementation-verification-lora-vram-dsp-codecs--calibration-math):** Exact LoRA leaf modules, complete `B=1,2,4,8` × `4.04s/10s` byte-level VRAM tables, `VeriSpoof-Plus` T4 bf16 blockers, `ffmpeg`/`opus_demo`/`libopus` PLC/`EVS`/`pywebrtc-audio`/VAD/MOS recipes, exact `ASVspoof 5` metrics & calibration math, and dedup tooling.
> 7. **[Appendix F](#appendix-f--handoff-checklist--10-sanity-checks-for-the-analyzing-agent):** Verification checklist, known inaccessible/gated items, and strategic decision forks.

---

## How to Read This Report (Evidence Grading & Integrity Key)

Every major claim, recommendation, and number in this report carries an explicit **Evidence Grade** and (for WhatsApp/codec mechanics) an **Epistemic Source Tag**.

| Evidence Grade | Meaning |
|---|---|
| **Grade A** | Strong, directly relevant evidence from multiple independent peer-reviewed/primary studies or directly reproduced experiments in this repo/audit. |
| **Grade B** | Good primary experimental evidence under closely related conditions (e.g., real cellular/VoIP calls in EN/ZH, or clean HI/TA/TE corpora). |
| **Grade C** | Plausible evidence with major domain gaps vs. live WhatsApp audio in EN/HI/TA/TE (e.g., studio TTS, simulated codecs, genuine-only corpora). |
| **Grade D** | Engineering hypothesis or proposed design requiring direct experimental verification before deployment. |

| WhatsApp / Codec Epistemic Tag | Meaning |
|---|---|
| `[1: WA-Verified]` | Verified in official Meta/WhatsApp engineering publications, whitepapers, API specs, or peer-reviewed WhatsApp-specific measurements. |
| `[2: Std/RFC/OS]` | Defined in official standards/docs (IETF RFCs, 3GPP TS, `libopus` source, Android/iOS OS audio docs, Fraunhofer press release, peer-reviewed papers). |
| `[3: Hypothesis]` | Plausible engineering inference connecting verified facts to deepfake failure; must be tested empirically. |
| `[4: Unverified]` | Community reverse-engineering, blog, forum report, or unmeasured proprietary detail (explicitly NOT treated as guaranteed truth). |

> **Metric Hygiene Warning (Mandatory):** **EER** (equal error rate, threshold-free ranking/operating point, lower = better), **ROC-AUC** (threshold-free ranking, higher = better), **Balanced Accuracy** (`(TPR + TNR)/2` at a *frozen* threshold), **FPR** (false-positive rate on genuine speech), **SRR** (spoof rejection rate = recall on spoof-only corpora), **`minDCF`/`actDCF`** (cost-weighted detection cost), and **`C_llr`** (proper log-loss calibration metric in bits) are **not interchangeable**. Published numbers from different benchmarks are never directly compared without stating protocol, dataset, and overlap caveats.

> **Direct Access & Transparency Log:**
> - **Verified directly:** All 3 private Kaggle notebooks (`notebookc0f842a30b` v1, `deep-fake` v1, `deep-fake-2` v2) via Kaggle MCP (`stdout` logs + `policy.json` downloaded); local repo source (`backend/app/services/`, `tools/`, `runs/stage1_dev/` 10 shards, `eval_data/diagnosis_results.json`); upstream Hugging Face source/configs/eval logs for `mms-300m-anti-deepfake`, `DF_Arena_1B_V_1`, `AASIST4`, `VeriSpoof-Plus`; `NISQA_Corpus.zip` exact CSVs (`NISQA_TEST_FOR`, `NISQA_TEST_P501`, `NISQA_TEST_LIVETALK`, readmes) extracted via HTTP byte-range directly from Zenodo; live `SpeechAntiSpoofingArena` v4 `cache.json` (`2026-12-21`); raw `DeepTrace-Bench` CSV/JSON outputs; downloaded primary PDFs/HTML (`arXiv:2506.21090v4`, `2603.06164v1`, `2612.23279v1`, `2611.04634`, `2610.27459v2`, `2604.23742`, `2603.02364v4`, `2401.09512v12`, `2604.19949v1`, `2506.19014v2`, `2211.09536v3`, `2407.14056v2`, `2409.08346v1`, Interspeech 2026 `SEA-Spoof`, ACL 2025 `IndicSynth`).
> - **Explicitly NOT accessed (never guessed or bypassed):** Kaggle signed-URL downloads for `validation/by_source.csv` and `validation/validation.json` returned **HTTP 403 Forbidden** (note `validation.csv` and NISQA rows of `by_source.csv` were already printed in `deep-fake-2` stdout); `RealComm` Supplementary Sections S2–S4 (absent from the 14-page arXiv PDF and GitHub repo); gated READMEs for `SAS-CF`, `Pellav2`/`Pellav3`, and `RTCFake` (HTTP 401); IEEE Xplore paywalled PDF for `MSS` (`CBMI 2025`); private `Speech-DF-Arena` CSV DB (paused Apr 2026); path-outlined SVG bar heights in `AASIST4` Figs. 13–14 and `RTCFake` Fig. 6 (`λ` value).
> - **Total resources screened:** **95** dataset/benchmark/meta resources (**86** full 20-column rows in Chapter 4 + **9** flagged non-table/secondary/text-only items) + **100+** papers, model cards, standards, and GitHub repositories/issues; **40+** primary studies deeply audited.

---

## Plain-English Story: What Actually Happened to Your Ensemble (In 5 Minutes)

If you strip away the jargon, **three separate things went wrong at the same time** — and understanding how they interact explains *every single number* from `99.78%` down to `45%` and `53.84%`.

1. **You taught three brilliant athletes to only move their pinky finger — on an unusually clean practice field.**
   - `MMS-300M` (`317M` params), `DF_Arena_1B` (`1,148M`), and `AASIST4` (`581M`) were **completely frozen**. In Stage 2 (`deep-fake`), you only trained their tiny final linear output layers: **`2,050` weights** (`0.000646%`) in MMS, **`2,562`** (`0.000223%`) in DF Arena 1B, and **`322`** (`0.000055%`) in AASIST4!
   - Worse, the training field (`IndicTTS-Deepfake-Challenge-Data`, 10 parquet shards) is tiny and narrow: **Tamil is 100% one single female voice (`TAM_F_*`)**, English/Hindi/Telugu have only **two voice prefixes (`_f`, `_m`)**, and almost **zero transcripts appear in both real and fake classes** (20 EN, 17 HI, 2 TA, 0 TE). So the frozen linear head mostly learned to say *"does this clip sound like the studio real recordings vs. the studio IndicTTS fakes, cleanly re-encoded at 12 kbps Opus?"* — not *"is this genuinely spoken by a human over a terrible phone line?"*
2. **Real phone calls broke the detector in *two opposite directions* — and our `NISQA` CSV extraction caught the smoking gun.**
   - **Failure Mode 1 — "Too many fake alarms on broken genuine calls" (Experiment C, `NISQA_TEST_FOR`, 45% genuine correctness):** When a real human talks on WhatsApp with **heavy background noise (`5 dB` SNR) on a good connection**, your ensemble got **4/4 (100%) right!** When the connection starved for bitrate or dropped packets (`low_bitrate`, `low_bitrate_noise_8dB`, `packet_loss`), **`col` (spectral coloration) collapsed from ~3.8 to 1.6–2.3 and `dis` (temporal discontinuity) collapsed from ~4.1 to 1.3–2.4** — and your ensemble panicked and flagged **11/12 (91.7%)** real humans as deepfakes! *Why?* Because FFmpeg `libopus -b:a 12k` cleanly encodes continuous 4 s waveforms with **zero packet loss, zero jitter-buffer glitches, zero AGC/AEC/NS pumping, zero room/handset acoustics, and zero Meta MLow codec switching**. To a detector trained only on smooth digital speech, choppy PLC glitches and starved codec coloration *look* just like neural-vocoder flaws.
   - **Failure Mode 2 — "Missing almost all fake voices on real calls" (Experiment B, `dawn_chorus_en`, 13.46% spoof recall vs. 0.739 ROC-AUC):** Here, **two** things happened at once:
     1. **Score shrinkage + overly strict threshold (calibration failure):** Playing audio through a speaker/artificial mouth, cellular/VoIP codecs (`67%` GSM, `16.5%` WA, `16.5%` TG), and a real phone mic washes away the high-frequency forensic artifacts that push fake margins to `+6…+10`. Fake scores collapse *down toward zero*. Meanwhile, your `policy.json` cutoff (`+0.46127`) was picked on a tied `100%`-accurate plateau using `[-1]` (the **strictest possible cutoff**), so raw margins `[0, 0, 0]` map to stack score **`-0.4325`** — meaning **all three tuned models must average `> +0.713` just to raise an alarm!** That turns a modest-but-real ranking signal (`AUC = 0.739`, theoretical max BalAcc `~67.5%`) into `13.46%` recall (`53.84%` BalAcc).
     2. **True representation damage (domain shift):** Even at the *oracle* best threshold on `dawn_chorus_en`, Balanced Accuracy tops out around **`~67.5%`** (EER `~32.5%`). You **cannot** calibrate your way from `67.5%` to `95%`. Closing that gap requires **better training data (real/realistic call chains + modern generators), real backbone adaptation (LoRA/DoRA, not frozen linear heads), and domain-aware inference**.
3. **And meanwhile, your *production backend* isn't even running Stage 2 yet!**
   - [`explainability.py`](backend/app/services/explainability.py#L370-L376) and [`analyze.py`](backend/app/api/v1/analyze.py#L225-L240) still run **single-model `AASIST-L` ONNX** (cutoff `0.75`, hard-gating `SYNTHETIC_DEEPFAKE` with no inconclusive state) — which on `eval_data/diagnosis_results.json` scores **`0.4458` AUROC** on Indic real vs. ASVspoof fakes and **`0.2533` AUROC** (dramatically inverted!) on `modern_ood`!

```mermaid
flowchart LR
    A["Studio Training Field<br/>(IndicTTS: 10 shards,<br/>TA = 1 female spk,<br/>clean + FFmpeg 12k Opus)"] --> B["Frozen Backbones +<br/>0.00006%-0.00065% Head<br/>(Strictest tied cutoff +0.461)"]
    B --> C["Exp A: Clean / Sim Opus<br/>99.69% / 99.53% BalAcc<br/>(Easy shortcuts + same domain)"]
    B --> D["Exp C: Real WA Genuine<br/>Noise 5dB = 4/4 (100%)<br/>Low-BR/PLC = 1/12 (8.3%)<br/>(col & dis drop -> Fake Alarm!)"]
    B --> E["Exp B: Real Mixed Calls<br/>AUC 0.739 (oracle ~67.5%)<br/>Recall 13.5% / BalAcc 53.8%<br/>(Artifact washout + strict cutoff)"]
    C --> F["Why Sim Opus Lied:<br/>Missing PLC, MLow, AMR/GSM,<br/>AEC/NS/AGC, room/mic IR,<br/>and background speech"]
    D --> F
    E --> F
```

---

## Chapter 1 — Executive Recommendation

| Decision Dimension | Recommended Choice (**NC Research / Highest Accuracy Track**) | Recommended Choice (**Commercial-Safe Apache-2.0 / MIT Track**) | Evidence Grade |
|---|---|---|---|
| **Primary Backbone #1 (Anchor)** | **`lab260/AASIST4`** (`W2V-BERT 2.0` 580M + ConvNeXt + 8×3 HS-GAL; `CC BY-NC 4.0`; #1 on Arena v4: `2.72%` pooled / `1.65%` aggMean across 32 sets) — **unfreeze via LoRA `r=16` (`attn+ffn1+ffn2`) + re-train head!** | **`facebook/w2v-bert-2.0`** (`MIT` base!) + clean `AASIST4`-style head trained on commercial-safe data (`IndicTTS-DF-Challenge` CC BY 4.0 + `CodecFake+` MIT + `ASVspoof 5` ODC-By + `SpeechFake` CC BY 4.0 + `MSS` + CC BY 4.0 BF) | **A** (Arena v4 + `2612.23279`) |
| **Primary Backbone #2 (Diverse SSL)** | **`Speech-Arena-2025/DF_Arena_1B_V_1`** (`XLS-R-1B` + 4L Conformer; Custom NC; #10 Arena v4, #1 on `DeepTrace-Bench` `DF-Eval-24` & `ITW` `0.66%`) — **LoRA `r=16` on SSL + Conformer** (or replace w/ **`tropa-voice-mini`** if runtime-constrained) | **`tropa-voice-mini`** (`wasitaigeneratedcom/ai-voice-detector-small`, **`Apache-2.0`**, 315.9M, #7 Arena v4: `6.24%` pooled / `5.19%` aggMean) **or** **`Ishiki-Deepfake-0.5`** (**`MIT`**, 317.5M, **best ASVspoof 5 = `6.67%`!**) | **A / B** (Arena v4 + DeepTrace) |
| **Backbone #3 (Retire vs. Replace)** | **Keep `MMS-300M-AntiDeepfake` ONLY as a frozen/LoRA diversity member for Indic closed-source TTS (`SEA-Spoof` leader: `0.11%` MiniMax FNR, `0.03%` ChatGPT-4o-mini!)** — replace as soon as `AASIST4-LoRA` matches or beats it on `SEA-Spoof` + Indic WA eval. **Do NOT use `FLEURS` to evaluate it!** | **Drop `MMS-300M`** (`facebook/mms-300m` is **`cc-by-nc-4.0`**!) and pair `W2V-BERT 2.0` + `tropa-voice-mini` + `Ishiki-Deepfake-0.5` (or `Nes2Net-X`, check missing license!). | **B** (`SEA-Spoof` + HF licenses) |
| **Optional 4th Expert (Post-T4 Upgrade / Async)** | **`AustinXiao/VeriSpoof-Plus`** (2.85B, `CC BY-NC 4.0`, #1 open on `Speech-DF-Arena` `2.14%` pooled / `1.79%` mean EER, grounded 0.16 s localization) — **ONLY** after patching 5 hardcoded `bf16` sites to `fp16`/NF4 for T4, and validating HI/TA/TE! | Not available commercially (`CC BY-NC 4.0`, no training code released yet). | **B** (`2611.04634`) |
| **Highest-ROI Training Data Additions (1st)** | 1. **`IndicVoices` + `Project VAANI` + `Svarah` + `Gram Vaani` + `RESPIN`** (BF, CC BY 4.0 / Gram Vaani academic) · 2. **`SEA-Spoof`** (gated manual, EN/HI/TA incl. 11Labs/HeyGen/MiniMax/4o-mini!) · 3. **`IndicSynth` (HI/TA/TE) paired w/ Kathbath TR spks ONLY** · 4. **`MSS` (`mss-hindi` Kaggle, code-switch VC)** · 5. **`LRLspoof` (HI/TE tar shards!)** · 6. **`MLAAD v12` (EN/HI/TA folders)** · 7. **`CodecFake+` (MIT, 31 codecs)** · 8. **`ReplayDF` (EN physical replay)** | Same BF (`CC BY 4.0`), `IndicTTS-DF-Challenge` (`CC BY 4.0`), `ASVspoof 5` (`ODC-By`), `SpeechFake` (`CC BY 4.0`), `CodecFake+` (`MIT`), `IndicVoices`/`Svarah`/`VAANI`/`RESPIN` (`CC BY 4.0`), plus `Svara-TTS`/`Indic-Parler-TTS` (`Apache-2.0`)-generated fakes. *(Verify `MSS` & `Gram Vaani` commercial terms before prod!)* | **A / B** |
| **Real-Channel Benchmarks (NEVER train blindly on final blind test)** | **Diagnostic:** `NISQA_TEST_FOR` + `NISQA_TEST_P501` (480 real WA/VoIP BF — FPR only!), `dawn_chorus_en` (mixed calls), `SEA-Spoof` val/test, `IndicSynth` spk-disjoint, `IndieFake` (Indian-EN). **Gated Real-Channel Eval:** **`RealCommBench`** (EN cellular, 9.22 GB) + **`RTCFake`** (real Telegram/Zoom!). **Final Blind:** **Your own consent-based EN/HI/TA/TE real WhatsApp corpus (Ch. 11)**! | Same evaluation benchmarks (non-commercial research eval only; never ship weights trained on NC sets). | **A** |
| **Training Strategy** | **LoRA `r=16` (`attn+ffn`) + trainable backend/head + `config.layerdrop=0.0` + FP16 frozen base + FP32 LoRA/AdamW + `use_reentrant=False` grad ckpt + unweighted (or class-balanced) CE** — **NO** speculative DANN/GRL/cosine aux losses (113-run negative study!). **Augmentation:** **`RealComm-Aug`-inspired 4-stage pipeline** (RIR/noise → mobile mic IR/EQ/clip/AGC → codecs incl. Opus/AMR-NB/AMR-WB/EVS/Speex/G.711/G.722/MP3/AAC → 20 ms PLC/burst loss), **identical across both classes**, `p_clean ≈ 0.30–0.50`! | Identical architecture/training recipe using commercial-safe checkpoints & corpora. | **A** (`2612.23279`, `2610.27459`, `2610.00539`) |
| **Inference & Decision Pipeline** | **Multi-window (`4.04 s` overlapping, 50% stride, VAD-gated)** → **`max`/`top-2` pooling option for partial edits** (NOT blind `mean`!) + **zero speech enhancement** (never run denoiser before detector!) → **non-negative L-BFGS-B quality-aware affine LLR fusion** (`f_95`, WADA-SNR, PLC discontinuity, `log(dur)`, optional DNSMOS/NISQA `col`/`dis`) → **3-way Bayes verdict** (`Likely Genuine` / `Likely Synthetic` / **`Inconclusive — Low Call Quality / Insufficient Evidence`**)! | Identical inference, fusion, and 3-way verdict layer. | **A / B** |
| **Recommended Compute Plan** | **Plan B (6-hour 2×T4 Kaggle sprint)** *after* your quota resets (`2027-01-02T00:00:00Z`; currently `58.0 min` left — spend those 58 min on **Plan A0 zero-retrain diagnostics + `stage4` smoke test**!). | Same 2×T4 plan, swapping `AASIST4`/`DF_Arena_1B` checkpoints for `W2V-BERT 2.0`/`tropa-voice-mini`/`Ishiki-Deepfake-0.5`. | **A** (verified VRAM & throughput) |
| **Biggest Remaining Uncertainty** | **True real-world WhatsApp recall on EN/HI/TA/TE with *MLow* (Meta's closed-source CELP-like VoIP codec) + modern 2026 Indic cloners (`Indic-Speak`, `Sarvam Bulbul v4 Flash`, `ElevenLabs v3` TE).** **Zero public datasets measure this today.** | Same — plus commercial licensing clearance on `Indic` closed-source generator terms. | **A** (verified gap) |

> **Core Strategic Verdict:** **Data + realistic communication-channel augmentation + LoRA unfreezing + quality-aware 3-way calibration** will beat swapping in a bigger frozen backbone every single time. Replacing `AASIST-L ONNX` in production is overdue, and **`AASIST4` + `DF_Arena_1B` (NC) / `W2V-BERT 2.0` + `tropa-voice-mini` + `Ishiki-Deepfake-0.5` (MIT/Apache-2.0)** give you the strongest possible foundation — *once you unfreeze them and fix the data and channel simulation*.

---

## Chapter 2 — Forensic Diagnosis of Your Current System

### 2.1 Complete Local Repo, Shard & Kaggle Pipeline Audit

Direct inspection of local repository files and the live private Kaggle notebook outputs (`notebookc0f842a30b` v1, `deep-fake` v1, `deep-fake-2` v2) establishes **exact code truth** — separating *confirmed bugs/weaknesses* from *ruled-out hypotheses*.

#### A. What Was Checked and **Ruled Out** (No Major Sign/Loading Bug in Stage 2/3)
1. **Class ordering & margin sign:** All three Stage 2/3 models (`MMS-300M`, `DF_Arena_1B`, `AASIST4`) use `index 0 = spoof`, `index 1 = bona fide`. Stage 2 computes `margin = logits[:, 0] - logits[:, 1]` and predicts `spoof if margin > cutoff`. `AASIST4` official card specifies `DEFAULT_THRESHOLD = -0.8046875` on `bona fide` logit (`score`), matching Stage 2's native check `-logits[:, 1] > +0.8046875`. **No inversion bug.**
2. **Waveform normalization parity:** `DF_Arena_1B_V_1`'s upstream `AntispoofingFeatureExtractor` applies **no** waveform `layer_norm` — matches Stage 2/3. `MMS-300M` uses `F.layer_norm(x, (L,))` — matches official card (`strict=True` fairseq→HF `rename()` checked in [`stage2_voice_ensemble_kaggle.txt`](file://[session scratch artifact]); numerical parity with fairseq is reported in `AntiDeepfake` PR #14 as max diff `0.0009`).
3. **Batched `DF_Arena_1B` fix:** Upstream `backbone.py` line 46 has `self.ssl_model(x.unsqueeze(0))` (single-clip only); Stage 2 cleanly patched it to `self.ssl_model(x)`.

#### B. Confirmed Code, Data & Architecture Defects Found in Local Repo
1. **Defect #1 — Production Backend Is Still Single-Model `AASIST-L` ONNX with a Hard Gate:**
   - [`backend/app/api/v1/analyze.py`](backend/app/api/v1/analyze.py#L225-L240) and [`backend/app/services/explainability.py`](backend/app/services/explainability.py#L370-L376) run `AASIST-L` ONNX (`cutoff = 0.75`). Hard Gate 2 immediately returns `SYNTHETIC_DEEPFAKE` (`HIGH` risk) whenever `spoof_probability > 0.75`, with **no quality check and no inconclusive state**.
   - Local [`eval_data/diagnosis_results.json`](eval_data/diagnosis_results.json) (97 clips, `AASIST-L` ONNX) proves severe domain collapse:
     - `asvspoof_bonafide` (`n=20`): FPR **`0.0%`**, `mean_p = 0.0999`, `med_ld = -11.799`; `asvspoof_spoof` (`n=20`): TPR **`90.0%`** → AUROC **`0.9875`**
     - `english_repo_benchmark` (`n=5`): FPR **`0.0%`**; `english_librispeech` (`n=10`): FPR **`10.0%`**, `mean_p = 0.4152` → `asv_spoof vs en_bonafide` AUROC **`0.9729`**
     - **`indic_all` (`n=12`: HI 4, TA 4, TE 4 genuine):** FPR **`91.7%`** (`[64.6%, 98.5%]`; HI `4/4`, TA `3/4`, TE `4/4`!), `med_ld = +7.466` → `asv_spoof vs indic_bonafide` AUROC **`0.4458`** (worse than coin flip!)
     - **`modern_ood_real` (`n=15`, 44.1 kHz stereo):** FPR **`93.3%`** (`mean_p = 0.9247`); **`modern_ood_fake` (`n=15`, 16 kHz mono):** TPR **`80.0%`** (`mean_p = 0.8593`) → AUROC **`0.2533`** (completely inverted!).
     - Single-factor Indic interventions (all 21 ranked in `factor_ranking_indic_single_factor`): resampler choice (`swr` vs `soxr` vs `pyav_swr`: `Δp = +0.0003…+0.0020`), `dc_remove` (`+0.0020`), `mp3_32k` (`+0.0021`), `padding` (`zero_pad -0.0175`, `tile_repeat +0.0013`) **do NOT fix it**! Only `duration_crop_loop:2.5s` (`-0.0850`, 1 flip) and `pooling:mean_vs_max` (`-0.0554`, 1 flip) nudge slightly; `peak_norm_-1dBFS` (`+0.0619`, `p=0.0049`) and `opus_16k` (`+0.0382`, `p=0.016`) push Indic real speech **further toward fake**!
   - Also in [`backend/app/services/preprocessor.py`](backend/app/services/preprocessor.py#L1296): line 1296 hard-clips resampled inter-sample peaks with `np.clip(audio_samples_16k, -1.0, 1.0, out=audio_samples_16k)` using default FFmpeg `swr` (`fltp`), and line 397 rejects Ogg streams lacking EOS flag `0x04` (good security check for truncated uploads, note valid behavior on truncated files).
2. **Defect #2 — Stage 2 Extreme Parameter Freezing (`0.000055%`–`0.000646%` Trainable):**
   - `MMS-300M`: `2,050 / 317,392,642` (**`0.000646%`**)
   - `DF_Arena_1B`: `2,562 / 1,147,850,000` (**`0.000223%`**)
   - `AASIST4`: `322 / 581,424,177` (**`0.000055%`**)
   - No intermediate SSL layer tuning, no attention/FFN adaptation, no conv/graph adaptation — literally just fitting a 2-class hyperplane on a frozen representation calibrated to clean/studio deepfakes!
3. **Defect #3 — Stage 2 Training Data Audit (ALL 10 `runs/stage1_dev/train-*.parquet.json` Shards Aggregated!):**
   Stage 2 ([`stage2_prepare_cpu_kaggle.txt`](file://[session scratch artifact])) fetched **exactly 10 of 35 shards** (`train-00020..00026`, `train-00032..00034`) = **8,882 rows**, downsampled to `900` real + `900` fake × 4 languages = `7,200` originals (`14,400` paired views):

   | Language | Shard `is_tts=0` (Real) | Shard `is_tts=1` (TTS) | Voice / Corpus Prefixes (Exact Counts) | Paired Texts in **Both** Classes | Critical Defect |
   |---|---:|---:|---|---:|---|
   | **English** | 1,000 | 1,000 | `en_m_EN` (348/333), `en_f_EN` (333/336), `en_f_lj` (93/83), `en_m_lj` (93/92), `en_f_libri` (47/58), `en_m_libri` (33/52) | **20** (vs. 1,939 unpaired) | Only **2 voice prefixes** (`en_f`, `en_m`), mixes LJSpeech + LibriTTS/LibriSpeech + IndicTTS-EN; note `en_m_lj` implies male voice reading LJSpeech transcripts! |
   | **Hindi** | 1,000 | 1,000 | `hi_f` (500/500), `hi_m` (500/500) — domains `books`, `general`, `education`, `other`, `weather`, `agri`, `health`, `finance` | **17** (vs. 1,951 unpaired) | Only **2 voice prefixes** (`hi_f`, `hi_m`), **zero `speaker_id` column**! |
   | **Tamil** | 959 | 956 | **100% `TAM_F_*`** (`ANGER`, `CONV`, `DISGUST`, `FEAR`, `HAPPY`, `BOOK` — ~83–84 per class per emotion!) | **2** (vs. 1,909 unpaired) | **SINGLE female speaker (`TAM_F`), ZERO male Tamil speakers**, AI4Bharat Rasa expressive studio 48 kHz! |
   | **Telugu** | 1,000 | 1,000 | `te_f` (500/500), `te_m` (500/500) — domains `books`, `education`, `politics`, `weather`, `health`, `general`, `agri` | **0** (vs. 1,999 unpaired) | Only **2 voice prefixes** (`te_f`, `te_m`), **0 paired texts**, no `speaker_id`! |
   | *Unused in Stage 2* | GU 377, OR 95, NE 11 | GU 372, OR 102, NE 10 | `train_gujaratimale` (100% 1 male), `textXXXX`, `NEP_F_SURPRISE_*` | 0 | Excluded by `LANGS` filter |

   **Leakage check in `split_audio()`:** Because `IndicTTS-Deepfake-Challenge-Data` has **no `speaker_id` column**, `split_audio()` could only group by `(normalized_text, id)`. Thus **all 5 splits (`train`/`dev`/`stack`/`cal`/`test`) share the exact same ~7 voices (and the exact same 1 Tamil female voice!)** — meaning **`99.78%` internal balanced accuracy is 100% speaker-dependent, single-generator-family, single-corpus accuracy!**
4. **Defect #4 — Stage 2 Hard-Crop Padding Bug (`np.resize`) & Opus Pre-Skip Misalignment:**
   - In [`stage2_prepare_cpu_kaggle.txt`](file://[session scratch artifact]): `np.stack([np.resize(v, L) for v in (x, coded)])` uses **hard cyclic `np.resize`** (introducing sharp waveform step discontinuities on clips `< 4.04 s`), *not* Hann crossfade!
   - In [`stage2_voice_ensemble_kaggle.txt`](file://[session scratch artifact]): `n = torch.tensor([min(L, original_lengths[j//2]) ...])` trims `AASIST4`'s `opus12` view to the *un-encoded* length, slightly clipping Opus pre-skip/frame padding.
   - Note also Stage 2 `MMS` uses **no `attention_mask`** on padded clips (same as official card).
5. **Defect #5 — `policy.json` Calibration Tie-Break Bias (Exact Math Audited):**
   - Saved parameters from `voice3_full/policy.json`:
     - `inputs = ["mms_tuned", "arena_tuned", "aas_tuned"]`
     - `mean = [-0.03103, 0.67662, -0.00779]` · `scale = [4.25081, 6.35412, 7.87507]`
     - `coef = [2.09589, 2.66658, 2.67719]` (relative weights **`28.2% / 35.8% / 36.0%`**, sum **`7.4397`**)
     - `intercept = -0.16647` · **`cutoff = +0.46127`** (selected by `pick()` via `np.flatnonzero(obj == obj.max())[-1]`, choosing the **strictest/highest cutoff on a tied `100%` plateau!**)
   - **Worked check at neutral raw margins `[0, 0, 0]`:**
     - Standardized `z = [(0 - (-0.03103))/4.25081, (0 - 0.67662)/6.35412, (0 - (-0.00779))/7.87507] = [+0.00730, -0.10649, +0.00099]`
     - Stack logit `s = 2.09589(0.00730) + 2.66658(-0.10649) + 2.67719(0.00099) - 0.16647 =` **`-0.4325`** (`0.8938` stack logits **below** cutoff `+0.46127`!).
     - Even if all three models output equal raw spoof-leaning logits, they must **all exceed `m > +0.713`** just to cross `+0.46127`! (Compare: balanced-neutral `cutoff = 0` would require only `m > +0.39`!) Note: Stage 1 quick (`runs/stage1_dev/testout/stage1_quick/voice_metrics.json`) had previously collapsed completely (`AUROC 0.46–0.54`, cutoff `-0.0642`).

### 2.2 Exact Pretrained (`*_base`) vs. Tuned (`*_tuned`) Stage 2 Diagnostics

From `deep-fake` stdout log (`dev` at native cutoffs; `test` = `1,394` views = `697` originals × `2` views):

| Model / Condition | EN Clean FPR / AUC | EN Opus12 FPR / AUC | HI Clean FPR / AUC | **HI Opus12 FPR / AUC** | **TA Clean FPR / AUC** | **TA Opus12 FPR / AUC** | TE Clean FPR / AUC | **TE Opus12 FPR / AUC** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MMS-300M` base** | `0.0% / 1.0000` | `5.3% / 0.9992` | `1.1% / 1.0000` | **`82.1% / 0.9782`** | **`36.6% / 0.9917`** | **`87.1% / 0.9663`** | `2.9% / 1.0000` | **`76.0% / 0.9446`** |
| **`DF_Arena_1B` base** | `1.8% / 0.9775` | `14.2% / 0.9593` | `1.1% / 1.0000` | **`65.3% / 0.9653`** | `16.8% / 0.9958` | **`78.2% / 0.9669`** | `4.8% / 0.9870` | **`48.1% / 0.9307`** |
| **`AASIST4` base** | `0.9% / 1.0000` | **`0.0% / 0.9965`** | `0.0% / 1.0000` | **`4.2% / 0.9918`** | `7.9% / 1.0000` | **`42.6% / 0.9859`** | `0.0% / 1.0000` | **`0.0% / 0.9980`** |

**Look at what that table just screamed at you:** **Before you even trained a single weight**, `MMS-300M` and `DF_Arena_1B` had **good ranking (`AUC 0.931–0.999`)** on Opus12 Indic speech — **yet their native cutoffs exploded into `48%–87%` false positives** (`TA clean = 36.6%` on `MMS` too)! Meanwhile **`AASIST4` base** (trained with 16% codec aug + 30% waveform aug on 26k h!) had **`0.0%` EN/TE Opus12 FPR and only `4.2%` HI Opus12 FPR** — **only slipping on Tamil (`42.6%`)** because Tamil in `IndicTTS` is expressive emotional `Rasa`!

| Stage 2 `test` Model (1,394 views) | `cal` Cutoff | Test BalAcc | Test ROC-AUC |
|---|---:|---:|---:|
| `mms_base` | `+4.31564` | `0.8979` | `0.9724` |
| `arena_base` | `+1.69665` | `0.8528` | `0.9605` |
| **`aas_base`** | **`+4.08790`** | **`0.9240`** | **`0.9922`** |
| `mms_tuned` | `+0.26944` | `0.9645` | `0.9978` |
| `arena_tuned` | `-0.12527` | **`0.9742`** | **`0.9992`** |
| `aas_tuned` | `+0.75847` | `0.9529` | `0.9936` |
| `average` (equal) | `-0.01520` | `0.9958` | `0.9998` |
| **`stack` (`policy.json`)** | **`+0.46127`** | **`0.9978`** | **`0.9998`** (`0.0%` FPR) |

*(Notice something subtle and crucial: head-tuning **dropped** `AASIST4` relative to `DF_Arena_1B` (`0.9529` vs `0.9742`) because `AASIST4`'s `out_layer` has only `322` params fitted to 1-speaker Tamil + 2-speaker IndicTTS!)*

### 2.3 Smoking-Gun Analysis of Experiments A, B & C

#### Experiment A — Independent Multilingual Benchmark (`640` originals × `2` views = `1,280`)
- English `98.75% / 98.75%`, Hindi `100.00% / 99.375%`, Tamil `100.00% / 100.00%`, Telugu `100.00% / 100.00%`; Macro BalAcc `99.6875% / 99.53125%`.
- **Zero-error confidence ceiling:** `0/80` gives 95% Wilson upper FPR **`4.58%`** (exact 1-sided `3.68%`); `0/320` gives **`1.19%`** (exact `0.93%`).
- **CRITICAL CONFOUND CONFIRMED:**
  - `Kathbath` (`Indic_ASR_Eval`, **`1` speaker group labeled `unknown`** in Stage 3 stdout!) vs. `IndicSynth` (`hi: 48`, `ta: 80`, `te: 42` `(gen, spk)` groups).
  - **AND `DeepTrace-Bench` shortcut probes (Ch. 5) PROVE `IndicSynth` has `probe_auc = 1.0000` (100% separable by sample rate `24 kHz` vs `44.1 kHz` alone!) AND `audible_auc = 0.787–0.909` (`rms_db`: HI fake `-16.59 dB` vs real `-24.16 dB`, TE fake `-19.79 dB` vs real `-26.43 dB`)!** So Experiment A's `100.00%` HI/TA/TE score is **heavily inflated by corpus/loudness/SR shortcuts and cannot be trusted as real-world proof**.

#### Experiment B — `ai-coustics/dawn_chorus_en` (Mixed Real Calls: `67%` GSM, `16.5%` WA, `16.5%` TG — NOT WhatsApp-only!)
- `n=450` (`P=156` synth, `7` machine speakers; `N=294` genuine, `19` human speakers).
- Frozen threshold `+0.46127`: `TP=21`, `FP=17`, `TN=277`, `FN=135`.
  - **TPR (recall):** `13.46%` (95% Wilson `[9.0%, 19.7%]`)
  - **FPR:** `5.78%` (`[3.6%, 9.1%]`)
  - **Precision:** `55.26%` (`[39.7%, 69.9%]`)
  - **Balanced Accuracy:** **`53.84%`**
- **Binormal Calibration vs. Representation Decomposition:**
  - Observed `ROC-AUC = 0.73934` → binormal `d' = √2 · Φ⁻¹(AUC) = 0.9070` → **equal-variance theoretical EER = `32.51%`, oracle max Balanced Accuracy ≈ `67.49%`!**
  - Observed operating point: `z(TPR) - z(FPR) = Φ⁻¹(0.1346) - Φ⁻¹(0.0578) = -1.1049 - (-1.5734) =` **`0.4685`** (`0.4385` *smaller* than `d' = 0.9070`!) → **proves unequal variance / bimodal spoof score distribution** (some GSM/WA/TG spoof clips stay clearly spoof-like while many collapse hard into genuine territory!).
  - **Verdict:** Threshold mismatch explains roughly **`~10–14 pp`** of BalAcc loss (from `~67.5%` down to `53.84%`), while **representation/channel/generator/playback mismatch accounts for the remaining `~32.5 pp`!** *(And remember: `dawn_chorus_en` has NO per-recording channel label, so GSM vs. WA vs. TG cannot be split.)*

#### Experiment C — **EXACT Verified `NISQA_TEST_FOR` Per-File CSV** (Zenodo `4728081`, 20 Genuine Australian EN WhatsApp Call Clips, 18 Unique Speakers!)

Extracted directly from `NISQA_Corpus.zip` (`NISQA_TEST_FOR/NISQA_TEST_FOR_file.csv`, `task-131`, 24 s byte-range read) and paired with Stage 3 (`deep-fake-2`) outcomes:

| Cond | Exact `con_description` | File (`deg`) | MOS | `noi` (Noisiness) | **`col` (Coloration)** | **`dis` (Discontinuity)** | `loud` | Stage 3 FPR (Cond) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **41** | `WhatsApp Good` | `c00041_for_cnv_m_0059_01.wav` | 4.38 | 4.19 | 3.91 | 4.32 | 4.21 | **0 / 4 (0%)** |
| **41** | `WhatsApp Good` | `c00041_for_cnv_m_0012_01.wav` | 4.09 | 4.23 | 3.66 | 4.09 | 4.18 | — |
| **41** | `WhatsApp Good` | `c00041_for_cnv_f_0112_02.wav` | 4.39 | 4.32 | 4.15 | 4.32 | 4.34 | — |
| **41** | `WhatsApp Good` | `c00041_for_cnv_f_0096_02.wav` | 4.26 | 4.15 | 3.82 | 4.26 | 4.17 | — |
| **42** | `WhatsApp Good + BGN 5 dB` | `c00042_for_cnv_m_0058_02.wav` | 2.61 | **1.83** | 3.85 | **4.13** | 4.04 | **0 / 4 (0%)** |
| **42** | `WhatsApp Good + BGN 5 dB` | `c00042_for_cnv_m_1036_03.wav` | 2.91 | **1.83** | 3.68 | **4.02** | 3.70 | — |
| **42** | `WhatsApp Good + BGN 5 dB` | `c00042_for_cnv_f_0118_02.wav` | 2.77 | **2.02** | 3.35 | **4.03** | 3.80 | — |
| **42** | `WhatsApp Good + BGN 5 dB` | `c00042_for_cnv_f_0570_02.wav` | 3.00 | **1.98** | 3.77 | **4.10** | 3.99 | — |
| **43** | `WhatsApp Low Bitrate` | `c00043_for_cnv_m_0626_02.wav` | 1.38 | 2.64 | **1.68** | **1.76** | 3.35 | **4 / 4 (100%)** |
| **43** | `WhatsApp Low Bitrate` | `c00043_for_cnv_m_0109_03.wav` | 2.06 | 3.33 | **2.18** | **2.38** | 3.33 | — |
| **43** | `WhatsApp Low Bitrate` | `c00043_for_cnv_f_0008_02.wav` | 1.31 | 2.86 | **2.24** | **1.62** | 2.88 | — |
| **43** | `WhatsApp Low Bitrate` | `c00043_for_cnv_f_0089_03.wav` | 1.26 | 3.01 | **1.96** | **1.58** | 3.04 | — |
| **44** | `WhatsApp Low Bitrate + BGN 8dB` | `c00044_for_cnv_m_0626_01.wav` | 1.61 | 1.78 | **2.32** | **2.83** | 3.15 | **4 / 4 (100%)** |
| **44** | `WhatsApp Low Bitrate + BGN 8dB` | `c00044_for_cnv_m_0616_01.wav` | 1.00 | 1.91 | **1.67** | **1.46** | 2.82 | — |
| **44** | `WhatsApp Low Bitrate + BGN 8dB` | `c00044_for_cnv_f_0087_03.wav` | 1.18 | 1.66 | **1.71** | **1.56** | 2.75 | — |
| **44** | `WhatsApp Low Bitrate + BGN 8dB` | `c00044_for_cnv_f_0585_03.wav` | 1.26 | 1.70 | **1.63** | **1.81** | 2.55 | — |
| **45** | `WhatsApp Packet Loss` | `c00045_for_cnv_m_0616_02.wav` | 1.19 | 2.93 | **1.69** | **1.64** | 3.46 | **3 / 4 (75%)** |
| **45** | `WhatsApp Packet Loss` | `c00045_for_cnv_m_0006_02.wav` | 1.52 | 3.31 | **2.08** | **1.41** | 3.09 | — |
| **45** | `WhatsApp Packet Loss` | `c00045_for_cnv_f_0053_02.wav` | 1.42 | 3.47 | **2.54** | **1.50** | 3.16 | — |
| **45** | `WhatsApp Packet Loss` | `c00045_for_cnv_f_0026_03.wav` | 1.48 | 3.08 | **2.48** | **1.28** | 3.46 | — |

> **Exact Speaker-Clustering Discovery:** Speakers `m_0626` (conds 43 & 44) and `m_0616` (conds 44 & 45) repeat → **18 unique speakers** across 20 clips (matching Stage 3 stdout!). **Overall FPR = `11/20 = 55%` (95% Wilson `[34.2%, 74.2%]`) — genuine-only, NO spoof clips, NO WhatsApp voice notes!**
> **Bonus Discovery inside the SAME ZIP:** `NISQA_TEST_P501` contains **12 MORE real WhatsApp genuine British English clips** — `con 54` (`WhatsApp Bad`, MOS `1.73–2.19`, `col 1.94–2.70`, `dis 1.81–2.16`), `con 55` (`WhatsApp Medium`, MOS `3.00–4.08`, `col 3.40–4.54`, `dis 2.23–3.12`), and `con 56` (`WhatsApp Good`, MOS `4.36–4.63`, `col 4.04–4.41`, `dis 4.34–4.39`) — **never yet evaluated in Stage 3!**
> **The Single Clearest Causal Pattern in the Entire Project:** Pure 5 dB additive noise (`con 42`: `noi = 1.83–2.02`, `dis = 4.02–4.13`, `col = 3.35–3.85`) caused **`0%` FPR (`0/4`)**! Codec coloration starvation (`col ≤ 2.54`) + temporal discontinuity/PLC (`dis ≤ 2.83`) caused **`91.7%` FPR (`11/12`)**! **Discontinuity (`dis`) and Coloration (`col`) — NOT background noise — trigger your WhatsApp call false alarms!**

### 2.4 Ranked Root-Cause Diagnosis Table

| Rank | Hypothesis | Supporting Evidence | Contradictory / Qualifying Evidence | Confidence | Verification Experiment | Proposed Solution |
|---:|---|---|---|---|---|---|
| **1** | **Unmodeled real-call codec starvation (`col`), discontinuity/PLC (`dis`), & acoustic replay (`OtA`)** | `NISQA` CSV: `con 42` (5 dB noise, `dis>4.0`) = **0/4 FP**, `con 43–45` (`col 1.6–2.5`, `dis 1.3–2.8`) = **11/12 FP**; `RealComm v2`: digital→call `0%→37.95%` (`Teffic-Audio`), `LtM 16.5%` vs `OtA 41.1–41.7%`; Stage 2 `*_base` Opus12 FPR `48–87%`; `RTCFake` `ASV5→TG 44.66%` | `dawn_chorus_en` lacks channel tags, so GSM/WA/TG contributions aren't separated; `NISQA` has `n=20` genuine only | **Very High (Grade A)** | Re-run Stage 2 on `NISQA_TEST_P501` (54–56), `RealCommBench`, `RTCFake` + run codec/PLC ablation (Exp E2/E3) | 4-stage `RealComm-Aug`-style pipeline (AMR-NB/WB, EVS, Opus w/ real `libopus` PLC, Speex, G.711/722, mic IR, RIR, AGC/NS) + real-call data if permitted |
| **2** | **Frozen backbones (`0.000055%–0.000646%` trainable) + narrow single-corpus training (`IndicTTS`, TA=1 spk)** | Local shard audit: TA=100% `TAM_F_*`, EN/HI/TE=2 prefixes, 20/17/2/0 paired texts; `aas_tuned` fell *below* `arena_tuned` on test; `RealComm v2`: `A+T` + LoRA cuts RCB `37.94→20.71%`; `VeriSpoof-Plus` DoRA drops det deg `8.39→6.33%` | Frozen SSL `*_base` still kept `AUC 0.93–0.99` on simulated Opus12 — so frozen features aren't *blind*, just brittle under real shift | **Very High (Grade A)** | Compare frozen head vs. LoRA `r=16` on identical balanced multi-corpus train set (Exp E4) | Unfreeze all backbones via LoRA `r=16` (`attn+ffn`, `layerdrop=0.0`) + multi-corpus Indic+EN training |
| **3** | **Dataset-source / loudness / SR shortcut inflation in Exp A (`IndicSynth` vs `Kathbath`)** | `DeepTrace-Bench` shortcut probes: `indicsynth_{hi,ta,te}` `probe_auc = 1.0000` (`24 vs 44.1 kHz`), `audible_auc = 0.787–0.909` (`rms_db` gap `3.8–7.6 dB`!); Stage 3 `Kathbath` had `1` speaker group (`unknown`) | EN `InTheWild` was speaker-matched (`98.75%`), so shortcuts didn't cause *all* of Exp A's EN score | **Very High (Grade A)** | Train 5-feature acoustic LR probe on Stage 2/3 manifest; loudness-match + 16 kHz-match both classes (Exp E0) | Identical preprocessing + RMS jitter + speaker-disjoint same-corpus BF/SP pairs + mandatory shortcut probe gate |
| **4** | **Calibration / threshold mismatch (`policy.json` cutoff `+0.46127` too strict for washed-out calls)** | Neutral `[0,0,0]` → stack `-0.4325` (`0.8938` below cutoff); `pick()` chose `[-1]` max-tie cutoff; `dawn_chorus_en` `AUC=0.7393` (oracle `~67.5%`) vs frozen `53.84%` (`13.46%` recall) | Oracle ceiling `~67.5%` proves calibration alone **cannot** rescue `dawn_chorus_en` to `>85%` | **High (Grade A)** | Sweep frozen scores on `dawn_chorus_en` + `NISQA` (Ch. 9 Exp E1 — 0 GPU!) | Prior-matched `C_llr` affine LLR + non-negative quality-conditioned fusion + **3-way inconclusive gate** |
| **5** | **Unseen modern generators & vocoders (`ElevenLabs`, `MiniMax`, `HeyGen`, `OpenAI`, `Indic-Speak`)** | `DeepTrace-Bench` `SEA-Spoof` FNR: `df_arena_1b` misses **`59.6%` HI MiniMax, `57.1%` TA MiniMax, `50.3%` HI HeyGen**; `mms_300m` misses **`35.0%` HI 11Labs, `37.7%` TA HeyGen**; `RealComm v2`: `MiniMax` call EER `43.7–49.9%`! | `MMS-300M` gets `0.03–0.12%` FNR on MiniMax & ChatGPT-4o-mini! So model *diversity* helps | **High (Grade A)** | Score `SEA-Spoof` val/test + self-generated `Indic-Speak`/`Sarvam`/`11Labs v3` | Train on `SEA-Spoof`/`MLAAD v12`/`LRLspoof` (holding out ≥2 generator families completely for blind test!) |
| **6** | **Ensemble correlation (all 3 are frame-level SSL + similar training corpora)** | `MMS-300M`, `DF_Arena_1B`, and `AASIST4` all share `ASVspoof 19/5`, `DFADD`, `Codecfake`, `WaveFake`, `MLAAD`, `SpoofCeleb` (`Stanek et al. Interspeech 2026`: LR fusion barely beats best model on AMR-8k/Opus because all 3 err on same real clips!) | `AASIST4` (`W2V-BERT 2.0`, 80-bin mel Conformer) vs `DF_Arena_1B` (`XLS-R-1B` raw wave) vs `MMS` (`300M`) DO have *partial* complementary strengths (`SEA-Spoof` MiniMax vs 11Labs!) | **Medium-High (Grade B)** | Measure pairwise error correlation & Cohen's κ on `RealCommBench` + `SEA-Spoof` + `NISQA` | Keep **≤3 genuinely diverse backbones** (e.g., `W2V-BERT 2.0` + `XLS-R` + future non-SSL/ALM/acoustic expert) |
| **7** | **Irreversible information loss in extreme low-BR / PLC / acoustic replay** | `NISQA` `con 43–45` MOS `1.00–2.06`; `RealComm v2` `OtA` drops `1–2 kHz` energy share `6.81%→1.84–2.25%` (`DNSMOS` Spearman `0.72–0.90` vs EER jump!) | `RealComm v2` `A⊕T` *still* got `10.37%` EER on the exact same `OtA` calls — so useful cues **do** survive below 4 kHz! | **High (Grade B)** | Bucket EER & AUC by `f_95`, WADA-SNR, NISQA `col`/`dis`, & MOS quintile | **Never bluff** on extreme low-MOS/PLC audio → trigger **3-way `Inconclusive` warning** with clear user advice |
| **8** | **Minor Stage 2 preprocessing bugs (`np.resize` hard loop, `opus12` length trim, `preprocessor.py` peak clip)** | Confirmed in local code (`stage2_prepare_cpu_kaggle.txt` L333, `stage2_voice_ensemble_kaggle.txt` L610, `preprocessor.py` L1296) | Unlikely to cause `99.7%→45%` drop alone, as `diagnosis_results.json` showed padding delta only `-0.0175` | **High (for existence); Low (as primary cause)** | A/B Hann-repeat vs `np.resize` + fix `opus12` length | Fix in Stage 4 (`torchaudio`/Hann crossfade, proper `opus12` length, soft limiter or headroom scaling before 16 kHz) |
| **9** | **Production `AASIST-L` ONNX mismatch (`0.446` Indic / `0.253` OOD AUROC)** | Direct output in `eval_data/diagnosis_results.json` + `explainability.py` L370 | Affects **production app**, NOT Experiments A–C (which used Stage 2 ensemble) | **Certain (Grade A)** | Already confirmed | Retire `AASIST-L` ONNX once Stage 4 ensemble passes blind validation |

---

## Chapter 3 — Comprehensive Literature & Competition Review

This review synthesizes **100+ screened sources** and **40+ deeply analyzed primary papers** across 9 domains, distinguishing peer-reviewed results from recent 2026 arXiv preprints and negative findings.

### 3.1 Audio Deepfake Detection & Flagship 2026 Systems

#### A. **`AASIST4` (`arXiv:2612.23279v1`, Dec 2026 — Preprint, `CC BY-NC 4.0`)** — Current #1 Open Detector
- **Architecture:** `facebook/w2v-bert-2.0` (580.5M, 25 hidden states softmax-weighted) → `MLPBridge(1024→128→128, SELU, drop=0.1)` → 6-block **ConvNeXt** encoder (replacing residual/Res2Net) → **8×3-layer HS-GAL** graph attention (`0.78M` back-end params; total **`581,424,177`**). Pre-emphasis `0.97`, `64,600` samples (`4.04 s`), first `64,200` fed to `SeamlessM4TFeatureExtractor` (`80` mel bins → `T=200`). Trained 312k steps × batch 192 (6×A100, **1,236 GPU-h**), AdamW `1e-5`, cosine, plain unweighted **CrossEntropy**.
- **Exact Training Inventory (Appendix A, Table 36 — ALL 57 Raw `train` Rows → 43–44 Unique Codes; Table 1 says "42 sources", `20,848 h` spoof + `5,374 h` bf = `26,222 h`, `41 langs`):**
  > **Leakage Audit Confirmed:** **NO standalone `IndicTTS`, `IndicSynth`, or `Kathbath` exists in Table 36!** `LRLspoof` and `VoiceWukong` are **test-only**. `SpeechFake`, `MLAAD`, and `DeepFakeEval` **are** in `train`! *(Table 36 collapses 13 ElevenLabs HF sets into `ELTRN` [`0.0–9.6 h` ea, sum `26.9 h`], ADD22 T1+T3 into `ADADP`, duplicates `AD2TR` as `AD3TR†`, and splits `DFDDV`+`DFDTR`.)*

  | Source | Code | Spoof (h) | BF (h) | Source | Code | Spoof (h) | BF (h) | Source | Code | Spoof (h) | BF (h) |
  |---|---|---:|---:|---|---|---:|---:|---|---|---:|---:|
  | ADD2022 T1 adopt | ADADP | 0.6 | 0.4 | DiffSSD | DFSSD | 150.9 | 0.0 | ODSS | ODSSP | 17.1 | 6.8 |
  | ADD2022 T3 adopt | ADADP | 0.8 | 0.0 | ElevenLabs 1–13 | ELTRN | 26.9 | 0.0 | PyAra | PYARA | 187.7 | 111.8 |
  | ADD2022 train | AD2TR | 21.0 | 2.7 | EmoFake train | EMFTR | 12.9 | 7.9 | Samromur synth | SAMRM | 72.9 | 0.0 |
  | ADD2023 T1.2 train† | AD3TR | 21.0 | 2.7 | EmoSpoof | EMSPF | 29.8 | 0.0 | ShiftySpeech | SHFTS | 4,172.2 | 94.0 |
  | Arabic Audio DF | ARADF | 12.4 | 1.9 | Fake or Real | FOROR | 22.6 | 50.2 | Speech2latex | SP2LT | 473.7 | 163.4 |
  | ASVspoof2019 train | AS19T | 21.7 | 2.4 | FMFCC | FMFCC | 6.2 | 40.3 | SpeechFake | SPCFK | 4,466.3 | 388.3 |
  | ASVspoof5 train | AS24T | 526.1 | 77.9 | Gemini Flash 2.0 | GMNFL | 142.2 | 0.0 | SpMis | SPMIS | 4,154.0 | 0.0 |
  | CD-ADD LibriTTS TR | CDTRN | 228.5 | 49.6 | In-house multi (prop.) | DSPML | 312.6 | 180.0 | SpoofCeleb | SPCLB | 2,089.2 | 0.0 |
  | CFAD | CHFAD | 224.5 | 171.2 | J-SPAW | JSPAW | 1.0 | 17.6 | TimitTTS | TIMIT | 84.9 | 0.0 |
  | CodecFake | CDCFK | 960.0 | 217.0 | LatinaVoice | LVOIC | 78.5 | 40.7 | ToneSpeak | TNSPK | 29.2 | 0.0 |
  | CVoiceFake | CVCFK | 178.5 | 36.4 | LibriSeVoc train | LSVTR | 124.2 | 20.9 | VoxCeleb2 | VCLB2 | 0.0 | 2,355.2 |
  | DDSD | DORCF | 330.9 | 0.0 | M-AILABS | MLABS | 0.0 | 991.1 | VoxCelebSpoof | VCSPF | 234.9 | 0.0 |
  | DECRO | DECRO | 102.4 | 35.2 | MASRI | MASRI | 99.3 | 0.0 | WaveFake | WAVFK | 216.2 | 0.0 |
  | DeepFakeEval | DFEVL | 21.8 | 40.4 | MLAAD | MLAAD- | 485.3 | 0.0 | XMAD | XMADB | 340.9 | 228.3 |
  | DeepVoice | DPVCE | 7.3 | 1.0 | DFADD dev | DFDDV | 3.4 | 0.8 | DFADD train | DFDTR | 176.5 | 40.9 |

  *(Data bugs caught in Table 33: **SONAR** had 600 real Seed-TTS prompts mislabeled spoof & MP3-in-WAV; **ArAD** inverted labels; **ITW** float WAV decoded silent if read 16-bit; **XMAD** 46,773 missing bf files dropped.)*

- **Key Architectural & Backbone Ablations (Tables 7–12, EER % — *note WavLM & MMS are NOT in Table 11/12!*):**
  - **Back-end (Table 7, XLS-R 300M last):** AASIST `7.31%` micro / `4.39%` macro · AASIST3-KAN `7.70 / 4.48` · **AASIST+ `7.07 / 4.17`** · Conformer `8.62 / 4.68` · ECAPA-TDNN `11.29 / 5.02`.
  - **Encoder blocks (Table 8, XLS-R 300M wtd.):** Residual `6.77 / 4.31` · Res2Net `6.98 / 4.60` · **ConvNeXt `6.47 / 4.39`**.
  - **Graph width×depth (Table 9):** `4×2` `6.47%` · `4×3` `6.27%` · `4×4` `6.63%` · **`8×3` `6.09%` (`AS24E 10.70%`, `WUKNG 6.73%`)** · `16×3` `7.16%`. (+MHSA `6.90%` and +learnable fusion `7.96%` both *hurt*!)
  - **Layer aggregation (Table 10):** XLS-R 300M `last 7.31%` → **`wtd 6.77%`** (gated `+0.53M` = `7.34%`, worse!); W2V-BERT 2.0 `last 4.06 / 2.28` → **`wtd 4.05 / 2.15`** (`AS24E 10.82→10.34%`, `AD2EV 8.85→8.09%`). *Verbatim layer weights:* barely move from uniform `0.040` (`0.038–0.041` W2V-BERT, slight peak at **layer 14**!).
  - **Front-end family (Tables 11–12, 8×3 ConvNeXt):** XLS-R 300M wtd `6.09 / 4.24` · XLS-R 1B last `5.89 / 4.37` · XLS-R 2B last `5.95 / 3.64` · OmniASR 300M `8.68` · OmniASR 1B wtd `5.71 / 3.27` · OmniASR 3B wtd `6.10 / 3.13` · USM (Gemma 3n) `5.22 / 4.17` · Qwen3-Omni AuT `7.22 / 3.60` · ReDimNet-B6 (13M!) `6.53 / 3.29` · SimAM-ResNet-100 `34.21` · **W2V-BERT 2.0 wtd `4.05 / 2.15`**!
- **Key Augmentation Ablations (Tables 16 & 18, EER % — `C`=codec, `W`=waveform, `R`=RawBoost, `S`=SSL SpecAugment):**
  - Table 16 (XLS-R 300M wtd, 4×2): **No aug `10.77%` micro (`AS24E 20.47%`) → With aug `6.77%` (`AS24E 12.36%`)** (**+59% worse without aug!**).
  - Table 18 (14 test sets, excl. RUHRD): `None 11.05%` · `C 9.75%` (best **val** `1.89%`!) · `W 9.22%` · `R 10.58%` · `S 10.32%` · `C+W 8.27%` · `C+R 10.46%` · `C+S 9.30%` · `W+R+S 8.10%` · `C+W+S 7.98%` · **`C+W+R 7.62% / 4.49%` (winner on test!)** · `C+R+S 10.39%`. *(Note: `C+W+R+S` was not tested; `R` and `S` alone barely help!)*
- **Exact Multilingual / Real-World / Hard Spots:**
  - `1-win → 32-win` (HF `evaluation/multisegment/summary.md`): `ASV5 10.30→9.98%`, `LA21 3.08→3.00%`, `DF21 1.13→1.08%`, `ITW 0.97→0.90%`, `LRLspoof 1-SRR 0.089→0.038%`, `VW-Hard 4.56→4.54%`, `RuASD-Hard 6.94→5.61%`.
  - **`LRLspoof` Telugu Blind Spot:** Overall 66-lang SRR **`98.6%`** (cal EER `6.9%`), EN/HI ~98–100%, **EXCEPT Telugu = `62.6%`!** (*"The one weak spot is Dravidian, through Telugu."*)
  - **VoiceWukong commercial generators (§5.3):** OpenAI **`13.8%`**, Voicemaker **`11.9%`**, ElevenLabs **`9.5%`**, SpeechGen **`8.7%`** (vs. research StarGAN-VC `1.5%`). Time-stretch (no pitch): `4.6–6.2%`; env noise `1.9–3.3%`.
  - **ASVspoof 5 (§5.3):** TTS/VC mean `7.4%` (`A19` MaryTTS unit selection = **`16.3%`** worst!), adversarial mean `10.8%` (`A20` MF/A12 = **`13.9%`**). `Nes2Net` beats `AASIST4` on 15/16 attacks (`1.8–9.2%`), fails `A28` YourTTS (`21.4%`).

#### B. **`VeriSpoof-Plus` (`arXiv:2611.04634`, Nov 2026 — Preprint, `CC BY-NC 4.0`)**
- **Architecture:** `Qwen/Qwen3-ASR-1.7B-hf` audio tower (DoRA `r=16` in PA only) → 25-layer softmax mix tokenizer (16 utt + 52 frame tokens @ **0.16 s/tok**) → `MiniCPM5-2B` (`LlamaForCausalLM`, 42L, GQA 16:2, LoRA `r=16` on `q/k/v/o`) + **OC-Softmax (`0.1`)** + **per-token localization head (`0.3`)**. **`2,848,944,819` params (`5.925 GiB` disk)**; Base `29.7M` trainable.
- **Training Data:** `Plus` = **`4.4 M` utterances across 23 corpora** (12 detection + partial-spoof + 5 BF: CV 15.0, LibriSpeech, AISHELL-3, GigaSpeech, CN-Celeb2). **ZERO explicit HI/TA/TE evaluation** (EN + ZH focused!).
- **Exact `Speech-DF-Arena` 14-Set Benchmark (Table 1, EER %, 31 Oct 2026):** `Teffic-Audio` (prop.) `1.24%` avg / `1.45%` pooled · `Modulate VELMA-2` (prop.) `1.10 / 1.59` · `Hiya v1` (prop.) `2.11 / 2.32` · **`VeriSpoof-Plus` `1.79% / 2.14%`** (`ASV5 3.40`, `LA21 3.44`, `DF21 1.24`, `ITW 1.90`, `Codec 0.12`, `A22T1 8.65`) · **`VeriSpoof-Base` `4.28% / 4.43%`** (`ITW 1.20`, `ASV5 2.59`, `LA21 5.48`) · `DF-Arena-1B` `5.66 / 9.52` · `XLSR-SLS` `13.87 / 16.08` · `Nes2Net-X` `16.10 / 17.37`. *(Caveat: `Plus` overlaps LA19, ASV5, ADD22, Codecfake, FoR, LibriSeVoc, DFADD, SpoofCeleb!)*
- **Key Findings & Gotchas:** (1) Moving precomputed L8/11 4 s → in-loop 8 s 25-layer mix drops ASV5 `9.56→5.80%`; DoRA drops deg `8.39→6.33%`; narrowband codecs drop ASV5 `5.95→4.27%`. (2) **Direct-answer collapse in `Plus`:** `HAD` direct **`48.4%`** vs reasoning **`97.6%`**! (3) Shortcut probes after both-class post-proc: 2 kHz HP `ITW 11.9→3.7%`, `ASV5 11.6→1.7%`; `+10 dB` clip `ASV5 15.6→8.4%`. (4) **Hardcodes `bfloat16` in 5 code sites (T4 blocker!)** & **no training code released yet** (GitHub Issue #1).

#### C. **`RealComm` v2 (`arXiv:2610.27459v2`, Dec 2026 — Preprint)** — Best Real Cellular Benchmark
- **Protocol:** `560` paired EN/ZH refs × **`42` real mobile-call conditions** = `23,520` calls (7 TTS gens, 4-device directed ring: Mate70 Pro, Samsung S25+, iPhone 15 Pro, Vivo X300 Pro; `14` `OtA-Handset` + `16` `OtA-Speakerphone` + `12` `LtM` wired). Note: *cellular vs Wi-Fi / negotiated codec NOT logged!*
- **Digital → Real Call Zero-Shot Collapse (Fig. 2a/b/c):**
  - `WavLM-L`: `4.64% → 40.00%` (`LtM 23.72%`, `H 41.96%`, `S 45.33%`)
  - `Teffic-Audio`: `0.00% → 37.95%` (`LtM 16.46%`, `H 41.10%`, `S 41.70%`)
  - `DF Arena`: `7.86% → 38.77%` · `AASIST`: `7.50% → 40.19%` (denoising ON slightly *helped* AASIST: `42.70%→40.18%`, though speakerphone WER worsened `+3.96 pp`!) · `Whisper`: `15.71% → 47.88%`.
  - **Midband Mechanism Discovered:** `4–8 kHz` energy loss did **NOT** correlate with EER jump (`ρ = -0.22 to +0.11`)! Instead, **DNSMOS (`ρ = 0.72–0.90`), WER/CER (`0.65–0.80`), SIM (`0.64–0.81`), and `1–2 kHz` midband collapse** (`6.81% → 1.84% H / 2.25% S` vs `LtM 6.79%`) predicted failure!
- **All 35 + 35 Generator Heatmap Cells (Digital / Call EER %, Fig. 2e–f):**

  | Detector | CosyVoice2 | F5-TTS | FlexiVoice | IndexTTS2 | MaskGCT | Vevo2 | **MiniMax** |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `WavLM-L` | `0.00 / 42.26` | `0.00 / 35.30` | `0.00 / 40.60` | `0.00 / 37.80` | `0.00 / 38.33` | `0.00 / 37.08` | **`22.50 / 47.67`** |
  | `Whisper` | `10.00 / 47.50` | `2.32 / 43.81` | `27.50 / 49.88` | `15.00 / 47.37` | `7.32 / 47.32` | `20.00 / 49.94` | **`17.50 / 49.70`** |
  | `AASIST` | `2.86 / 40.17` | `0.00 / 33.10` | `14.82 / 43.23` | `5.00 / 39.58` | `2.32 / 41.25` | `9.64 / 39.35` | **`7.50 / 43.70`** |
  | `Teffic-Audio` | `0.00 / 40.30` | `0.00 / 33.15` | `0.00 / 37.26` | `0.00 / 36.31` | `0.00 / 34.04` | `0.00 / 35.96` | **`0.00 / 47.86`** |
  | `DF Arena` | `6.96 / 45.17` | `0.54 / 37.19` | `0.54 / 37.14` | `2.50 / 31.12` | `0.54 / 37.14` | `0.54 / 33.86` | **`32.50 / 49.64`** |

- **`RealComm-Aug` & Gated Adaptation `A⊕T` (Tables IV–V, EER % — `Teffic-Audio`):**
  - `F` (baseline): RCB **`37.94%`**, `LA21 2.04`, `ASV5 1.41`, `ITW 1.32`, `C3-PSTN 3.76`, `WB 2.01`, `NB 2.75`.
  - `A` (`RealComm-Aug` only — **no real calls!**): RCB `34.92%`, `LA21 1.43`, **`C3-PSTN 2.22`, `WB 0.73`, `NB 1.11`!**
  - `T` (`RealCommTrain` only): RCB `23.84%`, `ASV5 2.80` (forgets public!).
  - `A+T`: RCB `22.37%` · `LoRA on A+T`: RCB `20.71%` (`ASV5 2.60`).
  - **`A⊕T` (gate `g(x) = max(0, 2π(x)-1)` on frozen L6 `(μ,σ)` activating L7–24 LoRA):** RCB **`10.37%`** while keeping `LA21 1.56`, `ASV5 1.60`, `ITW 1.89`, `WB 0.91`, `NB 1.51`! *(Caveat: gate opened preferentially on spoof vs bf on LA `C3` [`26.9% vs 4.1%`] — validate false-open balance on your own data!)*

#### D. **`RTCFake` (`arXiv:2604.23742`, ACL 2026 Findings) & ICASSP 2027 `RTC-SDD` Challenge**
- **~600 h EN/ZH**, 10 TTS/VC gens, **7 real RTC apps** (Train: Zoom, QQ; Dev: +WeChat; Eval: ALL 7 incl. **Telegram**!), 7 noise conditions.

  | Train Data | Offline | P01 Zoom | P02 QQ | P03 WeChat | P04 DingTalk | P05 Lark | P06 VooV | **P07 Telegram** | Online Avg | All |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `ASVspoof2019` | 51.15 | 54.68 | 29.70 | 49.71 | 53.87 | 49.45 | 48.23 | 43.67 | 49.40 | 50.28 |
  | `ASVspoof5` | 42.49 | 48.76 | 29.99 | 44.09 | 46.86 | 45.72 | 44.88 | 44.66 | 44.92 | 43.71 |
  | `SpoofCeleb` | 29.56 | 40.05 | 30.70 | 35.16 | 38.54 | 36.41 | 32.48 | 40.33 | 38.55 | 34.06 |
  | `CD-ADD` | 33.86 | 42.13 | 26.66 | 32.11 | 40.32 | 35.10 | 34.07 | 31.57 | 34.01 | 33.95 |
  | `Off` (paired) | 5.42 | 6.79 | 20.40 | 13.10 | 12.56 | 16.72 | 16.07 | 19.05 | 13.79 | 9.60 |
  | `Mix` (off+on) | 6.09 | 4.93 | 8.85 | 8.10 | 8.53 | 10.97 | 11.65 | 12.18 | 8.57 | 7.33 |
  | **`PCL` (paired)** | **4.84** | **3.79** | **6.24** | **7.03** | **6.76** | **8.51** | **10.17** | **8.75** | **6.77** | **5.81** |

- **Phoneme-Guided Consistency Learning (PCL):** Uses [`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) to pool hidden states into phoneme spans $\mathbf{p}_k = \frac{1}{|f_k|}\sum_{t \in f_k} h_t$, minimizing:
  $$\mathcal{L} = \frac{1}{2}\big(\mathcal{L}_{\mathrm{ce}}(\mathbf{z}^{(a)}, y) + \mathcal{L}_{\mathrm{ce}}(\mathbf{z}^{(b)}, y)\big) + \lambda \, D_{\mathrm{MSE}}\big(\mathbf{p}^{(a)} \| \mathbf{p}^{(b)}\big)$$
  *(Beats Frame-level FCL `6.55%→5.81%`; Noise Table 3: `Clean 3.88%`, `Office 10.95%`, `Coffee 9.30%`, `Echo 13.40%`, `Rain 13.09%`, `Footsteps 9.57%`, `Keyboard 9.53%`; note exact `λ` is SVG-only. Also note the **contradiction** with `Collapse, Not Invariance` below — PCL worked specifically on **paired real offline+online** speech, not naive aug! Treat as **Grade B/D ablation**, NOT guaranteed!)*
- **ICASSP 2027 `RTC-SDD` Challenge (`Weighted Macro-F1 = 0.3·Clean + 0.7·Noisy`):** `XLS-R+AASIST` = `90.81` clean / **`64.38` noisy** / `72.31` weighted; `XLS-R+Nes2Net` = `90.80` clean / **`59.30` noisy** / `68.75` weighted.

### 3.2 Domain Generalization, Negative Findings & Shortcut Science (Read Before Coding!)
1. **Auxiliary Objectives Negative Finding — *"Collapse, Not Invariance"* (`arXiv:2610.00539`, 113 runs across AASIST3 + 4 detectors):** **NO** auxiliary objective (MSE/MAE/cosine consistency, NT-Xent, label smoothing, GRL/DANN) consistently outperformed plain **CrossEntropy** across architectures, corpora, and seeds! Cosine consistency appeared helpful only by shrinking the embedding space by `42%`; 4 runs collapsed; rankings flipped up to `12%` by seed. **(Grade A — start with plain CE; only test PCL on genuine paired channel views!)**
2. **Shortcut Audit — Müller et al. (*AAAI-27*, `arXiv:2612.07089`):** `15/20` deepfake corpora yield `≤35%` EER from trivial non-speech/low-level cues! Cutting clips `4 s → 1 s` spikes commercial detector FPR from **`2.1% → 20.1%`**. *(Grade A — confirmed independently on `IndicSynth` by `DeepTrace-Bench`!)*
3. **Enhancement / Denoising Negative Findings:**
   - **Seo et al. (*Interspeech 2026*):** Noise cancellation hurts bona fide detection (`66.3% → 34.1%`); naive NC augmentation hurts both seen-NC and clean!
   - **AUDDT & `arXiv:2603.14767`:** **82%** of enhanced real speech flagged fake; denoising *hurts* detection at `20 dB` SNR. **(Grade A — DO NOT prepend denoising/BWE/super-res before detection!)**
4. **TTA & Calibration Negative Findings (`arXiv:2606.21584`; `RAPTOR` Table 4):** AS-norm collapses `In-the-Wild` (`11.2% → 60.2%`); pseudo-labeling fails under class-prior shift; `WavLM-Base` under TTA blows up `+13.9–16.6%` ΔEER due to overconfidence, and **every** model in `RAPTOR` blows up on FoR under TTA (`+42.5–46.0%`!).
5. **Fusion & Aggregation Negative Findings:**
   - **Stanek et al. (*Interspeech 2026*):** Logistic-regression fusion barely moves `3.98% → 3.77%` on AMR-8k/Opus because all 3 SSL detectors misclassify the *same* real clips as spoof!
   - **Majority-Vote Collapse (`arXiv:2612.15384`):** Majority voting over short windows collapses genuine BPCER from **`0.4% → 68.7%`**!
   - **Real WhatsApp Commercial Failure (`Frontiers 2025`):** Commercial Hive scored **`0.04` and `0.12`** (classified as human!) on real WhatsApp-transmitted ElevenLabs audio.
   - **Cross-Modal Dilution (`DeepTrace-Bench` `audio_dilution.csv`):** 1 fake window inside a longer clip → `mean` TPR **`22.26%`**, `top2` **`38.34%`**, vs **`max` `98.76%`**!

### 3.3 Codec Robustness, Acoustic Replay, Multilingual, Calibration & Competitions
- **Codec Robustness:** `Codecfake` (Xie et al., *IEEE/ACM TASLP 2025*), `CodecFake` (Wu et al., *Interspeech 2024*), `CodecFake+` (MIT, 31 NACs + 17 CoSG, *TASLP 2026*), `Indic-CodecFake` (`arXiv:2604.19949v1`, CodecFake AASIST `10.13% → 40.32%` on Indic!). `ASVspoof 2021 LA` (real PSTN/VoIP) + `DF` (lossy codecs) + `ASVspoof 5` (11 codecs + Malafide/Malocopula adversarial attacks) establish that codec augmentation MUST cover *both* traditional CELP/SILK/MDCT telephony codecs AND neural codecs.
- **Acoustic Replay:** `ReplayDF` (*Interspeech 2025*, 109 speaker-mic combos, 132.5 h) + `RealComm v2` (`OtA` vs `LtM`) + `ACE 3-ch mobile` + `DAPS` (12 real phone/tablet envs) prove room+loudspeaker+handset coloration dominates over simple additive noise.
- **Multilingual:** `Liu et al.` (*IEEE SLT 2024*, `arXiv:2409.08346`): EN-only→EN+JA adds `+20.1%` rel EER; multi-accent EN data cuts cross-lingual EER `15.6–28.5%` (incl. Tamil `VC-CL3`). `LRLspoof` (`arXiv:2603.02364v4`): identical `Indic-TTS` model yields `59–88 pp` SRR swings across Indic languages! `SEA-Spoof` (*Interspeech 2026*) + `Indic-CodecFake` independently show **Dravidian (`ta`, `te`) harder than Hindi (`hi`)**.
- **Calibration & Selective Decisions:** Cumani, Ferrer, Nandwana, Lawson & McLaren (*IEEE/ACM TASLP 31:2204–2219, 2023*) and Ferrer, McLaren & Brümmer (*Computer Speech & Language 71:101258, 2022*) formalize **trial-dependent / condition-aware logistic calibration**; Geifman & El-Yaniv (*NeurIPS 2017; ICML 2019*) formalize **Risk-Coverage / AURC**. Zhang, Jiang & Duan (*IEEE SPL 2021*) introduced **OC-Softmax** *(URL dropped — unverified arXiv ID)*.
- **Competition Winning Patterns Across ASVspoof 2021 / 5, ADD 2022/2023, `RTC-SDD` 2027:** Virtually every top system shares: (1) **large multilingual SSL front-end** (`W2V-BERT 2.0`, `XLS-R`, `WavLM`, or `mHuBERT`) with **weighted multi-layer fusion**, (2) **full or LoRA/DoRA fine-tuning** (never frozen linear head!), (3) **aggressive codec + waveform/RawBoost `algo 5` + RIR/noise augmentation** (`p_clean = 0.3–0.7`), (4) **multi-window/long-crop (`4–10 s`) evaluation** (`MMS-300M` Table III: `4 s→50 s` DF-Eval-24 `17.15%→10.79%`), (5) **diverse multi-corpus synthetic + genuine training** (balancing languages & generators), and (6) **calibration-aware fusion** (`C_llr` / `minDCF` / `a-DCF`). *(Note: Kaggle `indic-tts-deepfake-challenge` has **no** public leaderboard/winning write-ups found on Kaggle, GitHub, Medium, or arXiv!)*

### 3.4 Upstream Anti-Spoofing GitHub Repo Bug & License Audit (Save Yourself Weeks!)

| Repository | License | Critical Verified Bugs & Gotchas (From Actual Code & Issues!) |
|---|---|---|
| [`lab260ai/AASIST4`](https://github.com/lab260ai/AASIST4) | `CC BY-NC 4.0` | `Augmentor.forward()` catches exceptions & implicitly returns `None` → **`7,252` skips** (run 03) & **`6,193` skips** (run 04)! Enable `safe_audio_shapes`. ONNX CUDA EP needs `cudnn_conv1d_pad_to_nc1d=1` (else 1 utt/s!). |
| [`nii-yamagishilab/AntiDeepfake`](https://github.com/nii-yamagishilab/AntiDeepfake) | Code: `BSD-3` · Ckpt: **`CC BY-NC-SA 4.0`** | **PR #14 [open]:** native HF matches fairseq on `mms_300m`/`xlsr_2b` (`diff 0.0009`), **FAILS** on `w2v_small`/`w2v_large` (norm mismatch `"group"` vs `"layer"`) & `mms_1b` (ASR adapters!). **PR #11:** fixed old EER bug. **Issue #4:** local `fairseq/` shadows pip. Uses RawBoost `algo=5`, `lr=1e-7`, `max_batch_length=100s` (`50s` for 2B), `fp16`. |
| [`Speech-Arena-2025/DF_Arena_1B_V_1`](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1) | **Custom NC** (`LICENSE.txt`) | **Discussion #8 [open]:** `librisevoc.csv` contains **ALL `13,201` utts** (train+dev+test), NOT just `2,641` test — leakage if trained on LibriSeVoc! `backbone.py` L46 `x.unsqueeze(0)` crashes batched training. `speech_df_arena` #6: `dfadd.csv` `.flac` vs `.wav`. |
| [`AustinXiao/VeriSpoof-Plus`](https://huggingface.co/AustinXiao/VeriSpoof-Plus) | `CC BY-NC 4.0` | **5 hardcoded `bfloat16` sites** (`config.json`, `encoder.py`, `model.py`, `inference.py`, `vllm_backend.py`) fail/crawl on T4! Issue #1: **inference code only** (no training code released). Negate output score for ASVspoof 5 sign convention! |
| [`QiShanZhang/SLSforASVspoof-2021-DF`](https://github.com/QiShanZhang/SLSforASVspoof-2021-DF) | **NO LICENSE** (`#11` open!) | **6 SEVERE CODE BUGS:** (1) runs `self.model(...)` **twice** per forward pass; (2) `fc1 = nn.Linear(22847, 1024)` hardcoded to `64,600` samples; (3) **`SELU` after `fc3`** warps logits; (4) **`LogSoftmax` into `CrossEntropyLoss`** (double log-softmax!); (5) **`main.py` L285–306 comments out dev val** → early-stops on **train loss**; (6) requires custom patched fairseq zip! |
| [`swagshaw/XLSR-Mamba`](https://github.com/swagshaw/XLSR-Mamba) | `MIT` | **`model.py` L40–41 runs `self.model(...)` twice**, then discards `layerresult`! Mismatch: train `cut=66800` vs eval `64600`. Issue #5 [open]: can't replicate 2% LA21 EER. |
| [`Liu-Tianchi/Nes2Net`](https://github.com/Liu-Tianchi/Nes2Net) & `_ASVspoof_ITW` | **No `LICENSE` file** | `#3`: CtrSVDD ckpts are **singing-only** (flag AI audiobooks 1–10 as real!). `Nes2Net_ITW #4`: pass `--n_output_logits=1`. Uses `BinaryFocalLoss(γ=2, α=0.25)` + RawBoost `algo=8`. |
| [`TakHemlata/SSL_Anti-spoofing`](https://github.com/TakHemlata/SSL_Anti-spoofing) | `MIT` | Fairseq `xlsr2_300m.pt` dependency pain (`#9`), ASV19 dev selects ckpt (`#4`). Clean baseline: `CE(weight=[0.1, 0.9])`, `lr=1e-6`, `bs=14`. |
| [`wasitaigeneratedcom/ai-voice-detector-small`](https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small) | **`Apache-2.0`** | **Card error caught:** mislabels `lab260/Spectra-AASIST` as Apache-2.0 (HF API confirms `cc-by-nc-4.0`)! `tropa-voice-mini` itself is verified Apache-2.0. |

---

## Chapter 4 — Dataset Master Inventory (**95 Resources Screened: 86 Full Table Rows + 9 Extra**)

> **Key answer up front:** **NO single public dataset** contains **matched genuine + synthetic speech transmitted over real WhatsApp across English, Hindi, Tamil, and Telugu.** Below is the complete verified 20-column inventory (updated with Phase-2 PDF/API reconciliations for `SEA-Spoof` = `888.88 h` total, `SAS-CF` = `gated: manual` as of `2026-12-19`, `IndicTTS` = `39` parquet files / `18,318,102,787` B, `MLAAD v12` = `1,565.7 h`, and `LRLspoof` = `61` plain `.tar` shards / `~304 GB`).
> Abbreviations: **NR** = not reported / unverified · **BF** = bona fide / genuine · **SP** = spoofed / synthetic · **NC** = non-commercial · **Gated-M** = manual review · **Gated-A** = auto/form gate.

### Group A — Real Communication, VoIP, Telephony, Messaging & Social Media (Rows 1–13)

| # | Name | Direct URL | Languages | Genuine Count | Synthetic Count | Duration (hrs) | Speakers | Generators | Real WhatsApp? | Channels | Audio Conditions | Labels | License | Access | Download Size | Kaggle Usability | Training Suitability | Evaluation Suitability | Leakage Risks | Priority |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **RealComm** (`RealCommBench`) | https://huggingface.co/datasets/wli3221134/RealComm | EN, ZH | 280 digital refs (+11,760 calls) | 280 digital refs (+11,760 calls) | NR (23,520 calls + 560 digital) | NR | CosyVoice2, F5-TTS, FlexiVoice, IndexTTS2, MaskGCT, Vevo2, MiniMax | **No** (real mobile calls) | Real mobile calls: 14 OtA-H, 16 OtA-S, 12 LtM | Caller denoising on/off, acoustic capture, 42 conds/src | BF/SP, paired ref, lang, gen, cond | RealComm NC Terms (`other`) | **Gated-M** (test-only; `RealCommTrain` NOT released) | 9.22 GB | Low-Med (HF token) | No (test-only) | **Excellent** (real-call shift, EN) | NOT in MMS/DF_Arena/AASIST4; on SpoofRadar | **High** |
| 2 | **RTCFake** (ICASSP 2027 `RTC-SDD`) | https://huggingface.co/datasets/JunXueTech/RTCFake | EN, ZH | TR: 7,463 off/6,890 on · Dev: 1,452/1,397 · Ev: 14,948/22,737 | TR: 31,197/30,235 · Dev: 6,287/6,068 · Ev: 74,806/113,596 | ~600 h full (~400 h challenge) | 307 (TR 105, Dev 21, Ev 181) | F5-TTS, OpenAudio-S1, VOXCPM, LLaSA, IndexTTS2, Doubao, SparkTTS, CosyVoice, SeedVC, ChatterboxVC | **No** (**Telegram**, Zoom, WeChat, QQ, DingTalk, Lark, VooV) | **Real VoIP / RTC apps** | Clean, Office, Coffee, Echo, Rain, Footsteps, Keyboard; app NS/codecs | BF/SP, platform, gen, noise | CC BY-NC 4.0 | **Gated-A** (ICASSP 2027 reg; README 401) | NR (400 h challenge) | Low (gate + large) | High (once registered, NC, EN) | **Excellent** (real TG/Zoom matched BF+SP!) | NOT in MMS/DF_Arena/AASIST4 | **High** |
| 3 | **NISQA_TEST_FOR** *(anchor)* | https://zenodo.org/records/4728081 | EN (AU) | 240 files (20 real WA) | 0 | ~0.57 h (6–12 s) | 80 (40M/40F; 18 in WA) | None | **Verified** (live **WhatsApp**, Zoom, Skype, Meet, Discord + sim) | Live VoIP + sim codecs | Packet loss, low BR, 5/8 dB BGN, warping | MOS, `noi`, `col`, `dis`, `loud` (100% BF) | Non-commercial research + forensic | Public Zenodo | Part of 15.95 GB ZIP64 (`NISQA_Corpus.zip`) | High (range-extract!) | No (BF only) | **High for FPR only** (real WA BF) | Zero w/ pretrained models; never mix w/ other fakes | **High** |
| 4 | **NISQA_TEST_P501** *(newly audited!)* | https://zenodo.org/records/4728081 | EN (UK) | 240 files (**12 real WA**, conds 54–56!) | 0 | ~0.4–0.8 h (6–12 s) | 4 (2M/2F; ITU-T P.501 Annex C) | None | **Verified** (live **WhatsApp Bad/Med/Good**, Zoom, Skype) | Live VoIP + sim codecs | Packet loss, low BR, warping | MOS, `noi`, `col`, `dis`, `loud` (100% BF) | Free public, **no commercial product** | Public Zenodo | Part of 15.95 GB ZIP64 | High | No | **High for FPR only** (12 extra real WA!) | Zero w/ pretrained models | **High** |
| 5 | **NISQA_TEST_LIVETALK** | https://zenodo.org/records/4728081 | DE | 232 files | 0 | ~0.4–0.8 h (6–12 s) | 8 (4M/4F) | None | **No** (real Pixel 3 cellular & laptop VoIP) | Real mobile & VoIP | Cafés, highway, metro, elevator, poor reception (58 conds) | MOS + dims (100% BF) | **CC BY 4.0** | Public Zenodo | Part of 15.95 GB ZIP64 | High | No | Medium (FPR, DE only) | Zero | Low |
| 6 | **NISQA TRAIN/VAL (SIM & LIVE)** | https://zenodo.org/records/4728081 | EN (AusTalk, LibriVox, TSP, UK-IE) | 13,720 (10k TR_SIM, 2.5k VAL_SIM, 1,020 TR_LIVE, 200 VAL_LIVE) | 0 | NR (>14k clips w/ test) | 2,322 / 938 / 486 / 102 | None | **No** (SIM codecs: AMR-NB/G.711/G.722/EVS/Opus + live phone/Skype) | Sim tandem/triple + live phone/Skype | Noise, clipping, filters, burst PLC | MOS + distortion params (100% BF) | Source terms (TR/VAL_LIVE: LibriVox PD) | Public Zenodo | 15.95 GB ZIP64 | High | Aux BF/codec-param ref only | Low (no fakes) | Source overlap w/ LibriVox/MLS/DNS | Low |
| 7 | **Dawn Chorus (`dawn_chorus_en`)** *(anchor)* | https://huggingface.co/datasets/ai-coustics/dawn_chorus_en | EN | 294 (65.3% of 450) | 156 (34.7% of 450) | 1.52 h (5.4–17.8 s) | 19 real + 7 synth | NR | **Verified** (**16.5% WA**, 16.5% TG, 67% GSM; **no per-clip tag**) | Artificial mouth GRAS 44AA → real mobile → Pixel 6A | Loudspeaker bg speech | Transcript, `speech_source`, `speaker_id` | CC BY-NC 4.0 | Public HF | 280 MB | High | Unsuitable (enhancement set) | Low-Med (mixed diagnostic only) | Zero w/ MMS/DF_Arena/AASIST4 | **Medium** |
| 8 | **Real or Clone? (`real-or-clone-data`)** | https://huggingface.co/datasets/IlyasDaoud/real-or-clone-data | EN, FR | 28,790 (recipe) | 32,346 (recipe) | NR | Multi | MLAAD + Chatterbox Multi | **Simulated** (WA voice note) | Sim Opus | FLEURS + VoxPopuli + ITW + MLAAD | Binary | CC BY-NC 4.0 | **EMPTY REPO (7.78 kB recipe only)** | 7.78 kB (~60 GB rebuild) | No | Low | **No (leaks!)** | **SEVERE:** FLEURS, ITW, MLAAD | Low |
| 9 | **Deepfake-Eval-2024** | https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024 | 42 audio langs (78.7% EN) | NR (audio eval n=1,167 in DeepTrace) | NR (n=813 in DeepTrace) | 56.5 h audio (45.1 h video) | 88 web domains | Unknown 2024 wild models | **No** (social/TrueMedia uploads) | Social media / web | Wild compression, bg noise | Real / AI-gen / AI-manip | CC BY-SA 4.0 (**eval-only card!**) | **Gated-M** | NR | Low | **No (prohibited!)** | **High** (real 2024 wild!) | **Flag:** In `AASIST4` Table 36 `train` & `MMS-300M` paper! | **High** |
| 10 | **Fake Speech Wild (FSW)** | https://github.com/xieyuankun/FSW | ZH | 70,877 (117.69 h) | 75,220 (136.89 h) | 254.58 h | 128 social accts | Unknown wild | **No** (4 ZH social platforms) | Platform transcoding | Music/noise | Binary | NC academic | **Gated** (GDrive form) | NR | No | Low (ZH) | Med (ZH wild) | Zero w/ Indic | Low |
| 11 | **Polish GSM/VoLTE/VoIP Corpus** | https://www.mdpi.com/2624-599x/8/2/41 | PL | NR | NR | NR | 9 (7M/2F) | ElevenLabs | **Simulated** | Sim AMR-NB/WB, VoIP PLC | Codec + PLC | BF/SP | MDPI supp. | Public | NR | Low | No | Low (PL) | Zero | Low |
| 12 | **WhatsApp Opus→AMR-NB Chain** | https://www.researchsquare.com/article/rs-11544834/v1 | EN | 500 (ASV5) | 500 (A17–A32) | NR | ASV5 subset | ASV5 A17–A32 | **Simulated** | Opus, AMR-NB, Opus→AMR-NB | Clean vs CH1–CH3 | BF/SP | Request-only scripts | No audio hosted | N/A | N/A | No | Protocol ref only | Same as ASV5 | Low |
| 13 | **Shama AI 200M Voice Attack** | http://shama.ai/blog/200m-voice-attack-dataset | 40+ langs | NR | 50M+ DF, 100M+ hybrid | NR (200M+ files) | NR | TTS, VC, GAN, replay | **No** (mobile/PSTN/VoIP) | 250 net configs, 2–200 kbps | Real noise, NB–FB | Replay/DF/Hybrid | **Proprietary** | **NOT PUBLIC** | N/A | No | No | No | N/A | Low (unavail.) |

### Group B — Core Anti-Spoofing, Codec, Replay, Partial-Spoof, Multilingual & Multimodal (Rows 14–49)

| # | Name | Direct URL | Languages | Genuine Count | Synthetic Count | Duration (hrs) | Speakers | Generators | Real WhatsApp? | Channels | Audio Conditions | Labels | License | Access | Download Size | Kaggle Usability | Training Suitability | Evaluation Suitability | Leakage Risks | Priority |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 14 | **ASVspoof 2019 LA** | https://zenodo.org/records/6906306 | EN | 2,580 TR / 2,548 DEV / 7,355 EV | 22,800 TR / 22,296 DEV / 63,882 EV | ~121.4 h | 107 (VCTK) | 19 TTS/VC (A01–A19) | **No** | Clean studio | Hemi-anechoic | BF/SP, attack | ODC-By 1.0 | Public Zenodo/Kaggle | 7.6 GB | **High** | Med (legacy) | Low-Med (sanity) | **In ALL 3 models** + RealComm `F` | Medium |
| 15 | **ASVspoof 2019 PA** | https://zenodo.org/records/6906306 | EN | 5,400 TR / 5,400 DEV / 18,090 EV | 48,600 TR / 24,300 DEV / 116,640 EV | NR | 107 (VCTK) | Sim acoustic replay | **No** | Sim room/spk/mic | Reverb replay | BF/SP | ODC-By 1.0 | Public Zenodo | 17.7 GB | High | Low | Low | VCTK overlap | Low |
| 16 | **ASVspoof 2021 LA** | https://zenodo.org/records/4837263 | EN | 1,676 prog / 14,816 EV | 14,788 prog / 133,360 EV | 132.5 h | 67 | 13 TTS/VC (2019 ev) | **No** (real VoIP/PSTN) | **Real VoIP + PSTN** | G.711/G.722/Opus/PLC | BF/SP, codec | ODC-By 1.0 | Public Zenodo/Kaggle | 7.8 GB | **High** | Low (eval-only) | **High** (real tel. EN) | **In MMS-300M**; AASIST4 dev | **High** |
| 17 | **ASVspoof 2021 DF** | https://zenodo.org/records/4835108 | EN | 5,768 prog / 14,869 EV | 53,557 prog / 519,059 EV | 507.7 h | 93 | 100+ TTS/VC | **No** | Lossy mp3/m4a/ogg | Lossy codecs | BF/SP, codec | ODbL v1.0 | Public Zenodo/HF | 34.5 GB | Med | Low (eval-only) | High (codec stress) | **In MMS-300M**; AASIST4 dev | Medium |
| 18 | **ASVspoof 2021 PA** | https://zenodo.org/records/4834716 | EN | 14,472 prog / 94,068 EV | 72,576 prog / 627,264 EV | NR | 67 | Real physical replay | **No** | Physical replay | Diverse rooms/mics | BF/SP | ODC-By 1.0 | Public Zenodo/Kaggle | 45.4 GB | Low-Med | Low | Low | VCTK base | Low |
| 19 | **ASVspoof 5** | https://zenodo.org/records/14498691 | EN (MLS) | 18,797 TR / 31,334 DEV / 138,688 EV | 163,560 TR / 109,616 DEV / 542,086 EV | 2,222 h | ~2,000 | 32 TTS/VC + adv (MF/MC) | **No** (11 eval codecs) | Crowdsourced + 11 codecs | Volunteer mics, adv | BF/SP, attack, codec | ODC-By 1.0 (audio CC BY 4.0) | Public Zenodo/HF | 142.3 GB (tars) | Med (tars) | **High** (modern EN) | High (codec+adv) | **In ALL 3 models** + RealComm `F` | **High** |
| 20 | **WaveFake** | https://zenodo.org/records/5642694 | EN, JA | **0** | 104,885–136,085 | ~175–199 h | 2 | 7 vocoders/TTS | **No** | Clean studio | Read | SP only | CC BY-SA 4.0 | Public Zenodo/Kaggle | 28.9 GB | Med-High | Low | Low | **In MMS & AASIST4** | Low |
| 21 | **FoR (Fake-or-Real)** | https://bil.eecs.yorku.ca/datasets/ | EN | ~half (`norm`: 69.4k, `rerec`: 13.3k) | ~half (`orig`: 195k+) | NR | Multi | DV3, WaveNet, Polly | **No** (`rerec`=replay) | Clean + replay | Norm/2s/rerec | BF/SP | None stated | Public YorkU/Kaggle | 16.0 GB | **High** | Low (old) | Low | **In AASIST4** & RealComm `F` | Low |
| 22 | **In-the-Wild** *(anchor)* | https://huggingface.co/datasets/mueller91/In-The-Wild | EN | 19,963 (20.8 h) | 11,816 (17.2 h) | 37.9 h | 58 | Unknown online | **No** (web/social) | YT/podcast | Wild noise/lossy | BF/SP | **CONFLICT:** Apache-2.0 / CC-BY-SA-4.0 / CC-BY-NC-4.0 | Public HF/Kaggle | 8.16 GB | **High** | **No** (eval!) | **High** (wild EN) | In `IlyasDaoud`, MMS eval, AASIST4 test | **High** |
| 23 | **ADD 2022** | https://zenodo.org/records/12188127 | ZH | TR: 3,012 | TR: 24,072; T1: 109,199 | NR | 218 | TTS/VC | **No** | Noisy/comp/PF/FG | Noise/music | BF/SP, partial | CC BY-NC-ND 4.0 | Public Zenodo | 3.7 GB | High | Low (ZH) | Low (ZH) | **In AASIST4** | Low |
| 24 | **ADD 2023** (T1.2) | https://zenodo.org/records/12151404 | ZH | TR: 3,012 | TR: 24,072; R1/R2: 112k/118k | NR | 80 | TTS/VC + T3 | **No** | Noisy/RL/AR | Clean TR, noisy ev | BF/SP, span | CC BY-NC-ND 4.0 | Public Zenodo | 4.3 GB | High | Low (ZH) | Low (ZH) | **In AASIST4** | Low |
| 25 | **ADD 2026** | http://addchallenge.cn/add2026 | ZH/NR | NR | NR | NR | NR | T1: human impers.; T2: EAD | **No** | NR | Impers./explain | EAD | Challenge NC | **Restricted** | NR | No | No | Low | Zero | Low |
| 26 | **MLAAD v12** *(Dec 2026)* | https://huggingface.co/datasets/mueller91/MLAAD | **82 langs:** EN `336.0h`, **HI `26.6h`**, **TA `16.0h`**, **NO TE!** | **0** (pair M-AILABS) | **741,000 files** | **1,565.7 h** | M-AILABS + fixed TTS | **242 TTS models (145 archs!)** | **No** | Clean digital | 22.05 kHz WAV | SP only, model, lang | CC BY-NC 4.0 | **Gated-A** HF | **249 GB** (folder-select!) | Med (EN/HI/TA only) | **High** (huge TTS diversity!) | **No** (overlap!) | **In ALL 3 models** + RealComm `F` | **High** |
| 27 | **LibriSeVoc** | https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/LibriSeVoc | EN | TE: 2,641 (full 7.9k+) | TE: 15,846 (full 47.5k+) | NR | LibriTTS | 6 vocoders | **No** | Clean read | 16k FLAC (Arena) | BF/SP, voc | CC BY-SA 4.0 | Public HF | NR | High | Low | Low | **In DF_Arena & AASIST4** *(Disc. #8 leak!)* | Low |
| 28 | **DFADD** | https://huggingface.co/datasets/isjwdu/DFADD | EN | 44,455 (te 755) | 163,500 | 179.9 h SP | 109 (VCTK) | Grad, Matcha, NS2, PFlow, StyleTTS2 | **No** | Clean studio | Use 04/2025 ZIP! | BF/SP, gen | **MIT** | Public HF | 28.6 GB | High | Med | Med | **In ALL 3 models** | Medium |
| 29 | **SpoofCeleb** | https://huggingface.co/datasets/jungjee/spoofceleb | Multi (mostly EN) | ~173 h | ~1,916 h | ~2,089 h | 1,251 (Vox1) | 23 TTS | **No** (YouTube) | Wild celeb | Real noise/mics | BF/SP, SASV | CC BY 4.0 | **Gated-M** (inst. email) | 134 GB | Low | **High** (NC/inst.) | Med-High | **In ALL 3 models** | Medium |
| 30 | **CtrSVDD** | https://zenodo.org/records/10467648 | ZH, JA (**singing**) | 32,312 | 188,486 | 308.0 h | 164 | 7 SVS + 7 SVC | **No** | Clean singing | 16k mono | BF/SP | CC BY-NC-ND 4.0 | Public Zenodo | 20.3 GB | High | Unsuitable | Unsuitable | **In DF_Arena_1B** | Low |
| 31 | **SONAR** | https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/SONAR | EN | 2,274 | 1,674 | NR | LibriTTS te | OpenAI, XTTS, VoiceBox, NS3, Flash | **No** | Clean digital | **Check Table 33 bug!** | BF/SP, gen | CC BY-NC 4.0 | Public HF | <5 GB | **High** | No | Med (EN) | In AASIST4 dev/test, Arena | Medium |
| 32 | **Codecfake (Xie)** | https://github.com/xieyuankun/Codecfake | EN, ZH | 132,277 | 925,939 | ~938 h | VCTK + AIS3 | 7 NAC + 3 ALM | **No** | NAC resynth | Clean→NAC | BF/SP, codec | CC BY-NC-ND 4.0 | Public Zenodo (6) | >49 GB | Low | Med | Med | **In ALL 3 models** | Medium |
| 33 | **CodecFake (Wu)** | https://huggingface.co/datasets/rogertseng/CodecFake | EN | VCTK sep. | 707,872 (661 h) | ~661 h | 109 (VCTK) | 15 NACs | **No** | NAC resynth | 0.6–19.3 s | codec, spk | CC BY 4.0 | Public HF | 102 GB | Low | Med | Low | **In MMS-300M** | Low |
| 34 | **CodecFake+** | https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset | EN | 44,455 CoRS + 866 CoSG | 1.38M CoRS + 931 CoSG | NR | VCTK base | **31 NACs + 17 CoSG** | **No** | NAC resynth | Small CoSG eval | BF/SP, codec | **MIT** | Public HF | 101 GB | Med (eval) | **High** (MIT!) | Med | VCTK base | Medium |
| 35 | **ReplayDF** | https://huggingface.co/datasets/mueller91/ReplayDF | EN/FR/DE/PL/ES/IT | ~50% (16,960 RC) | ~50% (16,960 RC) | **132.5 h** | M-AILABS/MLAAD | 4 TTS × **109 spk-mic combos** | **No** (physical replay) | Real loudspeaker→mic | Rooms/mics + MOS | BF/SP, dev, MOS | CC BY-NC 4.0 | Public HF | ~15–30 GB est. | High | Med | **High** (replay EN) | M-AILABS/MLAAD v5; RealComm `F` | **High** |
| 36 | **PartialSpoof** | https://zenodo.org/records/5766198 | EN | ASV19 LA BF | Spliced ASV19 | NR (121,461) | 107 | ASV19 attacks | **No** | Clean spliced | Seg labels v1.2 | Utt + seg | Check Zenodo | Public Zenodo | 10.0 GB | High | Med (partial!) | Med | ASV19 base | Medium |
| 37 | **AV-Deepfake1M / ++** | https://huggingface.co/datasets/ControlNet/AV-Deepfake1M-PlusPlus | EN | 0.32M | 1.74M | ~4,600 h | 2.6k/4.5k | LLM edits + perturbs | **No** | Video/AV | TED/Vox2/LRS3 | Temporal loc | CC BY-NC 4.0 / `other` | Public/Reg HF | Multi-TB | No | Low | Low | VoxCeleb2 | Low |
| 38 | **MAVOS-DD** | https://huggingface.co/datasets/unibuc-cs/MAVOS-DD | 8 langs incl. **EN, HI** | 25,195 vid | 35,169 vid | 252.5 h | Diverse | Talking-head video *(HI kNN-VC audio in DeepTrace!)* | **No** | Video | Open-set | Real/fake | CC BY-NC-SA 4.0 | **Gated-A** | Large vid | Low | Low (verify audio) | Med (HI kNN-VC `clean`!) | Check YT | Low |
| 39 | **FakeAVCeleb** | https://github.com/DASH-Lab/FakeAVCeleb | EN | 500 vid | 19,500 vid | 42.3 h | 500 (Vox2) | 4 incl. SV2TTS | **No** | Video/AV | Vox2 YT | AV labels | Form (`MIT` code) | **Gated** | ~15–30 GB | No | Low | Low | VoxCeleb2 | Low |
| 40 | **XMAD-Bench** | https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/XMAD | 7 langs incl. **EN** | 160,656 | 207,429 | 668.8 h | Disjoint | Cross-domain TTS/VC | **No** | Mixed corpora | 16k mono; 5 SP-only sub | BF/SP | Source terms | Public HF | NR | Med-High | Caution | **High** (EN) | **In AASIST4 train!** | Medium |
| 41 | **EmoFake** | https://huggingface.co/datasets/DeepFense/EmoFake | EN, ZH | Incl. in 107.8k | Incl. in 107.8k | NR | ESD | Emotional VC | **No** | Clean studio | 5 emotions | BF/SP, emo | CC BY-NC-ND 4.0 | Public HF | 8.8–9.1 GB | High | Low-Med | Med | **In AASIST4 train!** | Low |
| 42 | **EmoSpoofTTS** | https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/EmoSpoofTTS | EN | **0** | 36,000 | ~29 h | 10 (ESD) | StyleTTS2, F5, CosyVoice | **No** | Clean emo TTS | 4 emotions | SP only | ESD terms | Public HF | <5 GB est. | High | Low | Med | **In AASIST4** | Low |
| 43 | **SpeechFake** | https://modelscope.cn/datasets/inclusionAI/SPEECHFAKE | **46 langs** incl. **EN, HI** | VCTK/Libri/AIS/CV | **3,338,508** | **3,000–4,855 h** | Multi | 30 open TTS/VC/NV | **No** | Clean/CV | BD + MD | BF/SP, gen | **CC BY 4.0** | ModelScope | Huge | Low (CN slow) | **High** (CC BY!) | No (in AASIST4!) | **In AASIST4 + RealComm `F`!** | **High** |
| 44 | **ShiftySpeech** | https://huggingface.co/datasets/ash56/ShiftySpeech | EN, ZH, JA | Ref sep. | 3,000+ h | 3,000+ h | Multi | 6 TTS + 12 voc | **No** | 7 shifts (YT/pod) | Diverse | SP + shift | **Apache 2.0** | Public HF | 418 GB | Low | Med (Apache!) | Low | **In AASIST4!** | Medium |
| 45 | **SpMis** | https://huggingface.co/datasets/amphion/spmis | EN | NR | 360,611 | 4,938.7 h | 1,094 | Amphion, OpenVoice2 | **No** | Digital TTS | Misinfo domains | Misinfo | **MIT** | Public HF | >100 GB | Low | Low-Med | Low | **In AASIST4!** | Low |
| 46 | **LRLspoof** *(Interspeech 2026)* | https://huggingface.co/datasets/lab260/LRLspoof | **66 langs** incl. **EN, HI, TE** (+9 Indic; **NO TA!**) | **0** | **1,304,455** | **2,732.17 h** | CV 24.0 / fixed TTS | **24 open TTS** (incl. Indic-TTS) | **No** | Clean digital | **61 plain `.tar` shards (≤5 GB)** | SP only, lang, model | CC BY-NC 4.0 | Public HF | **~304 GB** (select HI/TE tars!) | **Med-High** | **High** (HI+TE!) | High (SRR) | Built w/ AASIST4 (test only) | **High** |
| 47 | **RuASD / RuASD-Hard** | https://huggingface.co/datasets/lab260/RuASD | RU | Multi | 37 RU TTS | 692+234 / 320+167 h | Multi | 37 RU TTS | **No** | Realistic codec | Hard channel | BF/SP | CC BY-NC 4.0 | Public HF | Large | Low (RU) | No | No | AASIST4 test | Low |
| 48 | **CFSDD** | https://huggingface.co/datasets/Izzyzlin/CFSDD | ZH | MagicData | TeleAntiFraud | NR | NR | TTS | **No** | Fraud task | Confounded! | Real vs fraud | NR | Public HF | NR | Low | No | No | N/A | Low |
| 49 | **SynHate** | https://www.iab-rubric.org/resources | **37 langs** incl. **HI, TA, TE** | ~half | ~half (134k+) | NR | Multi | TTS | **No** | Hate speech | 4-class | Real/Fake×Hate | CC BY-NC-SA 4.0 | Portal/req | NR | Low | Low (confound) | Low-Med | Zero | Low |

### Group C — Indian-Language Deepfake & Telecom Fraud Corpora (Rows 50–63)

| # | Name | Direct URL | Languages | Genuine Count | Synthetic Count | Duration (hrs) | Speakers | Generators | Real WhatsApp? | Channels | Audio Conditions | Labels | License | Access | Download Size | Kaggle Usability | Training Suitability | Evaluation Suitability | Leakage Risks | Priority |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | **IndicTTS-DF-Challenge** *(anchor)* | https://huggingface.co/datasets/SherryT997/IndicTTS-Deepfake-Challenge-Data | **16 Indic langs** incl. **EN, HI, TA, TE** | In 31,102 TR *(+2,635 unlab TE)* | In 31,102 TR | ~57–58 h *(19.47 GB dec, mean 6.69 s)* | NR (TA=1F `TAM_F`, GU=1M!) | IndicTTS/Rasa-family *(exact undisclosed)* | **No** | Clean studio/read | 39 parquet files, varied SR | `is_tts` (0/1; `-1` TE) | **CC BY 4.0** | Public HF | **18.32 GB** | **High** | Med (CC BY; **narrow spk!**) | **Anchor TR only** | Zero w/ pretrained; overlaps IndicTTS/Rasa | **High** |
| 51 | **IndicSynth** *(anchor, ACL 2025)* | https://huggingface.co/datasets/vdivyasharma/IndicSynth | **12 Indic** incl. **HI, TA, TE** (NO EN) | **0** (fetch Kathbath!) | HI 206k, TA 282k, TE 170k (all ~2M+) | **~4,000 h** (HI 339 h, TA 579 h, TE 355 h) | **989** (Kathbath TR spks!) | **XTTS-v2**, **FreeVC24** (`VITS` = **BN only!**) | **No** | Clean read | **24 vs 44.1 kHz SR shortcut (`AUC=1.000`!)** | SP only, model, spk | CC BY-NC 4.0 | Public HF (by lang) | Huge (pull HI/TA/TE) | **Med-High** | **High** (NC; spk-disjoint!) | **Loudness/SR-match mandatory!** | **Kathbath TR spks!** Overlaps `Indic_ASR_Eval`/`ICF`/`SAS-CF` | **High** |
| 52 | **Indic-CodecFake (ICF)** *(ACL 2026)* | https://helixometry.github.io/IndicFake | **12 Indic** incl. **HI, TA, TE** | IndicSUPERB base | ×8 NACs | NR | IndicSUPERB | DAC, EnCodec, SoundStream, SpeechTok, FunCodec, AudioDec, SNAC, MIMI | **No** | NAC resynth | Seen + Unseen (clean/noisy) | BF/SP, NAC | NR | **DATA LINK EMPTY** (regen!) | N/A | Low (regen) | Med-High | High (unseen NAC) | Same IndicSUPERB base! | Medium |
| 53 | **SEA-Spoof** *(Interspeech 2026)* | https://huggingface.co/datasets/Jack-ppkdczgx/SEA-Spoof | **HI**, **TA**, MS, ID, TH, VI *(HF tags `en`, **NO TE!**)* | **354.8 h TR + 44.35 VAL + 44.35 TE = 443.5 h** | **356.3 h TR + 44.54 VAL + 44.54 TE = 445.4 h** | **888.88 h** *(554,265 paper / 553,746 HF!)* | 1,800+ | **10 open + 4 closed (`HeyGen`, `11Labs`, `MiniMax`, `4o-mini-TTS`)!** | **No** | Clean/mixed paired | 16 kHz FLAC, **utt-level 8:1:1** | BF/SP, lang, gen | NC academic only (`other`) | **Gated-M** | **81.54 GB** (TR 64.7, V 8.6, T 8.3) | **Med** (HF approval) | **VERY HIGH** (modern closed HI/TA!) | **VERY HIGH** (verify spk overlap!) | `CommonVoice` + `IndicSpeech [19]` (NOT Kathbath!) | **High** |
| 54 | **SAS-CF** *(updated 2026-12-19)* | https://huggingface.co/datasets/ggirishg/SAS-CF | **EN, HI, TA**, VI, ML, TH (**NO TE**) | Paired speech+scene | Codec-resynth 8-class | NR (`100K–1M` / 375 parquets) | NR (gated README) | 15 NACs *(verify after approval)* | **No** | Acoustic scene + NAC | `train/val/seen/unseen/unseen_lang/all` | 8-class | CC BY-NC-SA 4.0 | **Gated-M** (README 401!) | ~135 GB (prev.) | Low-Med | **High** (scene+NAC EN/HI/TA) | High | Check Kathbath base! | **High** |
| 55 | **MLADDC** *(NeurIPS 2024)* | https://speech007.github.io/MLADDC_Nips/ | 20 langs (6 Indic incl. **HI, TA, TE**) | In ~400k | In ~400k (incl. Half-Truth) | 1,125+ h | NR | HiFi-GAN, BigVGAN | **No** | Clean + partial | 4 tracks | BF/SP, partial | NC request | Portal/req | NR | Low | Med (verify access) | Med | Verify base | Medium |
| 56 | **IndieFake (IFD)** | https://indie-fake-dataset.netlify.app/ | **EN (Indian accent!)** | 8,164 (11.3 h) | 11,396 (15.82 h) | **27.17 h** | **50** (38M/12F) | Polly, Play.ht, ElevenLabs | **No** | YouTube CC + NPTEL2020 | 16 kHz WAV, 80:20 spk-disj | BF/SP | **CC BY 4.0** | **Gated** (web form) | ~3–5 GB est. | Low (form) | Med | **High** (only Indian-EN!) | Zero | **High** |
| 57 | **MSS** *(IEEE CBMI 2025)* | https://www.kaggle.com/datasets/mssdataset/mss-hindi | **EN, HI, UR** (code-switch! **NO TA/TE**) | HI 8,136 · EN 19,429 · UR 12,706 | HI 127,395 · EN 216,420 · UR 88,400 | ~1,960 h est. (16k FLAC) | 154 (99M/55F) | **5 VC:** FreeVC, Diff-HierVC, HierSpeech++, KNN-VC, SeedVC | **No** (MAV-Celeb YT) | Code-switched YouTube | Real bg noise | BF/SP, attack, split | **Unknown** (MAV-Celeb: MIT) | **Public Kaggle!** | HI **59.35 GB** · UR 42.5 · EN 103.8 | **High** (native Kaggle!) | **High** (code-switch VC!) | **High** | Zero w/ pretrained (check MAV-Celeb) | **High** |
| 58 | **MHTVDD** | https://huggingface.co/datasets/thesatyam12/MHTVDD | **EN, HI** | V1–V4 (~442k tot) | V1–V4 | NR | VCTK | YourTTS | **No** | Clean/stitched | Half-truth | V1–V4 | CC BY 4.0 | Public HF (NOT stub!) | NR | Med | Low-Med | Low-Med | VCTK overlap | Low |
| 59 | **`satwc-reddy/indian-language-deepfake-speech`** | https://huggingface.co/datasets/satwc-reddy/indian-language-deepfake-speech | **TE, TA**, ML, Konkani | ~50% of ~15k+ | ~50% | ~20–30 h | OpenSLR | MMS-TTS, SIGVC, RVC | **No** | Clean read | OpenSLR clean | label, lang, method | **CC BY 4.0** | Public HF | **3.1 GB** | **High** | Med (TE/TA!) | Low-Med | OpenSLR 65/66 base! | Medium |
| 60 | **`prachii18088/Audiodeepfakedataset`** | https://huggingface.co/datasets/prachii18088/Audiodeepfakedataset | 17 Indic | NR | NR | NR (816,930) | NR | **EMPTY README** | NR | NR | NR | NR | **`unknown`** | Public HF | **1.05 TB** | **No** | **DO NOT USE** | **No** | Unknown high | Low (flag) |
| 61 | **MSDF-India** | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7662333 | HI/BN/PA/TA/TE/OR (**singing**) | 18,086 | 3× paired | ~200 h | 294 | RVC, FFT, So-VITS | **No** | Singing | 10 s | BF/SP | NR | SSRN | NR | No | Unsuitable | Unsuitable | Zero | Low |
| 62 | **InDeepFake** | https://www.sciencedirect.com/science/article/pii/S0167865525002545 | 7 Indian incl. EN/HI/TA/TE | NR | NR | NR | NR | Video multimodal | **No** | Video | Dialects | Multimodal | NR | Paywalled | NR | No | Low | Low | Unverified | Low |
| 63 | **INDICA / IndiF** | https://huggingface.co/datasets/vikrant-vikram/INDICA | 10 Indic incl. EN/HI/TA/TE | 189,420 (**fraud intent!**) | Hybrid TTS regen | NR | NR | Unspec. | **No** | Sim fraud calls | **NOT BF/SP!** | Fraud/benign | Research only | Public HF | NR | Med | **No (confound!)** | **No** | Script ref only | Low |

### Group D — Indian & Multilingual Genuine Speech Corpora (Rows 64–76, BF Pairing & FPR)

| # | Name | Direct URL | Languages | Genuine Count | Synth Count | Duration (hrs) | Speakers | Generators | Real WhatsApp? | Channels | Audio Conditions | Labels | License | Access | Download Size | Kaggle Usability | Training Suitability | Evaluation Suitability | Leakage Risks | Priority |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | **Kathbath / Noisy** | https://huggingface.co/datasets/ai4bharat/Kathbath | 12 Indic incl. **HI, TA, TE** | 1,684 h | 0 | 1,684 h | 1,218 | None | **No** | Read mobile (+noisy) | Clean/noisy | Trans, spk | CC0 / CC BY 4.0 (check) | Public HF | ~174 GB | Med (by lang) | **High** (pair IndicSynth TR!) | Spk-disj ONLY | **Base of `IndicSynth`, `Indic_ASR_Eval`, `ICF`, `SAS-CF`!** | **High** |
| 65 | **IndicVoices** | https://huggingface.co/datasets/ai4bharat/IndicVoices | 22 Indic incl. **HI, TA, TE** | 23.7k h (11.2k trans) | 0 | **23,700 h** | **51,000** | None | **No** | **76% extempore, 15% conv** | Real mobile noise! | Trans, spk, demo | **CC BY 4.0** | Public HF | Multi-TB (stream!) | **Med-High** | **EXCELLENT BF!** | **EXCELLENT BF FPR!** | Verify vs SEA-Spoof | **High** |
| 66 | **IndicVoices-R** | https://huggingface.co/datasets/ai4bharat/indicvoices_r | 22 Indic incl. **HI, TA, TE** | 1,704 h | 0 *(enhanced!)* | 1,704 h | 10,496 | None *(enh. artifacts!)* | **No** | Denoised extempore | Studio-like | Trans, spk | **CC BY 4.0** | Public HF | 1.05 TB | Low | **CAUTION (denoiser!)** | Hard-BF stress only | From IndicVoices | Medium |
| 67 | **Rasa** | https://huggingface.co/datasets/ai4bharat/Rasa | 22 Indic (HI 50.8, TA 56.1, TE 52.3 h) | 640,950 | 0 | 1,145.4 h | 44 (1M+1F/lang) | None | **No** | Studio expressive | 48 kHz clean | Emotion, trans | **CC BY 4.0** | Public HF | Large | Med | Low (2 spk/lang!) | Voice prompt source | **In `IndicTTS-DF-Challenge` (`TAM_F_*`)!** | Medium |
| 68 | **Svarah** | https://huggingface.co/datasets/ai4bharat/Svarah | **EN (Indian accent!)** | 9.6 h | 0 | **9.6 h** | **117** (65 dist.) | None | **No** | Crowdsourced | Real Indian-EN | Trans, L1 | **CC BY 4.0** | Public HF | ~1–2 GB | **High** | **High** | **EXCELLENT** Indian-EN BF | Zero | **High** |
| 69 | **Shrutilipi** | https://huggingface.co/datasets/ai4bharat/Shrutilipi | 12 Indic incl. HI/TA/TE | 6,457 h | 0 | 6,457 h | NR | None | **No** | AIR news | Broadcast | Trans | **CC BY 4.0** | Public HF | Very large | Low-Med | Med | Low | Zero | Low |
| 70 | **Project VAANI** | https://vaani.iisc.ac.in/ | **105 langs** (HI 2,378, **TE 2,339**, **TA 851 h**) | 31,278 h | 0 | **31,278 h** | **158k** | None | **No** | Spontaneous mobile | Real noise/dialects | Partial trans | **CC BY 4.0** | Public portal/HF | Multi-TB (subset!) | Med | **EXCELLENT BF!** | **EXCELLENT BF FPR!** | **Zero!** | **High** |
| 71 | **RESPIN-S1.0** | https://spiredatasets.ee.iisc.ac.in/respincorpus | 9 langs incl. **HI (1,290 h), TE (1,335 h)** | 7.66–7.96M | 0 | **11,235 h** | **18,886** | None | **No** | Clean/semi/**noisy** | Real SNR tiers! | Trans, dialect, SNR | **CC BY 4.0** | Public IISc/HF | 480–515 GB | Med (HI/TE) | **High** | High (noisy HI/TE) | **Zero!** | **High** |
| 72 | **Common Voice** (v27/v5) | https://mozilladatacollective.com/organization/cmfh0j9o10006ns07jq45h7xk | 295 langs incl. EN/HI/TA/TE | 32.35M | 0 | 42,593 h | Huge | None | **No** | MP3 read | Volunteer mics | Trans, demo | **CC0** | Public MDC | Large | High | Med | Low (overused!) | **In `SpeechFake`/`XMAD`/`LRLspoof`/`SEA-Spoof`/`RealComm F`!** | Medium |
| 73 | **FLEURS** | https://huggingface.co/datasets/google/fleurs | 102 langs incl. EN/HI/TA/TE | ~1,389 h | 0 | ~1,389 h | ~3+/lang | None | **No** | Read 16k WAV | Clean-ish | Trans, spk | **CC BY 4.0** | Public HF | 878 GB (~1.5/lang) | High | **Low (leak!)** | **DO NOT EVAL w/ MMS-300M!** | **`FLEURS`+`FLEURS-R` IN `MMS-300M`!** | Low (leak) |
| 74 | **Gram Vaani** (`SLR118`) | https://www.openslr.org/118/ | **HI** | 108 h trans (+1,000 h unlab) | 0 | ~1,108 h | NR | None | **No** (real HI phone!) | **Real PSTN/mobile MP3** | Narrowband, callers | Trans | **Academic free** (comm. ask) | Public OpenSLR | **1.9 GiB** (100h TR) | **High** | **High** (real HI tel!) | **High** (HI tel FPR!) | Zero | **High** |
| 75 | **MUCS 2021** (`SLR103`/`104`) | https://www.openslr.org/103/ *(+ /104/)* | `103` HI/MR/OR · `104` **HI-EN** | `103` HI 100.6h · `104` 95h | 0 | ~600 h | 78+ | None | **No** | `103` 8k · `104` 16k | NB + **Hinglish!** | Trans | `104`: **CC BY-SA 4.0** | Public OpenSLR | Small-Med | High | **High** (Hinglish!) | Med | Zero | Medium |
| 76 | **OpenSLR `SLR65` (TA) & `SLR66` (TE)** | https://www.openslr.org/65/ *(+ /66/)* | TA (`65`), TE (`66`) | ~14–15 h | 0 | ~14–15 h | ~50 | None | **No** | Clean read | Clean | Trans | **CC BY-SA 4.0** | Public OpenSLR | 1.31 / 1.03 GB | **High** | Low-Med | Low (`satwc-reddy`!) | Likely `satwc-reddy` base | Low |

### Group E — Noise, RIR, Real Mobile Device & Room Augmentation Corpora (Rows 77–86)

| # | Name | Direct URL | Type | File Count | Synth | Duration | Envs / Rooms | Generator | Real WA? | Format / SR | Conditions | Labels | License | Access | Size | Kaggle | Train | Eval | Leakage | Priority |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 77 | **MUSAN** (`SLR17`) | https://www.openslr.org/17/ | Music/Speech/Noise | 929 noise + ~42h mus + ~60h sp | 0 | ~109 h | Diverse | None | No | 16 kHz mono WAV | DTMF, ambient, car, wind | Class | CC BY 4.0 (mixed) | Public | 11 GB | **High** | **EXCELLENT** | N/A | Std aug | **High** |
| 78 | **RIRS_NOISES** (`SLR28`) | https://www.openslr.org/28/ | Sim + real RIR/noise | 60k sim + 417 real + 843 noise | 0 | N/A | 3 real + sim | Image method | No | 16 kHz WAV | Sm/med/lg rooms | Dirs | **Apache 2.0** | Public | 1.3 GB zip | **High** | **EXCELLENT** | N/A | Std aug | **High** |
| 79 | **SLR26 Sim RIRs** | https://www.openslr.org/26/ | Sim RIRs | 60,000 IRs | 0 | N/A | 600 rooms | Image method | No | 8k / 16k WAV | RT60 med 0.8 s | Config | **Apache 2.0** | Public | 170.5 MiB | **High** | High | N/A | Overlap SLR28 | Medium |
| 80 | **DNS-5 (`noise` + `RIR`)** | https://github.com/microsoft/DNS-Challenge | Noise + RIR | Fullband corpus | 0 | 180+ h noise | AudioSet/Freesound/SLR | None | No | 48 kHz WAV | Huge real diversity | Noise/RIR | Source terms | Public Azure | 58+5.9 GB | Med | **EXCELLENT** | N/A | Overlap SLR26/28/DEMAND | **High** |
| 81 | **DEMAND** | https://zenodo.org/records/1227121 | 16-ch real noise | 15 envs × 16 ch | 0 | ~1.25 h | Indoor/transit | None | No | 16k/48k WAV | Café, bus, metro, street | Env | CC BY-SA 3.0 | Public Zenodo | 7.4 GB | High | Med | N/A | In DNS-5 | Medium |
| 82 | **WHAM! / WHAMR!** | http://wham.whisper.ai/ | Ambient noise | 28,000 clips | 0 | 81.7 h | Café/bar/street | None | No | 16k/48k | Real babble! | Split | **CC BY-NC 4.0** | Public S3 (noise!) | 17 GB (16k) | Med | **High** | N/A | Skip WSJ0! | Medium |
| 83 | **ACE Challenge** | https://zenodo.org/records/6257551 | Real AIR + noise | 7 rooms × 6 arrays | 0 | N/A | Office/hall/lect | None | No | **48 kHz, 3-ch mobile!** | Fan/babble + mobile IR | Room/mic | **CC BY-ND 4.0** | Public Zenodo | **1.59 GB (mobile)** / 24.5 tot | **High** | **EXCELLENT** | N/A | Std | **High** |
| 84 | **DAPS** | https://zenodo.org/records/4660670 | Real device-mic speech | 15 env × ~4.5 h | 0 | ~67.5 h | **12 phone/tablet envs** | None | No | Real phone/tablet | Mic coloration + room | Device/env | Check Zenodo | Public Zenodo | 16.1 GB | High | **High** (BF/IR!) | Med (FPR) | Zero | **High** |
| 85 | **BUT ReverbDB** | https://speech.fit.vut.cz/software/but-speech-fit-reverb-database | Real RIRs | **1,674 RIRs** | 0 | N/A | 9 rooms × 31 mics | None | No | Multi-mic | Real reverb + silence | Room/mic | **CC BY 4.0** | Public BUT | 8.7 GB (RIR-only) | High | High | N/A | Std | Medium |
| 86 | **MIT IR Survey** | https://mcdermottlab.mit.edu/Reverb/IR_Survey.html | Everyday RIRs | 270–271 IRs | 0 | N/A | 270 real places | None | No | 32 kHz 24-bit | Homes/streets/cafés | Loc | None stated | Public MIT | <1 GB | High | Med | N/A | Std | Medium |

### §4.1 Flagged Non-Table / Meta / Text-Only Items (9 Extra = **95 Total Resources Screened**)
1. **`DeepTrace-Bench`** (`github.com/Colombo-HCI-Lab/deeptrace-bench`) — South Asian detector evaluation harness (no license chosen yet).
2. **`SpeechAntiSpoofingBenchmarks/arena-manifest`** — 24-dataset Parquet wrapper (no WA, no HI/TA/TE beyond MLAAD/LRLspoof).
3. **`SpoofRadar`** (`tefficlabs.com/spoofradar`) — Commercial robustness leaderboard.
4. **`rishia2220/icfd-31k`** — IJCAI 2026 EN/Hinglish scam text transcripts (gated; useful as **TTS test scripts** only!).
5. **`ggirishg/MultiFraudAlign`** — 28.7k EN/HI/KO/Hinglish fraud dialogues (TTS scripts only!).
6. **`Kalv/ushaar-sms-scam`** — SMS scam text (script ref only).
7. **`seerror-technologies/seerie-dataset`** — 144.5k scam-safety chats (script ref only).
8. **`NISQA_TEST_NSC`** — German; removed from public Zenodo for license reasons.
9. **`JayrajLakkad/MHTVDD`** — 7.39 kB metadata stub redirecting to `thesatyam12/MHTVDD`.

*(Additional warning: `prachii18088/Audiodeepfakedataset` [1.05 TB, empty README, unknown license], `IlyasDaoud/real-or-clone-data` [empty + leaks], `IndicVoices-R` [denoiser artifacts], and `INDICA` [fraud intent, not spoof] are **explicitly excluded from core training/eval**.)*

### §4.2 Deep Verified Sub-Tables for Key Indic Datasets

#### A. `IndicTTS-Deepfake-Challenge-Data` (`39` Parquet Files, `18,318,102,787` B, `31,102` Train + **`2,635` Exact Test** — card wrongly says `2,664`)
- Exact Test Per-Language Counts (`datasets-server/statistics`, `partial: false`): `AS 192`, `BN 177`, `BRX 185`, `DOI 91`, **`EN 200`**, `GU 57`, **`HI 200`**, `KN 196`, `ML 150`, `MR 191`, `MNI 200`, `NE 127`, `OR 168`, `SA 101`, **`TA 200`**, **`TE 200`** (sum = `2,635`; all `is_tts = -1`!).
- **4 Distinct Provenance ID Schemes Verified:** (1) **AI4Bharat Rasa** (`AS, BN, BRX, DOI, KAN, MAL, MAR, SAN, NEP, TAM` — e.g. `TAM_F_ANGER_00342`), (2) **IITM IndicTTS** (`HI, TE` — e.g. `hi_f_politics_03489`), (3) **Bhashini/IITM export** (`MNI, GU` — `train_gujaratimale_02958`), (4) **LJSpeech + IndicTTS-EN** (`EN` — `en_m_lj_LJ021-0143`!), plus `textNNNN` (`OR`). Exact TTS/vocoders/speaker counts inside `is_tts=1` are **undisclosed** on the HF card. *(Background: AI4Bharat Indic-TTS [`arXiv:2211.09536`] = FastPitch + HiFi-GAN V1, 22.05 kHz, 2 spk/lang; Rasa [`arXiv:2407.14056`] = 48 kHz expressive, 1M+1F/lang.)*

#### B. `SEA-Spoof` Exact Table 2 (`wu26m_interspeech.pdf`, **Interspeech 2026**, DOI `10.21437/Interspeech.2026-3019`, `gated: manual`, NC only)
- **Bona-fide sources:** Common Voice (all 6) + **`IndicSpeech` (LREC 2020, Srivastava et al. — HI & TA, ref `[19]`)**, NOT Kathbath!
- **Exact Train / Val / Test (h) — Open / Closed Spoof:**
  - **Hindi (`A1,A4,A5,A6,A7,A9` + `C1–C4`):** TR `47.2 / 17.04` · Val `5.9 / 2.13` · Te `5.9 / 2.13` = **`80.30 h` spoof**
  - **Tamil (`A1,A5,A6,A7,A9,A10` + `C1–C4`):** TR `44.8 / 13.6` · Val `5.6 / 1.7` · Te `5.6 / 1.7` = **`73.00 h` spoof**
  - All 6 langs (MS, ID, TH, HI, TA, VI): Spoof `356.30 + 44.54 + 44.54 = 445.38 h` · BF `354.8 + 44.35 + 44.35 = 443.50 h` · **Grand Total = `888.88 h`** *(abstract mistakenly writes `711.1 h`, which is Train alone!)* · HF size: **`81.54 GB`**, `553,746` rows (**No Telugu**; **utterance-level** 8:1:1 split — **speaker disjointness NOT guaranteed!**).
- **Table 3–4 Detector EER (%):** `AASIST` `43.32%` · `AASIST3` `33.93%` · `MoLEx` zero-shot `43.82%` (**Closed HI `64.50%`, Closed TA `68.60%`**, HeyGen `44.39%`, MiniMax `56.50%`, ElevenLabs `65.50%`, **GPT-4o-mini-TTS `67.30%`!**) → `MoLEx-FT` `0.2%` (HI `0.06%`, TA `0.08%`, **but ASV5 degraded `1.25% → 5.6%`**!).

#### C. `IndicSynth` Exact Tables 1–2 (`2025.acl-long.1070.pdf`, ACL 2025 Outstanding Paper, `CC BY-NC 4.0`)
*(Note: **`VITS` is Bengali-only!** `XTTS-v2` HI is `Diversity` — NOT fine-tuned mimicry!)*

| Lang | Model | Subset | #F / #M | Clips | Hours | AASIST EER% | AASIST-L EER% | RawNet-2 EER% |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Hindi** | `XTTS-v2` | Diversity | 53 / 48 | 101,202 | 171.36 | 42.01% | 45.44% | 14.53% |
| **Hindi** | `FreeVC24` | Diversity | 53 / 48 | 104,736 | 167.77 | **81.78%** | **81.91%** | **48.51%** |
| **Tamil** | `XTTS-v2` | Mimicry | 32 / 106 | 138,276 | 280.42 | 61.73% | 51.19% | 51.65% |
| **Tamil** | `FreeVC24` | Diversity | 32 / 106 | 144,036 | 298.42 | **81.70%** | **83.14%** | **55.00%** |
| **Telugu** | `XTTS-v2` | Mimicry | 41 / 43 | 84,168 | 175.65 | 54.28% | 52.70% | 46.28% |
| **Telugu** | `FreeVC24` | Diversity | 41 / 43 | 85,728 | 179.41 | **75.65%** | **79.00%** | **52.79%** |

#### D. `LRLspoof` (`arXiv:2603.02364v4`, Interspeech 2026, `~304 GB`, 61 `.tar` Shards, **NO Tamil!**)
- **EN:** `56.89 h` (4 synths) · **HI:** `31.21 h` (2 synths; incl. `Indic-TTS`, 2nd unnamed outside `manifest.jsonl`) · **TE:** `22.12 h` (1 synth, unnamed outside `manifest.jsonl`) · Other Indic: OR `45.69 h`, MR `39.17`, MNI `39.11`, GU `37.38`, AS `32.32`, ML `31.50`, NE `23.83`, BRX `20.03`, RAJ `17.93`.
- **Fixed-TTS language proof (Table 4):** Identical **`Indic-TTS`** yields **`59.22–87.88 pp`** SRR swings between HI, OR, MNI, AS, and GU!

#### E. `MLAAD v12` (`arXiv:2401.09512v12`, 8 Dec 2026 — **NO Telugu, HTTP 404!**)
- **Hindi (`26.6 h`, 11 gens verified on HF):** `Indri-TTS-0.1`, `Maya2-Native`, `OmniVoice`, `Paradee-8M-v1.3`, `Ringg Squirrel TTS v1.0`, `Veena`, `VoxCPM2`, `Voxtral`, `rumik-oss-1`, `bark`, `xtts_v2`.
- **Tamil (`16.0 h`, 6 gens verified on HF):** `HeyGen-Voice-1`, `Higgs-Audio-V3`, `Maya2-Native`, `drama-3`, `mithi-v2-flash`, `rumik-oss-1`.
- **English (`336.0 h`, 168 gens):** ElevenLabs v2/v2.5/v3, HeyGen, OpenAI TTS-1 HD, MiniMax, Gemini-3.1-Flash-TTS, XTTS, F5-TTS, Kokoro, MMS, Indic models, etc.

#### F. `Indic-CodecFake` (`SATYAM`, `arXiv:2604.19949v1`) Exact Table 3 Language EERs (%)
- Seen `3.27%`, Unseen clean `5.23%`, Unseen noisy `7.41%` (vs. English CodecFake-trained `AASIST` `10.13% → 40.32%`!).
- **By language:** **Hindi `2.34%`**, MR `2.52%`, KN `2.69%`, OR `2.85%`, BN `2.95%`, GU `2.98%`, PA `3.16%`, UR `3.38%`, SA `3.41%`, ML `3.64%`, **Telugu `4.01%`**, **Tamil `4.11%`** (**Dravidian consistently hardest!**).

### §4.3 Modern TTS & Voice Cloning Generator Matrix (Unseen-Generator Eval Priorities)

| Generator | Open / Commercial & License | EN | HI | TA | TE | Voice Cloning? | Verified Dec 2026 Notes |
|---|---|:-:|:-:|:-:|:-:|:-:|---|
| **`bodhan-ai/indic-speak`** | Open (Indic Open Model License v1.0, gated) | **✓** | **✓** | **✓** | **✓** | 45 voices + code-mix | **#1 2026 Indic threat!** 3.36B, native+Latin code-mixed; supersedes IndicF5. |
| **`Sarvam Bulbul v3 / v4 Flash`** | Commercial API (₹20–30 / 10k chars) | **✓** (`en-IN`) | **✓** | **✓** | **✓** | 200+ personas (v4) | **#1 commercial India threat!** Hinglish `enhi`, `<250 ms` latency. |
| **`ElevenLabs` (v2 / v2.5 / `v3`)** | Commercial API | **✓** | **✓** | **✓** | **`v3` only!** | **✓** (Instant/Pro VC) | Telugu absent in v2/Flash v2.5 — **must use `Eleven v3`** for TE! |
| **`Cartesia`** | Commercial API | **✓** | **✓** | **✓** | **✓** | **✓** | `<90 ms` streaming Indic voice agents + code-mixing. |
| **`ai4bharat/indic-parler-tts`** | Open (**Apache 2.0**) | **✓** | **✓** | **✓** | **✓** | 69 preset voices | 0.9B, emotion/style prompt control. |
| **`ai4bharat/IndicF5`** | Open (check card) | via F5 | **✓** | **✓** | **✓** | **✓** | Widely deployed open Indic clone model. |
| **`Svara-TTS`** | Open (verify card) | check | **✓** | **✓** | **✓** | **✓** | Orpheus-based, 19 Indic langs, emotion control. |
| **`Chatterbox Multi v3`** | Open (**MIT**) — **retired Aug 2026** | **✓** | **✓** | ✗ | ✗ | **✓** | Archived but still downloadable & abused by scammers. |
| **`OpenAI` (`tts-1`/`gpt-4o-mini-tts`)** | Commercial API (deprecating→Realtime) | **✓** | **✓** | quirks | quirks | Preset | Hardest in `SEA-Spoof` zero-shot (`67.3%`) & `VoiceWukong` (`13.8%`). |
| **`coqui/XTTS-v2`** | Open (`CPML`, NC) | **✓** | **✓** | FT only | FT only | **✓** | Base of `IndicSynth` (FT for TA/TE). |
| **`ARTPARK-IISc/DhVaani-0.5`** | Open (**MIT**) | check | check 27 | check 27 | check 27 | **✓** (0.1B) | Verify exact 27-lang list on HF before use. |
| **`hexgrad/Kokoro-82M`** | Open (Apache 2.0) | **✓** | **✓** | ✗ | ✗ | Preset | Fast CPU/Colab; `LRLspoof` median `1-SRR >56%` on HI Kokoro! |
| **`CosyVoice 2/3` / `Fish-Speech 1.5`** | Open / API | **✓** | ✗ | ✗ | ✗ | **✓** | Crucial unseen **EN** generators (`RealComm`/`RTCFake`). |
| **`facebook/mms-tts`** / `SeamlessM4T v2` | Open (`CC BY-NC 4.0`) | **✓** | **✓** | **✓** | **✓** | ✗ | Legacy baseline (already in LRLspoof/SEA-Spoof). |

---

## Chapter 5 — Model Master Comparison & Live Leaderboards

### 5.1 Live `SpeechAntiSpoofingArena` v4 Top 20 (`loaded_at: 2026-12-21`, 32 Active Sets, 5.97M Trials)
*(Source: [`cache.json`](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena/raw/main/cache.json). `Pooled` = trial-weighted micro EER with **50% missing penalty**; `AggMean` = macro over covered sets only; `LRL` = `1 - SRR`.)*

| # | System | Cov | Params (M) | Verified HF License | Pooled | AggMean | ASV5 | ITW | RuASD-H | VW-Std | VW-Hard | ArA-T1 | ArA-T2 | LRL (`1-SRR`) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`AASIST4`** (`lab260/AASIST4`) | 32/32 | 581.4 | `cc-by-nc-4.0` | **2.72** | **1.65** | 9.98 | 0.90 | **5.61** | 0.45 | **4.54** | 3.75 | **4.48** | **0.04** |
| 2 | `Pellav3` (`Sadanie/pellav3-...`) | 32/32 | 1,544.1 | `other` (gated) | 3.94 | 2.99 | 9.88 | 1.00 | 12.04 | **0.20** | 5.11 | **3.65** | 7.41 | 1.77 |
| 3 | `Forensics-WavLM-Base` | 32/32 | 317.3 | `cc-by-nc-4.0` | 5.78 | 5.23 | 11.89 | 1.51 | 19.54 | 1.89 | 7.68 | 6.24 | 7.58 | 1.92 |
| 4 | `Forensics-WavLM-OCSoftmax` | 32/32 | 317.3 | `cc-by-nc-4.0` | 5.83 | 5.17 | 12.04 | 1.97 | 17.49 | 2.37 | 8.94 | 6.33 | 8.70 | 2.00 |
| 5 | `Spectra-AASIST` | 32/32 | 316.0 | `cc-by-nc-4.0` | 5.96 | 4.13 | 14.22 | 1.46 | 19.57 | 2.72 | 7.44 | 5.38 | 9.71 | 2.94 |
| 6 | `Spectra-AASIST3` | 32/32 | 319.0 | `cc-by-nc-4.0` | 6.18 | 4.12 | 15.09 | 1.20 | 20.00 | 2.69 | 8.73 | 4.52 | 11.14 | 2.32 |
| 7 | **`tropa-voice-mini`** *(NEW!)* | 32/32 | 315.9 | **`apache-2.0`** | **6.24** | **5.19** | 12.19 | 1.27 | 22.16 | 2.60 | 8.46 | 4.68 | 11.99 | 2.93 |
| 8 | `Pellav2` | 32/32 | 580.5 | `other` (gated) | 6.51 | 4.41 | 17.64 | 1.57 | 18.64 | 0.58 | 8.21 | 6.36 | 15.51 | 4.09 |
| 9 | `Spectra-0` | 32/32 | 318.3 | `cc-by-nc-4.0` | 7.08 | 5.34 | 14.82 | 1.10 | 18.45 | 7.90 | 12.76 | 5.28 | 11.85 | 0.75 |
| 10 | **`DF Arena 1B`** | 32/32 | 1,147.9 | Custom NC | 7.59 | 6.12 | 17.34 | 0.91 | 23.96 | 5.12 | 14.96 | 4.00 | 13.48 | 0.45 |
| 11 | `Forensics-XLSR-Wild` | 32/32 | 315.9 | `cc-by-nc-4.0` | 8.21 | 6.93 | 13.39 | 1.09 | 20.96 | 3.47 | 10.35 | 6.13 | 10.99 | 8.14 |
| 12 | **`Ishiki-Deepfake-0.5`** *(NEW!)* | 32/32 | 317.5 | **`mit`** | 8.94 | 10.30 | **`6.67`** | 2.74 | 26.83 | 4.12 | 13.95 | 19.88 | 27.89 | 1.39 |
| 13 | `DF Arena 500M` | 32/32 | 436.2 | Custom NC | 8.97 | 7.79 | 13.43 | 1.87 | 24.09 | 6.96 | 19.11 | 8.70 | 17.99 | 1.61 |
| 14 | `XLSR-Nes2Net-LA` | 32/32 | 318.0 | Unlisted | 9.18 | 8.66 | 15.66 | 1.43 | 25.52 | 1.00 | 9.51 | 22.84 | 19.35 | 0.72 |
| 15 | **`Ishiki-DF-0.5-Compact`** *(NEW!)* | 32/32 | **88.4** | **`mit`** | 9.71 | 10.99 | **`6.97`** | 2.92 | 27.25 | 5.53 | 17.30 | 20.83 | 28.07 | 1.48 |
| 16 | `Codecfake-W2V2-AASIST-CoTrain` | 32/32 | 76.6 | — | 10.19 | 9.20 | 17.51 | 4.56 | 32.03 | 5.50 | 16.52 | 20.86 | 24.40 | 2.13 |
| 17 | `UTCN-XLSR2B-LogReg` | 32/32 | 433.1 | Unlisted | 11.00 | 9.71 | 12.68 | **0.37** | 29.80 | 7.09 | 17.50 | 11.71 | 22.01 | 7.28 |
| 18 | `Codecfake-W2V2-AASIST-Codec` | 32/32 | 76.6 | — | 12.10 | 11.18 | 17.93 | 9.27 | 32.56 | 9.93 | 20.70 | 22.73 | 25.09 | 4.25 |
| 19 | `XLSR-MamBo` | 32/32 | 319.4 | — | 14.64 | 13.84 | 14.45 | 5.47 | 29.42 | 7.22 | 25.69 | 23.42 | 24.31 | 11.43 |
| 20 | `DeepFense-CF-W2V2-MLP` | 32/32 | 317.5 | — | 16.71 | 17.00 | 24.54 | 8.08 | 33.45 | 16.50 | 23.86 | 24.05 | 26.80 | 7.29 |

*Partial-coverage references:* `XLS-R-2B-AntiDeepfake-NDA` (`20/32`, aggMean `6.09%`, `LRL 0.32`) · `MMS-300M-AntiDeepfake` (`20/32`, aggMean `9.89%`, `ITW 4.83`, `VW-Hard 25.23`, `LRL 2.27`) · `XLSR-SLS` (`32/32`, `17.88 / 18.52`) · `XLSR-Mamba-DF` (`19.68 / 19.79`) · `Nes2Net` (`20.28 / 20.56`) · `W2V2-AASIST` (`21.84 / 24.82`) · `AASIST` (`34.51 / 40.37`). *(Note: `Speech-DF-Arena` Space paused Apr 2026; raw DB private — Verispoof Table 1 in Ch. 3.1B provides the Oct 2026 snapshot!)*

### 5.2 Complete `DeepTrace-Bench` Indic & Global Matrix (Raw CSV/JSON, `4.04 s` Mean Pool)

| Model | `ITW` EER / AUC (`clean`) | `DF-Eval-24` EER / AUC (`clean`) | `AV-DF1M` EER (`overlap`?) | `IndicTTS` EN / HI / TA / TE EER% | `IndicSynth` HI / TA / TE EER% *(SR shortcut!)* | **`SEA-Spoof` HI / TA EER% (AUC)** |
|---|---|---|---|---|---|---|
| **`df_arena_1b`** | **0.66% / 0.9990** | **26.99% / 0.8220** | 37.80% (`clean`) | `1.10 / 0.40 / 2.09 / 1.50` | `1.67 / 0.46 / 0.46` | `14.81% (0.932) / 9.80% (0.960)` *(CV ovlp)* |
| **`mms_300m_AD`** | 4.29% / 0.9909 | 33.16% / 0.7309 | 34.00% (`vox2`) | `0.40 / 0.00 / 0.83 / 0.00` *(lj ovlp)* | `0.08 / 0.02 / 0.08` | **`7.74% (0.972) / 7.78% (0.973)`** *(CV ovlp)* |
| `df_arena_500m` | 1.51% / 0.9986 | 34.62% / 0.7265 | **33.50%** (`clean`) | `3.80 / 3.20 / 3.25 / 4.50` | `2.58 / 1.32 / 1.48` | `20.72% / 15.57%` *(CV ovlp)* |
| `w2v_small_AD` | 4.23% / 0.9926 | 38.56% / 0.6847 | 40.60% (`vox2`) | `9.40 / 3.90 / 14.57 / 13.60` *(ovlp)* | `2.46 / 4.00 / 3.66` | `14.17% (0.933) / 9.10% (0.958)` (**`clean`**!) |
| `xlsr_sls` | 6.73% / 0.9812 | 35.39% / 0.6858 | 42.00% (`clean`) | `7.30 / 9.90 / 11.53 / 6.30` | `12.67 / 13.57 / 15.31` | `24.95% / 20.74%` *(CV ovlp)* |
| `nes2net_x` | 7.34% / 0.9741 | 38.87% / 0.6491 | 40.50% (`clean`) | `11.00 / 15.32 / 12.93 / 11.70` | `20.16 / 20.06 / 23.45` | `32.04% / 31.71%` *(CV ovlp)* |
| `xlsr_mamba` | 6.29% / 0.9811 | 44.90% / 0.5644 | 42.10% (`clean`) | `24.72 / 21.42 / 20.86 / 25.00` | `27.99 / 26.93 / 31.27` | `30.70% / 29.77%` *(CV ovlp)* |
| `xlsr_aasist` | 10.79% / 0.9606 | 47.11% / 0.5604 | 43.60% (`clean`) | `22.70 / 41.40 / 35.53 / 37.30` | `24.67 / 35.00 / 29.68` | `36.11% / 32.34%` *(CV ovlp)* |
| `aasist3` | 30.80% / 0.7662 | 43.96% / 0.5839 | 40.40% (`clean`) | `38.60 / 63.56 / 75.91 / 60.10` | `30.28 / 31.52 / 27.09` | `44.06% / 38.43%` *(CV ovlp)* |
| `aasist_l` *(prod!)* | **44.83% / 0.5824** | **50.92% / 0.4849** | **49.90%** (`clean`) | **`49.90 / 50.20 / 68.61 / 55.20`** | **`58.95 / 67.33 / 59.64`** | **`35.27% / 40.51%`** (`clean`) |

#### Per-Generator Miss Rates (`FNR%` at Run EER Threshold) — `sea_spoof_hi` & `sea_spoof_ta` (Commercial Closed-Source Spotlight!)

| Model | HI `ChatGPT-4o` | HI `11Labs` | HI `HeyGen` | HI `MiniMax` | HI `vits_mms` | HI `edge (CV)` | TA `ChatGPT-4o` | TA `11Labs` | TA `HeyGen` | TA `MiniMax` | TA `vits (CV)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mms_300m_AD`** | **`0.03%`** | **34.96%** | 7.85% | **`0.11%`** | 36.22% | 9.97% | **`0.06%`** | **32.74%** | **37.72%** | **`0.12%`** | 20.39% |
| `w2v_small_AD` | 1.15% | **59.68%** | 36.69% | 7.10% | 12.22% | 25.83% | 0.18% | 40.98% | 42.19% | 5.23% | 4.16% |
| **`df_arena_1b`** | **`0.00%`** | **38.77%** | **50.32%** | **59.59%** | 3.98% | 8.67% | **`0.00%`** | **15.49%** | **16.28%** | **57.08%** | 3.05% |
| `xlsr_sls` | 14.86% | 36.30% | 19.21% | 48.07% | 38.96% | 40.48% | 17.51% | 24.08% | 29.69% | 52.72% | 43.69% |
| `nes2net_x` | 21.53% | 43.41% | 26.25% | **`90.23%`** | 43.81% | 57.25% | 12.70% | 38.75% | 67.34% | **`92.66%`** | 63.73% |
| `aasist_l` *(prod!)* | 15.90% | 48.11% | 53.77% | 56.85% | 27.03% | 43.84% | 10.86% | 31.92% | 16.87% | 46.98% | 25.28% |

> **Look at the complementary error goldmine:** `df_arena_1b` misses **`59.59%` HI / `57.08%` TA MiniMax**, whereas `mms_300m_AD` gets **`0.11%` / `0.12%`**. Conversely, on TA `11Labs` & `HeyGen`, `df_arena_1b` (`15.5% / 16.3%`) beats `mms_300m_AD` (`32.7% / 37.7%`) by **>2×**! *(Note: `AASIST4` was NOT run in DeepTrace-Bench yet — testing it on `SEA-Spoof` is a Phase-1 priority!)*

#### All 13 `DeepTrace-Bench` Shortcut Probes (5-Fold Standardized Logistic Regression)

| Dataset | Pairing | `probe_auc` | `audible_auc` (no SR) | Mean SR (F/R) | Strongest Audible Feature (AUC) |
|---|---|---:|---:|---|---|
| **`indicsynth_hi`** | same_corpus | **`1.0000`** | **`0.9094`** | `24 / 44.1 kHz` | `rms_db = 0.9001` (`-16.6 vs -24.2 dB`) |
| **`indicsynth_ta`** | same_corpus | **`1.0000`** | `0.7869` | `24 / 44.1 kHz` | `rolloff = 0.7140` (`-19.3 vs -23.1 dB`) |
| **`indicsynth_te`** | same_corpus | **`1.0000`** | `0.7989` | `24 / 44.1 kHz` | `rms_db = 0.7899` (`-19.8 vs -26.4 dB`) |
| `indicsynth_mr` | same_corpus | `1.0000` | `0.9736` | `24 / 44.1 kHz` | `rms_db = 0.950` |
| `bangla_voices` | same_corpus | `1.0000` | `0.9735` | `24 / 16 kHz` | `bandwidth = 0.907` |
| `mavos_dd_hi_audio` | same_corpus | `0.8326` | `0.8326` | `44.1 / 44.1 kHz` | `silence_ratio = 0.8406` |
| `sea_spoof_ta` | same_corpus | `0.7097` | `0.7097` | `16 / 16 kHz` | `duration_s = 0.6700` |
| `indictts_challenge` | same_corpus | `0.6991` | `0.6991` | `44.1 / 44.1 kHz` | `rms_db = 0.6822` |
| `sea_spoof_hi` | same_corpus | `0.6963` | `0.6963` | `16 / 16 kHz` | `duration_s = 0.5918` |
| `mlaad_hi` | cross_corpus | **`1.0000`** | n/a | `22.05 / 44.1 kHz` | `duration_s = 0.7521` |
| `mlaad_si` | cross_corpus | **`1.0000`** | n/a | `22.05 / 16 kHz` | `bandwidth = 0.9631` |
| `speechfake_ta` | cross_corpus | **`1.0000`** | n/a | `16 / 44.1 kHz` | `silence_ratio = 0.9296` |
| `speechfake_hi` | cross_corpus | `0.8747` | n/a | `16 / 16 kHz` | `rolloff = 0.8136` |

### 5.3 Master Model Comparison & Base-Model License Matrix

| Candidate Model | Arch / Params | Checkpoint License | T4 Meas./Est. Speed (4 s) | Indic Evidence | Real-Channel / Codec | Role / Rank |
|---|---|---|---|---|---|---|
| **`lab260/AASIST4`** (`2612.23279`) | W2V-BERT 2.0 (25L wsum) + ConvNeXt + 8×3 HS-GAL (`581.4M`) | `CC BY-NC 4.0` *(base MIT!)* | `2.60 GB` FP32 `bs=4`, `14 views/s` (`~3×` faster FP16!) | LRLspoof: EN/HI ~98–100%, **TE `62.6%`!** | Arena #1 (`2.72%`), Stage 2 base Opus12 FPR `0–4.2%` EN/HI/TE! | **#1 NC Anchor (Unfreeze via LoRA!)** |
| **`Speech-Arena-2025/DF_Arena_1B_V_1`** (`2603.06164`) | XLS-R-1B + gate + 4L Conformer (`1,147.8M`) | Custom NC *(base Apache-2.0!)* | `5.34 GB` FP32 `bs=4`, `8.3 views/s` | DeepTrace: `#1 DF-Eval-24` (`27%`), SEA-Spoof TA 11Labs `15.5%`, **misses 57–60% MiniMax!** | RealComm `38.77%` zero-shot; Arena #10 | **#2 NC Diverse SSL (LoRA!)** |
| **`nii-yamagishilab/mms-300m-anti-deepfake`** (`2506.21090`) | MMS-300M last layer + linear (`317.4M`) | **`CC BY-NC-SA 4.0`** *(base NC!)* | `1.60 GB` FP32 `bs=4`, `26.6 views/s` | **#1 SEA-Spoof** (`0.03–0.12%` MiniMax/4o-mini!); misses `33–35%` 11Labs! | Stage 2 base Opus12 FPR **`48–87%`!** | **#3 NC Conditional (Keep for diversity; drop for comm.!)** |
| **`wasitaigeneratedcom/ai-voice-detector-small`** (`tropa-voice-mini`) | XLS-R-300M + SLS + ASP + MLP (`315.9M`) | **`Apache-2.0`** | ~1.6 GB est. (`bs=4`, fast!) | Untested on SEA-Spoof / IndicSynth yet | Arena #7 (**`6.24%` pooled / `5.19%` aggMean**), `VW-Hard 8.46%` | **#1 Commercial-Safe Diverse SSL!** |
| **`ishiki-labs/ishiki-deepfake-0.5`** (`-Compact` `88.4M`) | XLS-R-300M + 12L + gated MoE + AASIST (`317.5M`) | **`MIT`** | ~1.6–2.0 GB est. | Untested on SEA-Spoof yet | **Best ASV5 in Top 20 (`6.67%` / `6.97%`!)**, weaker ArA-T2 (`27.9%`) | **#2 Commercial-Safe (`ASV5` specialist!)** |
| **`AustinXiao/VeriSpoof-Plus`** (`2611.04634`) | Qwen3-ASR-1.7B + MiniCPM5-2B (`2,848.9M`) | `CC BY-NC 4.0` | **5.31 GiB FP16** / **2.59 GiB NF4** (needs bf16 patch!) | **Zero HI/TA/TE eval!** (EN/ZH) | #1 open `Speech-DF-Arena` (`2.14%`!), `LA21 3.44%`, 0.16 s loc | **Optional 4th Expert / Async Rationale (post-patch)** |
| **`XLSR-SLS`** / **`Nes2Net-X`** | XLS-R-300M (`318–341M`) | SLS: **NO LICENSE** · Nes2Net: **no LICENSE file** | Fast (`~25 views/s` est.) | SEA-Spoof `21–32%`, Nes2Net misses **`90–93%` MiniMax!** | Arena: SLS `17.9%`, Nes2Net `20.3%` | Skip SLS repo (6 bugs); Nes2Net optional baseline only |
| **`AASIST-L` ONNX** *(current prod)* | Raw waveform graph (`~85K`) | MIT | CPU ms | **`Indic FPR 91.7%`**, `SEA-Spoof 35–41%` | **`OOD AUROC 0.253`**, `ITW 44.8%` | **RETIRE from production!** |

**Verified Base-Model Licenses (HF API):** `facebook/w2v-bert-2.0` = **`mit`** (YES comm.) · `facebook/wav2vec2-xls-r-1b` = **`apache-2.0`** (YES comm.) · `facebook/wav2vec2-xls-r-300m` = **`apache-2.0`** (YES comm.) · `microsoft/wavlm-large` = **`CC-BY-SA-3.0`** (YES comm. w/ ShareAlike + attrib. — *corrected from v1!*) · `facebook/mms-300m` & `mms-1b-all` = **`cc-by-nc-4.0`** (NO comm.) · `utter-project/mHuBERT-147` = **`cc-by-nc-sa-4.0`** (NO comm.).

---

## Chapter 6 — WhatsApp Audio Processing, Meta MLow, Indian Telecom & Indic Phonetics

### 6.1 Eight Distinct WhatsApp Audio Domains (Do NOT Treat Them as One Pipeline!)

| # | WhatsApp Domain | Container / Transport | Codec / Bandwidth | Key Transformations Affecting Forensics | Epistemic Status |
|---:|---|---|---|---|---|
| **1** | **Native voice note (PTT, hold-to-record)** | Ogg Opus (`audio/ogg; codecs=opus`, mono required for bubble rendering per Meta Cloud API docs!) | Opus **SILK**, ~12–24 kbps typical, `OpusHead` 16 kHz, `OpusTags="WhatsApp"`, TOC `code 3` (e.g. 3×20 ms = 60 ms packed frames; iOS rejects `code 0`!) | Android `VOICE_COMMUNICATION` / iOS `VoiceProcessingIO` (OS-level AEC/NS/AGC) → single Opus encode; **NO packet loss or jitter buffer!** | `[1: WA-Verified]` MIME/mono · `[4: Unverified]` exact modern Android vs iOS `opusinfo` byte tables *(no peer-reviewed table found — verify w/ 2-device capture!)* |
| **2** | **Native in-app forwarded voice note** | Reuses encrypted media blob (updates `forward_count` metadata) | **Byte-identical** ciphertext payload to original PTT | **Does NOT re-encode** on native in-app forward! **Contrast:** exporting via **OS Share Sheet**, saving & re-uploading as audio, or re-recording **DOES** trigger transcoding (reconciling Meta E2EE whitepaper + ICWSM 2024 MD5 tracking vs. SWGDE/blog guidance!) | `[1: WA-Verified]` E2EE blob reuse · `[3: Hypothesis]` Share-Sheet re-encode risk |
| **3** | **Uploaded audio attachment** (MP3/M4A/WAV) | WhatsApp media transcoder (`ffmpeg`-like client pipeline) | Typically re-encoded to AAC/M4A or Ogg/Opus depending on client/OS | Lossy transcode + container rewrite + possible stereo→mono / SR conversion | `[2: Std/RFC/OS]` + `[4: Unverified]` exact bitrates |
| **4** | **Audio sent as a Document** | Raw original file bytes (no media transcoding!) | Preserves original WAV/FLAC/MP3/M4A/OGG **bit-for-bit** | Best-case forensic integrity (retains full bandwidth & phase artifacts, unless already pre-degraded!) | `[1: WA-Verified]` document pass-through |
| **5** | **Live WhatsApp voice call (1:1 & group)** | **SRTP over RTP** (no Ogg header!) | **Opus** (legacy/interleaved) **OR Meta `MLow`!** Dynamic bitrate/bandwidth adaptation + DTX/CNG + FEC + jitter buffer + PLC | **Severe degradation:** adaptive starvation, packet-loss concealment, real-time OS AEC/NS/AGC, double-talk ducking — **this is where `NISQA` got `11/12` FPs!** | `[1: WA-Verified]` MLow rollout + E2EE · `[4: Unverified]` interleaved framing (`wacrg.org`) |
| **6** | **Loudspeaker-to-microphone replay** | Acoustic air path + Domain 1 or 5 | Room RIR + speaker EQ + mic nonlinearities + OS DSP | **Kills `1–2 kHz` midband & phase coherence** (`RealComm v2`: `LtM 16.5%` → `OtA 41.1–41.7%`!) | `[2: Std/RFC/OS]` (`RealComm v2`, `ReplayDF`) |
| **7** | **Second-phone recording / screen-rec** | OS mic/internal loopback + AAC/M4A/MP4 | Device-dependent AGC/HPF + room noise + lossy AAC | Dual-room/dual-mic or OS loopback + re-encode | `[2: Std/RFC/OS]` |
| **8** | **Multi-generation transcoding** | e.g., TTS `24k WAV` → `MP3 128k` → `Opus 16k` → `AAC 64k` → `Opus 12k` | Cascaded pre-echo, bandwidth cuts, phase smearing | Cumulative quantization + transient smearing; hard to distinguish *N*-gen Opus from weak vocoder | `[3: Hypothesis]` |

> **Why Voice Notes ≠ Voice Calls (Answer to Q5):** A downloaded **WhatsApp voice note** travels reliably over TCP/HTTPS — **zero packet loss, zero PLC gaps, zero jitter-buffer time-warping, zero MLow frame switching!** So `NISQA_TEST_FOR` (`con 43–45`, live calls with packet loss/low bitrate) **does NOT prove voice notes have 55% FPR**! Conversely, *live calls* add MLow/Opus starvation + PLC + real-time AEC/NS/AGC — the exact `col`/`dis` collapse measured in Chapter 2.3!

### 6.2 `libopus` Limits vs. Meta `MLow` Codec (Official Blog vs. Community RE)

- **`[2: Std/RFC/OS]` Standard `libopus` hard ceilings (`xiph/opus` `opus_encoder.c`):** Hybrid mode is capped to **WB (`≤8 kHz`) below ~15 kbps**. In-band LBRR FEC at `10%` loss is **practically unavailable below ~19–19.55 kbps** (corroborated directly by Meta's MLow engineering blog!).
- **Meta `MLow` Comparison Table:**

| Parameter | Official Meta Blog (`engineering.fb.com`, 2024-06-13) `[1: WA-Verified]` | Community RE (`wacrg.org/spec/encodings/mlow*`, 2026-06-21) `[4: Unverified]` |
|---|---|---|
| **Codec family** | **CELP-based split-band** (low + high band sharing side info) + range encoder | Split-band CELP (`"smpl"`) reusing **Opus/CELT range coder** (RFC 6716 §4.1) |
| **Rollout** | Started late 2021; live on IG/Messenger by Jun 2024, **rolling out on WhatsApp** (**>20%** of Meta calls on ARMv7; **10s of millions** of daily WA calls on 10+ yr-old phones) | Default 1:1 WA calls; **interleaved per-frame with Opus on same SRTP SSRC** (`(b & 0xC0)==0xC0` → Opus, else MLow) |
| **Bandwidth / SR** | **SuperWideBand (`32 kHz`)** at low bitrates; WB @ 6 kbps demo vs Opus NB 6 kbps | TOC bit 5: `0→16 kHz`, `1→32 kHz` (**only 16 kHz observed live!**) |
| **Frame size** | Not disclosed in blog | `{10, 20, 60, 120} ms`; captured active = **`60 ms`** (3×20 ms sub-frames @ 16 kHz) |
| **Quality / Complexity** | **POLQA MOS `3.9` vs Opus `1.89` @ 6 kbps WB**; **10% lower CPU** than Opus | 3 deterministic f32 post-filters (harmonic/HP-pitch combs); optional neural post-filter |
| **FEC / Loss** | **In-band FEC at much lower bitrates** (demo: `14 kbps` w/ **30% RX loss**!) | Optional **"SplitRed"** redundant block envelope + Reed-Solomon FEC |
| **Open Encoder?** | **NO — closed-source!** | Proxy in augmentation via **AMR-WB / AMR-NB / EVS / Speex / G.722** (other CELP codecs!) + Opus `4–30 kbps` |

### 6.3 Indian Telecom Cellular Call Codecs (Jio, Airtel, Vi) — Why Calls in India Differ!

| Operator / Standard | Codecs & Bitrates | Bandwidth | Verification Status |
|---|---|---|---|
| **3GPP TS 26.441 (`EVS`)** | SC-VBR `~5.9k`; Primary `7.2, 8.0, 9.6, 13.2, 16.4, 24.4, 32, 48, 64, 96, 128 kbps` + AMR-WB IO | NB/WB/SWB/FB (`20 Hz–20 kHz`) | `[2: Std/RFC/OS]` |
| **3GPP TS 26.171 (`AMR-WB`)** | `6.60, 8.85, 12.65, 14.25, 15.85, 18.25, 19.85, 23.05, 23.85 kbps` | WB (`50–7,000 Hz`, 16 kHz SR) | `[2: Std/RFC/OS]` |
| **Bharti Airtel (VoLTE)** | Pan-India **EVS `13.2 kbps` Channel-Aware WB** (partial redundancy for loss/indoor; national since Oct 2019!) + AMR-WB fallback | WB | **`[2: Std/RFC/OS]`** (Fraunhofer IIS 2019 press release) |
| **Reliance Jio (VoLTE / 5G SA VoNR)** | All-IP, no 2G/3G fallback; reported EVS (`24.4 kbps` SWB VoNR-to-VoNR, `13.2 kbps` WB) + AMR-WB fallback | WB / SWB | `[4: Unverified]` (exact SDP rates from community reports) |
| **Vi (Vodafone Idea)** | Primarily AMR-WB (`6.6–23.85 kbps`); selective circle EVS `13.2 kbps` | WB | `[4: Unverified]` |

**Practical Impact `[3: Hypothesis]`:** Indian voice-scam audio arrives through *three* completely different acoustic worlds — **(a)** WA PTT voice notes (Ogg/Opus SILK 12–24k, zero PLC), **(b)** WA VoIP calls (MLow/Opus + PLC + OS AEC/NS/AGC), and **(c)** Indian cellular VoLTE/VoNR (`EVS 13.2 CA / 24.4 SWB` or `AMR-WB`). Training only on FFmpeg `libopus -b:a 12k` leaves massive blind spots on both (b) and (c)!

### 6.4 Indic Phonetics, Prosody & Code-Switching Deepfake Science

> **Evidence boundary:** Cross-lingual anti-spoofing benchmarks prove **language-family & Dravidian-vs-Indo-Aryan error gaps**, while Indic phonetics papers explain the mechanisms. **Open gap:** No peer-reviewed study yet isolates phoneme-by-phoneme false positives on retroflexes vs. voiced aspirates vs. geminates vs. Tenglish/Tanglish code-switch boundaries inside SSL deepfake detectors.

1. **Quantitative Proof That Language/Accent Independently Drives Error:**
   - **`Liu et al.` (*IEEE SLT 2024*, `arXiv:2409.08346`):** EN-only → EN+JA adds **`+20.1%`** mean relative EER; adding multi-accent EN TTS cuts cross-lingual EER **`15.6%–28.5%`** (incl. **Tamil `VC-CL3`**). Note `WavLM-Large` without aug *overfit* (`39.16% → 48.04%`!).
   - **`LRLspoof` Table 4 (`arXiv:2603.02364v4`):** Identical **`Indic-TTS`** model yields **`59.22–87.88 pp`** SRR swings across HI/OR/MNI/AS/GU!
   - **Dravidian > Indo-Aryan pattern across 3 independent studies:** `AASIST4` on `LRLspoof` (**TE `62.6%`** vs. HI ~98–100%), `SEA-Spoof` zero-shot (**TA `68.60%`** vs. HI `64.50%`), `Indic-CodecFake` SATYAM (**TA `4.11%`, TE `4.01%`** vs. HI `2.34%`!).
   - **Indian English (`IndieFake`, `arXiv:2506.19014v2`):** ASVspoof21-DF models fail sharply on Indian-EN (`LFCC-MesoNet 0.505`, `RawNet3 0.402`, `MFCC-LCNN 0.390`).
2. **Articulatory Mechanisms & Codec Cue-Destruction Matrix:**

| Indic Cue / Feature | Target Languages | Why TTS/VC or Low-BR Codecs Break It | Survives 12–16k Opus / AMR-WB / MLow? |
|---|---|---|---|
| **4-way laryngeal contrast / voiced aspirates & breathy murmur** (`/bʱ, d̪ʱ, gʱ/`, Ohala; GCI/TECC, Patel & Patil 2015/2016) | **HI** (native), borrowed **TE** *(absent natively in TA)* | Neural vocoders & NACs struggle to recreate authentic breathy glottal murmur & sharp Glottal Closure Instants (GCIs) | **Partially destroyed** by low-BR SILK/CELP LP residual coding + OS NS (`col↓`)! |
| **Retroflex stops & liquids** (`/ʈ, ɖ, ɳ, ɽ, ʂ/`) | **HI, TA, TE**, Indian EN | Rapid F2 rise / F3–F4 drop transitions; unnatural burst spectra in TTS; distorted bursts in noisy real calls | **Degraded** by 8 kHz NB (`>3.4 kHz` cut!); **mostly preserved** in WB 16 kHz (`<7–8 kHz`) |
| **Gemination & phonemic vowel length** (`/a/ vs /aː/`, closure ratios) | **TA, TE** (critical!), HI | Duration modeling fragile (`IndicTTS` ICASSP 2023 needed **0.77× tempo scaling** on TE female just to converge alignments!) | **SURVIVES codecs well!** Timing/duration stays intact — **but** jitter-buffer time-warp (`dis↓`) breaks it! |
| **Indian English syllable-timed rhythm & VOT** (Sailaja 2009) | **Indian EN** | Western ASVspoof/ITW priors flag authentic Indian-EN cadence/retroflexes as anomalous | **Survives codecs** — requires **`Svarah` + `IndieFake`** BF training! |
| **Code-switching boundaries** (Hinglish, Tanglish, Tenglish) | **EN+HI/TA/TE** | Phonotactic/prosodic jumps, micro-pauses, & strained switches mimic partial-spoof splicing & Rasa emotion CER (`0.116–0.132`) | **Survives codecs** — requires **`MSS` (`mss-hindi`)** + `MUCS 104` + code-switched eval! |
| **High-freq vocoder artifacts (`4–8 kHz` / `8–16 kHz`)** | All | Classic clean-bench cue (`4–8 kHz` phase, checkerboard) | **Wiped out** by NB/AMR-NB & attenuated in low-BR Opus/MLow; **note `RealComm v2` proved `1–2 kHz` midband matters more on `OtA` calls!** |

### 6.5 Why Simulated `12 kbps` Opus Maintained `99.53%` While Real Calls Collapsed
Stage 2's FFmpeg command (`libopus -b:a 12k -application voip`) produced **zero** packet loss, **zero** PLC concealment frames, **zero** jitter-buffer acceleration/CNG, **zero** DTX silence gating, **zero** Meta MLow CELP split-band switching, **zero** AMR-NB/AMR-WB/EVS/GSM narrowband filters, **zero** loudspeaker/room impulse response (`1–2 kHz` midband loss!), **zero** mobile mic frequency response/soft-clipping, **zero** OS AEC/NS/AGC pumping, and **zero** competing background speech — *and* both clean and Opus12 views came from the same 7-voice single-corpus `IndicTTS` speakers!

---

## Chapter 7 — Proposed Final Architecture & Implementation-Verified Engineering Blueprint

### 7.1 Target Production Architecture (Smallest High-Generalization Design)

```mermaid
flowchart TD
    IN["Input Audio<br/>(PTT .opus / Forward / Attachment / Doc / Call Capture)"] --> DEC["Stage 1: Safe Decode & Integrity<br/>(PyAV / libsndfile -> float32 mono 16 kHz,<br/>soft headroom scaling, NO hard clip, NO denoiser!)"]
    DEC --> QUAL["Stage 2: Fast Quality & Telemetry Estimator<br/>(Silero-VAD 6.3, f_95/f_99 BW, WADA-SNR,<br/>PLC step/dropout score, duration, optional DNSMOS/NISQA col & dis)"]
    QUAL --> WIN["Stage 3: Speech-Aware Multi-Windowing<br/>(4.04 s overlapping windows, 50% stride,<br/>Hann-repeat if <4.04 s, skip pure silence)"]
    WIN --> B1["Branch 1 (Primary):<br/>AASIST4-LoRA (NC) / W2V-BERT-2.0-AASIST4 (MIT)<br/>25L wsum + ConvNeXt + 8x3 HS-GAL, pre-emph 0.97"]
    WIN --> B2["Branch 2 (Diverse SSL):<br/>DF_Arena_1B-LoRA (NC) / tropa-voice-mini (Apache-2.0)<br/>XLS-R + attn gate + Conformer/SLS+ASP"]
    WIN --> B3["Branch 3 (Optional / Specialist):<br/>MMS-300M (NC, SEA-Spoof MiniMax/4o-mini)<br/>OR Ishiki-DF-0.5 (MIT, ASV5=6.67%)"]
    B1 --> AGG["Stage 4: Dual Window Aggregation<br/>(mean/attention-weighted + max-anomaly flag<br/>for partial edits > 1 window)"]
    B2 --> AGG
    B3 --> AGG
    QUAL --> CAL["Stage 5: Non-Negative Quality-Conditioned LLR Fusion<br/>(L-BFGS-B, w_m >= 0, regularized q=[f_95, WADA, PLC, log_dur, col, dis])"]
    AGG --> CAL
    CAL --> DECIDE["Stage 6: 3-Way Bayes Selective Verdict<br/>(C_miss, C_fa, C_abs calibrated per deployment route)"]
    DECIDE --> V1["Likely Genuine<br/>(Calibrated LLR & Quality OK)"]
    DECIDE --> V2["Likely Synthetic / Manipulated<br/>(High LLR, alert + verify via callback!)"]
    DECIDE --> V3["Inconclusive / Low Evidence<br/>(col/dis severe, <1 s speech, or uncertain LLR band)"]
```

**Why every component is justified:**
- **NO speech enhancement before detection** (Grade A: `Seo et al. 2026`, `AUDDT`, `arXiv:2603.14767`).
- **Soft headroom scaling (`0.95 / max(1.0, peak)`) instead of `np.clip`** (fixes `preprocessor.py` L1296 peak clipping without altering normal clips).
- **VAD-gated overlapping `4.04 s` windows + `max` anomaly flag** (fixes `DeepTrace-Bench` dilution `22.3%→98.8%`, avoids `arXiv:2612.15384` majority-vote BPCER collapse!).
- **<= 3 genuinely diverse SSL architectures** (`W2V-BERT 2.0` mel-Conformer + `XLS-R` raw-waveform Conformer/SLS + specialist; avoids correlated deadweight per `Stanek et al. 2026`!).
- **Quality-conditioned non-negative affine LLR + 3-way Bayes verdict** (directly solves `NISQA` `con 43–45` `col`/`dis` false alarms without blaming innocent callers!).

### 7.2 Exact LoRA Leaf Module Names, Regex & DDP Pitfalls (Verified Against `transformers/main` & `peft 0.22.0`)

| Model | Verified Params (Base + Head) | **Exact Leaf `target_modules` (Never Pass Container Names!)** | Verified LoRA `r=16` Trainable Params | Critical Source Quirks |
|---|---|---|---:|---|
| **`facebook/w2v-bert-2.0`** & **`lab260/AASIST4`** | `580,493,120` base (`diff=0`!) · `581,424,177` AASIST4 (`~928k` head+`layer_logits`) | `["linear_q", "linear_k", "linear_v", "linear_out", "intermediate_dense", "output_dense"]` *(opt. add `"pointwise_conv1"`, `"pointwise_conv2"` = `+1.97M`)* | **`11,010,048` (`1.90%`)** + `928,367` head = **`11,938,415`** | `position_embeddings_type="relative_key"` → **NO `linear_pos`!** `depthwise_conv` uses **left-only causal pad**. Full `T×T` `position_bias` blocks FlashAttn. `SeamlessM4TFeatureExtractor` is CPU numpy (`2.97 ms/utt`) → use DataLoader workers! |
| **`MMS-300M` / `XLS-R-300M`** (`Wav2Vec2Model`) | `315,438,720` (`317.4M` w/ head) | `["q_proj", "k_proj", "v_proj", "out_proj", "intermediate_dense", "output_dense"]` | **`7,077,888` (`2.24%`)** + `2,050` head | Freeze 7-layer CNN & weight-normed `pos_conv_embed.conv`! |
| **`XLS-R-1B`** standalone | `962,497,408` | Same as above (`48` layers, `H=1280`) | **`17,694,720` (`1.84%`)** + `2,562` head | Same frozen CNN + `pos_conv_embed.conv`. |
| **`DF_Arena_1B_V_1`** (`XLS-R-1B` + `FinalConformer`) | `962.5M` + `172.5M` Conformer + `12.8M` frozen `sin_pe` = **`1,147,845,253`** | Regex: `r".*(q_proj\|k_proj\|v_proj\|out_proj\|intermediate_dense\|output_dense\|attn\.fn\.qkv\|attn\.fn\.proj\|ff[12]\.fn\.fn\.net\.[03])$"` *(opt. add `attn\.fn\.ht_proj` `+102k`)* | **`19,824,640`** (+ `6,405` pool/cls/fc5) | **Fix `backbone.py` L46:** `x.unsqueeze(0)` → `x`! `ff1`/`ff2` use unnamed `nn.Sequential` indices `0, 3`. Eager `(q @ k.T)` attention in `conformer.py`. |

**3 Mandatory `peft 0.22.0` + `DDP` + `GC` Guardrails:**
1. **Set `config.layerdrop = 0.0` before wrapping!** All 3 HF configs (`w2v-bert-2.0`, `mms-300m`, `xls-r-1b`) ship with `"layerdrop": 0.1` — causes random DDP `Expected to have finished reduction` crashes when `find_unused_parameters=False`!
2. **Use `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`** + attach a forward hook on `feature_projection` output setting `requires_grad_(True)` when the CNN feature extractor is frozen!
3. **Keep frozen base weights in FP16 (`2 B/p`), trainable LoRA + head params in FP32 (`16 B/p` for weight+grad+AdamW `m,v`), run `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")`.** Never use `bfloat16` on Tesla T4 (`SM 7.5` has zero BF16 Tensor Cores!) and never use FP16 master weights with AdamW (underflow!).

### 7.3 Byte-Level Peak VRAM Tables on Single `14.6 GiB` Tesla T4 (`SM 7.5`, FP16 Frozen Base + FP32 LoRA `r=16` + `+1.50 GiB` CUDA Context Reserve)

*(Add exact `+2 B/p` if leaving frozen base in FP32: W2V-BERT `+1.081`, MMS/XLS-R-300M `+0.588`, XLS-R-1B `+1.793`, DF_Arena_1B `+2.138 GiB`. Allow extra `1–2.5 GiB` allocator/GradScaler slack in practice!)*

| Model (LoRA `r=16` + Head) | Static FP16+Opt | `4.04s B=4` NoGC / **GC** | `4.04s B=8` NoGC / **GC** | `10s B=4` NoGC / **GC** | `10s B=8` NoGC / **GC** | Fits 14.6 GiB T4? |
|---|---:|---:|---:|---:|---:|:---:|
| **`W2V-BERT 2.0 + AASIST4`** | `1.259 GiB` | `4.54` / **`2.99 GiB`** | `6.32` / **`3.21 GiB`** | `8.13` / **`3.44 GiB`** | `13.50*` / **`4.12 GiB`** | **YES** (GC safe!) |
| **`MMS-300M` / `XLS-R-300M`** | `0.693 GiB` | `2.89` / **`2.26 GiB`** | `3.59` / **`2.33 GiB`** | `3.93` / **`2.36 GiB`** | `5.67` / **`2.52 GiB`** | **YES** (huge room!) |
| **`XLS-R-1B` standalone** | `2.057 GiB` | `5.31` / **`3.69 GiB`** | `7.06` / **`3.81 GiB`** | `7.90` / **`3.88 GiB`** | `12.25*` / **`4.19 GiB`** | **YES** (GC safe!) |
| **`DF_Arena_1B` (a: LoRA both)** | `2.434 GiB` | `5.94` / **`4.31 GiB`** | `7.94` / **`4.69 GiB`** | `8.92` / **`4.90 GiB`** | `13.91*` / **`5.86 GiB`** | **YES** (GC safe!) |
| **`DF_Arena_1B` (b: LoRA+FullConf)** | `4.651 GiB` | `8.15` / **`6.53 GiB`** | `10.15` / **`6.91 GiB`** | `11.14` / **`7.11 GiB`** | **16.13 OOM** / **`8.08 GiB`** | **GC mandatory** at 10s B=8! |

### 7.4 `VeriSpoof-Plus` (2.85B) T4 Compatibility Audit & Patch Checklist
- Disk size verified: **`6,362,352,220 B` (`5.925 GiB`)** — LLM `4.688 GiB` BF16 + audio enc `1.171 GiB` F32 + tokenizer `68.1 MiB` + token head `24.3 KiB`. Requires `transformers>=5.13`.
- **5 Hardcoded `bfloat16` Sites to Patch to `float16` Before Running on T4:** (1) `config.json` `"llm_dtype"`, (2) `verispoof/encoder.py` L52 & L64, (3) `verispoof/model.py` L77 & L85, (4) `verispoof/inference.py` L154/169/190/198, (5) `verispoof/vllm_backend.py` (`dtype="bfloat16"` — vLLM hard-refuses `<SM 8.0`!). Validate `Qwen3ASREncoder` activations do not overflow FP16 (`>65,504`).
- **T4 Memory (`14.6 GiB`):** Patched **FP16 inference = `5.307 GiB`** (`KV = 42 KiB/tok` → easily fits w/ `>7.5 GiB` free!) · 8-bit LLM = `3.461 GiB` · 4-bit NF4 LLM = `2.593 GiB` · **NF4 QLoRA `r=16` (`paged_adamw_8bit`, `bnb_4bit_compute_dtype=torch.float16`) = `2.860 GiB` static (`~5.86 GiB` peak @ `seq=512, B=4`)**. **Sign warning:** negate `VeriSpoof-Plus` score (`log p(spoof) - log p(bf)`) for ASVspoof 5!

### 7.5 Verified Codec, Real PLC, WebRTC APM, VAD & Quality Estimator Recipes

- **FFmpeg `libopus` (`ffmpeg 8.0.1` verified — NOTE: lacks `-dtx`, `-bandwidth`, `-complexity`!):**
  ```bash
  # WhatsApp PTT-style mono 16 kHz VoIP Opus (sweep -b:a 6k,8k,12k,16k,20k,24k,32k, -vbr off|on|constrained, -frame_duration 20|60)
  ffmpeg -y -i in.wav -vn -c:a libopus -application voip -ar 16000 -ac 1 -b:a 16k -vbr on -frame_duration 20 out.ogg
  # Note: -fec 1 requires -packet_loss > 0!
  ffmpeg -y -i in.wav -vn -c:a libopus -application voip -ar 16000 -ac 1 -b:a 20k -packet_loss 10 -fec 1 out.ogg
  ```
- **`opus_demo` (`xiph/opus`, raw s16le — exposes DTX, bandwidth, complexity, sim burst loss!):**
  ```bash
  opus_demo voip 16000 1 16000 -bandwidth WB -framesize 20 -cvbr -dtx -inbandfec -loss 10 -complexity 10 in_16k.pcm out_16k.pcm
  ```
- **Exact `libopus` real-PLC packet drop via `ctypes` (Python, zero build!):**
  ```python
  # Pass data=None, len=0, frame_size = EXACT missing samples/ch (20 ms @ 16 kHz => 320, NOT buffer max!)
  n_samples = libopus.opus_decode(dec_state, None, 0, pcm_buf, 320, 0)  # decode_fec=0 (or 1 w/ next pkt)
  ```
  *(Full adaptive jitter buffer option: Chromium WebRTC `neteq_rtpplay` or Python `aiortc 1.18.1` `JitterBuffer`.)*
- **Telephony codecs verified vs. FFmpeg C source** *(local Ubuntu `ffmpeg 8.0.1` lacks `libopencore_amrnb` / `libvo_amrwbenc` — rebuild/install w/ `--enable-version3` or check Kaggle's `ffmpeg`!)*:
  - **AMR-NB (`libopencore_amrnb`, 8 kHz):** `4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200` bps
  - **AMR-WB (`libvo_amrwbenc`, 16 kHz, `-dtx 0|1`):** `6600, 8850, 12650, 14250, 15850, 18250, 19850, 23050, 23850` bps
  - **GSM FR:** `libgsm` (`13000` bps) / `libgsm_ms` (`13200`) · **G.711:** `pcm_alaw`/`pcm_mulaw` (`64k`, 8 kHz) · **G.722:** `g722` (`48/56/64k`, 16 kHz) · **Speex:** `libspeex` (`-abr`, `-cbr_quality 0..10`, `-vad`, `-dtx`)
  - **EVS (3GPP TS 26.442/443, proxy for Indian VoLTE/VoNR & CELP!):** `EVS_cod -max_band WB 13200 16 in.raw out.192` → `EVS_dec 16 out.192 out.raw` (`32` for SWB, `48` for FB; mirrors `wanglihe/3gpp-evs`, `old6ix/EVS_codec`)
- **WebRTC APM (`pywebrtc-audio 0.2.0`):** Pre-built Linux/macOS/Windows wheels, **`~146×` real-time** (`686 µs / 10 ms`), `AudioProcessor(sample_rate=16000, noise_suppression=True, echo_cancellation=True, auto_gain_control=True, stream_delay_ms=40)`.
- **Silero-VAD `6.3`:** `16 kHz → window_size_samples=512` (32 ms), `threshold=0.5`, `torch.set_num_threads(1)`.
- **Lightweight Telemetry & Non-Intrusive MOS Models (all HTTP 200 verified!):**
  - `f_95` / `f_99` effective BW (Hann rFFT power spectrum over VAD-active frames) + `SNR_VAD` + **WADA-SNR** (Kim & Stern 2008, `α=0.4`, 121-pt curve) + PLC step-energy ratio (`max|x[n]-x[n-1]| / RMS`) & active-span zero-run dropout fraction.
  - **DNSMOS ONNX** (`microsoft/DNS-Challenge`): `sig_bak_ovr.onnx` (`1.16 MB`), `model_v8.onnx` (`225 KB`).
  - **NISQA v2.0** (`gabrielmittag/NISQA`, MIT code / **CC BY-NC-SA 4.0 weights**): `nisqa.tar` (`1.05 MB` — gives **exact `col` & `dis`!**; ONNX at `OpenVoiceOS-Model-Exports/nisqa-onnx`). **UTMOS22** ONNX: `OpenVoiceOS-Model-Exports/utmost-onnx` (`CC BY-NC 4.0`).

### 7.6 Exact Evaluation, Quality-Conditioned Calibration, Fusion & 3-Way Verdict Math

1. **ASVspoof 5 Metrics (`+` = bona fide, `-` = spoof — negate spoof-positive margins!):**
   - `P_spoof = 0.05`, `C_miss = 1`, `C_fa = 10` → $\beta = \frac{1 \cdot 0.95}{10 \cdot 0.05} = 1.90$, Bayes cutoff $\tau^* = -\ln(1.90) = -0.6419$, $\text{DCF}(\tau) = 1.90\,P_{\text{miss}}(\tau) + P_{\text{fa}}(\tau)$.
   - Proper log-loss calibration metric **$C_{\text{llr}}$ (bits)**:
     $$C_{\text{llr}} = \frac{1}{2\ln 2}\left[\frac{1}{N_{\text{bon}}}\sum_{i\in\text{bon}}\ln(1+e^{-s_i}) + \frac{1}{N_{\text{spf}}}\sum_{j\in\text{spf}}\ln(1+e^{s_j})\right]$$
     ($C_{\text{llr}}^{\text{cal}} = C_{\text{llr}} - C_{\text{llr}}^{\min}$ via isotonic/PAV!).
   - **`a-DCF` gotcha:** `shimhz/a_DCF` defaults (`Ptrg=0.9, Cfa_cm=20`) do **NOT** match ASVspoof 5 — pass `Ptrg=0.9405, Pnontrg=0.0095, Pspf=0.05, Cmiss=1, Cfa_asv=10, Cfa_cm=10` (`norm_denom = 0.5950`).
2. **Quality-Conditioned Non-Negative Affine LLR Fusion (Cumani & Ferrer TASLP 2023; Ferrer et al. CSL 2022):**
   $$\ell(\mathbf{s}, \mathbf{q}) = (b_0 + \mathbf{b}_q^\top \mathbf{q}) + \exp(\mathbf{v}^\top \mathbf{q})\sum_{m=1}^{M} w_m s_m, \qquad w_m \ge 0$$
   Fit via `scipy.optimize.minimize(..., method="L-BFGS-B", bounds=[(0,None)]*M + [(None,None)]*n_rest)` on prior-weighted regularized logistic loss ($\pi_{\text{eff}} = \frac{1}{1+\beta} \approx 0.3448$ or balanced `0.50` for general consumer alerts) with **$\lambda_q \gg \lambda_w$** selected by speaker-grouped nested CV so tiny OOD calibration splits smoothly fall back to global affine calibration!
3. **3-Way Bayes Selective Decision Rule** (abstention/review cost $0 < C_{\text{abs}} < \frac{C_{\text{miss}} C_{\text{fa}}}{C_{\text{miss}} + C_{\text{fa}}}$, posterior $p_i = \sigma(\ell_i + \operatorname{logit}(1 - P_{\text{spoof}}))$):
   - **Likely Genuine** if $p_i \ge 1 - C_{\text{abs}} / C_{\text{fa}}$
   - **Likely Synthetic** if $p_i \le C_{\text{abs}} / C_{\text{miss}}$
   - **Inconclusive / Low Evidence** otherwise! *(Always report Risk-Coverage / AURC alongside full 100%-coverage BalAcc — never hide rejections!)*
4. **Speaker-Grouped Cluster Bootstrap:** Resample $G$ speakers **with replacement** (`B=2000` replicates), keeping all utterances of sampled speakers; report paired percentile 95% CIs `[q_2.5, q_97.5]`.

### 7.7 **Four Concrete Worked Numerical Examples** *(Illustrative Walkthrough — Not Real Stage 4 Measurements!)*

Assume *illustrative* Stage 4 parameters oriented **`+` = bona fide**: `w = [0.55, 0.35, 0.10]`, `b0 = 0.0`, `bq = [-0.6, 0.0, 0.0, 0.0]` on standardized `q = [low_col_dis_deficit, low_snr_deficit, plc_spike, short_dur]` (note: `low_col_dis_deficit > 0` *lowers* score variance / shrinks confidence toward `0` via `exp(-0.7 · q_def)`!), `P_spoof = 0.20` (consumer suspicious-message prior; adjust carefully — at base rate `1%`, `PPV` collapses unless FPR `≪ 1%`!), `C_miss = 5`, `C_fa = 10`, `C_abs = 2.5` → thresholds: **Likely Synthetic** if $p_{\text{bon}} \le 2.5/5 = 0.50$? Wait — check cost inequality! $C_{\text{abs}} < \frac{5 \cdot 10}{15} = 3.33$, with `C_abs = 2.0`: **Genuine** if $p_{\text{bon}} \ge 1 - 2/10 = \mathbf{0.80}$; **Synthetic** if $p_{\text{bon}} \le 2/5 = \mathbf{0.40}$; **Inconclusive** if $\mathbf{0.40 < p_{\text{bon}} < 0.80}$! Prior offset $\operatorname{logit}(0.80) = +1.386$.

| Scenario | Raw Detector LLRs `[AASIST4, DF_Arena, Spec3]` (`+`=BF) | Quality State `q_def` (`col/dis`, `PLC`) | Shrinkage `exp(-0.7·q_def)` | Fused LLR $\ell$ | Posterior $p_{\text{bon}} = \sigma(\ell + 1.386)$ | **3-Way Verdict** |
|---|---:|---:|---:|---:|---:|---|
| **1. Clean WA PTT Voice Note (Genuine)** | `[+4.2, +3.1, +2.0]` | `0.0` (MOS 4.2, `col 4.0, dis 4.2`, no PLC) | `1.00` | **`+3.60`** | **`0.993`** (`≥0.80`) | **Likely Genuine** (high confidence) |
| **2. Low-BR / PLC WA Call (Genuine — NISQA `con 43–45`-like!)** | `[-0.8, -0.5, -0.4]` *(slight codec panic!)* | **`+2.2`** (`col 1.8, dis 1.5`, PLC spikes!) | **`0.214`** | `0.214×(-0.66) =` **`-0.14`** | **`0.777`** *(in `[0.40, 0.80]`!)* | **Inconclusive — Poor Call Quality** *(avoids false accusation!)* |
| **3. Cloned HI ElevenLabs v3 PTT (Synthetic)** | `[-3.8, -2.9, -1.5]` | `0.0` (clean 16k Opus PTT) | `1.00` | **`-3.26`** | **`0.133`** (`≤0.40`) | **Likely Synthetic** (warn: verify via callback!) |
| **4. Very Short 1.5 s Urgent Clip (Ambiguous)** | `[-1.1, +0.2, -0.4]` | `+0.9` (1.5 s, 1 padded window) | `0.533` | `0.533×(-0.58) =` **`-0.31`** | **`0.746`** *(in `[0.40, 0.80]`!)* | **Inconclusive — Audio Too Short (<2.5 s)** |

*(Takeaway: Compare Scenario 2 vs. your current `policy.json` hard cutoff — previously, a degraded genuine WhatsApp call tripped a confident `SYNTHETIC_DEEPFAKE / HIGH RISK` alarm; with quality-shrunk LLR + 3-way Bayes, clean fakes are caught, clean reals pass, and degraded/short uncertain calls honestly ask the user to verify! Note: **also test Scenario 2 against degraded *fakes*** — verify `C_abs` doesn't absorb too many real scam calls!)*

### 7.8 Verified Duplicate & Leakage Detection Tooling
1. **Acoustic Near-Duplicates:** `apt install libchromaprint-tools && pip install pyacoustid==1.3.1` → `fpcalc -raw -json`, sliding-window XOR popcount `int.bit_count()` BER (`<0.15` flags codec/trim duplicates — calibrate empirically!).
2. **Speaker Overlap Audit:** `speechbrain/spkrec-ecapa-voxceleb` (`speechbrain 1.1.2`, **`Apache-2.0`**) 192-d cosine similarity (calibrate threshold on target Indic/tel pairs!). Lightweight fallback: `Resemblyzer 0.1.4` (`Apache-2.0`).
3. **Transcript Fuzzy Dedup:** `rapidfuzz 4.0.1` (**MIT**) `fuzz.ratio` / `partial_ratio` / `token_set_ratio` via `process.cdist(..., workers=-1)` after NFKC + Indic punctuation normalization.

---

## Chapter 8 — Proposed Training Recipe & Cell-by-Cell `stage4_diagnostic_and_lora_kaggle.ipynb` Blueprint

### 8.1 Recommended Hyperparameters & Data Mix (Starting Points — Marked `[D]` Where Ablation-Pending)

| Parameter | Recommended Starting Value | Rationale / Evidence |
|---|---|---|
| **Balanced Train Corpus (`~24k–40k` originals)** | **BF:** `IndicVoices` (HI/TA/TE spontaneous) + `Project VAANI` (HI/TA/TE) + `Svarah` (Indian EN) + `Gram Vaani` (HI 8/16k tel.) + `RESPIN` (HI/TE noisy) + `Kathbath` (**TR spks ONLY!**) + `ASVspoof 5` BF (EN) · **SP:** `IndicSynth` (HI/TA/TE, matched w/ Kathbath TR spks!) + `SEA-Spoof` TR (EN/HI/TA, once approved!) + `LRLspoof` (HI/TE tars) + `MLAAD v12` (EN/HI/TA, **hold out ≥2 gens!**) + `MSS` (`mss-hindi` VC) + `IndicTTS-DF-Challenge` TR (`CC BY 4.0`) + `CodecFake+` (MIT) + `ASVspoof 5` TR | Fixes single-speaker TA, adds Indian-EN, Hinglish VC, modern closed-source TTS, real telephony BF; **zero `FLEURS`**, **zero `IndicVoices-R`**, **zero `Deepfake-Eval-2024`**! |
| **Language & Class Sampling** | **Strict temperature/balanced:** `25% EN / 25% HI / 25% TA / 25% TE`, `50% BF / 50% SP` inside each language, capped per speaker & per generator (`max 5%` per single speaker!) | Prevents English dominance & `TAM_F` memorization; protects worst-language accuracy! |
| **Ordered 4-Stage Augmentation Pipeline** *(identical for BF & SP!)* | **`p_clean = 0.35`** · Else (`p = 0.65`) draw scenario (`RealComm-Aug`-inspired): `0.30` direct-call (`LtM`-like), `0.30` acoustic-call (`OtA`-like), `0.15` PTT Opus voice-note (`12–24k`, `20/60 ms`, `VBR/CVBR`), `0.10` multi-gen transcode (`MP3/AAC→Opus`), `0.10` acoustic-only, `0.05` clipping/gain/EQ. Stages: **(1)** RIR (`SLR28`/`BUT`/`MIT`, `p=0.5` on OtA) + noise (`MUSAN`/`DNS-5`/`WHAM!`, SNR `3–25 dB`, `p=0.7`) → **(2)** Mobile mic IR (`ACE 3-ch`/`DAPS`, `p=0.5`) + smooth EQ + soft-clip / AGC (`pywebrtc-audio` NS/AGC on `p=0.3` `[D]`, verify vs Seo et al.!) → **(3)** Codec (Opus `6–30k`, AMR-NB `4.75–12.2k`, AMR-WB `6.6–23.85k`, EVS `13.2/24.4k`, Speex, G.711/G.722, GSM `13k`, MP3/AAC) → **(4)** **20 ms PLC/burst loss** (`libopus` `NULL` pkt or `2–15%` burst mask, `p=0.4` on call scenarios!) + **RawBoost `algo=5`** (`p=0.2`, `AASIST4` cfg: `N_f=3, nBands=3, P=5, g_sd=1`). **RMS-jitter** both classes (`[-30, -10] dBFS`) to kill loudness shortcuts! | Directly targets the `NISQA` `col`/`dis` & `RealComm v2` `OtA` failure modes! **Critical:** ablate `pywebrtc-audio` NS & RawBoost separately (`AASIST4` Table 18 showed `C+W+R` beat `C+W+R+S`!). |
| **Input Duration / Windowing** | Training: random `4.04 s` (`64,600` @ 16 kHz) crop (Hann-crossfade repeat if `<4.04 s` — NOT `np.resize`!); optional `20%` short `1.5–3.0 s` crops `[D]` | Fixes Stage 2 `np.resize` step discontinuities & Müller et al. short-clip FPR spike! |
| **Trainable Layers** | **`AASIST4`:** LoRA `r=16, α=32, drop=0.05` (`linear_q/k/v/out`, `intermediate_dense`, `output_dense`) + full `layer_logits` + `MLPBridge` + `ConvNeXt` + `HS-GAL` + `out_layer` · **`DF_Arena_1B`:** LoRA `r=16, α=32` (SSL + Conformer regex) + `attn_scores`/`fc0`/`fc5` · **`tropa-voice-mini` / `Ishiki`:** LoRA `r=16` on `Wav2Vec2Model` + head | Unlocks domain adaptation in `~2–6 GiB` VRAM per T4! |
| **Optimizer / LR / WD / Schedule** | `AdamW` (FP32 master params), **LoRA `lr = 1e-4`**, **backbone `layer_logits`/head `lr = 5e-5`–`1e-4`** (`[D]` sweep `3e-5, 1e-4, 2e-4`), `wd = 0.01`, `10%` linear warmup → cosine decay to `0.05×`, grad clip `1.0` | Standard LoRA LR (10× higher than full-FT `1e-5` in `AASIST4`!). |
| **Batch / Epochs / Early Stop / Seeds** | `batch = 4/GPU × 2 GPUs × grad_accum 4 = eff_bs 32` (`4.04 s`, FP16 + GC `use_reentrant=False`), `3–5` epochs (or `3k–6k` steps on 6 h T4 budget), eval every `500` steps on speaker-disjoint + codec-stressed `dev` (`C_llr` + worst-lang `minDCF`), patience `4` evals, **seeds `42, 43, 44`** (use 2 seeds if tight on 6 h!). | Fits 2×T4 comfortably with early-stopping against overfitting! |
| **Loss Function** | **Plain unweighted CrossEntropy** *(class-balanced sampling!)* — optional **ablation** on `PCL` (only on genuine paired clean+degraded views!) & `OC-Softmax` (`[D]`) | Grade A: `arXiv:2610.00539` (113 runs) proved aux losses don't beat CE reliably! |
| **Fusion & Calibration** | Non-negative `L-BFGS-B` quality-aware affine LLR on **disjoint `cal` split** (nested speaker-grouped CV for `λ_q`), optimizing `C_llr` + `minDCF`/`actDCF` (`+` = bonafide!), **never** `np.flatnonzero(obj==max)[-1]`! | Eliminates `policy.json` `-0.4325` neutral-point bias! |

### 8.2 Cell-by-Cell Blueprint: `tools/stage4_diagnostic_and_lora_kaggle.ipynb` *(Design Only — NOT Created Yet)*

| Cell | Purpose | Runtime (2×T4) | Key Outputs / Safety Assertions |
|---:|---|---:|---|
| **0** | **Pin Environment & Guardrails:** verify GPU (`T4×2`), `torch`, `transformers`, `peft==0.22.0`, `libopus`, `ffmpeg` encoders (check `amrnb`/`amrwb`!), `silero-vad`, `rapidfuzz`, `pyacoustid`, `speechbrain` | `~2 min` | Prints encoder capability table; asserts `NO bf16` autocast |
| **1** | **Phase 0 Diagnostic (Zero Retrain!):** score **`NISQA_TEST_P501` (conds 54–56, 12 real WA)** + re-score `NISQA_TEST_FOR` (20) + `dawn_chorus_en` (450) with Stage 2 `policy.json` & **pretrained `AASIST4` + `tropa-voice-mini` + `Ishiki-DF-0.5`**, compute `C_llr`, `AUC`, `minDCF`, `actDCF`, quality telemetry (`f_95`, `WADA-SNR`, `PLC`, `NISQA col/dis`) | **`~6 min`** | `diag_scores.parquet` + `shortcut_probe.json` (confirms `IndicSynth` SR/RMS shortcut!) |
| **2** | **Manifest Builder & Dedup Gate:** load pinned subsets (`IndicVoices`/`VAANI`/`Svarah`/`GramVaani`/`Kathbath TR`/`IndicSynth`/`MLAAD EN-HI-TA`/`LRLspoof HI-TE`/`MSS HI`/`IndicTTS TR`/`ASV5`), run **Chromaprint BER `<0.15` + ECAPA cosine + `rapidfuzz`** against eval sets, assert **zero speaker/text/hash overlap** | `~10–15 min` (CPU prep preferred!) | `stage4_manifest.parquet`, `leakage_audit.json`, `shortcut_probe_postnorm.json` (assert `audible_auc < 0.60`!) |
| **3** | **4-Stage `RealComm-Aug` Engine + Unit Tests:** implement Hann-repeat (fix `np.resize`!), RMS-jitter, RIR/MUSAN, mobile IR, `ffmpeg`/`opus_demo`/real-`libopus`-PLC, `pywebrtc-audio` flag (off by default), RawBoost `algo=5`; save 12 sample WAVs + spectrograms for manual ear/eye check | `~3 min` | `aug_audit.png`, unit tests verifying `0` NaN/`None` returns (no `AASIST4` silent-skip bug!) |
| **4** | **Model Wrapper + LoRA Patch + 1-Step Grad Check:** load `AASIST4` (`config.layerdrop=0.0`, FP16 frozen base + FP32 LoRA `r=16` + full head + GC `use_reentrant=False` + `feature_projection` hook) and `DF_Arena_1B` (patch `x.unsqueeze(0)`) / `tropa-voice-mini`; **assert all trainable LoRA params receive finite non-zero grads on step 1!** | `~2 min` | Prints exact param counts, VRAM usage, DDP check |
| **5** | **DDP Training Loop (`torchrun --nproc_per_node=2`):** FP16 autocast + `GradScaler`, `eff_bs=32`, checkpoint every `500` steps to `/kaggle/working/ckpt/` (resume-safe!), save `dev` `C_llr` / worst-lang `minDCF` | `~60–110 min` per backbone | `ckpt_best.pt`, `learning_curves.csv`, `wall_clock.json` |
| **6** | **Multi-Window Inference + `max`/`mean` Eval:** `4.04 s` 50%-overlap Silero-VAD windows on `val`, `cal`, diagnostic benchmarks (`NISQA FOR+P501`, `dawn_chorus_en`, `SEA-Spoof`, `RealCommBench`, `RTCFake`, held-out `Indic`!) | `~15–25 min` | `eval_windows.parquet` (stores per-window logits + quality vector `q`) |
| **7** | **Nested-CV Non-Negative Quality-Aware Calibration & 3-Way Analysis:** fit `L-BFGS-B` affine + quality-conditioned LLR on `cal` ONLY; evaluate `C_llr`, `minDCF`, `actDCF`, `EER`, `BalAcc`, **Risk-Coverage / AURC**, speaker-grouped cluster bootstrap 95% CIs (`B=2000`), **confusion matrices per lang & condition** | `~3 min` | `policy_v2.json`, `risk_coverage.png`, `report_tables.md` |

---

## Chapter 9 — Detailed Experimental Roadmap (Ordered by Information Gain per GPU Hour)

*(Treat `IndicTTS`, `IndicSynth`+`Kathbath`, `dawn_chorus_en`, and `NISQA_TEST_FOR` as **known diagnostic benchmarks** from now on — never as your untouched blind test!)*

| Exp | Hypothesis | Controlled Variables | Dataset(s) | Est. Runtime (2×T4) | Primary Metric(s) | Success Criterion | Decision Rule |
|---|---|---|---|---:|---|---|---|
| **E0** *(0 GPU!)* | `IndicSynth` vs `Kathbath` + `IndicTTS` contain SR/RMS/silence shortcuts | 5-feature LR probe (`SR, RMS, dur, sil, BW`) before/after 16 kHz + RMS norm | Stage 2/3 manifests + `eval_data/` | **5 min CPU** | `probe_auc`, `audible_auc` | Post-norm `audible_auc < 0.60` | If `>0.60`, add RMS/EQ jitter + check corpus balance **before any training** |
| **E1** *(Tiny GPU)* | Pretrained `AASIST4` / `tropa-voice-mini` / `Ishiki-DF-0.5` differ sharply on `NISQA P501`, `dawn_chorus_en`, & `SEA-Spoof`; calibration fixes `~10 pp` on Exp B | Zero training; identical 4.04 s Hann-window eval + oracle threshold sweep | `NISQA FOR+P501` (32 real WA!), `dawn_chorus_en` (450), `InTheWild`, `SEA-Spoof` (if approved) | **~15–25 min** *(fits `58 min` left!)* | `C_llr`, `AUC`, `minDCF`, `FPR@col/dis` | Find best zero-shot base + quantify exact `cal` vs `rep` gap | Pick top 2–3 backbones (NC or MIT/Apache track) for E2–E5 |
| **E2** | Real-call **codec + PLC** aug (`AMR/EVS/Opus-PLC/Speex/G.711`) beats clean + `12k Opus` alone | Fix `AASIST4` frozen base + identical multi-corpus train data; vary aug: (a) clean+Opus12, (b) `AASIST4 C+W+R`, (c) `RealComm-Aug` 4-stage w/ `libopus` PLC | Same balanced 4-lang train (`~24k` orig) | **~1.5–2 h** (fast LoRA run) | `NISQA FOR+P501` FPR, `dawn_chorus` AUC, `RealComm`/`RTCFake` EER | `NISQA` low-BR/PLC FPR `< 25%` **and** `dawn_chorus` AUC `> 0.80` | Adopt winning aug pipeline for all subsequent runs; drop harmful transforms |
| **E3** | `pywebrtc-audio` NS/AGC & RawBoost `algo=5` help or hurt on real calls vs. clean | Toggle NS/AGC (`on/off`) & RawBoost (`on/off`) on top of E2 winner | Same + `IndicVoices` clean/noisy FPR | **~1.5 h** | `C_llr`, clean FPR, `RealComm`/`RTCFake` EER | `ΔEER < -1.0 pp` w/o clean FPR jump `> +1 pp` | Keep only components passing ablation (watch `Seo et al.` NS risk!) |
| **E4** | **LoRA `r=16`** beats frozen head (`Stage 2`) and matches/beats higher-cost unfreezing | Identical E2 data + aug: (a) frozen linear head, (b) last-4L FT, (c) LoRA `r=16` (`attn+ffn`) + head | Same | **~2–3 h** | `minDCF`, `C_llr`, worst-lang EER, `SEA-Spoof` unseen gen | `ΔAUC ≥ +0.05` or `ΔminDCF ≥ -0.10` over frozen head | Standardize LoRA `r=16` across all backbones if win confirmed |
| **E5** | Second diverse SSL (`DF_Arena_1B` NC / `tropa-voice-mini` Apache / `Ishiki` MIT) reduces worst-generator error (`MiniMax` vs `11Labs`) | Train #2 & #3 w/ E2–E4 winning recipe; compute pairwise error κ | Same + `SEA-Spoof` per-gen + `MSS` HI | **~2–3 h** / model | Pairwise κ, worst-gen FNR, ensemble `minDCF` | Ensemble beats best single model on cluster-bootstrap 95% CI | Drop any model adding `< 0.5 pp` gain or `κ > 0.85` redundancy |
| **E6** | **Multi-window (`4.04 s`, 50% stride) + `max`/dual pooling** improves `>4 s` & partial-spoof clips w/o blowing up BPCER | Fixed E5 checkpoints; sweep 1-win center vs `mean` vs `top-2` vs `max` vs VAD-gated | `dawn_chorus`, `PartialSpoof`, Ch. 11 WA (short+long) | **~20 min** (inference) | BPCER/FPR, partial-spoof TPR, AURC | Partial TPR `+20 pp`, genuine FPR Δ `< +1 pp` | Never use majority vote (`arXiv:2612.15384`!) |
| **E7** | **Quality-aware L-BFGS-B LLR + 3-way Bayes** cuts low-BR/PLC false accusations without hiding fakes | Disjoint `cal` split, nested spk-grouped CV for `λ_q`, compare global vs quality-aware | `NISQA FOR+P501`, `RealComm`/`RTCFake`, **Ch. 11 WA** | **~5 min CPU** | `C_llr`, `actDCF`, **AURC**, FPR @ 85–95% coverage | Cuts degraded genuine FPR by `≥50%` at `≥80%` coverage | Keep `q` features only if nested-CV `C_llr` beats global affine! |
| **E8** | **Optional:** `PCL` loss (on real/sim clean+degraded pairs), `VeriSpoof-Plus` patched FP16/NF4, `A⊕T` domain-gated LoRA | Compare vs. plain CE E4/E5 winner | Paired `RTCFake`/`RealComm`/Ch. 11 WA | **~3–6 h** (Plan C) | Worst-channel & unseen-lang `minDCF` | Must beat E5/E7 on paired bootstrap 95% CI | Abandon if plain CE + E7 ties (remember 113-run `2610.00539` negative study!) |

---

## Chapter 10 — Hardware & Two-T4 Kaggle Execution Plans (A / B / C)

- **Verified Live Kaggle Quota (`praneethkumar2010`, checked 2026-12-31):** **`58.0 min` remaining** (`104,518.9 s / 108,000 s` used; resets **`2027-01-02T00:00:00Z`** = ~48 h from audit!).
- **Measured 2×T4 FP32 Reference Throughput (`BATCH=4/GPU`, `14.6 GiB` usable VRAM each):** `MMS-300M` **`1.60 GB`**, `26.6 views/s` (`8.7m / 14.4k`) · `AASIST4` **`2.60 GB`**, `13.9 views/s` (`17.1m / 14.4k`; **FP16 ~3× faster!**) · `DF_Arena_1B` **`5.34 GB`**, `8.3 views/s` (`28.0m / 14.4k`).
- **Two-T4 Utilization Rule:** Two `16 GB` T4s are **NOT** a single `32 GB` GPU. Use **`torchrun --nproc_per_node=2` DDP** when training one large model (`eff_bs = 4 × 2 × 4 = 32` with FP16 + GC `use_reentrant=False`, `~2.3–6.5 GiB`/GPU!), **OR** run **two independent jobs** (e.g., `tropa-voice-mini` on GPU 0, `Ishiki-DF-0.5` on GPU 1) when sweeping checkpoints/seeds! Pre-fetch, dedup, and pre-compute/cache `SeamlessM4T` mel features or augmented shards in a **CPU preparation notebook** (Kaggle CPU quota is separate and free!).

| Plan | Budget | Scope / Architecture | Dataset & Downloads | CPU Prep | GPU Time | Peak VRAM / T4 | Storage | Checkpoints & Key Risk |
|---|---|---|---|---:|---:|---:|---:|---|
| **Plan A0** *(Use remaining `58 min` today!)* | **`~30–45 min`** | **E0 + E1 Diagnostics ONLY** (`NISQA FOR+P501`, `dawn_chorus`, `InTheWild`, pretrained `AASIST4` + `tropa-voice-mini` + `Ishiki` + `Stage 2`!) | `~1 GB` selective downloads (HTTP byte-range `NISQA P501`!) | `~10 min` | `~25–35 min` | `2.6–5.3 GiB` | `<3 GB` | Zero wasted quota; gives immediate `NISQA` + `tropa`/`Ishiki` answer before reset! |
| **Plan A** *(Fast Improvement)* | **`1–2 GPU h`** | **LoRA `r=16` on `AASIST4` only** (1 seed) + E2 4-stage aug + multi-window + non-neg affine LLR | `IndicTTS TR` + `IndicVoices`/`Svarah`/`VAANI` sample (`12k` BF) + `IndicSynth` HI/TA/TE (`12k` SP, Kathbath TR spks) + `MSS HI` (`4k`) + `MUSAN` + `SLR28` + `ACE mobile` (`~15–20 GB`) | `~40 min` | **`~1.5–1.8 h`** | **`~3.4 GiB`** (GC!) | `~25 GB` | Single-model risk (no ensemble diversity yet); huge leap over frozen Stage 2! |
| **Plan B** *(**RECOMMENDED** 6-h Sprint)* | **`~6 GPU h`** (2×T4 post-reset) | **Dual-Backbone LoRA Ensemble** (`AASIST4` + `DF_Arena_1B` [NC] **OR** `W2V-BERT 2.0` + `tropa-voice-mini` [Apache/MIT]) + 2 seeds + E2/E4 + multi-window + E7 quality-aware 3-way cal | **Balanced `~36k` orig** (`9k`/lang): `IndicVoices`/`VAANI`/`Svarah`/`GramVaani`/`RESPIN` BF + `IndicSynth` + `LRLspoof` HI/TE tars + `MLAAD v12` EN/HI/TA + `MSS HI` + `IndicTTS TR` + `CodecFake+` + `ASV5` *(+ `SEA-Spoof` if approved!)* + `MUSAN`/`SLR28`/`ACE mobile`/`DAPS` | `~60–90 min` (1–2 CPU notebooks -> private Kaggle dataset!) | **0.4 h** E1 · **2.0 h** `AASIST4`-LoRA · **2.5 h** `DF_Arena_1B`-LoRA · **0.6 h** multi-win eval · **0.5 h** buffer/cal = **`6.0 h`** | **`3.2–4.7 GiB`** (GC!) | `~45–60 GB` (stream/delete tars!) | Save every `500` steps to `/kaggle/working/`; resume-safe. **Risk:** download timeouts on HuggingFace — pin via private Kaggle Dataset from CPU prep! |
| **Plan C** *(Max Accuracy Multi-Session)* | **`3–5 × 6 h`** (`18–30 GPU h`) | **Full E2–E8 Roadmap:** 3-backbone LoRA (3 seeds ea) + `SEA-Spoof` + `RealCommBench` + `RTCFake` + `VeriSpoof-Plus` (patched FP16/NF4) + `PCL` / `A⊕T` gated LoRA ablations + full Ch. 11 blind eval | Full `SEA-Spoof` (`81.5 GB`), `RealCommBench` (`9.2 GB`), `RTCFake` (subset), `MLAAD v12` EN/HI/TA, `LRLspoof` HI/TE, `IndicSynth` HI/TA/TE, `ReplayDF`, `DNS-5` | `3–4` CPU notebooks | `18–30 h` across sessions | `2.9–8.1 GiB` | `~100–150 GB` staged | Requires gated approvals (`SEA-Spoof`, `RealComm`, `RTCFake`, `IndieFake`) + Ch. 11 real WA data! |

---

## Chapter 11 — Independent Real-World Four-Language WhatsApp Evaluation Protocol & Consent-Based SOP

### 11.1 Why Public Datasets Are Insufficient
No public corpus has **matched genuine + synthetic speech** passed through **real WhatsApp** in **EN, HI, TA, and TE**. Therefore, `RealCommBench` + `RTCFake` + `NISQA FOR+P501` + `SEA-Spoof` + `IndieFake` can **stress-test components**, but **only a small, clean, consent-based real WhatsApp capture can prove production WhatsApp accuracy across your four languages!**

### 11.2 Statistically Justified Sample Sizes (Per Language & Per Route!)

| Target Metric / Accuracy | `n = 80` (95% Wilson HW) | `n = 200` (HW) | `n = 400` (HW) | `n = 1,000` (HW) | Zero-Error Exact 95% 1-Sided Upper (Bonferroni ×4 langs) |
|---|---:|---:|---:|---:|---|
| **`90%`** | `±6.6%` | `±4.2%` | `±2.9%` | `±1.9%` | `n=80` (0 err): `3.7%` (`5.3%` ×4) |
| **`95%`** | `±4.8%` | `±3.0%` | `±2.1%` | `±1.4%` | `n=200` (0 err): `1.5%` (`2.2%` ×4) |
| **`98%`** | `±3.1%` | `±1.9%` | `±1.4%` | `±0.9%` | `n=400` (0 err): `0.75%` (`1.1%` ×4) |
| **`99%`** | `±2.2%` | `±1.4%` | `±1.0%` | `±0.6%` | `n=1,000` (0 err): `0.30%` (`0.44%` ×4) |

- **Speaker-Clustering Inflation (Kish DEFF = `1 + (m − 1) · ICC`):** If each speaker records `m = 10` clips and within-speaker correlation is `ICC = 0.15`, `DEFF = 2.35` → `400` clips behaves like only **`~170` independent clips!** Prioritize **more unique speakers** over repeating many clips from 2–3 friends!
- **Low-Prevalence Scam Warning (Bayes PPV):** Even at `TPR = 95%` and **`FPR = 1%`**, if only **`1%`** of incoming WhatsApp messages are real deepfakes, **PPV = `49%`** (more than half of alerts are false alarms!). At `FPR = 5%`, PPV crashes to **`16%`!** That is why **consumer-facing phrasing must say "Suspicious — verify via callback" (never "Confirmed fake!")** and **low-BR/PLC calls must use `Inconclusive`!**

### 11.3 Three Practical Collection Tiers

| Tier | Speakers (Total, 4 langs) | Genuine / Synth Originals | Transmitted Variants | Est. Duration | Storage | Est. Time & Cost | Precision / Role |
|---|---:|---:|---:|---:|---:|---|---|
| **1. Minimum Viable Research (MVR)** | `32` (`8`/lang, 4M/4F) | `160` BF / `160` SP (`40`/lang/cls) | ×4 key routes (`orig`, `PTT`, `fwd`, `live WA call`) = **`1,280` clips** | `~2.1 h` | `~0.5 GB` | `1 weekend`, **\$0–\$20** (API credits) | Catches catastrophic gaps (`±10%` cluster-adjusted per lang/route); **great first check!** |
| **2. Strong Independent Validation** | `80` (`20`/lang, 10M/10F) | `400` BF / `400` SP (`100`/lang/cls) | ×6 routes (+`attachment`, `loudspeaker replay`) = **`4,800` clips** | `~8 h` | `~2 GB` | `2–3 wks`, **\$50–\$150** | `±4–5%` per lang, detects unseen-gen drops (`Indic-Speak`, `Sarvam`, `11Labs v3`!) |
| **3. Production-Grade Blind Eval** | `160+` (`40+`/lang, varied age/accent/devices) | `1,600` BF / `1,600` SP (`400`/lang/cls) | ×8 routes (+`doc`, `2-gen re-upload`) = **`25,600` clips** | `~42 h` | `~10 GB` | `6–8 wks`, paid consented study | `±2–3%` per lang × route, supports `FPR ≤ 2%` claims w/ tight CIs |

### 11.4 Copy-Pasteable Consent-Based WhatsApp Collection SOP (Zero Private Chats!)
1. **Informed Consent & Legal Compliance (India DPDP Act 2023):** Written consent form stating purpose (anti-scam research), non-public/retention cap (delete raw voice on withdrawal; **no voice cloning of any volunteer without separate explicit opt-in**!), anonymized `speaker_id` (`SPK_HI_001`). **For synthetic fakes:** use **only** licensed API voices (`Sarvam`, `ElevenLabs v3`, `Cartesia`) or open models (`Indic-Speak`, `IndicF5`, `Indic-Parler-TTS`, `Svara-TTS`, `Chatterbox v3` HI) — **hold out ≥2 generators untouched from training!**
2. **Script Categories (Balanced Across Both Classes — Identical Text Pool!):** (a) Urgent/emergency scam-like read (`30%`, adapted from `icfd-31k` / benign emergency templates, clearly fictional!), (b) Everyday conversational/spontaneous (`30%`), (c) Code-switched Hinglish/Tanglish/Tenglish (`20%`), (d) Short `1.5–2.5 s` + long `10–20 s` prompts (`20%`, incl. silence/pauses).
3. **Devices & Environments:** ≥1 budget Android (`VOICE_COMMUNICATION` aggressive NS), ≥1 mid/flagship Android, ≥1 iPhone (`VoiceProcessingIO`); quiet indoor (`>25 dB`), fan/home (`10–20 dB`), street/traffic (`0–10 dB`).
4. **Matched 8-Route Protocol (**CRITICAL: pass BOTH Genuine & Synthetic through identical physical routes!**):**
   - `R0_orig`: raw 16/48 kHz WAV/FLAC reference (control)
   - `R1_ptt`: record live / play via clean monitor at fixed `20 cm` into WA PTT mic (both BF & SP!)
   - `R2_fwd_native`: native in-app forward (verify SHA-256 vs `R1_ptt` — confirms E2EE pass-through!)
   - `R3_reupload_attach`: export `R1_ptt` → Share Sheet / attach as Audio (tests real transcode!)
   - `R4_doc`: send `R0_orig` as Document (verify SHA-256 byte-identity!)
   - `R5_wa_call_good` & `R6_wa_call_degraded`: live WA call (good Wi-Fi + throttled `4G`/indoor weak-signal + `30–60 s` capture on receiving device; record `Android` & `iOS`!)
   - `R7_speaker_replay`: `R0_orig` played from laptop/BT speaker → second phone PTT at `30–50 cm`!
5. **Exact `whatsapp_manifest.csv` Schema:**
   `clip_id,parent_id,speaker_id,lang,is_code_switched,class_label,generator_family,generator_version,script_category,duration_s,device_send,os_send,device_recv,os_recv,route_id,env_noise_cat,wa_app_version,capture_date,file_path,file_sha256,pcm_sha256,opus_input_sr,opus_vendor_tag,opus_toc_code,consent_id`
6. **Mandatory Integrity Check:** Compute `file_sha256` & decoded `pcm_sha256`, verify `R4_doc == R0_orig` (`file_sha256`), inspect `opusinfo` on `R1_ptt` vs `R2_fwd_native` vs `R3_reupload_attach` (finally resolving Android vs iOS `OpusTags`/`code 3` empirically!), and **lock the manifest read-only as `BLIND_TEST`!**

---

## Chapter 12 — Risks, Limitations & Unresolved Problems

1. **Irreversible Information Loss (Honest Ceiling — Q32 & Q33):** On severe narrowband/low-bitrate MLow/Opus calls (`MOS < 1.5`, heavy packet loss `>15–20%`, loud babble `< 0 dB` SNR, `< 1.0 s` speech), high-frequency vocoder phase, breathy glottal murmurs, and fine spectral texture are **physically destroyed**. Reliable `>95%` detection may be **fundamentally impossible** under those extremes — even `RealComm v2`'s best adapted system (`A⊕T`) achieves **`10.37%` EER** (not `1%`!), and zero-shot SOTA hits **`38–48%`!** Any claim of *"99.9% on real WhatsApp calls"* is scientifically unsupported. **Realistic evidence-backed targets (Grade C/D):**
   - Clean / PTT voice notes (matched train, EN/HI/TA/TE): **`~85–95%` BalAcc** (unseen gens lower: `~75–90%`, watch Telugu & ElevenLabs/MiniMax!)
   - Real VoIP / cellular calls (`LtM` / good connection): **`~80–90%` BalAcc** (with LoRA + `RealComm-Aug`!)
   - Degraded `OtA` speakerphone / severe low-BR / PLC calls: **`~65–82%` BalAcc** at 100% coverage → **must use `Inconclusive` abstention** for consumer safety!
2. **Closed-Source `MLow` Drift:** Meta evolves MLow (and optional neural post-filters) silently over time. Unseen codec updates can shift score distributions overnight — requiring **periodic drift monitoring** on fresh consented live-call sentinels!
3. **Unseen 2026–2027 Generators:** Open-set TTS/VC evolves faster than datasets (`OpenAI 13.8%`, `ElevenLabs 9.5–35%`, `MiniMax 57–60%` on `DF_Arena_1B`!). Even strong ensembles have blind spots; **never claim immunity to unknown cloners.**
4. **False Accusations & Harm Asymmetry:** A false positive on a genuine family emergency message breaks trust (and risks ignoring real danger). Low scam base rates crash PPV. Mitigation: **3-way `Inconclusive` verdict + calm non-accusatory wording + always recommend independent out-of-band verification (call back on a known number / family codeword!).**
5. **Licensing Risk (NC vs. Commercial):** **`AASIST4`, `DF_Arena_1B`, `MMS-300M`, `VeriSpoof-Plus`, `SEA-Spoof`, `IndicSynth`, `LRLspoof`, `MLAAD v12`, `SAS-CF`, `NISQA` weights, `RealCommBench`, `RTCFake`, `WHAM!`** are **all Non-Commercial (`CC BY-NC` / Custom NC)!** If WhatsApp Panic Shield ever launches commercially/monetized, **you MUST switch to the Apache-2.0 / MIT / CC BY 4.0 track** (`w2v-bert-2.0` MIT + `tropa-voice-mini` Apache-2.0 + `Ishiki-DF-0.5` MIT + `IndicTTS-DF-Challenge` CC BY 4.0 + `CodecFake+` MIT + `ASVspoof 5` ODC-By + `SpeechFake` CC BY 4.0 + `IndicVoices`/`VAANI`/`Svarah`/`RESPIN` CC BY 4.0!).
6. **Privacy & Security:** Process user voice notes transiently in `/dev/shm` (already implemented cleanly in `preprocessor.py`!), zero persistent logging of raw audio, explicit consent + DPDP Act compliance on any evaluation dataset.
7. **Unresolved Technical Gaps:** Exact modern Android vs iOS `.opus` `OpusHead`/`OpusTags` bytes (empirical test needed); Telugu scarcity in `SEA-Spoof`/`MLAAD v12`/`SAS-CF`/`MSS` (only `IndicSynth`, `LRLspoof`, `IndicTTS`, `satwc-reddy`, and custom `Indic-Speak`/`ElevenLabs v3`/`Sarvam` fill TE!); `VeriSpoof-Plus` HI/TA/TE performance & T4 FP16 overflow check; phoneme-level Indic error attribution; `MSS` CBMI 2025 baseline EERs & `SAS-CF` gated details.

---

## Chapter 13 — Final Prioritized Action Plan

1. **Do Immediately (Today — `0` to `45 min` GPU, fits remaining `58 min` Kaggle quota):**
   - Run **E0** locally/CPU (5-feature shortcut probe on Stage 2/3 manifest) and **E1 (`Plan A0`)** scoring `NISQA_TEST_FOR` + **`NISQA_TEST_P501` (12 extra real WA!)** + `dawn_chorus_en` + `InTheWild` with **`AASIST4`**, **`tropa-voice-mini`**, and **`Ishiki-DF-0.5`**.
   - **Submit gated access requests in parallel TODAY** (takes 2–5 days to approve!): [`SEA-Spoof`](https://huggingface.co/datasets/Jack-ppkdczgx/SEA-Spoof), [`RealCommBench`](https://huggingface.co/datasets/wli3221134/RealComm), [`RTCFake` / ICASSP 2027 RTC-SDD](https://junxue.tech/rtc-sdd-challenge/), [`SAS-CF`](https://huggingface.co/datasets/ggirishg/SAS-CF), [`IndieFake`](https://indie-fake-dataset.netlify.app/), [`Deepfake-Eval-2024`](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024) (eval-only!), [`bodhan-ai/indic-speak`](https://huggingface.co/bodhan-ai/indic-speak).
   - **Decide NC Research Track vs. Commercial MIT/Apache Track** before investing 6 h of training!
2. **Test First (Week 1 — After `2027-01-02` Quota Reset):**
   - Build CPU prep notebook: fetch balanced `EN/HI/TA/TE` BF (`IndicVoices`, `VAANI`, `Svarah`, `Gram Vaani`, `RESPIN`, `Kathbath TR`), SP (`IndicSynth` HI/TA/TE matched w/ Kathbath TR, `LRLspoof` HI/TE tars, `MLAAD v12` EN/HI/TA, `MSS HI`, `IndicTTS TR`, `CodecFake+`, `ASV5`), run **Chromaprint + ECAPA + `rapidfuzz` dedup**, save as private Kaggle Dataset.
   - Capture **Tier 1 MVR consent-based WhatsApp set** (32 speakers, `1,280` clips, `~1 weekend`) + inspect `opusinfo` on `R1_ptt` vs `R2_fwd_native` vs `R3_reupload_attach`!
   - Run **Plan B (6-hour 2×T4 sprint)** with `stage4_diagnostic_and_lora_kaggle.ipynb` (`LoRA r=16`, `layerdrop=0.0`, FP16 + GC, 4-stage `RealComm-Aug` w/ `libopus` PLC, non-neg quality-aware LLR + 3-way Bayes verdict).
3. **Reuse Directly:** Stage 2/3 Hugging Face download pinning/SHA checks, `DF_Arena_1B` batched `backbone.py` patch, `MMS` fairseq→HF `rename()` (`strict=True`), `preprocessor.py` `/dev/shm` safe container decoding (replace L1296 `np.clip` w/ soft headroom scaling!).
4. **Download First (Highest ROI/GB):** `NISQA_TEST_FOR` + `P501` (range-extract, MBs!), `ACE 3-ch mobile` (`1.59 GB`), `RIRS_NOISES` (`1.3 GB`), `Gram Vaani TR 100h` (`1.9 GiB`), `Svarah` (`~1–2 GB`), `satwc-reddy` (`3.1 GB`), `RealCommBench` (`9.22 GB`), `ASVspoof 2021 LA` (`7.8 GB`), `MUSAN` (`11 GB`), `DAPS` (`16.1 GB`), `IndicTTS TR` (`18.3 GB`), `LRLspoof` HI/TE shards, `IndicSynth` HI/TA/TE subsets, `MLAAD v12` EN/HI/TA folders.
5. **Avoid Completely:** `prachii18088/Audiodeepfakedataset` (1.05 TB, empty/unknown), `IlyasDaoud/real-or-clone-data` (empty + leaks), `FLEURS` eval w/ `MMS-300M`, `IndicVoices-R` as clean BF, `INDICA` as BF/SP, `SLSforASVspoof-2021-DF` upstream code (6 bugs + no license!), `np.resize` hard looping, speech enhancement before detection, majority-vote pooling, `np.flatnonzero(obj==max)[-1]` tie-breaking, and `bfloat16` on T4!
6. **Reserve Expensive GPU (`Plan C`) Until After E0–E4 Pass:** `VeriSpoof-Plus` NF4/FP16 experiments, `PCL` loss ablation, `A⊕T` gated LoRA, multi-seed 3-model sweeps. **Abandon** `PCL`/`OC-Softmax`/`A⊕T`/`VeriSpoof-Plus` if they fail to beat plain-CE LoRA + E7 calibration on paired cluster-bootstrap 95% CIs!
7. **Production Swap Only After Blind Pass:** Replace `AASIST-L` ONNX + hard Gate 2 in `backend/app/services/explainability.py` only after Stage 4 clears your untouched Ch. 11 blind WhatsApp test!

---

## All 35 Explicit Questions — Direct, Evidence-Backed Answers

| # | Question | Direct Answer (With Exact Numbers & Evidence Grade) |
|---:|---|---|
| **1** | Why did `~99.7%` collapse on real calls? | Three compounding causes: (a) frozen backbones (`0.000055%–0.000646%` trainable) on narrow 10-shard `IndicTTS` (TA = 1 speaker `TAM_F`), (b) unmodeled real-call codec starvation (`col`) + PLC discontinuity (`dis`) + `OtA` acoustic replay, and (c) overly strict tied `policy.json` cutoff (`+0.46127`, neutral `[0,0,0] → -0.4325`). `[Grade A]` |
| **2** | Is the current model learning dataset shortcuts? | **Yes — guaranteed in training & Exp A:** Stage 2 splits share the same ~7 voices (TA = 1F `TAM_F`, 20/17/2/0 paired texts), and `DeepTrace-Bench` proves `IndicSynth` has `probe_auc = 1.0000` (`24 vs 44.1 kHz`) and `audible_auc = 0.787–0.909` (`rms_db`). `[Grade A]` |
| **3** | Are Exp A multilingual results inflated? | **Yes, severely for HI/TA/TE:** `Kathbath` (`1` unknown spk group) vs `IndicSynth` (`48/80/42` groups) suffers exact SR & RMS shortcuts (`3.8–7.6 dB`!). EN `InTheWild` (`98.75%`) was speaker-matched, so EN is far more credible than HI/TA/TE `100%`. `[Grade A]` |
| **4** | Why does simulated `12 kbps` Opus fail to match real calls? | FFmpeg `libopus -b:a 12k` has zero packet loss, zero PLC, zero jitter buffer, zero DTX, zero Meta MLow CELP switching, zero AMR/EVS/GSM filtering, zero room/speaker/mic IR (`1–2 kHz` midband loss!), zero AEC/NS/AGC, and zero bg speech. `[Grade A]` |
| **5** | Are WA voice notes fundamentally different from WA calls? | **Yes.** Native PTT voice notes run Ogg/Opus SILK over reliable TCP/HTTPS (no PLC, no MLow, no jitter-buffer warp). Live calls run SRTP w/ MLow/Opus dynamic starvation + PLC + real-time AEC/NS/AGC. `NISQA` `11/12` FPs were **call-only** `col`/`dis` failures! `[Grade A]` |
| **6** | Which real-world conditions are most destructive? | **`NISQA` CSV proves:** (1) Codec coloration starvation (`col ≤ 2.5`) + discontinuity/PLC (`dis ≤ 2.8`) → **`11/12 (91.7%)` FPR** (vs **`0/4`** for `5 dB` pure noise!); (2) `OtA` speakerphone/handset replay (`RealComm v2`: `41–45%` EER vs `LtM 16–24%`); (3) unseen commercial cloners (`MiniMax`, `11Labs`, `OpenAI`). `[Grade A]` |
| **7** | Which of the 3 existing models is most promising? | **`AASIST4`** (`2.72%` Arena #1, `W2V-BERT 2.0` MIT base, `0–4.2%` EN/HI/TE base Opus12 FPR vs `48–87%` on `MMS`/`DF_Arena`!). Note `DF_Arena_1B` beat it on Stage 2 test *only* because `AASIST4`'s 322-param head overfit! `[Grade A]` |
| **8** | Which existing model should be replaced? | **NC track:** keep `AASIST4` + `DF_Arena_1B`; make `MMS-300M` conditional (strong on `SEA-Spoof` MiniMax/4o-mini `0.03–0.12%`, weak on Opus12 & 11Labs `33–35%`). **Commercial track:** replace ALL 3 NC checkpoints with `W2V-BERT 2.0` (MIT) + **`tropa-voice-mini`** (Apache-2.0) + **`Ishiki-DF-0.5`** (MIT)! `[Grade A/B]` |
| **9** | Should we retain frozen backbones? | **No.** Frozen heads (`0.000055%–0.000646%`) cannot undo real-call/codec/generator representation collapse (`RealComm v2`: LoRA + data slashes RCB `37.9→20.7%`; `A⊕T` → `10.4%`). `[Grade A]` |
| **10** | Partial FT vs full FT vs LoRA? | **LoRA `r=16` (`attn+ffn`) + trainable head/layer-weights!** Full FT of `1.15B` `DF_Arena_1B` on `2×T4` risks OOM/overfitting/forgetting; LoRA fits in **`2.3–5.9 GiB`** w/ GC and preserves generalization (`VeriSpoof` DoRA & `RealComm` LoRA proven!). `[Grade A/B]` |
| **11** | Which datasets should we add first? | **BF:** `IndicVoices`, `VAANI`, `Svarah`, `Gram Vaani` (1.9 GiB!), `RESPIN`, `Kathbath TR`. **SP:** `SEA-Spoof` (request now!), `IndicSynth` (HI/TA/TE), `LRLspoof` (HI/TE tars), `MLAAD v12` (EN/HI/TA), `MSS HI` (Kaggle!), `CodecFake+`, `ASV5`. **Aug:** `ACE mobile` (1.59 GB), `RIRS_NOISES`, `MUSAN`, `DAPS`. `[Grade A/B]` |
| **12** | Which datasets have matched BF+SP through real channels? | **`RealCommBench`** (EN/ZH real cellular, 42 conds, gated), **`RTCFake`** (EN/ZH real **Telegram**/Zoom/5 apps, gated), and **`ASVspoof 2021 LA`** (EN PSTN/VoIP, old attacks). **None in HI/TA/TE!** `[Grade A]` |
| **13** | Best public dataset for actual WhatsApp detection? | **None exists with both BF+SP!** Best *genuine-only* real WA = **`NISQA_TEST_FOR` (20) + `NISQA_TEST_P501` (12) = 32 real WA clips** (EN only, FPR only!). Best *mixed* = `dawn_chorus_en` (16.5% WA, untagged). Best *messaging-app matched proxy* = **`RTCFake` (Telegram!)**. `[Grade A]` |
| **14** | Is meaningful 4-language WA eval possible using only public data? | **No.** Zero public WA deepfake corpora exist for HI, TA, TE, or Indian-EN. `[Grade A]` |
| **15** | Minimum additional original data to collect? | **Tier 1 MVR:** `32` consented speakers (`8`/lang), `160` BF + `160` SP × 4 routes = **`1,280` clips** (`~2.1 h`, `~0.5 GB`, 1 weekend). Better: **Tier 2** `80` speakers / `4,800` clips! `[Grade B]` |
| **16** | Which augmentations give strongest benefit? | **`AASIST4` Table 18 + `RealComm-Aug`:** **codec diversity** (`Opus 6–30k`, `AMR-NB/WB`, `EVS`, `Speex`, `G.711/722`, `MP3/AAC`), **real RIR + mobile mic IR**, **noise (`MUSAN`/`DNS-5`)**, **20 ms real `libopus` PLC/burst loss**, **waveform aug (`C+W+R`: `11.05→7.62%`!)**, and **RMS jitter**. `[Grade A]` |
| **17** | Which augmentations are likely to harm? | Aggressive **denoising/NS augmentation** (`Seo et al. 2026` — test `pywebrtc-audio` separately!), excessive **time-stretching/pitch shift** (`AASIST4`: `4.6–6.2%` EER hit), SpecAugment stacked on RawBoost (`C+R+S 10.39%`), and **class-asymmetric augmentation** (creates instant shortcuts!). `[Grade A/B]` |
| **18** | One multilingual model vs separate per-language models? | **One shared multilingual backbone** (language-balanced `25/25/25/25` sampling!) + optional **language-aware calibration** *only if* Tier 2 data proves systematic offset shift. Per-language models starve TA/TE data & break code-switching! `[Grade B]` |
| **19** | Best strategy for code-switched audio? | Single multilingual model trained with **`MSS` (`mss-hindi` EN/HI VC)** + `MUCS 104` (Hinglish BF) + **balanced 4-lang data** + overlapping multi-window scoring (prevents language-boundary misses). Test Tanglish/Tenglish explicitly in Ch. 11! `[Grade B/C]` |
| **20** | Should we use multiple inference windows? | **Yes — overlapping `4.04 s` windows (50% stride), VAD-gated** (`MMS-300M`: `4s→50s` `17.15→10.79%`; `AASIST4`: `RuASD-Hard 6.94→5.61%`, `LRL 1-SRR 0.089→0.038%`). Report **dual** `mean` + `max` anomaly flag (fixes `22.3%→98.8%` partial-spoof dilution); **never** majority vote! `[Grade A]` |
| **21** | Should we enhance noisy audio before detection? | **NO.** Denoising/BWE/super-res destroy forensic micro-artifacts and trigger fake alarms (`AUDDT`: **82%** enhanced real flagged fake; `Seo et al. 2026`: BF `66.3→34.1%`; `arXiv:2603.14767`: hurts at 20 dB). Feed **raw decoded PCM** only! `[Grade A]` |
| **22** | Can better calibration substantially improve the existing model? | **Moderately — NOT decisively.** Fixes `~10–14 pp` on `dawn_chorus_en` (`53.8% → ~67.5%` oracle) and cuts `NISQA` false accusations via `col/dis` abstention, but **cannot** create missing separation (`AUC=0.739` stays `0.739`!). `[Grade A]` |
| **23** | How much failure is threshold mismatch? | On `dawn_chorus_en`: **`~10–14 pp`** BalAcc (oracle `~67.5%` vs frozen `53.84%`) — ~30% of the gap to 100%, while **~70% (`~32.5 pp`) is representation/domain failure**! On `NISQA`, cutoff bias + codec panic interact (need raw Stage 3 logits — `validation.json` 403!). `[Grade A]` |
| **24** | What extra info separates calibration vs representation failure? | Raw **per-clip logits** (before thresholding) + `C_llr` vs `C_llr_min` decomposition (`C_llr_cal = C_llr − C_llr_min`), reliability diagrams, and `AUC` bucketed by `NISQA col/dis`, `f_95`, `WADA-SNR`, & channel tag! `[Grade A]` |
| **25** | How to minimize genuine-audio false alarms? | Train w/ diverse BF (`IndicVoices`/`VAANI`/`Svarah`/`GramVaani`/`RESPIN`) + codec/PLC aug + `col`/`dis` quality-conditioned LLR + **3-way `Inconclusive` gate** + cost ratio `C_fa > C_miss` + **never** break ties w/ `max` cutoff! `[Grade A]` |
| **26** | How to maximize detection of unseen voice cloners? | Diverse multi-family synthetic train (`IndicSynth`, `LRLspoof`, `MLAAD v12` 242 models, `SEA-Spoof` closed APIs, `MSS` VC, `CodecFake+`), **LoRA adaptation of strong SSL backbones** (don't overfit 1 generator!), and **≥2 genuinely diverse architectures** (`W2V-BERT 2.0` + `XLS-R`). `[Grade A/B]` |
| **27** | How to handle extremely low-quality audio? | Compute `f_95`, `WADA-SNR`, PLC step/dropout, `duration`, & optional `NISQA col/dis`. When quality enters the unreliable zone (`MOS < 2.0`, `col/dis < 2.5`, or heavy PLC), shrink LLR confidence toward prior and return **`Inconclusive — Poor Call Quality`**! `[Grade B]` |
| **28** | Should the app provide an inconclusive outcome? | **Yes — mandatory for consumer safety!** Use 3-way Bayes thresholds (`Likely Genuine` / `Likely Synthetic` / `Inconclusive`). Always publish **Risk-Coverage / AURC** so abstention isn't gamed! `[Grade A]` |
| **29** | Best ensemble architecture for deployment? | **Compact 2–3 diverse SSL ensemble** (`AASIST4-LoRA` + `DF_Arena_1B-LoRA` [+ conditional `MMS-300M`] for NC; `W2V-BERT-2.0-AASIST4` + `tropa-voice-mini` + `Ishiki-DF-0.5` for MIT/Apache) fused with **non-negative `L-BFGS-B` quality-conditioned affine LLR**. Complex gating/GBM stacking is **unjustified** without massive real-call `cal` data! `[Grade A/B]` |
| **30** | Best achievable solution in 6 h on 2×T4? | **Plan B (Ch. 10):** dual-backbone **LoRA `r=16`** (`AASIST4` + `DF_Arena_1B` or `W2V-BERT 2.0` + `tropa-voice-mini`), `~36k` balanced 4-lang corpus, 4-stage `RealComm-Aug` w/ `libopus` PLC, FP16+GC `DDP`, multi-window eval, & E7 quality-aware 3-way calibration. `[Grade A/B]` |
| **31** | Highest expected improvement per GPU hour? | **(1)** E0+E1 (`Plan A0`, 35 min), **(2)** adding **diverse Indic BF/SP + 4-stage codec/PLC aug + LoRA `r=16` on `AASIST4`** (`~2 h`!). Adding 4th/5th similar backbones or speculative aux losses yields far less! `[Grade A]` |
| **32** | What accuracy range is realistically supported? | **Cannot be guaranteed!** Evidence-supported ballpark after Stage 4: `~85–95%` clean/PTT, `~80–90%` good-connection VoIP/cellular, `~65–82%` degraded `OtA`/low-BR/PLC (higher w/ `Inconclusive` abstention!). **Unknown for real EN/HI/TA/TE WA until Ch. 11 runs.** `[Grade C/D]` |
| **33** | What conditions make reliable detection fundamentally impossible? | `< 0.5–1.0 s` speech, `MOS < 1.3` extreme packet loss/PLC (`>20%` loss), `< 0 dB` loud babble/music masking, severe dual-stage analog replay + clipping, or **human impersonation** (non-synthetic!). `[Grade A/B]` |
| **34** | What should our next Kaggle notebook implement? | **`tools/stage4_diagnostic_and_lora_kaggle.ipynb`** following the **exact 8-cell blueprint in §8.2** (start w/ Cell 0–1 on your remaining `58 min` quota!). `[Grade A]` |
| **35** | Which experiments must finish before expensive GPU training? | **(1)** E0 shortcut probe (`5 min` CPU), **(2)** E1 `NISQA P501` + `dawn_chorus` zero-shot baseline (`tropa`/`Ishiki`/`AASIST4`), **(3)** manual check of 12 augmented WAVs + 1-step LoRA grad/DDP check, **(4)** Chromaprint/ECAPA/fuzzy dedup, **(5)** deciding NC vs MIT/Apache track! `[Grade A]` |

---

## Chapter 14 — Complete Verified References

*(Every URL verified directly during this session; dropped unverified `arXiv:2103.00560` for OC-Softmax.)*

1. **AASIST4 (`arXiv:2612.23279v1`, Dec 2026)** — lab260. [Paper](https://arxiv.org/html/2612.23279) · [Code](https://github.com/lab260ai/AASIST4) · [Checkpoint](https://huggingface.co/lab260/AASIST4) · [Arena Toolkit](https://github.com/lab260ai/speech_spoof_bench) — *#1 Arena v4 (`2.72%`), Table 36 42 sources, `C+W+R` aug ablation, Telugu `62.6%` gap. Preprint, `CC BY-NC 4.0`.*
2. **VeriSpoof / VeriSpoof-Plus (`arXiv:2611.04634`, Nov 2026)** — Xiao et al. [PDF](https://arxiv.org/pdf/2611.04634) · [Code](https://github.com/swagshaw/verispoof) · [Checkpoint](https://huggingface.co/AustinXiao/VeriSpoof-Plus) — *2.85B reasoning + 0.16 s loc, #1 open `Speech-DF-Arena` (`2.14%`), bf16-hardcoded T4 blocker, no HI/TA/TE eval. Preprint, `CC BY-NC 4.0`.*
3. **RealComm v2 (`arXiv:2610.27459v2`, Dec 2026)** — AmphionTeam. [PDF](https://arxiv.org/pdf/2610.27459) · [Code](https://github.com/AmphionTeam/RealComm) · [Dataset](https://huggingface.co/datasets/wli3221134/RealComm) — *42 real cellular call conds, 35-cell gen matrix, `1–2 kHz` midband finding, `RealComm-Aug`, `A⊕T` (`37.9→10.4%`). Preprint, gated.*
4. **RTCFake (`arXiv:2604.23742`, ACL 2026 Findings)** & **ICASSP 2027 `RTC-SDD`** — JunXueTech. [Paper](https://arxiv.org/html/2604.23742) · [Dataset](https://huggingface.co/datasets/JunXueTech/RTCFake) · [Code](https://github.com/JunXue-tech/RTC-SDD) · [Challenge](https://junxue.tech/rtc-sdd-challenge/) — *~600 h 7 real RTC apps incl. Telegram, PCL formula. Peer-reviewed Findings, gated.*
5. **AntiDeepfake / MMS-300M (`arXiv:2506.21090v4`, 2025/2026)** — Yamagishi Lab, NII. [Paper](https://arxiv.org/abs/2506.21090) · [Code](https://github.com/nii-yamagishilab/AntiDeepfake) · [Checkpoint](https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake) — *56.4k h BF + 18.3k h SP, `FLEURS`/`FLEURS-R` overlap, `4s→50s` gain. `BSD-3` code / `CC BY-NC-SA 4.0` ckpt.*
6. **RAPTOR & DF_Arena_1B (`arXiv:2603.06164v1`, Mar 2026)** — Speech-Arena. [Paper](https://arxiv.org/abs/2603.06164) · [Checkpoint](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1) · [Arena](https://github.com/Speech-Arena/speech_df_arena) — *XLS-R-1B + 4L Conformer, TTA fragility, `LibriSeVoc` Disc. #8 leak flag. Custom NC.*
7. **SEA-Spoof (Interspeech 2026, pp. 777–781)** — Wu et al. DOI `10.21437/Interspeech.2026-3019` · [Dataset](https://huggingface.co/datasets/Jack-ppkdczgx/SEA-Spoof) — *`888.88 h` EN/HI/TA + SEA, 10 open + 4 closed (`11Labs`, `HeyGen`, `MiniMax`, `4o-mini-TTS`), utt-level split, gated NC.*
8. **IndicSynth (ACL 2025 Long Papers, pp. 22037–22060)** — Sharma, Ekbote & Gupta. [Dataset](https://huggingface.co/datasets/vdivyasharma/IndicSynth) · [Code](https://github.com/vdivyas/IndicSynth) — *~4,000 h HI/TA/TE spoof (Kathbath TR spks), SR/RMS shortcut warning. `CC BY-NC 4.0`.*
9. **LRLspoof (`arXiv:2603.02364v4`, Interspeech 2026)** — lab260. [Paper](https://arxiv.org/abs/2603.02364) · [Dataset](https://huggingface.co/datasets/lab260/LRLspoof) — *2,732 h, 66 langs (HI/TE, NO TA), fixed-TTS `59–88 pp` swing. `CC BY-NC 4.0`.*
10. **MLAAD v12 (`arXiv:2401.09512v12`, 8 Dec 2026)** — Müller et al. [Paper](https://arxiv.org/abs/2401.09512) · [Dataset](https://huggingface.co/datasets/mueller91/MLAAD) — *1,565.7 h, 242 TTS, 82 langs (HI 26.6 h, TA 16.0 h, NO TE). `CC BY-NC 4.0`.*
11. **Indic-CodecFake & SATYAM (`arXiv:2604.19949v1`, Apr 2026)** — Girish et al. [Paper](https://arxiv.org/abs/2604.19949) · [Site](https://helixometry.github.io/IndicFake) — *IndicSUPERB + 8 NACs; AASIST `10.1→40.3%`, Dravidian hardest (`TA 4.11%`, `TE 4.01%`).*
12. **IndieFake (`arXiv:2506.19014v2`, Jun 2025)** — Kumar, Verma & More. [Paper](https://arxiv.org/abs/2506.19014) · [Site](https://indie-fake-dataset.netlify.app/) — *27.17 h Indian-EN, 50 spks, `CC BY 4.0` gated.*
13. **MSS (IEEE CBMI 2025, pp. 1–7)** — Hamza et al. DOI [`10.1109/CBMI66578.2025.11339326`](https://doi.org/10.1109/CBMI66578.2025.11339326) · [Kaggle `mss-hindi`](https://www.kaggle.com/datasets/mssdataset/mss-hindi) — *Code-switched EN/HI/UR 5 VC systems.*
14. **Cross-Lingual & Multi-Accent Anti-Spoofing (`arXiv:2409.08346`, IEEE SLT 2024)** — Liu et al. [Paper](https://arxiv.org/abs/2409.08346) — *`+20.1%` EN→JA; multi-accent EN cuts Tamil `VC-CL3` EER `15.6–28.5%`.*
15. **AI4Bharat Indic-TTS (`arXiv:2211.09536`, ICASSP 2023)** & **Rasa (`arXiv:2407.14056`, Interspeech 2024)** — [Indic-TTS](https://arxiv.org/abs/2211.09536) · [Rasa](https://arxiv.org/abs/2407.14056) · [IndicTTS-DF-Challenge](https://huggingface.co/datasets/SherryT997/IndicTTS-Deepfake-Challenge-Data) — *Provenance of Stage 2 training shards (`TAM_F_*`, TE `0.77×` tempo scaling).*
16. **Key Negative & Audit Studies:** `Collapse, Not Invariance` ([`arXiv:2610.00539`](https://arxiv.org/abs/2610.00539), 113 runs) · Müller et al. *AAAI-27* ([`arXiv:2612.07089`](https://arxiv.org/abs/2612.07089), shortcuts & short clips) · TTA/AS-norm failure ([`arXiv:2606.21584`](https://arxiv.org/abs/2606.21584)) · Majority-vote BPCER ([`arXiv:2612.15384`](https://arxiv.org/abs/2612.15384)) · Denoising harm ([`arXiv:2603.14767`](https://arxiv.org/abs/2603.14767)) · Seo et al. (*Interspeech 2026*, NC harm) · Stanek et al. (*Interspeech 2026*, LR fusion correlation) · `Frontiers 2025` (Hive real WA failure).
17. **Benchmarks, Commercial-Safe Models & Calibration:** [DeepTrace-Bench](https://github.com/Colombo-HCI-Lab/deeptrace-bench) · [SpeechAntiSpoofingArena v4](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena) · [`tropa-voice-mini` (Apache-2.0)](https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small) · [`Ishiki-Deepfake-0.5` (MIT)](https://huggingface.co/ishiki-labs/ishiki-deepfake-0.5) · [ASVspoof 5 Eval Package](https://github.com/asvspoof-challenge/asvspoof5) · [NISQA Corpus (Zenodo `4728081`)](https://zenodo.org/records/4728081) · [Dawn Chorus](https://huggingface.co/datasets/ai-coustics/dawn_chorus_en) · Cumani, Ferrer, Nandwana, Lawson & McLaren (*IEEE/ACM TASLP 31:2204–2219, 2023*) · Ferrer, McLaren & Brümmer (*CSL 71:101258, 2022*) · Geifman & El-Yaniv (*NeurIPS 2017; ICML 2019*) · Zhang, Jiang & Duan (*IEEE SPL 2021*, OC-Softmax).
18. **WhatsApp, Meta MLow, Codecs & Telecom Standards:** [Meta MLow Engineering Blog (Jun 2024)](https://engineering.fb.com/2024/06/13/web/mlow-metas-low-bitrate-codec/) · [WhatsApp Cloud API Media Spec](https://developers.facebook.com/docs/whatsapp/cloud-api/reference/media) · `wacrg.org` MLow RE (`[4: Unverified]`) · Karpisek, Baggili & Breitinger (*Digital Investigation 15:110–118, 2015*) · IETF RFC 6716 (Opus) & RFC 7845 (Ogg Opus) · 3GPP TS 26.441 (EVS) & TS 26.171 (AMR-WB) · Fraunhofer IIS Airtel EVS 13.2 CA Press Release (2019) · [`xiph/opus`](https://github.com/xiph/opus) · [`pywebrtc-audio`](https://github.com/strands-labs/pywebrtc-audio) · [`silero-vad`](https://github.com/snakers4/silero-vad) · [`microsoft/DNS-Challenge`](https://github.com/microsoft/DNS-Challenge) · [`gabrielmittag/NISQA`](https://github.com/gabrielmittag/NISQA).
19. **Local Repo & Kaggle Artifacts Audited:** [`backend/app/services/explainability.py`](backend/app/services/explainability.py#L370-L376) · [`backend/app/services/preprocessor.py`](backend/app/services/preprocessor.py#L1296) · [`backend/app/api/v1/analyze.py`](backend/app/api/v1/analyze.py#L225-L240) · [`eval_data/diagnosis_results.json`](eval_data/diagnosis_results.json) · [`policy.json`](file://[session scratch artifact]) · [`stage2_prepare_cpu_kaggle.txt`](file://[session scratch artifact]) · [`stage2_voice_ensemble_kaggle.txt`](file://[session scratch artifact]).

---

## Final Decisive Recommendation (Answering Section 23)

If I personally had to build the most accurate, honest, and reliable real-world WhatsApp audio deepfake detector possible for **English, Hindi, Tamil, and Telugu** using **two Kaggle T4 GPUs, existing pretrained checkpoints, and publicly accessible datasets**:

1. **First (this week, 35 min of your remaining 58 min quota):** I would **NOT** launch a giant retraining job blind. I would run **E0** (the 5-feature shortcut probe on Stage 2/3) and **E1** (`NISQA_TEST_FOR` + the 12 un-tested real WhatsApp clips in **`NISQA_TEST_P501`** + `dawn_chorus_en` + `InTheWild`) across **`AASIST4`**, **`tropa-voice-mini` (Apache-2.0)**, and **`Ishiki-Deepfake-0.5` (MIT)**, while submitting gated applications for **`SEA-Spoof`**, **`RealCommBench`**, **`RTCFake`**, and **`IndieFake`** immediately.
2. **What I would actually build (after the `2027-01-02` quota reset, Plan B 6-hour 2×T4 sprint):**
   - **If non-commercial research:** a **2-backbone LoRA `r=16` ensemble** — **`lab260/AASIST4`** (`W2V-BERT 2.0` + ConvNeXt + 8×3 HS-GAL, `~3.2 GiB` peak/T4 w/ GC!) **+** **`DF_Arena_1B_V_1`** (`XLS-R-1B` + 4L Conformer patched for batching, `~4.7 GiB` peak/T4 w/ GC!) — keeping `MMS-300M` only if E1/SEA-Spoof proves it rescues `MiniMax`/`4o-mini` misses!
   - **If commercial-ready WhatsApp Panic Shield:** **`facebook/w2v-bert-2.0` (MIT) + clean AASIST4-style head** **+** **`tropa-voice-mini` (Apache-2.0)** **+** **`Ishiki-Deepfake-0.5` (MIT)** trained strictly on commercial-compatible data (`CC BY 4.0` / `MIT` / `ODC-By`).
   - **Training data:** A **strictly deduplicated (Chromaprint + ECAPA + `rapidfuzz`), speaker-disjoint, language-balanced (`25/25/25/25`) ~36k-original corpus** built from spontaneous Indic mobile/telephony genuine speech (`IndicVoices`, `VAANI`, `Svarah`, `Gram Vaani`, `RESPIN`, `Kathbath TR`) paired against diverse modern fakes (`IndicSynth` HI/TA/TE matched w/ Kathbath TR, `LRLspoof` HI/TE, `MLAAD v12` EN/HI/TA, `MSS` HI code-switch VC, `IndicTTS TR`, `CodecFake+`, `ASVspoof 5`, and `SEA-Spoof` once approved) — **never** `FLEURS`, **never** `IndicVoices-R` as clean BF, **never** `prachii18088`, and holding out **≥2 generator families** untouched!
   - **Training recipe:** **`config.layerdrop=0.0`**, FP16 frozen base + FP32 LoRA `r=16` (`attn+ffn`) + trainable head, `use_reentrant=False` gradient checkpointing, **plain unweighted CrossEntropy**, **Hann-crossfade** (killing `np.resize`!), **RMS jitter** (killing loudness shortcuts!), and a **4-stage `RealComm-Aug`-inspired pipeline** spanning real RIRs, `ACE 3-ch` mobile mic IRs/`DAPS`, `MUSAN`/`DNS-5`, **Opus `6–30k` w/ real `libopus` `NULL`-packet PLC**, **AMR-NB/WB**, **EVS `13.2/24.4`**, Speex, G.711/G.722, and multi-gen transcodes — **zero denoising/enhancement before the detector!**
   - **Inference & decision layer:** **Silero-VAD-gated `4.04 s` overlapping windows** (`mean` + `max` anomaly flag, never majority vote!), **non-negative `L-BFGS-B` quality-conditioned affine LLR fusion** (`f_95`, `WADA-SNR`, PLC step/dropout, `log(dur)`, optional `NISQA col/dis`), and a **3-way Bayes verdict** (`Likely Genuine` / `Likely Synthetic` / **`Inconclusive — Poor Call Quality / Too Short`**) so degraded real WhatsApp calls stop producing scary false alarms!
3. **How I would scientifically prove it works on genuinely unseen real-world WhatsApp audio:**
   - Before touching production, I would lock down a **consent-based Tier 1/2 real WhatsApp blind benchmark** (32–80 consented speakers across `en-IN`, `hi`, `ta`, `te`, **both genuine & unseen modern synthetic** — `Indic-Speak`, `Sarvam Bulbul v4 Flash`, `ElevenLabs v3` incl. Telugu, `Svara-TTS` — sent through **identical** real Android/iOS routes: `R0_orig`, `R1_ptt`, `R2_fwd_native`, `R3_reupload`, `R4_doc`, `R5/R6` good & degraded live WA calls, `R7` loudspeaker replay), report **speaker-grouped cluster-bootstrap 95% CIs** for `BalAcc`, `ROC-AUC`, `C_llr`, `minDCF`, `actDCF`, **worst-language / worst-channel / worst-generator** slices, and **Risk-Coverage / AURC** — and **refuse to swap out `AASIST-L` ONNX until it beats baselines honestly across every slice without hiding failures inside abstentions!**

---

## Appendix A — Exact Local Repo, `policy.json`, Shard, Diagnosis & `NISQA_TEST_P501` Data

### A.1 Verbatim `voice3_full/policy.json` (Downloaded from Private Kaggle Run `deep-fake` v1)

```json
{
  "winner": "stack",
  "inputs": [
    "mms_tuned",
    "arena_tuned",
    "aas_tuned"
  ],
  "cutoffs": {
    "mms_base": 4.315639019012451,
    "arena_base": 1.6966454982757568,
    "aas_base": 4.087895393371582,
    "mms_tuned": 0.2694413363933563,
    "arena_tuned": -0.12526512145996094,
    "aas_tuned": 0.7584743499755859,
    "average": -0.015202005616428836,
    "stack": 0.4612667459122055
  },
  "objective": {
    "mms_base": 0.8824235304074014,
    "arena_base": 0.8422448990997378,
    "aas_base": 0.9205527707543838,
    "mms_tuned": 0.9527590942913524,
    "arena_tuned": 0.975710160589193,
    "aas_tuned": 0.9512311141343399,
    "average": 0.9952322670064607,
    "stack": 0.9961186372476696
  },
  "mean": [
    -0.03103445518682252,
    0.6766210775205234,
    -0.007794921844479334
  ],
  "scale": [
    4.250807740673141,
    6.354118971730481,
    7.8750717919328235
  ],
  "coef": [
    2.09589158559438,
    2.6665815409576448,
    2.677189517411559
  ],
  "intercept": -0.16646841860278105,
  "fingerprint": "e02dd49dc3fb22c5d45e3aa27fb2b0fc32baa48c4a9f3a9995d4f49f209a1f44",
  "seeds": [
    42,
    43,
    44
  ],
  "quick": false,
  "window": 64600,
  "sample_rate": 16000,
  "rule": "spoof if margin > cutoff"
}
```

### A.2 Exact Local Production Diagnostic (`eval_data/diagnosis_results.json` — `AASIST-L` ONNX, `cutoff = 0.75`, 97 clips)

**AUROCs:**
```json
{
  "asv_spoof_vs_asv_bonafide": 0.9875,
  "asv_spoof_vs_indic_bonafide": 0.44583333333333336,
  "asv_spoof_vs_en_bonafide": 0.9728571428571429,
  "modern_ood_fake_vs_real": 0.25333333333333335
}
```

**Baseline Summaries:**

| Subset | `n` | `mean p_spoof` | `rate@0.75` | 95% Wilson CI | `median logit_diff` |
|---|---:|---:|---:|---|---:|
| `indic_all` | 12 | 0.9353 | 0.917 | `[0.646, 0.985]` | 7.466 |
| `indic_hi` | 4 | 0.9971 | 1.000 | `[0.510, 1.000]` | 8.806 |
| `indic_ta` | 4 | 0.8114 | 0.750 | `[0.301, 0.954]` | 10.000 |
| `indic_te` | 4 | 0.9973 | 1.000 | `[0.510, 1.000]` | 7.150 |
| `indic_44k1_48k_only` | 11 | 0.9303 | 0.909 | `[0.623, 0.984]` | 8.278 |
| `indic_16k_native_only` | 1 | 0.9905 | 1.000 | `[0.207, 1.000]` | 4.643 |
| `english_librispeech` | 10 | 0.4152 | 0.100 | `[0.018, 0.404]` | -0.501 |
| `english_repo_benchmark` | 5 | 0.0079 | 0.000 | `[0.000, 0.434]` | -6.115 |
| `asvspoof_bonafide` | 20 | 0.0999 | 0.000 | `[0.000, 0.161]` | -11.799 |
| `english_bonafide_all` | 35 | 0.1768 | 0.029 | `[0.005, 0.145]` | -5.801 |
| `asvspoof_spoof (TPR)` | 20 | 0.9119 | 0.900 | `[0.699, 0.972]` | 6.207 |
| `modern_ood_real` | 15 | 0.9247 | 0.933 | `[0.702, 0.988]` | 6.573 |
| `modern_ood_fake (TPR)` | 15 | 0.8593 | 0.800 | `[0.548, 0.930]` | 3.789 |

**All 21 Single-Factor Indic Interventions (`factor_ranking_indic_single_factor`):**

| Hyp | Factor | `n` | `Δp_spoof` | 95% Boot CI | `Δrate@0.75` | Flip B/S | Wilcoxon `p` |
|---|---|---:|---:|---|---:|---|---:|
| H2 | `duration_crop_loop:2.5s` | 12 | `-0.0850` | `[-0.2492, -0.0007]` | `-0.083` | 1/0 | 0.1514 |
| H2 | `duration_crop_loop:4.0s` | 12 | `-0.0667` | `[-0.2268, +0.0268]` | `-0.083` | 1/0 | 0.9097 |
| H3 | `peak_norm_-1dBFS` | 12 | `+0.0619` | `[+0.0004, +0.1836]` | `+0.083` | 0/1 | 0.004883 |
| H3 | `peak_norm_-3dBFS` | 12 | `+0.0588` | `[+0.0002, +0.1749]` | `+0.083` | 0/1 | 0.04248 |
| H3 | `rms_match_asv_med` | 12 | `+0.0586` | `[+0.0003, +0.1741]` | `+0.083` | 0/1 | 0.04248 |
| H3 | `rms_norm_0.10` | 12 | `+0.0564` | `[+0.0005, +0.1671]` | `+0.083` | 0/1 | 0.04248 |
| H2 | `pooling:mean_vs_max` | 12 | `-0.0554` | `[-0.1491, +0.0000]` | `-0.083` | 1/0 | 0.5 |
| H3 | `highpass_50Hz` | 12 | `+0.0431` | `[-0.0001, +0.1292]` | `+0.083` | 0/1 | 0.8501 |
| H3 | `trim_silence_-30dB` | 12 | `+0.0404` | `[-0.0579, +0.1805]` | `+0.083` | 0/1 | 0.791 |
| H4 | `codec:opus_16k` | 12 | `+0.0382` | `[+0.0005, +0.1115]` | `+0.000` | 0/0 | 0.01611 |
| H3 | `trim_silence_-40dB` | 12 | `+0.0305` | `[-0.0931, +0.1859]` | `+0.000` | 1/1 | 0.6772 |
| H2 | `duration_crop_loop:1.5s` | 12 | `-0.0286` | `[-0.2315, +0.1441]` | `+0.000` | 1/1 | 0.1763 |
| H2 | `padding:zero_pad` | 12 | `-0.0175` | `[-0.0360, -0.0029]` | `+0.000` | 0/0 | 0.03223 |
| H3 | `rms_norm_0.05` | 12 | `-0.0060` | `[-0.0140, -0.0009]` | `+0.000` | 0/0 | 0.009277 |
| H4 | `codec:mp3_32k` | 12 | `+0.0021` | `[-0.0019, +0.0080]` | `+0.000` | 0/0 | 0.6221 |
| H3 | `dc_remove` | 12 | `+0.0020` | `[-0.0000, +0.0056]` | `+0.000` | 0/0 | 0.5186 |
| H1 | `resampler:ffmpeg_soxr_hq` | 11 | `+0.0020` | `[-0.0000, +0.0054]` | `+0.000` | 0/0 | 0.7002 |
| H1 | `resampler:ffmpeg_swr_default` | 11 | `+0.0015` | `[+0.0000, +0.0043]` | `+0.000` | 0/0 | 0.02441 |
| H1 | `resampler:pyav_swr` | 11 | `+0.0015` | `[+0.0000, +0.0043]` | `+0.000` | 0/0 | 0.02441 |
| H2 | `padding:tile_repeat` | 12 | `+0.0013` | `[+0.0000, +0.0032]` | `+0.000` | 0/0 | 0.4131 |
| H1 | `resampler:ffmpeg_soxr_cheby` | 11 | `+0.0003` | `[-0.0000, +0.0009]` | `+0.000` | 0/0 | 0.6377 |

### A.3 Untested Real WhatsApp Genuine Clips Inside `NISQA_Corpus.zip` (`NISQA_TEST_P501`, conds 54–56, British EN)

| Cond | Description | File | MOS | `noi` | `col` | `dis` | `loud` |
|---:|---|---|---:|---:|---:|---:|---:|
| 54 | `WhatsApp Bad` | `c00054_P501_C_english_f1_FB_48k.wav` | 2.00 | 3.34 | 2.29 | 2.16 | 3.24 |
| 54 | `WhatsApp Bad` | `c00054_P501_C_english_f2_FB_48k.wav` | 1.81 | 3.35 | 2.38 | 1.81 | 3.35 |
| 54 | `WhatsApp Bad` | `c00054_P501_C_english_m1_FB_48k.wav` | 2.19 | 3.75 | 2.70 | 2.16 | 3.47 |
| 54 | `WhatsApp Bad` | `c00054_P501_C_english_m2_FB_48k.wav` | 1.73 | 3.51 | 1.94 | 1.86 | 3.19 |
| 55 | `WhatsApp Medium` | `c00055_P501_C_english_f1_FB_48k.wav` | 4.08 | 4.39 | 4.54 | 3.12 | 4.41 |
| 55 | `WhatsApp Medium` | `c00055_P501_C_english_f2_FB_48k.wav` | 3.00 | 4.09 | 3.80 | 2.23 | 4.07 |
| 55 | `WhatsApp Medium` | `c00055_P501_C_english_m1_FB_48k.wav` | 3.25 | 4.32 | 3.40 | 2.81 | 3.82 |
| 55 | `WhatsApp Medium` | `c00055_P501_C_english_m2_FB_48k.wav` | 3.19 | 4.36 | 3.40 | 2.66 | 3.78 |
| 56 | `WhatsApp Good` | `c00056_P501_C_english_f1_FB_48k.wav` | 4.62 | 4.61 | 4.41 | 4.39 | 4.63 |
| 56 | `WhatsApp Good` | `c00056_P501_C_english_f2_FB_48k.wav` | 4.47 | 4.54 | 4.16 | 4.34 | 4.45 |
| 56 | `WhatsApp Good` | `c00056_P501_C_english_m1_FB_48k.wav` | 4.36 | 4.45 | 4.04 | 4.37 | 4.27 |
| 56 | `WhatsApp Good` | `c00056_P501_C_english_m2_FB_48k.wav` | 4.62 | 4.51 | 4.32 | 4.34 | 4.24 |

### A.4 Stage 2 10-Shard Exact `IndicTTS-Deepfake-Challenge-Data` Counts (`runs/stage1_dev/train-*.parquet.json`)

| Language | `is_tts=0` (Real) | `is_tts=1` (TTS) | Paired Texts in Both Classes |
|---|---:|---:|---:|
| English | 1000 | 1000 | 20 |
| Gujarati | 377 | 372 | 0 |
| Hindi | 1000 | 1000 | 17 |
| Nepali | 11 | 10 | 0 |
| Odia | 95 | 102 | 0 |
| Tamil | 959 | 956 | 2 |
| Telugu | 1000 | 1000 | 0 |

*Also note:* `NISQA_Corpus.zip` (`https://zenodo.org/records/4728081/files/NISQA_Corpus.zip`) is a **ZIP64** archive (`15,945,499,507` B, `27,830` entries). `NISQA_TEST_FOR` (`con 41–45`, 20 AU EN clips, 18 speakers) is tabulated verbatim in Chapter 2.3; `NISQA_TEST_P501` (`con 54–56`, 12 UK EN clips, 4 speakers) is tabulated above — **both** remain genuine-only (FPR only!).

---

## Appendix B — Verbatim Primary Extraction: `AASIST4`, `VeriSpoof-Plus`, `RealComm` v2 & `RTCFake`

### Deep Primary Extraction: AASIST4, VeriSpoof, RealComm v2, RTCFake (Exact Verified Numbers Only)

All numbers below are extracted verbatim from downloaded primary sources (`arXiv` HTML/PDFs, raw GitHub YAML/Python/READMEs, Hugging Face configs/eval logs, and high-res rendered figure PNGs). Anything inaccessible (path-only SVGs, missing supplementary PDFs, gated HF README, unreported breakdowns) is explicitly marked.

---

#### 1. `AASIST4` (`arXiv:2612.23279`)
**Primary sources:** [arXiv HTML](https://arxiv.org/html/2612.23279) · [GitHub `lab260ai/AASIST4`](https://github.com/lab260ai/AASIST4) · [GitHub `lab260ai/speech_spoof_bench`](https://github.com/lab260ai/speech_spoof_bench) · [HF `lab260/AASIST4`](https://huggingface.co/lab260/AASIST4)

##### Repo Notes (Issues, PRs, Key Files, Bugs)
- `lab260ai/AASIST4` (588 items): Hydra + Accelerate FSDP training stack (`configs/data/data.yaml`, `configs/augmentations/augmentations.yaml`, `configs/model/w2v_bert2_weighted_2mlp_mlp_plus_aasist.yaml`, `configs/train/train.yaml`, `configs/loss/crossentropy.yaml`, `data/augmentations.py`, `data/codec_utils.py`, `data/rawboost.py`, `augmentation-experiments/{results.md,combinations_results.md}`).
  - **Issues/PRs (5 total):** #1 [closed PR] Remove `lab260.ru` link; #2 [closed PR] Add BitmanagerAI/lab260 copyright; #3 [open] Verify evals on Papers with Code; #4/#5 [closed PRs] Add PwC badges.
  - **Repo bug caught in `data/augmentations.py` + `augmentation-experiments/results.md`:** In `Augmentor.forward()`, exceptions are caught/printed and the method implicitly returns `None` (`'NoneType' object has no attribute 'ndim'`), causing **7,252** skips in waveform-only run 03 and **6,193** skips in RawBoost-only run 04. Later combination runs (06–12) added opt-in `safe_audio_shapes` (fixing mono dims before `Compose` and integer sample rates in `SpeedPerturbation`).
- `lab260ai/speech_spoof_bench`: Reproducible Arena CLI (`speech-spoof-bench`, pinned HF commits, checksummed `scores.txt`). Issues/PRs (9 total): #9 open PwC eval verification, #7 open generic arena skills, #1 open HF validation hardening; #2–#6, #8 closed CI/badge PRs.
- **Model HF `model.py`:** `W2VBERT2WeightedEncoder` (`facebook/w2v-bert-2.0`, 25 hidden states, `self.layer_logits = nn.Parameter(torch.zeros(25))`) → `MLPBridge(1024→128→128, SELU, dropout=0.1, n_layers=1)` → ConvNeXt + 8×3 HS-GAL branches → 2 logits (`index 0 = spoof, index 1 = bona fide`). Pre-emphasis coeff `0.97`, 64,600 samples (4.04 s). Note `configs/model/w2v_bert2_weighted_2mlp_mlp_plus_aasist.yaml` still declares legacy `aasist.name: "kanaasist"` with `layer_type: "Linear"` (0.78 M back-end params).

##### (a) Training Data: Table 1 & Full Appendix A / Table 36
Table 1 summary: **42 training sources**, **20,848 h spoofed + 5,374 h bona fide = 26,222 h**, **41 languages** (14,882 h large synthetic [4], 799 h challenge [5], 662 h diff/flow [3], 1,300 h vocoder/codec [3], 72 h emotional [3], 1,503 h non-EN/multilingual [9], 482 h commercial/in-house [3], 3,346 h bona fide only [2], 1,149 h other [10]).
- **Indic / target dataset check in Table 36 & `configs/data/data.yaml`:**
  - `SpeechFake` (`SPCFK`): **train** (`4,466.3 h` spoof, `388.3 h` bf) — paper Table 23 notes SpeechFake has 46 languages / 21 LRL.
  - `MLAAD` (`MLAAD-`): **train** (`485.3 h` spoof, `0.0 h` bf) — Table 23 notes 51 languages / 29 LRL.
  - `DeepFakeEval` (`DFEVL`): **train** (`21.8 h` spoof, `40.4 h` bf).
  - **NO standalone Indic corpus (`Kathbath`, `IndicSynth`, `IndicTTS`) is in Table 36 or `data.yaml`!** `IndicSynth` is only cited in Table 23 (12 langs, 9 LRL, 3 systems, 4,000 h). `IndicTTS` appears only as a TTS generator inside **LRLspoof (test only, NOT in training)**.
  - `VoiceWukong` (`WUKNG`): **test** (`284.7 h` spoof, `317.5 h` bf).
  - `LRLspoof` (ours): **test only** (spoof-only, 2,732 h, 1,304,455 utts, 66 langs, 24 TTS).
  - `RuASD` / `RuASD-Hard` (ours): **test\*** (`691.6/234.1 h` and `320.3/167.2 h`).

Exact Table 36 rows with `Use = train` (**57 raw rows → 44 unique codes**: `ELTRN` collapses 13 ElevenLabs HF sets into 1; `ADADP` collapses ADD2022 T1+T3 adoption; `AD3TR †` duplicates `AD2TR` and is counted once; `DFDDV` [DFADD dev] + `DFDTR` [DFADD train] give 43 unique codes vs Table 1's "42 sources", likely counting DFADD dev+train as one source — reported transparently):

| Source | Code | Use | Spoof (h) | BF (h) | Source | Code | Use | Spoof (h) | BF (h) |
|---|---|---|---:|---:|---|---|---|---:|---:|
| ADD2022 track 1 adoption | ADADP | train | 0.6 | 0.4 | Gemini Flash 2.0 | GMNFL | train | 142.2 | 0.0 |
| ADD2022 track 3 adoption | ADADP | train | 0.8 | 0.0 | In-house multilingual (prop.) | DSPML | train | 312.6 | 180.0 |
| ADD2022 train | AD2TR | train | 21.0 | 2.7 | J-SPAW | JSPAW | train | 1.0 | 17.6 |
| ADD2023 track 1.2 train † | AD3TR | train | 21.0 | 2.7 | LatinaVoice | LVOIC | train | 78.5 | 40.7 |
| Arabic Audio Deepfakes | ARADF | train | 12.4 | 1.9 | LibriSeVoc train | LSVTR | train | 124.2 | 20.9 |
| ASVspoof2019 train | AS19T | train | 21.7 | 2.4 | M-AILABS | MLABS | train | 0.0 | 991.1 |
| ASVspoof5 train | AS24T | train | 526.1 | 77.9 | MASRI | MASRI | train | 99.3 | 0.0 |
| CD-ADD LibriTTS train | CDTRN | train | 228.5 | 49.6 | MLAAD | MLAAD- | train | 485.3 | 0.0 |
| CFAD | CHFAD | train | 224.5 | 171.2 | ODSS | ODSSP | train | 17.1 | 6.8 |
| CodecFake | CDCFK | train | 960.0 | 217.0 | PyAra | PYARA | train | 187.7 | 111.8 |
| CVoiceFake | CVCFK | train | 178.5 | 36.4 | Samromur synthetic | SAMRM | train | 72.9 | 0.0 |
| DDSD | DORCF | train | 330.9 | 0.0 | ShiftySpeech | SHFTS | train | 4,172.2 | 94.0 |
| DECRO | DECRO | train | 102.4 | 35.2 | Speech2latex | SP2LT | train | 473.7 | 163.4 |
| DeepFakeEval | DFEVL | train | 21.8 | 40.4 | SpeechFake | SPCFK | train | 4,466.3 | 388.3 |
| DeepVoice | DPVCE | train | 7.3 | 1.0 | SpMis | SPMIS | train | 4,154.0 | 0.0 |
| DFADD dev | DFDDV | train | 3.4 | 0.8 | SpoofCeleb | SPCLB | train | 2,089.2 | 0.0 |
| DFADD train | DFDTR | train | 176.5 | 40.9 | TimitTTS | TIMIT | train | 84.9 | 0.0 |
| DiffSSD | DFSSD | train | 150.9 | 0.0 | ToneSpeak | TNSPK | train | 29.2 | 0.0 |
| ElevenLabs Speech 1–13 | ELTRN | train | 0.0–9.6 ea (26.9 sum) | 0.0 | VoxCeleb2 | VCLB2 | train | 0.0 | 2,355.2 |
| EmoFake train | EMFTR | train | 12.9 | 7.9 | VoxCelebSpoof | VCSPF | train | 234.9 | 0.0 |
| EmoSpoof | EMSPF | train | 29.8 | 0.0 | WaveFake | WAVFK | train | 216.2 | 0.0 |
| Fake or Real | FOROR | train | 22.6 | 50.2 | XMAD | XMADB | train | 340.9 | 228.3 |
| FMFCC | FMFCC | train | 6.2 | 40.3 | — | — | — | — | — |

*(ElevenLabs Speech 1–13 individual hours: 0.9, 0.3, 2.3, 1.2, 0.4, 0.2, 0.2, 1.2, 0.2, 0.0, 0.8, 9.6, 9.6.)*
- **Dev (9 sets):** `AD2DV`, `AD3DV`, `AS19D`, `AS21D`, `AS21L`, `AS24D`, `CDDEV`, `EMFDV`, `LSVDV`.
- **Main 15 Test sets:** `AD2R1`, `AD2R2`, `AD2EV`, `AD3R1`, `AD3R2`, `AS19E`, `AS24E`, `CDTED`, `DFDTS`, `EMFTS`, `RUHRD`, `ITWLD`, `LSVTS`, `SONAR`, `WUKNG`.
- **Additional Test\* (not in pooled 15-set EER):** `ARDF1`, `ARDF2`, `EODYS`, `RUASD`, `RUAHD`, `LRLspoof`.
- **Data bugs found (Table 33):** SONAR (600 real Seed-TTS prompts mislabeled spoof → 3,948 trials; MP3-in-WAV), ArAD (inverted labels, 343 <1s dropped), ITW (float WAV decoded as silence if read 16-bit), XMAD (46,773 missing bf files dropped).

##### (b) Exact Ablation Tables (EER %, lower better)

**Table 7 — Classifier type (XLS-R 300M, last layer, MLP bridge):**
| Back-end | Params (M) | Dev Micro | Dev Macro | AS24E | ITWLD | SONAR | WUKNG | Test Micro | Test Macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AASIST | 0.43 | 2.38 | 1.09 | 14.06 | 1.46 | 1.03 | **7.29** | 7.31 | 4.39 |
| AASIST3 (KAN) | 3.46 | **2.00** | 0.94 | **13.82** | **0.96** | 1.47 | 7.43 | 7.70 | 4.48 |
| **AASIST+** | 3.37 | 2.09 | **0.87** | 14.01 | 1.05 | 1.06 | 7.85 | **7.07** | **4.17** |
| Conformer | 3.06 | 2.91 | 1.22 | 14.48 | 1.35 | **1.01** | 9.10 | 8.62 | 4.68 |
| ECAPA-TDNN | 2.75 | 3.59 | 1.66 | 14.43 | 1.02 | 3.24 | 12.57 | 11.29 | 5.02 |

**Table 8 — Encoder blocks (XLS-R 300M weighted, MLP bridge):**
| Encoder block | Enc (M) | Total (M) | Dev Micro | Dev Macro | AS24E | RUHRD | WUKNG | Test Micro | Test Macro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual (AASIST) | 0.21 | 0.43 | **1.55** | **0.71** | 12.36 | **4.83** | 7.64 | 6.77 | **4.31** |
| Res2Net (AASIST2) | 0.24 | 0.46 | 1.92 | 0.88 | 11.62 | 8.41 | 7.83 | 6.98 | 4.60 |
| **ConvNeXt (ours)** | 0.38 | 0.59 | 1.60 | **0.71** | **11.48** | 5.54 | **7.35** | **6.47** | 4.39 |

**Table 9 — Graph back-end (XLS-R 300M weighted, ConvNeXt encoder):**
| Variant | B×L | Params (M) | Dev Micro | Dev Macro | AD2EV | AD3R1 | AS24E | WUKNG | Test Micro | Test Macro |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 4×2 | 0.59 | 1.60 | 0.71 | 15.89 | 6.26 | 11.48 | 7.35 | 6.47 | 4.39 |
| + MHSA | 4×2 | 0.76 | 2.21 | 0.95 | 16.92 | 7.79 | 11.28 | 7.21 | 6.90 | 5.23 |
| + Learnable fusion | 4×2 | 0.61 | 2.60 | 1.07 | 16.96 | 6.12 | 15.22 | 8.59 | 7.96 | 4.36 |
| Deeper | 4×3 | 0.63 | **1.22** | **0.54** | 15.92 | 7.12 | 12.14 | 6.74 | 6.27 | 4.22 |
| Deeper | 4×4 | 0.76 | 1.52 | 0.71 | 16.02 | 5.51 | 12.64 | 7.20 | 6.63 | **4.07** |
| **Deeper+wider (AASIST4)** | **8×3** | **0.78** | 1.66 | 0.70 | 17.34 | **5.05** | **10.70** | **6.73** | **6.09** | 4.24 |
| Deeper+wider | 16×3 | 1.09 | 1.74 | 0.71 | **15.81** | 7.11 | 12.94 | 7.59 | 7.16 | 4.42 |

**Table 10 — Layer aggregation:**
| Front-end / back-end | Agg. | Dev Micro | Dev Macro | AS24E | AD2EV | WUKNG | Test Micro | Test Macro |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XLS-R 300M / 4×2 Res | Last | 2.38 | 1.09 | 14.06 | **15.21** | **7.29** | 7.31 | 4.39 |
| XLS-R 300M / 4×2 Res | Weighted | **1.55** | **0.71** | **12.36** | 15.35 | 7.64 | **6.77** | **4.31** |
| XLS-R 300M / 4×2 Res | Gated (+0.53M) | 1.75 | 0.74 | 13.47 | 16.87 | 8.11 | 7.34 | 4.34 |
| W2V-BERT 2.0 / 8×3 ConvNeXt | Last | **1.04** | **0.51** | 10.82 | 8.85 | **4.49** | 4.06 | 2.28 |
| W2V-BERT 2.0 / 8×3 ConvNeXt | **Weighted (AASIST4)** | 1.07 | 0.57 | **10.34** | **8.09** | 4.51 | **4.05** | **2.15** |

**Tables 11 & 12 — Front-end family & scale (AASIST4 8×3 ConvNeXt back-end; NOTE: WavLM is NOT in Table 11/12; MMS is NOT in Table 11/12 — only Arena rows `MMS-1B-AntiDeepfake-NDA` / `MMS-300M-AntiDeepfake` in Table 20):**
| Front-end | Size (B) | Layers | Dev Micro | Dev Macro | AD2EV | AD3R1 | AD3R2 | AS19E | AS24E | RUHRD | ITWLD | SONAR | WUKNG | Test Micro | Test Macro |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XLS-R 300M | 0.32 | wtd. | 1.66 | 0.70 | 17.34 | 5.05 | 13.31 | 0.27 | 10.70 | 6.16 | 1.20 | **0.16** | 6.73 | 6.09 | 4.24 |
| XLS-R 1B | 1.0 | last | 1.82 | 0.84 | 14.39 | 7.17 | 14.08 | 0.14 | 9.83 | 7.12 | 2.11 | 0.66 | 6.53 | 5.89 | 4.37 |
| XLS-R 2B | 2.2 | last | 1.76 | 0.75 | 11.81 | 5.67 | 14.08 | 0.11 | 9.98 | 1.94 | 1.51 | 0.96 | 6.04 | 5.95 | 3.64 |
| OmniASR 300M | 0.32 | last | 3.76 | 1.54 | 14.52 | 4.37 | 14.92 | 1.10 | 15.67 | 5.50 | 1.56 | 1.44 | 9.75 | 8.68 | 4.84 |
| OmniASR 1B | 1.0 | wtd. | 1.19 | 0.52 | 12.50 | 2.66 | 8.16 | 0.32 | **9.02** | 5.16 | **0.97** | 0.18 | 7.64 | 5.71 | 3.27 |
| OmniASR 3B | 3.0 | wtd. | 1.30 | **0.47** | 12.60 | 1.68 | 6.03 | 0.17 | 9.45 | 4.49 | 1.14 | 0.25 | 8.89 | 6.10 | 3.13 |
| USM (Gemma 3n) | 0.68 | last | 2.14 | 0.99 | 10.64 | 2.12 | 5.74 | 0.08 | 12.91 | 1.95 | 9.15 | 12.74 | 5.58 | 5.22 | 4.17 |
| Qwen3-Omni AuT | 0.6 | last | 4.20 | 1.50 | 14.16 | 2.48 | 4.53 | 1.06 | 18.98 | **0.01** | 4.14 | 0.41 | 6.16 | 7.22 | 3.60 |
| ReDimNet-B6 † | 0.013 | — | 3.10 | 1.53 | 10.11 | 0.98 | **3.72** | 0.27 | 14.50 | 0.98 | 4.37 | 5.42 | 6.61 | 6.53 | 3.29 |
| SimAM-ResNet-100 † | 0.013 | — | 25.67 | 11.77 | 38.55 | 19.62 | 40.93 | 7.38 | 38.52 | 17.46 | 43.51 | 23.23 | 37.50 | 34.21 | 22.46 |
| W2V-BERT 2.0 | 0.58 | last | **1.04** | **0.51** | 8.85 | 1.67 | 3.77 | 0.06 | 10.82 | 0.97 | 1.06 | 1.28 | **4.49** | 4.06 | 2.28 |
| **W2V-BERT 2.0 (AASIST4)** | **0.58** | **wtd.** | 1.07 | 0.57 | **8.09** | **0.97** | 3.96 | **0.05** | 10.34 | 0.98 | **0.98** | 1.14 | 4.51 | **4.05** | **2.15** |

**Augmentation ablations — Table 16 (XLS-R 300M wtd., AASIST 4×2, 15 test sets):**
- Without aug: Dev Micro `3.05`, Macro `1.21`; Test Micro `10.77`, Macro `5.65` (AS24E `20.47`, AD2EV `21.46`, WUKNG `11.50`).
- With aug: Dev Micro `1.55`, Macro `0.71`; Test Micro `6.77`, Macro `4.31` (AS24E `12.36`, AD2EV `15.35`, WUKNG `7.64`). (+59% worse Test Micro without aug.)

**Table 18 — All 12 augmentation profiles (XLS-R 300M last layer, AASIST4 8×3; RUHRD excluded → 14 test sets; `C`=codec, `W`=waveform, `R`=RawBoost, `S`=SSL SpecAugment):**
| Profile | C | W | R | S | Dev Micro | Dev Macro | AS24E | WUKNG | Test Micro (14) | Test Macro (14) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| None | | | | | 2.59 | 1.04 | 20.62 | 11.85 | 11.05 | 6.08 |
| C | ✓ | | | | **1.90** | **0.85** | 14.40 | 10.33 | 9.75 | 5.42 |
| W | | ✓ | | | 2.78 | 1.35 | 14.82 | 10.35 | 9.22 | 5.58 |
| R | | | ✓ | | 2.44 | 1.08 | 18.65 | 11.56 | 10.58 | 5.80 |
| S | | | | ✓ | 2.47 | 1.06 | 19.25 | 11.05 | 10.32 | 5.83 |
| C+W | ✓ | ✓ | | | 3.26 | 1.68 | 13.10 | 8.49 | 8.27 | 5.86 |
| C+R | ✓ | | ✓ | | 2.40 | 1.17 | 17.00 | 10.16 | 10.46 | 5.14 |
| C+S | ✓ | | | ✓ | 2.17 | 0.97 | 15.13 | 9.87 | 9.30 | 4.82 |
| W+R+S | | ✓ | ✓ | ✓ | 2.10 | 0.95 | 15.96 | 8.64 | 8.10 | 4.82 |
| C+W+S | ✓ | ✓ | | ✓ | 2.49 | 1.29 | **11.98** | 9.22 | 7.98 | 4.67 |
| **C+W+R \*** | **✓** | **✓** | **✓** | | 2.11 | 0.90 | 13.36 | **8.02** | **7.62** | **4.49** |
| C+R+S | ✓ | | ✓ | ✓ | 2.64 | 1.24 | 13.82 | 12.47 | 10.39 | 5.50 |

*(Note: repo `combinations_results.md` highlights that Codec-only gave the lowest **pooled val EER = 1.8904%**, whereas **C+W+R** won **test**! Full C+W+R+S was NOT run.)*

**Loss ablation (Appendix C):** No ablation table inside `2612.23279`; AASIST4 uses plain unweighted 2-class CrossEntropy (`configs/loss/crossentropy.yaml`), no label smoothing or margin. Appendix C summarizes companion study `[75]` (**113 runs**: consistency MSE/MAE/cosine, NT-Xent, DANN/GRL, label smoothing on AASIST3 + 4 detectors) → *"No auxiliary objective keeps an advantage over cross-entropy across architectures, corpora and seeds"* (cosine consistency looked effective only because embedding space shrank 42%; 4 runs collapsed; rankings flipped up to 12% across seeds).

##### (b+) Main Results vs Released Systems (Table 19 & Table 20)
- **Table 19 (15 sets, shared 9 non-overlapping sets):** `AASIST4`: All-15 Micro **4.05%** / Macro **2.15%**; Shared-9 Micro **3.44%** / Macro **2.29%** (vs `AntiDeepfake 2B NDA` 10.34% / 6.07%, `DF Arena 1B` 11.32% / 6.88%, `XLSR-SLS` 19.69% / 18.71%, `XLSR-TCM` 20.23% / 19.87%, `Wav2Vec2-AASIST` 22.43% / 21.12%, `Nes2Net` 28.98% / 28.43%).
  - Per-set `AASIST4` (1-window): AD2R1 `0.54`, AD2R2 `0.55`, AD2EV `8.09`, AD3R1 `0.97`, AD3R2 `3.96`, AS19E `0.05`, AS24E `10.34`, CDTED `0.00`, DFDTS `0.00`, EMFTS `0.01`, RUHRD `0.98`, ITWLD `0.98`, LSVTS `0.08`, SONAR `1.14`, WUKNG `4.51`.
- **Table 20 (5 additional benchmarks + LRLspoof `1-SRR` @ DeepVoice EER threshold):** `AASIST4` 1-win (`32-win` in parens): RUASD `1.26` (`1.22`), RUAHD `6.94` (`5.61`), EODYS `1.56` (`1.24`), ARDF1 `4.72` (`3.75`), ARDF2 `5.45` (`4.48`), Mean `3.98` (`3.26`), LRL `1-SRR` `0.20` (`0.04`). Compare `AntiDeepfake 2B`: Mean `9.56`, LRL `0.47`; `MMS-1B-AntiDeepfake-NDA`: Mean `11.17`, LRL `0.34`; `DF Arena 1B`: Mean `12.73`, LRL `0.45`.
- **HF `evaluation/multisegment/summary.md` (N=32 vs N=1):** ASVspoof5 `10.299→9.979%`, ASVspoof2021_LA `3.082→3.001%`, ASVspoof2021_DF `1.134→1.084%`, ITW `0.965→0.904%`, LRLspoof `1-SRR` `0.089→0.038%` (N=16 `0.037%`, threshold `-0.0678028` on DeepVoice), VoiceWukong_Std `0.469→0.453%`, VoiceWukong_Hard `4.561→4.535%`.

##### (c) `LRLspoof` Results for English, Hindi, Telugu, Tamil
- **Table 24 (calibrated on 6-dataset external pool):** `AASIST4` = calibration EER **`6.9%`**, Mean SRR (all 66) **`98.6%`**, Pooled SRR **`98.7%`**, LRL Mean **`98.4%`**, LRL Pooled **`98.8%`** (next best clean-calibration model: `XLSR-Conformer-TCM` EER `6.0%`, Mean SRR `45.9%`; `AASIST3` Mean SRR `90.4%` but cal EER `41.1%`; `DF Arena 1B` EER `37.0%`, Mean SRR `71.1%`).
- **Exact text quotes (§6.1 & §7.10):**
  - *"The rate stays above 86% in every language except **Telugu (62.6%)**, and Germanic and Baltic fakes... are rejected at 98.6 and 100%."* *"The one weak spot is Dravidian, through Telugu."*
  - Across Arena systems (§7.11): median `1-SRR > 56%` on Lithuanian (`OuteTTS`), **Hindi (`Kokoro`)**, **Telugu (`IndicTTS`)**, French (`Kokoro`), Korean (`CosyVoice 3`).
- **Exact heatmap check (`lrlspoof_families.png`, inspected at high-res — no numeric text printed inside cells, color-coded 0–100%):**
  - **English (`eng`, Germanic):** AASIST4 = dark navy (~98–100%).
  - **Hindi (`hin`, Indo-Aryan):** AASIST4 = dark navy (~98–100%); most older detectors (Res2TCN, ResCapsGuard, XLSR-SLS, W2V2-AASIST, XLSR-Conf-TCM, Nes2Net, XLS-R 1B) are near-white (0–20%).
  - **Telugu (`tel`, Dravidian):** AASIST4 = medium blue (**exact text value: `62.6%`**); Malayalam (`mal`, Dravidian) = dark navy (~98–100%).
  - **Tamil (`tam`):** **NOT PRESENT in LRLspoof** (only `mal` and `tel` appear under `Dra`).

##### (d) Exact Augmentation Parameters (Section 2.6 + `data/augmentations.py`, `data/codec_utils.py`, `data/rawboost.py`, `configs/augmentations/augmentations.yaml`)
- **Gate:** Clean path `p=0.7` (`use_orig_audio_prob: 0.7`), Augmented path `p=0.3`.
- **Stage 0 (on aug path only):** Codec `p=0.6` (`codec_prob: 0.6`), drawn uniformly from **9 presets** (8 codecs + `clear`/none); bitrates uniform:
  - `mp3`: `45–256` kbps @ 16 kHz
  - `opus_16k`: `6.0–30.0` kbps @ 16 kHz
  - `opus_8khz`: `4.0–20.0` kbps @ 8 kHz → decoded to 16 kHz
  - `g722`: `64` kbps
  - `alaw` / `mulaw`: `64` kbps @ 8 kHz → `torchaudio.transforms.Resample(8000, 16000)`
  - `speex_8khz`: `3.95–24.60` kbps @ 8 kHz → 16 kHz
  - `amr` (AMR-NB): `6.6–23.05` kbps @ 8 kHz → 16 kHz
  - `clear` (no codec) *(Note: `gsm` @ 13 kbps is commented out in `codec_utils.py`!)*
- **Common preprocessing:** mono avg → 16 kHz → pre-emphasis `y[t] = x[t] - 0.97 * x[t-1]`.
- **9 Waveform transforms in fixed code order** (`Augmentor.forward`), **each independently `p=0.2`** (avg 1.8/aug example):
  1. **RawBoost `algo=5`** (LnL convolutive + ISD impulsive in series; `RawBoostCfg`: `N_f=3, nBands=3, minF=20, maxF=8000, minBW=100, maxBW=500, minCoeff=10, maxCoeff=50, minG=0, maxG=0, minBiasLinNonLin=0, maxBiasLinNonLin=15, P=5, g_sd=1, SNRmin=0, SNRmax=20`).
  2. `SpliceOut` (`max_width=100` ms, 8 gaps).
  3. `AddBackgroundNoise` (MUSAN, `max_snr_in_db=15`, paper says 3–15 dB SNR).
  4. `ApplyImpulseResponse` (RIRS_NOISES; peak recovery if post-aug peak < `0.8 × orig_peak` → scale to `0.95 × orig_peak`).
  5. `PitchShift` (±4 semitones).
  6. `SpeedPerturbation` (`speeds=[0.9, 1.1]`, `lowpass_filter_width=6`).
  7. `TimeMask` (`min_band_part=0.1, max_band_part=0.3`, `fade=False`).
  8. `Gain` (-18 to +6 dB).
  9. Random 1 of `{BandPass, BandStop, LowPass, HighPass}` filter (`p=0.2`).
- **Crop/repeat:** 64,600 samples (4.04 s). Overall: 72% unchanged apart from pre-emphasis, 16% pass through a codec.
- **Training recipe (§3.4):** AdamW `lr=1e-5` (all params), `betas=(0.9,0.999)`, `eps=1e-8`, `wd=1e-4`, 10% linear warmup → cosine, grad clip `1.0`, batch `32 × 6 GPUs = 192` crops/step, BF16 FSDP, `torch.compile`, early stop patience `50,000` steps; released ckpt at **312,000 steps** (~60M crops).

##### (e) Learned 25-Layer Softmax Weights (§4.4.1)
- Exact per-layer 25-element vector is **NOT printed** in paper text (available only inside `model.safetensors`).
- **Verbatim reported values:** *"the layer weights barely move from their initialisation: they range from **0.039 to 0.041** for XLS-R and from **0.038 to 0.041** for W2V-BERT, against **0.040** for a uniform average. The slight maximum is in the middle of the network (**layer 14** in both)."*

##### (f) VoiceWukong Degradations, Commercial Generators, ASVspoof 5 Attacks
*(NOTE: `Figure 13` [`failures.svg`] and `Figure 14` [`robustness.svg`] in the arXiv HTML are path-outlined SVGs with zero `<text>` elements — only the exact values printed in §5.3 and §5.4 prose are reported below; full per-bar/per-level tables are figure-only.)*
- **VoiceWukong degradations (§5.4 exact prose values):**
  - Clean: `0.45%` (vs `9.3–10.6%` XLSR-TCM/SLS/W2V2-AASIST, `34%` Nes2Net).
  - Resampling (32/44.1 kHz): `0.51–0.52%`. Volume (0.5–1.5×): `0.51%` avg. Fades (lin/log/exp): `0.48%`.
  - Environmental noise (5 ESC-50 cats): `1.9%` (25 dB), `2.5%` (20 dB), `3.3%` (15 dB).
  - Gaussian noise: `2.0%` (25 dB), `3.1%` (20 dB), `4.8%` (15 dB).
  - Time stretching (no pitch change): `4.6%` (mild), `6.2%` (strong).
- **VoiceWukong generator breakdown (§5.3):** Chinese `2.39%` (generator labels unavailable); English `5.66%` (34 generators). Hardest commercial services: **OpenAI `13.8%`**, **Voicemaker `11.9%`**, **ElevenLabs `9.5%`**, **SpeechGen `8.7%`**; other online services `5–7%`. Best research systems: StarGAN-VC `1.5%`, DiffGAN-TTS `1.5%`, DDM-VC `1.6%`, DiffHierVC `1.8%`, VALL-E X `2.0%`.
- **ASVspoof 5 attack breakdown (Table 21 + §5.3 prose; exact per-attack bars in `failures.svg` are path-only):**
  - Attacks A17–A32: TTS/VC (`A17` ZMM-TTS, `A19` MaryTTS unit selection, `A21/A22` ToucanTTS+BigVGAN, `A24` PPG-VC, `A25` DiffVC, `A26` VC+denoiser, `A28` YourTTS, `A29` XTTS); Adversarial (`A18` MF/A17, `A20` MF/A12, `A23` MF/A09, `A27` MC/A26, `A30` MF+MC/A17, `A31` MC/A22, `A32` MC/A25).
  - Exact reported numbers: `AASIST4` TTS/VC = `5.4–8.1%` (mean **`7.4%`**) except **`A19` MaryTTS unit selection = `16.3%`** (worst overall; Nes2Net `4.4%`, XLSR-SLS `11.3%`, W2V2-AASIST `15.6%`). Adversarial = `8.2–13.9%` (mean **`10.8%`**; worst adversarial **`A20` MF on A12 = `13.9%`**). `Nes2Net` beats `AASIST4` on 15/16 attacks (`1.8–9.2%` adversarial; fails `A28` YourTTS at `21.4%` vs `7.4%`). Also in Appendix B: companion AASIST3 flaw analysis noted `A17` `14.26%` and `A18` `28.63%`.

---

#### 2. `VeriSpoof` / `VeriSpoof-Plus` (`arXiv:2611.04634`)
**Primary sources:** [arXiv PDF](https://arxiv.org/pdf/2611.04634) · [GitHub `swagshaw/verispoof`](https://github.com/swagshaw/verispoof) · [HF `AustinXiao/VeriSpoof-Plus`](https://huggingface.co/AustinXiao/VeriSpoof-Plus) (`config.json`, `llm/config.json`, `verispoof/*.py`, `docs/bench.json`)

- **Open-weight training code status:** GitHub issue #1 [open, 0 comments] asks when training code will be released — **inference code only** is currently in `swagshaw/verispoof`.

##### Architecture & Config (`config.json`, `llm/config.json`, `verispoof/*.py`, §3.2, Table 19)
- **Total params:** **2.85 B**, **29.7 M trainable** (`Base`).
- **Audio encoder:** `Qwen/Qwen3-ASR-1.7B-hf` audio tower (`Qwen3ASREncoder`, log-mel `n_fft=400, hop=160`, 8 s = `128,000` samples @ 16 kHz → `(B, 104, 25, 1024)` bf16 hidden states = input embedding + 24 layers). Adapted with **DoRA `r=16`** during **Stage 1 (PA) only**, then frozen.
- **Audio tokenizer (`audio_tokenizer.py`):** Learnable softmax mix `mix_logits` of shape `(n_mix=2, n_layers=25)` → `d_local=2048, d_global=2048` → **16 utterance tokens** (`d_q=512` → `d_llm`) + **52 frame tokens** (`frame_stack=2` over 104 frames → **0.16 s/token**), with text time markers inserted every **0.8 s**.
- **LLM:** **MiniCPM5-2B** (`architectures: ["LlamaForCausalLM"]`, `num_hidden_layers: 42`, `hidden_size: 2048`, `intermediate_size: 6144`, `num_attention_heads: 16`, `num_key_value_heads: 2`, `head_dim: 128`, `vocab_size: 130560`, `rope_theta: 5000000`, `dtype: bfloat16`, `sdpa`). Adapted with **LoRA `r=16, α=32, dropout=0.05` on `q/k/v/o`**.
- **Auxiliary heads/losses (Table 19):** Cross-entropy (next-token prediction; answers scored by sentence likelihood) + **OC-softmax** authenticity loss (weight `0.1`, pooled audio tokens) + **per-token head** (`LayerNorm(h) → Linear(h, 1)`, weight `0.3` in RT, classifies each 0.16 s frame token genuine/synthesized).
- **3 Training Stages (Table 19):**
  - PA (Perception Alignment: tokenizer + encoder DoRA, LLM frozen): Base `8k` (bs 32) / Plus `79.2k` (6 balanced epochs, bs 64), lr `1e-4`, warmup `5%` / `2%`.
  - QT (Forensic Question Tuning: LoRA + tokenizer, encoder frozen): `20k` steps, tok lr `5e-5`, LoRA lr `1e-4`.
  - RT (Grounded Rationale Tuning + 20% counterfactual reversed-localization examples): `10k` steps, tok lr `1e-5`, LoRA lr `2e-5`.

##### Training Corpora (ALL 23 corpora — Section 4 / Figure 4)
- **VeriSpoof-Base (`0.38 M` utterances, official train splits only):**
  - 8 detection corpora: `ASVspoof 2019 LA`, `ASVspoof 5`, `SpoofCeleb`, `MLAAD`, `STOPA`, `DFADD`, `LibriSeVoc`, `CodecFake+`.
  - 3 partial-spoof corpora (rationales): `PartialSpoof`, `HAD`, `PartialEdit`.
- **VeriSpoof-Plus (`4.4 M` total = Base + `4.0 M` added, 12 extra corpora, balanced over 211 spoof sources [MLAAD grouped into 82 arch families] & 18 bona fide sets):**
  - +7 spoof corpora: `ASVspoof 2015`, `ADD 2022 train/dev`, `Fake-or-Real` (norm), `ReplayDF`, `SpeechFake`, `WaveFake`, `Codecfake` (`F01–F06`).
  - +5 bona fide corpora: `Common Voice 15.0` subset, `LibriSpeech`, `AISHELL-3`, `GigaSpeech`, `CN-Celeb2`.
- **Held out:** MLAAD unseen-model & unseen-arch generators (also stripped from SpeechFake: `ChatTTS, FireRedTTS, Parler-TTS, StyleTTS 2`); `CodecFake+ CoSG` (unseen codec-based generators).
- **Languages (HI / TA / TE check):** **0 mentions of Hindi, Tamil, Telugu, or Indic anywhere in the VeriSpoof paper PDF!** Multilingual coverage comes indirectly via `Common Voice 15.0 subset`, `MLAAD`, `SpeechFake`, and test-only `XMAD-Bench` (7 langs; Plus uses `AISHELL-3` bf for 1,001 XMAD trials — Table 17). Primary focus is EN + ZH (`AISHELL-3`, `CN-Celeb2`, `ADD22`, `HAD`).

##### Precision, VRAM, Latency & Turing T4 FP16 Compatibility (§6.9, Table 15, Table 16, `encoder.py`, `model.py`)
- **Inference VRAM (bf16):** `2.85 B` params ≈ **`5.3 GiB`** frozen weights; single 8 s recording + rationale ≈ **`6–7 GiB`** (fits 8 GB RTX 3060 Ti/4060); batch 16 ≈ **`12 GB`**.
- **Training Peak VRAM (Table 15, global batch 32, L40S):**
  - No ckpt (released Base): PA `45.3 GiB` / QT `21.4 GiB` / RT `24.6 GiB` (~14 GPU-h total; 50 / 24 / 18 ex/s).
  - With grad ckpt (mb 32): PA `16.8` / QT `11.1` / RT `14.4 GiB` (fits single 24 GB RTX 3090/4090).
  - Est. with grad ckpt (mb 8): PA `≈9` / QT `≈7` / RT `≈8 GiB`.
- **Latency (Table 16, A100, VeriSpoof-Base rationale generation):** PyTorch bs=1: **`2.24 s/rec`**; vLLM bs=1: **`0.50 s`** (4.5×); vLLM bs=64: **`0.05 s`** (46×).
- **Turing T4 / FP16 Warning (VERBATIM from §6.9 + code inspection):** *"The code runs in bf16, which needs an Ampere or newer GPU (RTX 30-series, A10, L4 or later); **GPUs without bf16 such as the T4 or V100 would need fp16 or fp32, which we have not tested.**"* Furthermore, `verispoof/encoder.py` **hardcodes `with torch.autocast("cuda", dtype=torch.bfloat16):`** and `config.json` sets `"llm_dtype": "bfloat16"`, so running FP16 on T4 requires patching source code and testing for FP16 overflow.

##### Benchmarks vs DF-Arena-1B, Commercial APIs & SpoofRadar (Table 1, `docs/bench.json`, Table 17)
*(NOTE: **`AASIST4` has 0 mentions in VeriSpoof** — papers are contemporaneous Nov/Dec 2026 releases.)*

**Table 1 — 14 Speech-DF-Arena Sets (EER %, snapshot 31 Oct 2026):**
| System | Kind | ITW | LA19 | LA21 | DF21 | ASV5 | FoR | Codec | A22T1 | A22T3 | A23R1 | A23R2 | DFADD | LSV | SONAR | Mean | Pooled |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teffic-Audio | prop. | 1.32 | 0.24 | 2.04 | 0.26 | 1.41 | 0.97 | 0.75 | 7.03 | 0.84 | 0.36 | 1.84 | 0.00 | 0.00 | 0.25 | 1.24 | 1.45 |
| Modulate VELMA-2 | prop. | 1.27 | 0.30 | 1.33 | 0.33 | 0.38 | 0.13 | 1.54 | 5.06 | 1.17 | 1.04 | 1.74 | 0.00 | 0.27 | 0.89 | 1.10 | 1.59 |
| Hiya Authenticity v1 | prop. | 0.67 | 0.30 | 1.01 | 1.32 | 0.79 | 0.00 | 5.73 | 12.10 | 1.19 | 1.98 | 4.01 | 0.02 | 0.00 | 0.48 | 2.11 | 2.32 |
| DF-Arena-1B | open | 0.91 | 1.14 | 4.66 | 1.75 | 17.25 | 2.92 | 8.37 | 22.21 | 2.20 | 5.08 | 11.54 | 0.00 | 0.15 | 1.09 | 5.66 | 9.52 |
| DF-Arena-500M | open | 1.76 | 1.09 | 4.23 | 3.30 | 12.39 | 2.30 | 6.36 | 23.98 | 2.77 | 7.47 | 12.30 | 0.00 | 0.12 | 1.90 | 5.71 | 10.88 |
| XLS-R + SLS | open | 7.46 | 0.23 | 2.87 | 1.91 | 18.76 | 5.08 | 33.44 | 33.95 | 15.74 | 19.37 | 21.10 | 7.54 | 1.97 | 24.72 | 13.87 | 16.08 |
| Nes2Net-X | open | 7.75 | 0.12 | 2.17 | 1.49 | 22.06 | 6.32 | 39.34 | 34.47 | 26.56 | 21.14 | 18.45 | 11.15 | 2.88 | 31.54 | 16.10 | 17.37 |
| **VeriSpoof-Base** | ours | 1.20 | 0.49 | 5.48 | 0.97 | 2.59 | 5.39 | 4.97 | 14.05 | 3.87 | 5.01 | 10.61 | 0.00 | 0.02 | 5.19 | **4.28** | **4.43** |
| **VeriSpoof-Plus** | ours | 1.90 | 0.22 | 3.44 | 1.24 | 3.40 | 0.09 | 0.12 | 8.65 | 1.18 | 0.50 | 2.41 | 0.00 | 0.02 | 1.92 | **1.79** | **2.14** |

- **SpoofRadar v1.0 (16 sets, 2,460,822 trials, `docs/bench.json` & Table 17):** `Teffic-Audio` `1.37%` (Acc `98.63`, F1 `98.12`) · `WavLM-L (Teffic)` `3.65%` · **`VeriSpoof-Plus` `4.04%`** (Acc `95.96`, F1 `94.54`) · **`VeriSpoof-Base` `4.23%`** (Acc `95.77`, F1 `94.29`) · `DF Arena 500M V1` `9.96%` · `GRL` `13.25%` · `XLSR-SLS` `15.97%`. On `XMAD-Bench` (102,220 trials): Base `0.24%` (no train), Plus `1.33%` (AISHELL-3 bf); `SpoofCeleb`: Base `0.20%`, Plus `0.04%`. *(Caveat: Plus overlaps with LA19, ASV5, ADD22/23-via-ADD22, Codecfake, FoR, LibriSeVoc, DFADD, SpoofCeleb.)*

##### Partial-Spoof Localization, Reasoning & Robustness (Tables 3, 4, 8, 9, 11, 12, 13)
- **Table 12 — Localization (0.16 s grid):**
  - `VeriSpoof-Base` stated-span **IoU**: HAD `0.61`, PartialEdit `0.58`, PartialSpoof `0.25`, LlamaPS `0.31`.
  - Per-token head **F1**: HAD `0.91`, PartialEdit `0.79`, PartialSpoof `0.74`, LlamaPS `0.82`.
  - LLM ablation (MiniCPM5-2B vs Qwen2.5-1.5B vs Qwen3-1.7B): MiniCPM5-2B IoU `0.64 / 0.59 / 0.27 / 0.31` vs Qwen2.5-1.5B `0.35 / 0.36 / 0.24 / 0.30` vs Qwen3-1.7B `0.25 / 0.38 / 0.19 / 0.30`.
- **Table 13 — Reasoning vs Direct (500 utts/set, %):**
  - `Base`: PartialEdit `99.6` reason vs `78.4` direct; MLAAD unseen `97.4` vs `85.8`; CoSG `97.6` vs `91.8`; PartialSpoof `91.2` vs `90.2`; HAD `99.0` vs `99.0`; LlamaPS `92.2` vs `87.4`.
  - **`Plus` collapse on direct partial-spoof:** HAD **`48.4%`** direct vs **`97.6%`** reasoning; PartialSpoof **`80.0%`** direct vs **`89.2%`** reasoning; PartialEdit `94.4%` vs `99.6%`; LlamaPS `88.4%` vs `90.2%`.
- **Table 11 — Grounded verification & Counterfactual faithfulness (`Base`):** BW acc `0.64–0.91`, SNR `0.88–0.99`, Level `0.95–1.00`, Clip `0.73–1.00`. `Flip`/`Para.` = **`1.00`** on almost every set (`0.96` MLAAD para, `0.99` LlamaPS para; overall `99.5%` vs `73.8%` without counterfactual training).
- **Table 3 — Robustness to aug (noise/reverb/codecs) & logged cond. (up to 10k trials):**
  - `LA19` clean→aug→cond: Base `0.56→5.93→5.00%` · Plus `0.18→5.65→3.87%`
  - `DFADD` clean→aug→cond: Base `0.00→2.64→1.84%` · Plus `0.00→2.13→1.60%`
  - `LibriSeVoc` clean→aug→cond: Base `0.00→10.31→5.67%` · Plus `0.00→7.72→4.33%`
  - `ASV21 LA` (telephony): Base `5.17%` (full `5.48%`), Plus `3.18%` (full `3.44%`). `ASV21 DF`: Base `1.07%`, Plus `0.76%`.
- **Table 4 — Source verification EER (%) under aug/cond:** `MLAAD aug`: Base `30.33`, Plus `23.43`; `MLAAD cond`: Base `36.70`, Plus `29.95`; `STOPA aug`: Base `29.00`, Plus `22.97`; `STOPA cond`: Base `31.70`, Plus `25.55`. Recording-condition acc: Base `75.9%`, Plus `81.3%`.
- **Table 9 — Shortcut probes (error % before → after both-class post-proc):** 2 kHz HP: ITW `11.9→3.7`, ASV5 `11.6→1.7`, LA19 `26.8→7.4`; 0.5 s silence pad ASV5 `12.4→4.0`; +10 dB clipping ASV5 `15.6→8.4`.
- **Table 8(a) Representation ladder (key jumps):** Moving R0 (precomputed L8/11 4 s) → R3 (in-loop + 8 s + 25-layer mix) drops ASV5 `9.56→5.80%`; +DoRA (R5) Det clean `3.78→2.89%`, deg `8.39→6.33%`; +narrowband codecs (R6) ASV5 `5.95→4.27%`; MiniCPM5-2B (R7) ASV5 `4.27→3.43%`; +both-class post-proc (R8) Det clean `2.61→1.84%`.
- **Key limitations:** (1) `Plus` slightly worsens ASV5 (`2.59→3.40%`), ITW (`1.20→1.90%`), DF21 (`0.97→1.24%`), and direct partial-spoof detection (`HAD` 48.4%), (2) `Plus` acoustic-model acc under unseen vocoder drops (`84.7→69.8%`), (3) bf16-only tested (T4/V100 untested), (4) no training code released yet, (5) no dedicated telephony/replay-benchmark breakdown beyond `LA21` and `ReplayDF` in train, (6) no explicit Indic/HI/TA/TE evaluation.

---

#### 3. `RealComm` v2 (`arXiv:2610.27459v2`, 9 Dec 2026)
**Primary sources:** [arXiv PDF v2](https://arxiv.org/pdf/2610.27459) · [GitHub `AmphionTeam/RealComm`](https://github.com/AmphionTeam/RealComm) · HF `wli3221134/RealComm` (gated; benchmark-only release = 23,520 calls + 560 digital = 24,080 files; RealCommTrain NOT released).

##### Benchmark Design & All 42 Test / 44 Train Conditions (Tables I, II, III)
- **Digital source pool:** 2,800 utterances (50% EN / 50% ZH, 50% bf / 50% spoof; 7 TTS: `CosyVoice2`, `F5-TTS`, `FlexiVoice`, `IndexTTS2`, `MaskGCT`, `Vevo2`, `MiniMax`). Split: Train `1,792` (call subset `224 × 44 = 9,856`), Dev `448` (`56 × 44 = 2,464`), Test `560` (`560 × 42 = 23,520`). Mean dur: Digital `5.34 ± 1.31 s`, Call `5.49 ± 1.31 s`.
- **Directed rings (8 directed routes/ring):**
  - Train/Dev ring: `Mate70 Pro ↔ iPhone ↔ Samsung ↔ Oppo ↔ Mate70 Pro` (Oppo train-only).
  - Test ring: `Mate70 Pro ↔ Samsung ↔ iPhone ↔ Vivo ↔ Mate70 Pro` (Vivo test-only; `Samsung ↔ iPhone` shared).
- **Exact 42 test conditions** (Table II denoising switch: `Yes`=off+on = 2, `NA`=unavailable = 1; **2 outgoing routes per caller**):
  - `OtA–Handset` (`H`): Mate70 (Yes), Samsung (Yes), iPhone (Yes), Vivo (NA) → `(2+2+2+1)×2 =` **14 conditions** (`7,840` recs).
  - `OtA–Speakerphone` (`S`): Mate70 (Yes), Samsung (Yes), iPhone (Yes), Vivo (Yes) → `(2+2+2+2)×2 =` **16 conditions** (`8,960` recs).
  - `LtM` (line-to-microphone, `L`): Mate70 (Yes), Samsung (NA), iPhone (Yes), Vivo (NA) → `(2+1+2+1)×2 =` **12 conditions** (`6,720` recs).
  - Sum: `14 + 16 + 12 = 42` test conditions (`18 × 560 = 10,080` matched off/on pairs + `6 × 560 = 3,360` NA). Devices/OS: Huawei Mate70 Pro (HarmonyOS 6.1.0.135 SP8, Call noise reduction), iPhone 15 Pro (iOS 26.6.1, Voice Isolation), Samsung Galaxy S25+ (Android 16, Voice focus), Oppo Find X9 (ColorOS 16.0.1, Clear Voice), Vivo X300 Pro (OriginOS 6, Voice Isolation). OtA playback: Huawei Sound X speaker, **20 cm** fixed distance (test), 1 m floor height.
- **Cellular vs Wi-Fi:** **NOT varied or reported anywhere in the paper** (0 hits for `wifi`/`cellular`/`4G`/`5G`/`VoLTE`; paper explicitly states *"collection logs do not identify the codec or bitrate negotiated on the call"*).

##### Zero-Shot EERs (Fig. 2 PNG inspected at high-res + §VI text)
- **Digital → Call (Fig. 2a exact printed values):**
  - `WavLM-L`: `4.64% → 40.00%` (`+35.36 pp`)
  - `Whisper`: `15.71% → 47.88%` (`+32.17 pp`)
  - `AASIST`: `7.50% → 40.19%` (`+32.69 pp`)
  - `Teffic-Audio`: `0.00% → 37.95%` (`+37.95 pp`; FP32 re-eval `37.94%`)
  - `DF Arena`: `7.86% → 38.77%` (`+30.91 pp`)
- **OtA–Handset vs OtA–Speakerphone vs LtM (Fig. 2b — exact numbers only where printed in text; other bars unlabelled in PDF):**
  - `WavLM-L`: Handset **`41.96%`**, Speakerphone **`45.33%`**, LtM **`23.72%`**
  - `Teffic-Audio`: Handset **`41.10%`**, Speakerphone **`41.70%`**, LtM **`16.46%`**
  - `Whisper`, `AASIST`, `DF Arena`: *exact decimals not printed in text/figure (visual bars only: LtM ~34/26/25%, OtA ~49–50/45/44%).*
- **Denoising Off vs On (Fig. 2c, 10,080 matched pairs):** All 5 detectors lower pooled EER with denoising ON. Exact text number given only for `AASIST`: **`42.70% → 40.18%`** (*other 4 detectors' bars are unlabelled in PDF*). Note quality interaction: enabling denoising *raises* speakerphone WER/CER by `+3.96 / +3.48 pp`, but *lowers* LtM WER/CER by `-2.72 / -1.38 pp`.
- **TTS Generator Heatmap — Fig. 2(e) Digital & Fig. 2(f) Call (EER %, ALL 35+35 cells read verbatim from `realcomm_p6-06.png`):**

| Detector | CosyVoice2 (Dig/Call) | F5-TTS (Dig/Call) | FlexiVoice (Dig/Call) | IndexTTS2 (Dig/Call) | MaskGCT (Dig/Call) | Vevo2 (Dig/Call) | MiniMax (Dig/Call) |
|---|---:|---:|---:|---:|---:|---:|---:|
| WavLM-L | `0.00 / 42.26` | `0.00 / 35.30` | `0.00 / 40.60` | `0.00 / 37.80` | `0.00 / 38.33` | `0.00 / 37.08` | `22.50 / 47.67` |
| Whisper | `10.00 / 47.50` | `2.32 / 43.81` | `27.50 / 49.88` | `15.00 / 47.37` | `7.32 / 47.32` | `20.00 / 49.94` | `17.50 / 49.70` |
| AASIST | `2.86 / 40.17` | `0.00 / 33.10` | `14.82 / 43.23` | `5.00 / 39.58` | `2.32 / 41.25` | `9.64 / 39.35` | `7.50 / 43.70` |
| Teffic-Audio | `0.00 / 40.30` | `0.00 / 33.15` | `0.00 / 37.26` | `0.00 / 36.31` | `0.00 / 34.04` | `0.00 / 35.96` | `0.00 / 47.86` |
| DF Arena | `6.96 / 45.17` | `0.54 / 37.19` | `0.54 / 37.14` | `2.50 / 31.12` | `0.54 / 37.14` | `0.54 / 33.86` | `32.50 / 49.64` |

- **Quality/spectral correlations (Fig. 3 & Fig. 5):** Dig→Call: EN WER `0.71→10.12%`, ZH CER `1.19→7.18%`, bf SIM `0.747→0.503`, spoof SIM `0.754→0.537`, DNSMOS `3.32→2.57`. Spearman vs EER increase: DNSMOS `0.72–0.90`, WER/CER `0.65–0.80`, SIM `0.64–0.81`, **4–8 kHz energy-share loss `-0.22 to +0.11`** (does NOT explain difficulty!). OtA midband 1–2 kHz share drops `6.81% → 1.84% (H) / 2.25% (S)` vs LtM `6.79%`.

##### `RealComm-Aug` Pipeline, Params & Order (§VIII-A, Fig. 6)
**Scenario probabilities (drawn per utterance):** Preserve original `0.20` · Acoustic-only `0.08` · Device-output `0.06` · File-output `0.06` · **Direct-call (LtM-like) `0.30`** · **Acoustic-call (OtA-like) `0.30`**.
**4 ordered stages:**
1. **Acoustic environment** (bypassed on LtM-like direct-call): RIRs (`RIRS_NOISES` + 4 public DBs) + `MUSAN` / Gaussian noise (alone or together; injected *before* device/call processing).
2. **Device response & processing:** Measured mic/smartphone IRs (`MicIRP`, `MADIR`, `POLIPHONE`) or smooth EQ + capture noise + low-amplitude gating, soft clipping / convolutive nonlinear perturbation, level control, dynamic compression, linear bit-depth quantization. (Direct call uses optional EQ only, no mic IR.)
3. **File & communication coding:**
   - File branch (**13 uniform configs**): MP3 `{32, 64, 128, 192, 256}` kbps · AAC `{16, 32, 64, 96, 128}` kbps · Vorbis `{32, 64, 96}` kbps.
   - Call branch (**23 uniform configs**, with filtering+resampling): GSM `13` kbps · Opus `4–30` kbps · Speex `3.95–34.2` kbps · G.711 A-law/μ-law @ 8 kHz · G.723.1 `6.3` kbps.
4. **Packet-loss simulation & receiver output:** Independent or burst masks on **20-ms decoded frames** (replaced with silence or repeated preceding frame). No receiver-side replay/room/noise.
- **Missing details (explicitly noted):** Exact SNR/dB/RT60/clipping/mask-rate numeric bounds and citations live in **Supplementary Sections S2–S4**, which are **not included** in the 14-page arXiv PDF or `AmphionTeam/RealComm` GitHub repo (repo has README + 2 images only).
- **Stage-by-stage ablation:** **NOT present in `2610.27459v2`!** Only full-pipeline comparisons (`F`, `A`, `T`, `A+T`, `LoRA`, `A⊕T`) are reported in Tables IV & V.

##### Adaptation & Gated Adaptation Results (Tables IV & V, EER %)
**Gated adaptation `A⊕T` (§VIII-C/D):** Freezes `A` (`Teffic-Audio`, AdamW `4e-6`, bs 128, 10 ep); logistic-regression gate on standardized `(μ, σ)` of frozen layer-6 output `H6` estimates `π(x)`, strength **`g(x) = max{0, 2π(x) - 1}`**, rank-`r` updates `s·Bℓ·Aℓ` on `q/k/v/o` of layers `7–24` + head copy (`616` steps × `32` ex, `9,856` calls = 21% of 46,856 pool). *(Exact `r` and `s` are in unavailable Supplementary S4.)*

| Detector | Setting | RCB | LA21 | ASV5 | ITW | C3 (PSTN) | WB | NB | C11 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teffic-Audio | F | 37.94 | 2.04 | 1.41 | **1.32** | 3.76 | 2.01 | 2.75 | 0.35 |
| Teffic-Audio | A (RealComm-Aug) | 34.92 | 1.43 | **1.40** | 1.85 | **2.22** | **0.73** | **1.11** | **0.20** |
| Teffic-Audio | T (RealCommTrain) | 23.84 | 1.89 | 2.80 | 1.81 | 3.25 | 1.78 | 3.70 | 0.36 |
| Teffic-Audio | A+T | 22.37 | **1.40** | 2.08 | 2.17 | 2.37 | 1.06 | 1.88 | 0.31 |
| Teffic-Audio | LoRA on F | 23.89 | 1.96 | 3.37 | 1.52 | 3.55 | 3.21 | 4.36 | 0.49 |
| Teffic-Audio | LoRA on A+T | 20.71 | 1.53 | 2.60 | 2.11 | 2.79 | 1.54 | 2.09 | 0.31 |
| **Teffic-Audio** | **A⊕T (gated)** | **10.37** | 1.56 | 1.60 | 1.89 | 2.58 | 0.91 | 1.51 | **0.20** |
| WavLM-L | F / A / T / A+T | `40.00 / 38.71 / 35.48 / 34.16` | `2.06 / 1.74 / 2.16 / 1.85` | `6.75 / 4.37 / 7.37 / 4.50` | `1.19 / 1.19 / 1.29 / 1.44` | `4.04 / 2.16 / 4.13 / 2.22` | `4.26 / 2.90 / 5.22 / 3.09` | `7.40 / 4.96 / 8.69 / 5.07` | `2.50 / 2.12 / 2.99 / 1.93` |
| AASIST | F / A / T / A+T | `40.19 / 38.49 / 37.96 / 36.90` | `12.92 / 10.97 / 13.01 / 12.43` | `16.59 / 16.79 / 14.96 / 19.81` | `2.04 / 2.18 / 2.06 / 2.82` | `23.07 / 16.46 / 22.03 / 15.84` | `18.69 / 18.21 / 15.47 / 22.03` | `22.53 / 21.60 / 22.38 / 26.00` | `9.58 / 10.37 / 9.07 / 13.60` |

*(Gate false-open / recall stats: opens on `98.7%` of RCB trials, `0.57%` ITW, `7.14%` LA21, `2.74%` ASV5; held-out miss `0.51%`, worst condition `21.4%` [Mate70→iPhone, speakerphone, denoising on]; note gate opens preferentially on spoof vs bf on public sets [e.g. LA C3: 26.9% spoof vs 4.1% bf]!)*

---

#### 4. `RTCFake` (`arXiv:2604.23742`) & ICASSP 2027 `RTC-SDD` Challenge
**Primary sources:** [arXiv HTML](https://arxiv.org/html/2604.23742) · [HF `JunXueTech/RTCFake`](https://huggingface.co/datasets/JunXueTech/RTCFake) (README gated/restricted) · [GitHub `JunXue-tech/RTC-SDD`](https://github.com/JunXue-tech/RTC-SDD) · [Challenge Site](https://junxue.tech/rtc-sdd-challenge/)

##### Dataset Configuration (Tables 1, 5, 6, 7, 9)
- **~600 h bilingual (EN/ZH)** paired offline/online speech across **10 generators** (`G01` F5-TTS, `G02` OpenAudio-S1, `G03` VOXCPM, `G04` LLaSA, `G05` IndexTTS2, `G06` Doubao, `G07` SparkTTS [TTS]; `G08` CosyVoice, `G09` SeedVC, `G10` ChatterboxVC [VC]), **7 RTC platforms** (`P01` Zoom, `P02` QQ, `P03` WeChat, `P04` DingTalk, `P05` Lark, `P06` VooV, `P07` Telegram), **7 noise conditions** (`S01` Clean, `S02` Office, `S03` Coffee, `S04` Echo, `S05` Rain, `S06` Footsteps, `S07` Keyboard).
- **Splits (Table 6 & 7):**
  - Train: `G01–G04, G08–G09`; `P01–P02` (Zoom, QQ); 55F/50M; Real `7,463` off / `6,890` on; Fake `31,197` off / `30,235` on.
  - Dev: same gens; `P01–P03`; 10F/11M; Real `1,452` off / `1,397` on; Fake `6,287` off / `6,068` on.
  - Eval: ALL `G01–G10`, ALL `P01–P07`; 95F/86M; Real `14,948` off / `22,737` on; Fake `74,806` off / `113,596` on.

##### Exact Per-Platform & Offline vs Online EERs (Table 2, %)
| Train Data | Offline | P01 Zoom | P02 QQ | P03 WeChat | P04 DingTalk | P05 Lark | P06 VooV | P07 Telegram | Online avg | All |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ASVspoof2019 | 51.15 | 54.68 | 29.70 | 49.71 | 53.87 | 49.45 | 48.23 | 43.67 | 49.40 | 50.28 |
| DFADD | 47.86 | 50.45 | 39.49 | 46.70 | 48.38 | 47.73 | 48.26 | 46.42 | 47.56 | 47.71 |
| ASVspoof5 | 42.49 | 48.76 | 29.99 | 44.09 | 46.86 | 45.72 | 44.88 | 44.66 | 44.92 | 43.71 |
| FSW | 43.81 | 38.38 | 58.19 | 43.02 | 40.94 | 43.52 | 44.52 | 43.50 | 43.55 | 43.68 |
| CodecFake | 42.25 | 52.90 | 23.74 | 39.96 | 47.55 | 40.11 | 43.59 | 40.33 | 41.55 | 41.90 |
| speechfake-BD | 35.36 | 47.48 | 24.16 | 38.17 | 44.00 | 37.64 | 38.02 | 40.38 | 40.01 | 37.69 |
| SpoofCeleb | 29.56 | 40.05 | 30.70 | 35.16 | 38.54 | 36.41 | 32.48 | 40.33 | 38.55 | 34.06 |
| CD-ADD | 33.86 | 42.13 | 26.66 | 32.11 | 40.32 | 35.10 | 34.07 | 31.57 | 34.01 | 33.95 |
| Off | 5.42 | 6.79 | 20.40 | 13.10 | 12.56 | 16.72 | 16.07 | 19.05 | 13.79 | 9.60 |
| On | 9.57 | 5.05 | 7.30 | 8.05 | 8.79 | 10.53 | 11.77 | 11.80 | 8.35 | 8.96 |
| Mix | 6.09 | 4.93 | 8.85 | 8.10 | 8.53 | 10.97 | 11.65 | 12.18 | 8.57 | 7.33 |
| **PCL \*** | **4.84** | **3.79** | **6.24** | **7.03** | **6.76** | **8.51** | **10.17** | **8.75** | **6.77** | **5.81** |

##### Noise Conditions (Table 3, EER %, avg over offline + online)
| Train | S01 Clean (seen) | S02 Office | S03 Coffee | S04 Echo | S05 Rain | S06 Footsteps | S07 Keyboard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 7.68 | 17.24 | 16.05 | 16.56 | 18.65 | 14.28 | 15.28 |
| On | 6.66 | 12.33 | 12.60 | 17.34 | 14.30 | 11.27 | 11.92 |
| Mix | 5.63 | 12.80 | 12.72 | 16.92 | 13.61 | 12.11 | 10.80 |
| **PCL** | **3.88** | **10.95** | **9.30** | **13.40** | **13.09** | **9.57** | **9.53** |

##### Per-Generator Breakdown
- **NOT reported in `arXiv:2604.23742`** (no per-generator EER table or figure; Tables 5 & 9 only list the 10 generators and URLs).

##### PCL (Phoneme-Guided Consistency Learning) Formula, Hyperparameters & Ablations
- **Phoneme aligner:** [`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) predicts frame-level phoneme boundaries.
- **Equations (§4.2):**
  1. Phoneme pooling: $\mathbf{p}_k = \frac{1}{|f_k|} \sum_{t \in f_k} h_t$ for both offline ($\mathbf{p}^{(a)}$) and online ($\mathbf{p}^{(b)}$) sequences.
  2. Consistency loss: $\mathcal{L}_{\mathrm{pcl}}(\mathbf{p}^{(a)}, \mathbf{p}^{(b)}) = D_{\mathrm{MSE}}(\mathbf{p}^{(a)} \| \mathbf{p}^{(b)})$.
  3. Total objective: $\mathcal{L} = \frac{1}{2}\big(\mathcal{L}_{\mathrm{ce}}(\mathbf{z}^{(a)}, \mathbf{y}) + \mathcal{L}_{\mathrm{ce}}(\mathbf{z}^{(b)}, \mathbf{y})\big) + \lambda\,\mathcal{L}_{\mathrm{pcl}}(\mathbf{p}^{(a)}, \mathbf{p}^{(b)})$.
- **Hyperparameters (Table 8, `W2V+AASIST`):** Model size `3M` (backend/reported), 16 kHz, `RawBoost` aug, `Adam`, `lr=1e-6`, `wd=1e-4`, `100` epochs, early stop `10` epochs, CE + MSE. **Exact numeric `λ` value is NOT stated in text**; the `λ` sweep (`Fig. 6`, `PCR2.svg`) is a path-outlined SVG with no `<text>` elements.
- **Table 4 — Feature Granularity × Strategy Ablation (avg offline + online EER %):**
  - Phoneme features + FCL: `8.34%`
  - Phoneme features + PCL: `7.52%`
  - Frame features + FCL: `6.55%`
  - **Frame features + PCL: `5.81%`**

##### ICASSP 2027 `RTC-SDD` Grand Challenge (`junxue.tech/rtc-sdd-challenge/` & `JunXue-tech/RTC-SDD`)
- **Metric:** `Weighted Macro-F1 = λ·Clean_MacroF1 + (1 - λ)·Noisy_MacroF1` with **`λ = 0.3`** (70% weight on noisy online subset!).
- **Timeline:** Sep 1, 2026 progress stage · Nov 9, 2026 final eval · Nov 16, 2026 submission deadline · Dec 4, 2026 results announced · Jan 7, 2027 2-page paper deadline (top 5 invited to ICASSP 2027 + IEEE OJ-SP).
- **Official Baselines (`JunXue-tech/RTC-SDD`, RawBoost + 64,600 samples, bs 32, 100 ep):**
  - `XLS-R + AASIST`: Progress `91.47 / 64.36 / 72.50` · **Eval `90.81` clean / `64.38` noisy / `72.31` weighted Macro-F1**.
  - `XLS-R + Nes2Net`: Progress `91.01 / 58.84 / 68.49` · **Eval `90.80` clean / `59.30` noisy / `68.75` weighted Macro-F1**.
- **HF `JunXueTech/RTCFake` file tree (public API, README gated):** `data/meta/{audio_metadata,dev_offline_online_pairs,progress_eval_offline_online_pairs,train_offline_online_pairs}.csv`, `data/protocols/{challenge/,paper/,train_label.txt,dev_label.txt}`, `data/wav/{train,dev,progress,eval,offline_progress_eval}.tar.gz`.

---

## Appendix C — Verbatim Primary Extraction: `DeepTrace-Bench`, Arena v4, `AntiDeepfake`, `RAPTOR` & Repo Audits

All requested leaderboards, raw DeepTrace-Bench CSV/JSON files, arXiv HTML papers (`2506.21090v4`, `2603.06164v1`, `2612.23279v1`), official repo source files, licenses, and GitHub/HF issues were fetched directly and parsed verbatim. Every number and URL below comes directly from retrieved tool output (none fabricated).

---

### 1. DeepTrace-Bench Exact Per-Language Results, Generator Miss Rates, Shortcut Probes & Overlap Flags

- **Repo**: `https://github.com/Colombo-HCI-Lab/deeptrace-bench` (public since 2026-10-05; **no license chosen yet** per README).
- **Site**: `https://colombo-hci-lab.github.io/deeptrace-bench/results/`
- **Models**: 11 audio models (`antideepfake_mms_300m`, `antideepfake_w2v_small`, `df_arena_1b`, `df_arena_500m`, `xlsr_sls`, `nes2net_x`, `xlsr_mamba`, `xlsr_aasist`, `aasist`, `aasist_l`, `aasist3`). **`MMS-1B` is NOT in DeepTrace-Bench.** Also `asvspoof2019_la_eval` and `mlaad_hi` were not run for `antideepfake_*` or `df_arena_*`.
- **Scoring setup**: `4.04 s` audio windows (`summary.json`), `mean` pooling default, failed clips counted.

#### 1A. Overall Metrics by Dataset (EER% / AUC / R@1%FPR / R@5%FPR / Verdict)

##### `in_the_wild` (n=31,779; real=19,963 / fake=11,816; English) — all `clean`
| Model | EER% | AUC | R@1%FPR | R@5%FPR | thr |
|---|---:|---:|---:|---:|---:|
| `df_arena_1b` | 0.66% | 0.9990 | 99.44% | 99.72% | 0.7747 |
| `df_arena_500m` | 1.51% | 0.9986 | 98.13% | 99.40% | 0.9986 |
| `antideepfake_w2v_small` | 4.23% | 0.9926 | 90.59% | 96.25% | 0.0651 |
| `antideepfake_mms_300m` | 4.29% | 0.9909 | 90.09% | 96.12% | 0.0149 |
| `xlsr_mamba` | 6.29% | 0.9811 | 76.88% | 92.37% | 0.9981 |
| `xlsr_sls` | 6.73% | 0.9812 | 68.93% | 90.79% | 1.0000 |
| `nes2net_x` | 7.34% | 0.9741 | 46.64% | 88.88% | 0.9949 |
| `xlsr_aasist` | 10.79% | 0.9606 | 69.55% | 82.87% | 0.9993 |
| `aasist3` | 30.80% | 0.7662 | 0.00% | 13.82% | 0.9988 |
| `aasist` | 44.05% | 0.5778 | 1.03% | 3.98% | 0.7899 |
| `aasist_l` | 44.83% | 0.5824 | 1.16% | 5.49% | 0.9527 |

##### `deepfake_eval_2024_audio` (n=1,980; real=1,167 / fake=813; multilingual) — all `clean`
| Model | EER% | AUC | R@1%FPR | R@5%FPR | thr |
|---|---:|---:|---:|---:|---:|
| `df_arena_1b` | 26.99% | 0.8220 | 20.66% | 39.48% | 0.2502 |
| `antideepfake_mms_300m` | 33.16% | 0.7309 | 15.50% | 32.10% | 0.0576 |
| `df_arena_500m` | 34.62% | 0.7265 | 15.74% | 23.12% | 0.5704 |
| `xlsr_sls` | 35.39% | 0.6858 | 5.41% | 16.36% | 0.7788 |
| `antideepfake_w2v_small` | 38.56% | 0.6847 | 12.55% | 22.63% | 0.0410 |
| `nes2net_x` | 38.87% | 0.6491 | 4.92% | 13.53% | 0.4631 |
| `aasist3` | 43.96% | 0.5839 | 0.00% | 6.77% | 0.9828 |
| `xlsr_mamba` | 44.90% | 0.5644 | 2.46% | 10.33% | 0.8645 |
| `xlsr_aasist` | 47.11% | 0.5604 | 2.95% | 9.96% | 0.8510 |
| `aasist` | 49.70% | 0.5154 | 1.60% | 7.38% | 0.8015 |
| `aasist_l` | 50.92% | 0.4849 | 2.46% | 6.40% | 0.8701 |

##### `av_deepfake1m_audio_quick` (n=2,000; real=1,000 / fake=1,000)
| Model | EER% | AUC | R@1%FPR | R@5%FPR | `audio_modified` FNR | `both_modified` FNR | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `df_arena_500m` | 33.50% | 0.7405 | 3.20% | 19.60% | 30.80% | 35.60% | `clean` |
| `antideepfake_mms_300m` | 34.00% | 0.6977 | 1.90% | 14.10% | 32.40% | 35.60% | **`source_overlap`** (`voxceleb2`) |
| `df_arena_1b` | 37.80% | 0.6679 | 3.90% | 10.50% | 36.20% | 39.40% | `clean` |
| `aasist3` | 40.40% | 0.6402 | 1.70% | 7.70% | 39.20% | 41.60% | `clean` |
| `nes2net_x` | 40.50% | 0.6289 | 2.80% | 8.80% | 39.40% | 40.60% | `clean` |
| `antideepfake_w2v_small` | 40.60% | 0.6346 | 5.40% | 11.60% | 42.20% | 39.00% | **`source_overlap`** (`voxceleb2`) |
| `xlsr_sls` | 42.00% | 0.6194 | 1.40% | 10.40% | 42.60% | 41.40% | `clean` |
| `xlsr_mamba` | 42.10% | 0.6043 | 1.80% | 10.20% | 40.40% | 43.80% | `clean` |
| `xlsr_aasist` | 43.60% | 0.5895 | 3.00% | 10.20% | 42.60% | 44.40% | `clean` |
| `aasist_l` | 49.90% | 0.5129 | 0.60% | 6.30% | 46.60% | 53.20% | `clean` |
| `aasist` | 50.00% | 0.5006 | 1.40% | 4.50% | 48.40% | 51.40% | `clean` |

*(Note: `results/audio_dilution.csv` also shows why partial audio edits wreck mean pooling: on 566 sequences with 1 fake window, `mean` TPR=22.26%, `top2`=38.34%, vs `max`=98.76% at fp=28!)*

##### `indictts_challenge` (n=31,102; real=15,558 / fake=15,544; 16 languages) — Overall + `by_language.csv` (en, hi, ta, te)
*(No `by_method.csv` exists for `indictts_challenge`.)*
| Model | Overall EER% / AUC / R@1% / R@5% | Verdict | `en` EER (AUC, R@1%) | `hi` EER (AUC, R@1%) | `ta` EER (AUC, R@1%) | `te` EER (AUC, R@1%) |
|---|---|---|---|---|---|---|
| `antideepfake_mms_300m` | 2.34% / 0.9972 / 95.97% / 98.90% | **`source_overlap`** (`ljspeech`) | 0.40% (1.000, 99.8%) | 0.00% (1.000, 100.0%) | 0.83% (0.999, 99.3%) | 0.00% (1.000, 100.0%) |
| `df_arena_1b` | 5.08% / 0.9880 / 82.12% / 94.82% | `clean` | 1.10% (0.999, 98.9%) | 0.40% (1.000, 99.8%) | 2.09% (0.996, 97.0%) | 1.50% (0.999, 96.6%) |
| `df_arena_500m` | 6.88% / 0.9783 / 65.48% / 90.71% | `clean` | 3.80% (0.996, 92.4%) | 3.20% (0.994, 89.7%) | 3.25% (0.991, 91.9%) | 4.50% (0.991, 89.7%) |
| `xlsr_sls` | 16.17% / 0.8998 / 35.33% / 66.01% | `clean` | 7.30% (0.981, 75.9%) | 9.90% (0.967, 63.8%) | 11.53% (0.956, 50.4%) | 6.30% (0.980, 80.9%) |
| `antideepfake_w2v_small` | 16.67% / 0.8951 / 49.24% / 70.62% | **`source_overlap`** (`librispeech`, `ljspeech`) | 9.40% (0.960, 59.4%) | 3.90% (0.993, 91.8%) | 14.57% (0.928, 62.7%) | 13.60% (0.935, 60.1%) |
| `nes2net_x` | 20.89% / 0.8462 / 27.96% / 49.13% | `clean` | 11.00% (0.961, 69.6%) | 15.32% (0.925, 50.5%) | 12.93% (0.947, 57.8%) | 11.70% (0.955, 48.0%) |
| `xlsr_mamba` | 42.87% / 0.6612 / 23.13% / 34.14% | `clean` | 24.72% (0.849, 40.1%) | 21.42% (0.857, 24.3%) | 20.86% (0.838, 52.8%) | 25.00% (0.815, 23.7%) |
| `xlsr_aasist` | 45.57% / 0.5813 / 7.35% / 14.19% | `clean` | 22.70% (0.861, 26.9%) | 41.40% (0.617, 3.7%) | 35.53% (0.686, 21.8%) | 37.30% (0.680, 9.2%) |
| `aasist` | 57.71% / 0.4028 / 0.38% / 2.17% | `clean` | 51.95% (0.453, 0.1%) | 53.45% (0.456, 0.3%) | 66.35% (0.297, 0.1%) | 57.80% (0.388, 0.1%) |
| `aasist_l` | 58.83% / 0.3769 / 0.17% / 1.20% | `clean` | 49.90% (0.483, 0.1%) | 50.20% (0.501, 1.0%) | 68.61% (0.257, 0.0%) | 55.20% (0.434, 0.0%) |
| `aasist3` | 67.30% / 0.3030 / 0.00% / 2.20% | `clean` | 38.60% (0.650, 3.7%) | 63.56% (0.326, 0.1%) | 75.91% (0.160, 0.2%) | 60.10% (0.351, 0.4%) |

##### `indicsynth_hi` (n=15,059; 5,059/10,000), `indicsynth_ta` (n=14,401; 4,401/10,000), `indicsynth_te` (n=13,902; 3,902/10,000) — all `clean`
*(Generators: `freevc24` n=5,000, `xtts_v2` n=5,000 each.)*
| Model | `hi` EER / AUC / R@1% / R@5% (FNR: freevc24 / xtts_v2) | `ta` EER / AUC / R@1% / R@5% (FNR: freevc24 / xtts_v2) | `te` EER / AUC / R@1% / R@5% (FNR: freevc24 / xtts_v2) |
|---|---|---|---|
| `antideepfake_mms_300m` | 0.08% / 1.0000 / 100.00% / 100.00% (0.00% / 0.04%) | 0.02% / 1.0000 / 100.00% / 100.00% (0.00% / 0.02%) | 0.08% / 1.0000 / 100.00% / 100.00% (0.00% / 0.14%) |
| `df_arena_1b` | 1.67% / 0.9991 / 97.59% / 99.77% (3.34% / 0.00%) | 0.46% / 0.9999 / 99.86% / 99.98% (0.88% / 0.04%) | 0.46% / 0.9998 / 99.75% / 99.99% (0.92% / 0.00%) |
| `df_arena_500m` | 2.58% / 0.9968 / 93.23% / 98.97% (5.04% / 0.12%) | 1.32% / 0.9991 / 98.26% / 99.88% (2.28% / 0.28%) | 1.48% / 0.9992 / 98.03% / 99.77% (2.74% / 0.22%) |
| `antideepfake_w2v_small` | 2.46% / 0.9970 / 96.53% / 98.55% (0.04% / 4.88%) | 4.00% / 0.9937 / 88.42% / 96.73% (0.04% / 7.96%) | 3.66% / 0.9946 / 89.58% / 97.18% (0.00% / 7.32%) |
| `xlsr_sls` | 12.67% / 0.9473 / 60.47% / 78.07% (23.38% / 1.90%) | 13.57% / 0.9329 / 42.45% / 73.90% (22.20% / 4.92%) | 15.31% / 0.9268 / 49.84% / 71.12% (26.48% / 4.14%) |
| `nes2net_x` | 20.16% / 0.8782 / 28.40% / 59.29% (39.12% / 1.20%) | 20.06% / 0.8819 / 6.34% / 47.74% (38.28% / 1.80%) | 23.45% / 0.8469 / 9.51% / 35.12% (45.60% / 1.24%) |
| `xlsr_aasist` | 24.67% / 0.8281 / 36.42% / 50.13% (46.14% / 2.90%) | 35.00% / 0.7264 / 13.63% / 26.53% (56.62% / 13.38%) | 29.68% / 0.7815 / 21.76% / 37.27% (48.10% / 11.25%) |
| `xlsr_mamba` | 27.99% / 0.7985 / 14.32% / 42.06% (52.20% / 3.78%) | 26.93% / 0.7712 / 10.86% / 30.45% (47.30% / 6.52%) | 31.27% / 0.7365 / 8.42% / 21.59% (52.86% / 9.63%) |
| `aasist3` | 30.28% / 0.7634 / 0.00% / 36.04% (1.60% / 58.90%) | 31.52% / 0.7561 / 0.00% / 46.36% (0.44% / 62.60%) | 27.09% / 0.8043 / 0.00% / 55.16% (0.26% / 53.93%) |
| `aasist` | 59.43% / 0.3926 / 1.26% / 6.27% (91.92% / 26.94%) | 66.32% / 0.2885 / 0.45% / 1.03% (91.30% / 41.34%) | 57.25% / 0.4230 / 0.09% / 1.03% (80.92% / 33.56%) |
| `aasist_l` | 58.95% / 0.3901 / 3.25% / 8.46% (93.02% / 24.88%) | 67.33% / 0.2780 / 0.76% / 3.15% (95.30% / 39.34%) | 59.64% / 0.3731 / 0.22% / 1.62% (87.26% / 31.78%) |

##### `sea_spoof_hi` (n=71,171; 21,248/49,923) & `sea_spoof_ta` (n=49,640; 13,434/36,206)
*(Verdict: **`source_overlap`** (`commonvoice` pretrain) for ALL SSL models except `antideepfake_w2v_small`, `aasist`, `aasist_l` which are `clean`!)*
| Model | `sea_spoof_hi` EER% / AUC / R@1% / R@5% | `sea_spoof_ta` EER% / AUC / R@1% / R@5% |
|---|---|---|
| `antideepfake_mms_300m` | 7.74% / 0.9718 / 85.95% / 91.01% | 7.78% / 0.9732 / 83.85% / 90.06% |
| `antideepfake_w2v_small` (`clean`) | 14.17% / 0.9327 / 62.14% / 76.87% | 9.10% / 0.9583 / 80.35% / 89.41% |
| `df_arena_1b` | 14.81% / 0.9315 / 62.03% / 74.64% | 9.80% / 0.9596 / 74.44% / 86.17% |
| `df_arena_500m` | 20.72% / 0.8828 / 41.04% / 58.39% | 15.57% / 0.9250 / 51.85% / 72.39% |
| `xlsr_sls` | 24.95% / 0.8333 / 23.49% / 45.03% | 20.74% / 0.8600 / 27.49% / 50.48% |
| `xlsr_mamba` | 30.70% / 0.7576 / 20.47% / 45.21% | 29.77% / 0.7704 / 28.66% / 46.96% |
| `nes2net_x` | 32.04% / 0.7581 / 15.95% / 35.83% | 31.71% / 0.7567 / 31.62% / 49.72% |
| `aasist` (`clean`) | 34.23% / 0.6529 / 0.08% / 1.79% | 39.50% / 0.5719 / 0.02% / 0.21% |
| `aasist_l` (`clean`) | 35.27% / 0.6580 / 0.00% / 2.89% | 40.51% / 0.5750 / 0.00% / 0.78% |
| `xlsr_aasist` | 36.11% / 0.7083 / 14.69% / 31.03% | 32.34% / 0.7375 / 15.93% / 31.89% |
| `aasist3` | 44.06% / 0.6085 / 0.00% / 0.00% | 38.43% / 0.6521 / 0.00% / 0.00% |

##### Per-Generator Miss Rates (`fnr%` at run EER threshold) — `sea_spoof_hi`
| Model | `chatgpt_tts_flac` (3748) | `elevenlabs` (3060) | `heygen` (3249) | `minimax` (4464) | `hi_common_edge` (3311) | `hi_indic_edge` (3260) | `hi_common_vits_mms` (3802) | `hi_indic_vits_mms` (3515) | `hi_common_fastspeech` (3802) | `hi_indic_fastspeech` (2952) | `hi_common_indic-tts` (3802) | `hi_indic_indic-tts` (3700) | `hi_common_xttsv2` (3802) | `hi_indic_xttsv2` (3456) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `antideepfake_mms_300m` | 0.03% | 34.96% | 7.85% | 0.11% | 9.97% | 0.43% | 36.22% | 12.12% | 6.85% | 0.24% | 3.08% | 0.14% | 0.05% | 0.00% |
| `antideepfake_w2v_small` | 1.15% | 59.68% | 36.69% | 7.10% | 25.83% | 7.15% | 12.22% | 6.83% | 1.34% | 1.29% | 2.55% | 0.54% | 42.82% | 2.26% |
| `df_arena_1b` | 0.00% | 38.77% | 50.32% | 59.59% | 8.67% | 40.37% | 3.98% | 4.38% | 0.00% | 0.00% | 0.00% | 0.00% | 0.24% | 0.00% |
| `df_arena_500m` | 0.27% | 46.99% | 63.80% | 66.22% | 28.43% | 40.98% | 18.60% | 19.72% | 1.66% | 3.15% | 0.11% | 0.05% | 0.84% | 0.03% |
| `xlsr_sls` | 14.86% | 36.30% | 19.21% | 48.07% | 40.48% | 24.20% | 38.96% | 44.92% | 38.55% | 36.48% | 0.45% | 0.38% | 5.31% | 1.59% |
| `nes2net_x` | 21.53% | 43.41% | 26.25% | 90.23% | 57.25% | 52.45% | 43.81% | 40.37% | 32.33% | 18.90% | 0.08% | 0.05% | 11.76% | 1.30% |
| `xlsr_mamba` | 33.11% | 56.20% | 19.18% | 40.79% | 92.87% | 94.63% | 35.22% | 30.41% | 10.53% | 2.71% | 0.11% | 0.32% | 21.12% | 1.65% |
| `xlsr_aasist` | 17.64% | 25.12% | 34.29% | 32.86% | 98.34% | 99.02% | 53.37% | 46.06% | 46.97% | 17.62% | 0.60% | 2.24% | 34.85% | 4.20% |
| `aasist` | 7.28% | 20.32% | 37.12% | 38.26% | 50.51% | 17.73% | 61.49% | 46.17% | 83.10% | 78.83% | 3.29% | 2.68% | 22.62% | 14.41% |
| `aasist_l` | 15.90% | 48.11% | 53.77% | 56.85% | 43.84% | 15.98% | 27.03% | 20.40% | 71.38% | 75.14% | 8.00% | 6.35% | 31.93% | 24.83% |
| `aasist3` | 97.20% | 38.05% | 67.04% | 53.49% | 58.04% | 85.49% | 2.85% | 3.41% | 6.53% | 8.64% | 33.93% | 61.11% | 68.39% | 21.59% |

##### Per-Generator Miss Rates (`fnr%` at run EER threshold) — `sea_spoof_ta`
| Model | `chatgpt_tts_flac` (3324) | `elevenlabs` (3062) | `heygen` (3065) | `minimax` (3325) | `ta_common_edge` (2327) | `ta_indic_edge` (3524) | `ta_common_fastspeech` (2336) | `ta_indic_main_fastspeech` (3523) | `ta_common_indic-tts` (2336) | `ta_indic_indic-tts` (3524) | `ta_common_vits` (2336) | `ta_indic_vits` (3524) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `antideepfake_mms_300m` | 0.06% | 32.74% | 37.72% | 0.12% | 0.65% | 0.06% | 4.67% | 0.00% | 0.26% | 0.00% | 20.39% | 1.36% |
| `antideepfake_w2v_small` | 0.18% | 40.98% | 42.19% | 5.23% | 0.86% | 0.09% | 16.03% | 0.09% | 0.86% | 0.00% | 4.16% | 1.48% |
| `df_arena_1b` | 0.00% | 15.49% | 16.28% | 57.08% | 0.00% | 0.00% | 2.49% | 0.06% | 0.00% | 0.00% | 3.05% | 15.47% |
| `df_arena_500m` | 0.00% | 33.33% | 37.00% | 64.96% | 0.13% | 0.17% | 18.30% | 0.00% | 0.09% | 0.00% | 8.24% | 19.72% |
| `xlsr_sls` | 17.51% | 24.08% | 29.69% | 52.72% | 0.52% | 0.00% | 24.00% | 0.31% | 3.34% | 2.87% | 43.69% | 49.52% |
| `nes2net_x` | 12.70% | 38.75% | 67.34% | 92.66% | 0.13% | 0.03% | 40.59% | 2.02% | 1.88% | 0.77% | 63.73% | 60.87% |
| `xlsr_mamba` | 17.87% | 28.48% | 44.83% | 40.87% | 3.61% | 0.28% | 54.44% | 6.53% | 9.63% | 8.34% | 81.33% | 72.84% |
| `xlsr_aasist` | 9.60% | 13.16% | 38.99% | 16.27% | 28.09% | 6.30% | 79.60% | 25.69% | 37.41% | 27.81% | 71.93% | 58.94% |
| `aasist` | 7.94% | 18.57% | 14.36% | 48.30% | 23.18% | 10.70% | 96.70% | 61.99% | 65.97% | 41.69% | 72.45% | 38.65% |
| `aasist_l` | 10.86% | 31.92% | 16.87% | 46.98% | 30.67% | 22.02% | 89.71% | 71.73% | 77.57% | 61.69% | 25.28% | 15.89% |
| `aasist3` | 92.81% | 15.09% | 89.10% | 25.38% | 48.90% | 67.99% | 33.13% | 37.30% | 4.37% | 13.05% | 8.20% | 11.35% |

*(Bonus Indic context also retrieved: `mavos_dd_hi_audio` (kNN-VC, n=4,463, `clean`): `mms_300m` 0.14% EER / 0.9999 AUC, `df_arena_1b` 0.12% / 1.0000, `df_arena_500m` 0.11% / 1.0000. `speechfake_hi` (`source_overlap`): `df_arena_1b` 1.45%, `mms_300m` 2.66%, `xlsr_mamba` 68.69%, `xlsr_aasist` 65.77%. `speechfake_ta` (`source_overlap`): `df_arena_1b` 0.00%, `mms_300m` 0.11%.)*

#### 1B. DeepTrace Shortcut Probe Findings (`results/shortcut/*.json`, 5-fold standardised logistic regression)
Features: `duration_s`, `rms_db`, `silence_ratio`, `spectral_rolloff_hz`, `spectral_bandwidth_hz`, `original_sample_rate`. (`audible_auc` drops `original_sample_rate`.)

| Dataset | Pairing | `probe_auc` | `audible_auc` | Mean SR (fake/real) | Strongest Audible Feature AUC | Class means (fake vs real) |
|---|---|---:|---:|---|---|---|
| `indictts_challenge` | same_corpus | 0.6991 | 0.6991 | 44.1 / 44.1 kHz | `rms_db`=0.6822 | rms -26.07 vs -23.17 dB |
| `sea_spoof_hi` | same_corpus | 0.6963 | 0.6963 | 16 / 16 kHz | `duration_s`=0.5918 | dur 5.41 vs 6.45 s |
| `sea_spoof_ta` | same_corpus | 0.7097 | 0.7097 | 16 / 16 kHz | `duration_s`=0.6700 | dur 6.26 vs 8.46 s |
| `indicsynth_hi` | same_corpus | **1.0000** | **0.9094** | 24 / 44.1 kHz | `rms_db`=**0.9001** | rms -16.59 vs -24.16 dB |
| `indicsynth_ta` | same_corpus | **1.0000** | 0.7869 | 24 / 44.1 kHz | `spectral_rolloff_hz`=0.7140 | rms -19.31 vs -23.10 dB |
| `indicsynth_te` | same_corpus | **1.0000** | 0.7989 | 24 / 44.1 kHz | `rms_db`=0.7899 | rms -19.79 vs -26.43 dB |
| `indicsynth_mr` | same_corpus | **1.0000** | **0.9736** | 24 / 44.1 kHz | `rms_db`=0.950 | — |
| `bangla_voices` | same_corpus | **1.0000** | **0.9735** | 24 / 16 kHz | `spectral_bandwidth_hz`=0.907 | — |
| `mavos_dd_hi_audio` | same_corpus | 0.8326 | 0.8326 | 44.1 / 44.1 kHz | `silence_ratio`=0.8406 | sil 0.1132 vs 0.0333 |
| `mlaad_hi` | cross_corpus | **1.0000** | n/a | 22.05 / 44.1 kHz | `duration_s`=0.7521 | sil 0.2030 vs 0.1157 |
| `mlaad_si` | cross_corpus | **1.0000** | n/a | 22.05 / 16 kHz | `spectral_bandwidth_hz`=0.9631 | rms -21.25 vs -30.08 dB |
| `speechfake_hi` | cross_corpus | 0.8747 | n/a | 16 / 16 kHz | `spectral_rolloff_hz`=0.8136 | rolloff 1528.8 vs 1001.4 Hz |
| `speechfake_ta` | cross_corpus | **1.0000** | n/a | 16 / 44.1 kHz | `silence_ratio`=0.9296 | sil 0.2487 vs 0.0860 |

*(Note: `in_the_wild`, `deepfake_eval_2024_audio`, `av_deepfake1m_audio_quick` have no JSON in `results/shortcut/`. Key prose takeaway from `docs/src/content/docs/results.md`: simple features separate every cross-corpus set and 8 of 22 same-corpus ones well; "Sinhala... Its only fakes are in MLAAD Sinhala, which the shortcut probe separates by sample rate and bandwidth alone, so no Sinhala number counts yet.")*

**Exact overlap flags (`summary.json` `verdict_reasons`)**:
- `antideepfake_mms_300m`: `source_overlap` on `av_deepfake1m_audio_quick` (`voxceleb2`), `indictts_challenge` (`ljspeech`), `sea_spoof_hi/ta` (`commonvoice`), `speechfake_*` (`commonvoice`, `libritts`).
- `antideepfake_w2v_small`: `source_overlap` on `av_deepfake1m_audio_quick` (`voxceleb2`), `indictts_challenge` (`librispeech`, `ljspeech`), `speechfake_*` (`libritts`). **Clean** on `sea_spoof_hi/ta`.
- `df_arena_1b`, `df_arena_500m`, `xlsr_sls`, `nes2net_x`, `xlsr_mamba`, `xlsr_aasist`, `aasist3`: `source_overlap` on `sea_spoof_hi/ta`, `banglafake`, `speechfake_*` (all via `commonvoice` pretraining!).
- `aasist`, `aasist_l`: `clean` on all Indic/SEA-Spoof sets.

---

### 2. Speech Anti-Spoofing Arena (Live `cache.json`, `loaded_at: 2026-12-21T10:41:34Z`) & Speech DF Arena

#### 2A. `SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena` — v4 Top 20 by Official Pooled EER
- Space: `https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena` (raw `cache.json`: `.../raw/main/cache.json`; toolkit: `https://github.com/lab260ai/speech_spoof_bench`).
- **35 core datasets** (`J-SPAW_LA`, `PyAra`, `XMAD` marked `saturated`), **32 active core sets**, total **5,973,918 trials**, **79 systems**.
- Official v4 formulas (`ranking.py`):
  - `pooled`: trial-weighted micro-average across ALL 32 active core sets, **missing = 50.0% penalty** (`LRLspoof` & `EmoSpoofTTS` use `srr_complement = 1 - SRR`).
  - `aggMean`: unweighted macro-average over **covered** active core sets only.

| # | System (`slug`) | Cov | Params (M) | License (HF API / repo) | Pooled | AggMean | ASV5 | ITW | ADD22_31 | ADD22_32 | RuASD-H | VW-Std | VW-Hard | ArA-T1 | ArA-T2 | LRL (`1-SRR`) | Paper / Code |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **AASIST4** (`aasist4`) | 32/32 | 581.42 | `cc-by-nc-4.0` | **2.72** | **1.65** | 9.98 | 0.90 | 0.54 | 0.53 | 5.61 | 0.45 | 4.54 | 3.75 | 4.48 | 0.04 | `2612.23279` / `lab260ai/AASIST4` |
| 2 | **Pellav3** (`pellav3`) | 32/32 | 1544.09 | `other` (README 401/gated) | 3.94 | 2.99 | 9.88 | 1.00 | 1.08 | 1.31 | 12.04 | 0.20 | 5.11 | 3.65 | 7.41 | 1.77 | unpublished / `Sadanie/pellav3-...` |
| 3 | **Forensics-WavLM-Base** | 32/32 | 317.26 | `cc-by-nc-4.0` | 5.78 | 5.23 | 11.89 | 1.51 | 2.73 | 3.13 | 19.54 | 1.89 | 7.68 | 6.24 | 7.58 | 1.92 | unpublished / `eliya/forensics_0.3B_base_...` |
| 4 | **Forensics-WavLM-OCSoftmax** | 32/32 | 317.26 | `cc-by-nc-4.0` | 5.83 | 5.17 | 12.04 | 1.97 | 2.01 | 2.28 | 17.49 | 2.37 | 8.94 | 6.33 | 8.70 | 2.00 | unpublished / `eliya/forensics_0.3B_wavlm_oc_...` |
| 5 | **Spectra-AASIST** | 32/32 | 316.01 | `cc-by-nc-4.0` | 5.96 | 4.13 | 14.22 | 1.46 | 0.94 | 1.85 | 19.57 | 2.72 | 7.44 | 5.38 | 9.71 | 2.94 | `2612.23279` / `lab260/Spectra-AASIST` |
| 6 | **Spectra-AASIST3** | 32/32 | 318.95 | `cc-by-nc-4.0` | 6.18 | 4.12 | 15.09 | 1.20 | 1.67 | 2.00 | 20.00 | 2.69 | 8.73 | 4.52 | 11.14 | 2.32 | `2612.23279` / `lab260/Spectra-AASIST3` |
| 7 | **tropa-voice-mini** | 32/32 | 315.87 | **`apache-2.0`** | 6.24 | 5.19 | 12.19 | 1.27 | 3.93 | 5.07 | 22.16 | 2.60 | 8.46 | 4.68 | 11.99 | 2.93 | unpublished / `wasitaigeneratedcom/ai-voice-detector-small` |
| 8 | **Pellav2** (`pellav2`) | 32/32 | 580.49 | `other` (README 401/gated) | 6.51 | 4.41 | 17.64 | 1.57 | 1.13 | 1.72 | 18.64 | 0.58 | 8.21 | 6.36 | 15.51 | 4.09 | unpublished / `Sadanie/pellav2-...` |
| 9 | **Spectra-0** | 32/32 | 318.33 | `cc-by-nc-4.0` | 7.08 | 5.34 | 14.82 | 1.10 | 3.65 | 2.56 | 18.45 | 7.90 | 12.76 | 5.28 | 11.85 | 0.75 | `2612.23279` / `lab260/spectra_0` |
| 10 | **DF Arena 1B** | 32/32 | 1147.85 | non-commercial (`LICENSE.txt`) | 7.59 | 6.12 | 17.34 | 0.91 | 1.12 | 2.20 | 23.96 | 5.12 | 14.96 | 4.00 | 13.48 | 0.45 | `2603.06164` / `Speech-Arena-2025/DF_Arena_1B_V_1` |
| 11 | **Forensics-XLSR-Wild** | 32/32 | 315.93 | `cc-by-nc-4.0` | 8.21 | 6.93 | 13.39 | 1.09 | 3.12 | 4.29 | 20.96 | 3.47 | 10.35 | 6.13 | 10.99 | 8.14 | unpublished / `eliya/forensics_0.3B_xlsr_wild_...` |
| 12 | **Ishiki-Deepfake-0.5** | 32/32 | 317.51 | **`mit`** | 8.94 | 10.30 | **6.67** | 2.74 | 5.37 | 6.90 | 26.83 | 4.12 | 13.95 | 19.88 | 27.89 | 1.39 | unpublished / `ishiki-labs/ishiki-deepfake-0.5` |
| 13 | **DF Arena 500M** | 32/32 | 436.19 | non-commercial (`LICENSE.txt`) | 8.97 | 7.79 | 13.43 | 1.87 | 1.97 | 2.77 | 24.09 | 6.96 | 19.11 | 8.70 | 17.99 | 1.61 | `2603.06164` / `Speech-Arena-2025/DF_Arena_500M_V_1` |
| 14 | **XLSR-Nes2Net-LA** | 32/32 | 317.97 | `None` (unlisted on HF) | 9.18 | 8.66 | 15.66 | 1.43 | 2.69 | 4.81 | 25.52 | 1.00 | 9.51 | 22.84 | 19.35 | 0.72 | `2512.07352` / `XuepingZhang/MultiAPI-Spoof` |
| 15 | **Ishiki-Deepfake-0.5-Compact** | 32/32 | 88.38 | **`mit`** | 9.71 | 10.99 | 6.97 | 2.92 | 6.14 | 7.83 | 27.25 | 5.53 | 17.30 | 20.83 | 28.07 | 1.48 | unpublished / `ishiki-labs/ishiki-deepfake-0.5` |
| 16 | **Codecfake-W2V2-AASIST-CoTrain** | 32/32 | 76.55 | — | 10.19 | 9.20 | 17.51 | 4.56 | 3.87 | 4.22 | 32.03 | 5.50 | 16.52 | 20.86 | 24.40 | 2.13 | `2405.04880` / `xieyuankun/Codecfake` |
| 17 | **UTCN-XLSR2B-LogReg** | 32/32 | 433.05 | `None` (unlisted on HF) | 11.00 | 9.71 | 12.68 | **0.37** | 3.66 | 4.80 | 29.80 | 7.09 | 17.50 | 11.71 | 22.01 | 7.28 | `2506.09606` / `DavidCombei/deepfake-detection` |
| 18 | **Codecfake-W2V2-AASIST-Codec** | 32/32 | 76.55 | — | 12.10 | 11.18 | 17.93 | 9.27 | 5.66 | 5.72 | 32.56 | 9.93 | 20.70 | 22.73 | 25.09 | 4.25 | `2405.04880` / `xieyuankun/Codecfake` |
| 19 | **XLSR-MamBo** | 32/32 | 319.37 | — | 14.64 | 13.84 | 14.45 | 5.47 | 4.23 | 5.55 | 29.42 | 7.22 | 25.69 | 23.42 | 24.31 | 11.43 | `2601.02944` / `saki-ciallo/XLSR-MamBo` |
| 20 | **DeepFense-CodecFake-W2V2-MLP** | 32/32 | 317.52 | — | 16.71 | 17.00 | 24.54 | 8.08 | 5.06 | 7.50 | 33.45 | 16.50 | 23.86 | 24.05 | 26.80 | 7.29 | `2604.08450` / `Yaselley/deepfense-framework` |

**Key partial-coverage (`20/32`) & classic reference rows on the same Arena**:
- **`M1` (proprietary, no weights, no paper)**: `20/32`, `aggMean=1.72%`, `pooled=22.74%` (penalized for 12 missing), `ASV5=13.84`, `ITW=1.33`, `ADD22_31=0.37`, `LRL=0.43`.
- **`XLS-R-2B-AntiDeepfake-NDA`**: `20/32`, `aggMean=6.09%`, `pooled=20.15%`, `ITW=2.99`, `ADD22_31=1.69`, `ADD22_32=1.64`, `RuASD-H=19.13`, `VW-Std=4.97`, `VW-Hard=13.82`, `ArA-T1=5.57`, `ArA-T2=10.34`, `LRL=0.32`.
- **`MMS-300M-AntiDeepfake` / `-NDA`**: `20/32`, `aggMean=9.89% / 9.56%`, `pooled=23.05% / 22.39%`, `ITW=4.83 / 3.77`, `ADD22_31=3.14 / 3.56`, `RuASD-H=23.17 / 22.76`, `VW-Std=16.14 / 12.73`, `VW-Hard=25.23 / 22.56`, `ArA-T1=9.00 / 9.12`, `ArA-T2=15.89 / 14.60`, `LRL=2.27 / 1.26`.
- Classic baselines (`32/32`): `XLSR-SLS` (17.88 / 18.52), `XLSR-Mamba-DF` (19.68 / 19.79), `Nes2Net` (20.28 / 20.56), `W2V2-AASIST` (21.84 / 24.82), `AASIST` (34.51 / 40.37).

**Huge missed 2026 open-weight models discovered!**
1. **`AASIST4`** (`lab260/AASIST4`, `arXiv:2612.23279`, 2026-12): W2V-BERT 2.0 (580M, MIT base) + 8-branch HS-GAL AASIST, 26,000 h / 42 sources / 40+ languages, **1.65% aggMean / 2.72% pooled** across 32 sets (README reports 4.05% pooled across 15 public benchmarks vs 16.29% best prior released). **License: `CC BY-NC 4.0`**. Important Telugu note in `arXiv:2612.23279v1` HTML: *"The rate stays above 86% in every language except Telugu (62.6%) ... The one weak spot is Dravidian, through Telugu."* Also notes: *"RawBoost and SpecAugment add less"* compared to codec simulation + waveform augmentation.
2. **`tropa-voice-mini`** (`wasitaigeneratedcom/ai-voice-detector-small`, 2026-11): **Apache-2.0**, `315.87M` (`facebook/wav2vec2-xls-r-300m` Apache-2.0 base + SLS softmax layer-gate + ASP + 2-layer MLP). On Arena 32/32: **6.24% pooled / 5.19% aggMean** (`ITW=1.27`, `ASV5=12.19`, `VW-Hard=8.46`, `ArA-T1=4.68`). Self-reported card benchmarks: ITW `0.98%`, Deepfake-Eval-2024 `13.5%`, Commercial voices 2026 `0.19%` (note: its card *falsely* lists `lab260/Spectra-AASIST` as Apache-2.0 — HF API confirms `Spectra-AASIST` is **`cc-by-nc-4.0`**!).
3. **`Ishiki-Deepfake-0.5` & `-Compact`** (`ishiki-labs/ishiki-deepfake-0.5`, 2026-11): **MIT**, `317.5M` & `88.4M` (`facebook/wav2vec2-xls-r-300m` + AASIST + 12 tapped layers + gated MoE), **best ASVspoof 5 score in the entire Top 20 (`6.67%` / `6.97%`)**, though weaker on Arabic (`ArA-T2=27.89%`).
4. **`Pellav3` (`1.54B`, two-view XLS-R 1B + w2v-BERT 2.0)** and **`Forensics-WavLM-Base/OCSoftmax`** (`317M`, `cc-by-nc-4.0`).

#### 2B. `Speech-Arena-2025/Speech-DF-Arena`
- Space `app.py` shows a **pause banner** ("previous pause notification (14th April 2026)") and loads `eers.csv` / `model_licenses.json` / `model_parameter_count.json` from an env-gated `REPO_ID` (`Speech-Arena-2025/DF-Arena-Test` exists on HF, not the full leaderboard DB). Raw CSVs are NOT publicly exposed inside the Space repo.
- Secondary web-search snapshot (Modulate blog citation, NOT raw Space CSV) lists proprietary leaders: Modulate / VELMA-2 (`~1.10%` avg / `~1.10%` pooled, `~316M`), Hiya (`~2.11%` / `~2.32%`, `~1B`), Resemble Detect 3B Omni (`~2.57%` / `~2.10%`, `~3B`), Whispeak (`~3.05%` / `~3.00%`, `~98.9M`).

---

### 3. `nii-yamagishilab/AntiDeepfake` & `arXiv:2506.21090v4`

- **Repo**: `https://github.com/nii-yamagishilab/AntiDeepfake`
- **Dual License**:
  - `LICENSE-CODE`: **BSD 3-Clause** (Copyright 2025, Yamagishi Lab, NII).
  - `LICENSE-CHECKPOINT`: **`CC-BY-NC-SA-4.0`** (strictly **NonCommercial + ShareAlike**!).
- **Exact `hparams/mms_300m.yaml`** (identical to `xlsr_1b.yaml` except `ckpt_path`, `output_folder`, `model_name`):
  - `optimizer`: `torch.optim.AdamW`, `lr: 1e-7` (note: paper says `HuBERT-XL` uses `5e-6`), `weight_decay: 0.01`, `eps: 0.000001`.
  - `lr_scheduler`: `speechbrain.nnet.schedulers.WarmAndExpDecayLRSchedule`, `warmup: 80000`, `total_steps: 800000` (`optimizer_step_limit: 800000`), `decay_factor: 0.01`.
  - `number_of_epochs: 30`, `precision: fp16`, `max_grad_norm: 100.`, `valid_step: 100000`, `seed: 1234`, `valid_dataloader_options.batch_size: 10`, `num_workers: 16`.
  - **Dynamic batching** (`dataio.py` + yaml): `max_batch_length: 100` (seconds — **paper `2506.21090v4` says `50 seconds` for `XLS-R-2B`**, `100s` for all other models), `num_buckets: 20`, `shuffle: True`, `batch_ordering: random`. Audio `> 13 s` randomly trimmed to `10–13 s` during training; full length at test time. Resampled to `16 kHz`.
  - **Head & Loss**: `AdaptiveAvgPool1d + Linear(D, 2)` (score = real logit), standard cross-entropy loss.
- **Exact RawBoost parameters (`hparams/mms_300m.yaml` & `dataio/rawboost.py`)**:
  - `use_da: True`, **`algo: 5`** (series `1 + 2`: `LnL_convolutive_noise` + `ISD_additive_noise`; NOT `SSI`).
  - `LnL_convolutive_noise`: `nBands: 5`, `minF: 20`, `maxF: 8000`, `minBW: 100`, `maxBW: 1000`, `minCoeff: 10`, `maxCoeff: 100`, `minG: 0`, `maxG: 0`, `minBiasLinNonLin: 5`, `maxBiasLinNonLin: 20`, `N_f: 5`.
  - `ISD_additive_noise`: `P: 10`, `g_sd: 2`.
  - `SSI_additive_noise` (defined in yaml though unused by `algo: 5`): `SNRmin: 10` (note: `SNRmax` omitted in snippet/yaml tail).
- **Indic / `FLEURS-R` details (`arXiv:2506.21090v4` HTML)**:
  - `FLEURS`: `102 languages`, `1388.97 h` genuine, `0` fake (`Training: Train & Test sets; Validation: Dev`).
  - `FLEURS-R`: `102 languages`, `0` genuine, `1238.83 h` **Restored & vocoded** (diffusion vocoder; paired with original low-quality FLEURS).
  - Exact terms `Hindi`, `Tamil`, `Telugu` have **0 hits** in `2506.21090v4` HTML. Total train set: `56.37 k h` genuine + `18.28 k h` fake across >100 languages (includes `AISHELL3`, `CNCeleb2`, `MLS` 50,558 h, `VoxCeleb2-Vocoded` 4,721 h, `WaveFake`, `Codecfake`, `CodecFake`, `LibriTTS-R`).
- **GitHub Issues & PRs / Updates**:
  - **PR #14 [open, 2026-04-06]**: `feat: native HuggingFace Transformers backend (no fairseq)` — `mms_300m` & `xlsr_2b` match fairseq (`logit_abs_diff` max `0.0009`, AUROC `0.985`, EER `5.6%`, +24% speed). **Fails on `w2v_small`, `w2v_large`, `mms_1b`**: `w2v_small` & `w2v_large` HF defaults are `feat_extract_norm="group"` + `conv_bias=False`, while AntiDeepfake checkpoints were trained with `"layer"` + `conv_bias=True` (requires config override). `mms_1b` fails for a different reason — `facebook/mms-1b-all` is the ASR fine-tune with per-language adapter heads (`adapter_attn_dim=16`), not the pure SSL backbone!
  - **PR #11 [closed, Oct. 16, 2025]**: Fixed **EER calculation bug**: old `fpr[np.nanargmin(np.abs(fnr - fpr))]` → `(fpr[idx] + fnr[idx]) / 2`; updated arXiv v4 & HF tables.
  - **Issue #4 [closed]**: Local `fairseq/` folder inside repo shadows installed pip package (`ImportError`). README warns not to clone `fairseq`/`speechbrain` inside `AntiDeepfake/`.
  - **Issue #15 [closed, 2026-05-13]**: User unable to reproduce MMS-300M ITW results with same setup as July 2025 (no public resolution comment retrieved).
  - **GRPO update (`README_grpo.md`, `arXiv:2603.02914`)**: Added `algo/rl.py` (`grpo3`/`grpo2`, `sample_num: 64`, `beta: 0.04`, `epsilon: 0.2`, `inner_step_size: 1000`), fine-tuned on Deepfake-Eval-2024 train, val on ASV19 LA dev.

---

### 4. `Speech-Arena/speech_df_arena`, `DF_Arena_1B_V_1` & `RAPTOR` (`arXiv:2603.06164v1`)

#### 4A. RAPTOR Tables (Verbatim from `arXiv:2603.06164v1` HTML)
*(Note: RAPTOR has NO separate pooling/loss ablation table — its controlled study fixes the RAPTOR architecture & varies 6 compact SSL backbones.)*

**Table 1: Compact SSL backbones**
- `HuBERT-Base` (95M, LibriSpeech 960 h)
- `mHuBERT-Iter1` / `mHuBERT-Iter2` / `mHuBERT-Final` (95M each, 90K h, 147 lang., iterations 1/2/final)
- `WavLM-Base` (94M, LibriSpeech 960 h), `WavLM-Base+` (94M, 60K h + GigaSpeech + VoxPopuli)

**Table 2: EER (%) under Protocol 2 (multi-dataset) across 14 cross-domain benchmarks**
| System | ITW | ASV19 | 21LA | 21DF | ASV24 | FoR | CodecFake | ADD22 T1 | ADD22 T3 | ADD23 R1 | ADD23 R2 | DFADD | LibriSeVoc | SONAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W2V2-AASIST` | 2.12 | 1.88 | 6.01 | 1.78 | 11.31 | 3.80 | 13.35 | 22.76 | 3.62 | 12.43 | 17.44 | 0.23 | 0.08 | 1.07 |
| `W2V2-TCM` | 1.65 | 3.49 | 6.95 | 2.91 | 13.81 | 4.02 | 13.70 | 23.63 | 4.16 | 11.61 | 16.89 | 0.15 | 0.81 | 1.83 |
| `ResembleAI-2B [P]` | 3.94 | 1.32 | 1.64 | 3.79 | 16.29 | 1.36 | 33.04 | 28.21 | 6.11 | 21.07 | 28.27 | 0.00 | 1.62 | 2.98 |
| `MoLEX [P]` | 0.03 | 0.28 | 6.32 | 1.88 | 15.87 | 0.17 | 32.40 | 31.93 | 3.66 | 11.11 | 19.02 | 6.46 | 3.30 | 0.91 |
| `DF-Arena 500M` | 1.76 | 1.09 | 4.23 | 3.30 | 12.39 | 2.30 | 6.36 | 23.98 | 2.77 | 7.47 | 12.30 | 0.00 | 0.12 | 1.90 |
| `DF-Arena 100M-V1` | 2.21 | 1.53 | 7.61 | 5.50 | 21.39 | 7.42 | 8.74 | 27.06 | 5.42 | 8.90 | 17.04 | 0.00 | 0.22 | 4.48 |
| `HuBERT-Base` | 3.34 | 3.80 | 11.96 | 3.68 | 19.52 | 6.32 | 14.77 | 29.11 | 5.53 | 14.63 | 20.75 | 2.44 | 0.30 | 8.89 |
| `mHuBERT-Iter1` | 2.21 | 5.36 | 11.16 | 4.53 | 17.55 | 5.94 | 13.34 | 24.31 | 4.75 | 11.47 | 16.10 | 0.40 | 0.67 | 9.09 |
| `mHuBERT-Iter2` | 1.56 | 2.70 | 7.02 | 2.37 | 16.01 | 3.14 | 14.04 | 22.06 | 3.68 | 14.43 | 18.70 | 0.40 | 0.05 | 3.44 |
| `mHuBERT-Final` | 1.62 | 3.21 | 9.16 | 1.83 | 16.88 | 2.92 | 25.68 | 23.74 | 3.56 | 14.89 | 20.52 | 0.13 | 0.08 | 2.15 |
| `WavLM-Base` | 2.48 | 4.24 | 13.07 | 3.93 | 21.62 | 4.81 | 18.55 | 26.72 | 4.85 | 16.68 | 22.38 | 0.56 | 0.10 | 6.61 |
| `WavLM-Base+` | 2.24 | 2.84 | 8.66 | 3.59 | 18.45 | 4.59 | 13.79 | 26.38 | 6.61 | 13.95 | 19.59 | 0.68 | 0.18 | 8.59 |

**Table 3: Protocol 1 (ASV19 train) vs Protocol 2 Aggregate**
| System | Params | P1 ITW | P1 FoR | P1 ASV19 | P2 Avg EER | P2 Pooled EER |
|---|---:|---:|---:|---:|---:|---:|
| `W2V2-AASIST` | 317M | 11.19 | 7.46 | 0.22 | 6.99 | 12.46 |
| `W2V2-TCM` | 319M | 7.79 | 10.68 | 0.18 | 7.54 | 12.88 |
| `ResembleAI-2B` | 2000M | - | - | - | 10.83 | 12.74 |
| `MoLEX` | 376M | - | - | - | 9.51 | 12.40 |
| `DF-Arena 500M` | 500M | - | - | - | **5.78** | **10.88** |
| `DF-Arena 100M-V1` | 100M | - | - | - | 8.39 | 13.92 |
| `HuBERT-Base` | 100M | 9.06 | 20.47 | 3.75 | 10.36 | 14.90 |
| `mHuBERT-Iter1` | 100M | 13.58 | 8.61 | 0.49 | 9.06 | 14.35 |
| `mHuBERT-Iter2` | 100M | 12.24 | 20.83 | 0.59 | **7.83** | 11.72 |
| `mHuBERT-Final` | 100M | 10.08 | 16.70 | 0.53 | 9.03 | **11.11** |
| `WavLM-Base` | 100M | 11.12 | 16.65 | 1.74 | 10.47 | 13.46 |
| `WavLM-Base+` | 100M | 9.27 | 12.30 | 1.15 | 9.30 | 13.97 |

**Table 4: TTA `ΔEER%` & aleatoric uncertainty `U_ale` (K=3 views: VoIP codec, additive noise, speed-pitch)**
- `mHuBERT-Iter2` / `-Final`: ITW `+0.38 / 0.321` and `+0.38 / 0.358`; ASV19 `+1.66 / 0.277` and `-0.18 / 0.252`.
- `WavLM-Base` / `Base+`: **severe overconfident miscalibration** — ITW `+13.88 / 0.274` & `+13.14 / 0.214`; ASV19 `+16.57 / 0.190` & `+9.82 / 0.141`.
- ALL models blow up on FoR under TTA (`+42.51` to `+46.02` ΔEER%).

#### 4B. RAPTOR Recipe & `DF_Arena_1B_V_1` / `500M_V_1` Details
- **Architecture (`2603.06164` §2.2)**: Pairwise softmax gating over adjacent SSL layers → second hierarchical softmax gating stage → attention pooling → binary classifier. **Loss**: `L = L_cls(x, x̂, y) + λ L_cons` with **`λ = 0.25`**, where `L_cons` is Jensen-Shannon divergence between clean `x` and RawBoost `x̂` gate activations.
- **Note mismatch with released `DF_Arena_1B_V_1/backbone.py` & `DF_Arena_500M_V_1/backbone.py`**:
  - `DF_Arena_1B_V_1`: `facebook/wav2vec2-xls-r-1b` (`1280`-d) + attention pooling + sigmoid gate over layers + `BatchNorm2d(1)` + `SELU` + `FinalConformer(emb_size=1280, heads=4, ffmult=4, exp_fac=2, kernel_size=31, n_encoders=4)`.
  - `DF_Arena_500M_V_1`: identical head on `facebook/wav2vec2-xls-r-300m` (`1024`-d, `emb_size=1024`).
  - **Code quirk**: `forward(self, x)` calls `self.ssl_model(x.unsqueeze(0))` (expects unbatched 1D waveform).
- **Training (§3.1–3.2)**: Protocol 2 = `ASVspoof 2019, 2024`, `Codecfake`, `LibriSeVoc`, `DFADD`, `CTRSVDD`, `SpoofCeleb`, `MLAAD`, `EnvSDD`. Offline **MUSAN + RIR** (5 conditions: orig, reverb, speech, music, noise) + online **RawBoost**. 16 kHz, crop/zero-pad to `4 s`. **Adam**, `lr=1e-6`, `weight_decay=1e-4`, `batch_size=24`, full SSL fine-tuning, **50 epochs (P1) / 100,000 iterations (P2)**, model selection on held-out **FoR dev**.
- **License (`DF_Arena_1B_V_1/LICENSE.txt` & `500M`)**: **Non-Commercial License** (academic/teaching/personal only; commercial use requires emailing `ajinkya.kulkarni@idiap.ch`).
- **HF Discussions & `Speech-Arena/speech_df_arena` Issues**:
  - `DF_Arena_1B_V_1` **Discussion #8 [open, 2026-06-17]**: `Data leakage on LibriSeVoc ?` — points out `protocol_files/librisevoc.csv` contains **13,201 unique utterances (full train+dev+test)** instead of only the 2,641 test split, while `DF_Arena_X_V_1` lists LibriSeVoc in training data! Unanswered.
  - `DF_Arena_1B_V_1` **Discussion #5 [open]**: `FileNotFoundError: .../conformer.py` via `transformers` dynamic modules (user later said resolved without posting fix).
  - `speech_df_arena` **Issue #6 [open]**: `dfadd.csv` spoof entries have `.flac` instead of `.wav`; comment notes `sonar.csv` `"OpenAI_fixed"` renamed to `"OpenAI"`.
  - `speech_df_arena` **Issue #5 [open] & #3 [closed]**: `fairseq==1.0.0a0` unresolvable on pip/Python 3.12 (admin points to `ductuantruong/tcm_add` or `SLSforASVspoof-2021-DF` fairseq fork).
  - `speech_df_arena` **Issue #7 [open]**: Unanswered question about training data of ranked open models.

---

### 5. Five Upstream Repos (`AASIST4`, `SSL_Anti-spoofing`, `Nes2Net`, `SLS`, `XLSR-Mamba`) + Base Model Licenses

| Repo | License | Optimizer / LR / WD / BS / Epochs | Loss | Audio Pad/Cut | Pooling / Head / Norm | Critical Bugs & Open Issues |
|---|---|---|---|---|---|---|
| `lab260ai/AASIST4` (`2612.23279`) | **`CC BY-NC 4.0`** | AdamW `1e-5`, cosine, `bs=192`, 312k steps (6×A100, 1,236 GPU-h) | CE | `64,600` (4.04 s), pre-emphasis `0.97`, 32-window Arena eval | W2V-BERT 2.0 softmax sum (25 layers) → MLP `1024→128→128` SELU drop 0.1 → 6 ConvNeXt → 8×3-layer HS-GAL max | No code bugs found; PRs/issues #1–#5 are badges/copyright (`#3` open: Verify evals on PwC). |
| `TakHemlata/SSL_Anti-spoofing` | **`MIT`** | Adam `1e-6`, `wd=1e-4`, `bs=14`, `epochs=100` (LA `algo=5`, DF `algo=3`) | `CrossEntropyLoss(weight=[0.1, 0.9])` | `librosa.load(16k)`, `cut=64600`, `np.tile` repeat | fairseq `xlsr2_300m.pt` last layer (`['x']`), `AASIST` max+avg readout, `mask=False` | `#9` dependency mismatch; `#6` [open] best-model selection unclear; `#4` confirmed ASV19 dev loss selects ckpt; `#2` user mismatch error. |
| `Liu-Tianchi/Nes2Net` (SVDD2024) & `Nes2Net_ASVspoof_ITW` | No `LICENSE` file in contents list | **Nes2Net**: AdamW `1e-6→1e-9` Cosine (`T_max=5`), `wd=1e-4`, `bs=34`, `epochs=75`, `algo=8` parallel (1‖2). **ITW**: Adam `1e-6`, `wd=1e-4`, `bs=12`, `epochs=100`, `algo=8` | **Nes2Net**: **`BinaryFocalLoss(gamma=2.0, alpha=0.25)`** (logits). **ITW**: `CrossEntropyLoss(weight=[0.1, 0.9])` | `cut=64600` `np.tile` (ITW `eval_no_cut` optional; `pad(64000)` in one path) | WavLM/SSL agg=`SEA`/`AttM`/`WeightedSum`, `pool_func`=`mean`/`ASTP`, `Nes_ratio=[8,8]`, `SE_ratio=[1]` | `Nes2Net #3`: CtrSVDD ckpts are **singing-voice only** (classify AI audiobooks 1–10 as real!). `Nes2Net #4`: ASV5 results are **open track** (uses WavLM). `Nes2Net_ITW #4`: `fc` size `[1,1024]` vs `[2,1024]` → must pass `--n_output_logits=1`. `#2` [open]: `libgomp` thread error. |
| `QiShanZhang/SLSforASVspoof-2021-DF` | **NO LICENSE** (`#11` open, unanswered) | Adam `1e-6`, `wd=1e-4`, `bs=14`, `epochs=100`, `algo=3` | `CrossEntropyLoss(weight=[0.1, 0.9])` | `cut=64600`, `np.tile` repeat | All 24 layers `adaptive_avg_pool1d` → `fc0(1024,1)` sigmoid gate → `BatchNorm2d(1)` → `SELU` → `max_pool2d((3,3))` → `fc1(22847,1024)` → `fc3(1024,2)` → `SELU` → `LogSoftmax` | **6 SEVERE BUGS in verbatim code**: (1) `model.py` runs `self.model(...)` **twice** per forward pass; (2) **`fc1 = nn.Linear(22847, 1024)`** hardcoded to 64600 samples (`T=201`); (3) **`SELU` after `fc3`** distorts final logits; (4) **`LogSoftmax` fed into `nn.CrossEntropyLoss`** (double log-softmax); (5) **`main.py` lines 285–306 comments out dev validation** and triggers early stopping (`patience>=1`) on **training loss**; (6) `#3` [open] requires author's patched fairseq zip from OpenReview; `#1` [closed] pth mismatch (1.18G vs 1.27G); `#10` [open] RTX 4090 gets 2.26% vs 1.92% reported (+17%). |
| `swagshaw/XLSR-Mamba` | **`MIT`** | Adam `1e-6`, `wd=1e-4`, `bs=20`, `epochs=7` (early-stop patience), `algo=5` (LA/ITW; `3` for DF), `emb_size=144`, `num_encoders=12`, `average_model=True` (avg top-5 `n_mejores_loss=5`) | `CrossEntropyLoss(weight=[0.1, 0.9])` | **Train/dev `cut=66800` (~4.175 s)** vs ITW/eval `cut=64600` (`data_utils.py`) | `LL(1024→144)` → `BatchNorm2d(1)` → `SELU` → `MixerModel` (`n_layer=num_encoders//2`, `rms_norm=True`) | **SEVERE BUG in `model.py` L40–41**: runs `self.model(...)` **twice** (`emb` and `layerresult`), then `forward()` discards `layerresult` (`x_ssl_feat, _ = ...`)! Issues: `#5` [open] cannot replicate 2% EER on ASV21 LA (`DDP` / single GPU); `#3` torch must be installed separately; `#2` `mamba_ssm` version mismatch. |

##### Exact Base Model Licenses (HF API + Model Cards)
| Base Model | License | Commercial OK? | Gated? |
|---|---|---|---|
| `facebook/mms-300m` | **`cc-by-nc-4.0`** | **NO** | No |
| `facebook/mms-1b-all` | **`cc-by-nc-4.0`** | **NO** | No |
| `facebook/wav2vec2-xls-r-1b` | **`apache-2.0`** | YES | No |
| `facebook/w2v-bert-2.0` | **`mit`** | YES | No |
| `microsoft/wavlm-large` | `microsoft/UniSpeech/LICENSE` = **`CC-BY-SA-3.0`** | YES (with ShareAlike + attribution) | No |
| `utter-project/mHuBERT-147` | **`cc-by-nc-sa-4.0`** | **NO** | No (intermediate ckpts behind password `CC-BY-NC-SA-4.0`) |

---

### Direct Working Links
- DeepTrace-Bench repo / results: `https://github.com/Colombo-HCI-Lab/deeptrace-bench` | `https://colombo-hci-lab.github.io/deeptrace-bench/results/`
- Speech Anti-Spoofing Arena / raw cache: `https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena` | `https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena/raw/main/cache.json`
- Speech DF Arena / toolkit / DF_Arena_1B: `https://huggingface.co/spaces/Speech-Arena-2025/Speech-DF-Arena` | `https://github.com/Speech-Arena/speech_df_arena` | `https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1` | `https://arxiv.org/abs/2603.06164`
- AntiDeepfake: `https://github.com/nii-yamagishilab/AntiDeepfake` | `https://arxiv.org/abs/2506.21090`
- AASIST4 (2026-12): `https://github.com/lab260ai/AASIST4` | `https://huggingface.co/lab260/AASIST4` | `https://arxiv.org/abs/2612.23279`
- Commercial-safe 2026 open models: `https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small` (Apache-2.0) | `https://huggingface.co/ishiki-labs/ishiki-deepfake-0.5` (MIT)
- Other repos: `https://github.com/TakHemlata/SSL_Anti-spoofing` | `https://github.com/Liu-Tianchi/Nes2Net` | `https://github.com/Liu-Tianchi/Nes2Net_ASVspoof_ITW` | `https://github.com/QiShanZhang/SLSforASVspoof-2021-DF` | `https://github.com/swagshaw/XLSR-Mamba`

Full downloaded raw artifacts are cached locally under `[session scratch artifact]` (`deeptrace/clone/`, `arenas/`, `repos/`) if you need any extra slice queried.

---

## Appendix D — Verbatim Primary Extraction: Indic Datasets, Leakage Matrix, Indic Phonetics, Meta MLow & Indian Telecom

#### §1. Pretrained Model Training Corpora & Anchor Dataset Leakage Matrix

##### 1.1 Exact Training Corpora of the Three Reference Pretrained Models (+ RealComm Baseline `F`)

| Model / Source | Exact Training Corpora Verified | Critical EN/HI/TA/TE & Anchor Overlap |
|---|---|---|
| **`nii-yamagishilab/mms-300m-anti-deepfake`** (arXiv:2506.21090, Table I; 56.37k h genuine + 18.28k h fake, 100+ langs, CC BY-NC-SA 4.0) | **TTS/VC:** ASVspoof2019-LA, **ASVspoof2021-LA**, **ASVspoof2021-DF**, **ASVspoof5**, CFAD, DECRO, DFADD, Diffuse or Confuse, DiffSSD, DSD, HABLA, **MLAAD (38 langs, 377.96 h fake — likely v5/v6)**, **SpoofCeleb**, VoiceMOS. **Vocoded:** CVoiceFake, LibriTTS, LibriTTS-Vocoded, LJSpeech, VoxCeleb2, VoxCeleb2-Vocoded, WaveFake. **Restored:** **FLEURS (102 langs, 1,388.97 h real)**, **FLEURS-R (102 langs, 1,238.83 h fake)**, LibriTTS-R. **Neural codec:** Codecfake (Xie, 129.66/808.32 h), CodecFake (Wu, 660.92 h). **Extra genuine:** AISHELL3, CNCeleb2, MLS (50,558 h). | **SEVERE:** **`FLEURS` & `FLEURS-R` cover 102 langs incl. EN, HI, TA, TE!** Never evaluate MMS-300M-AntiDeepfake on FLEURS genuine clips or `IlyasDaoud/real-or-clone-data` (uses FLEURS + In-the-Wild + MLAAD). Also contains **MLAAD** (HI/TA present in v5+, 38 langs), **ASVspoof 2019/2021/5**, **Codecfake**, **CodecFake**, **DFADD**, **SpoofCeleb**, **WaveFake**. **NOT in train:** `IndicTTS-Deepfake-Challenge-Data`, `IndicSynth`, `Kathbath`, `In-the-Wild` (explicitly eval in paper Table!), `NISQA_TEST_FOR`, `dawn_chorus_en`. |
| **`Speech-Arena-2025/DF_Arena_1B_V_1`** (HF card) | ASVspoof 2019, ASVspoof 2024 (i.e. ASVspoof 5), Codecfake, LibriSeVoc, DFADD, CTRSVDD, SpoofCeleb, MLAAD, EnvSDD (secondary search snippets also mention SONAR — verify card before excluding SONAR). | **MODERATE-HIGH:** Contains **MLAAD** (HI/TA depending on snapshot version used), **ASVspoof 2019 & 5**, **Codecfake**, **LibriSeVoc**, **DFADD**, **CTRSVDD**, **SpoofCeleb**, **EnvSDD**. **NOT listed in train:** `IndicTTS-Deepfake-Challenge-Data`, `IndicSynth`, `Kathbath`, `In-the-Wild`, `NISQA_TEST_FOR`, `dawn_chorus_en`. |
| **`lab260/AASIST4`** (arXiv:2612.23279, Table 1 & Table 36; 20,848 h spoof + 5,374 h bona fide, 42 sources, 41 langs, CC BY-NC 4.0) | **Large synth (4):** SpeechFake, ShiftySpeech, SpMis, SpoofCeleb. **Challenge train (5):** ASVspoof2019 train, ASVspoof5 train, ADD2022 train (+adaption), ADD2023 trk1.2 train†, CD-ADD LibriTTS train. **Diffusion/flow (3):** DiffSSD, DFADD train, DDSD. **Vocoder/codec (3):** WaveFake, LibriSeVoc train, CodecFake. **Emotional (3):** EmoFake train, EmoSpoof, ToneSpeak. **Non-EN/multilingual (9):** CFAD, PyAra, Arabic Audio Deepfakes, LatinaVoice, J-SPAW, MASRI, Samromur, XMAD, MLAAD. **Commercial/in-house (3):** 13 HF ElevenLabs sets (27 h), Gemini Flash 2.0 (142 h), proprietary EN/ZH/AR (492.6 h). **Bona fide only (2):** VoxCeleb2 (2,355 h), M-AILABS (991 h). **Other (10):** DeepFakeEval (check split!), FMFCC, TimitTTS, FoR, VoxCelebSpoof, Speech2LaTeX, DECRO, ODSS, CVoiceFake, DeepVoice. *(In-the-Wild, ASVspoof2019/5 dev/eval, ASVspoof2021 LA/DF, RuASD, EchoOfDysarthria, ArA-DF-2026 are explicitly in dev/test splits in Table 36/data.yaml — note `itw` is commented out of train in `data.yaml`!)* | **HIGH:** **`SpeechFake` (46 langs, incl. Hindi as one of 9 primary langs!)** and **`MLAAD` (incl. HI/TA)** and **`XMAD`** (ar/de/en/es/ro/ru/zh) and **`DeepFakeEval`** (42 audio langs — verify train vs eval split before zero-shot claiming!). **NOT in train:** `IndicTTS-Deepfake-Challenge-Data`, `IndicSynth`, `Kathbath`, `NISQA_TEST_FOR`, `dawn_chorus_en`, `In-the-Wild` (held out in test/dev per Table 36 excerpt & `data.yaml`, though `data.yaml` is a sample template — verify exact paper Table 36 `Use` column for `In-the-Wild` & `DeepFakeEval`). |
| *Bonus:* **`RealComm` detector `F`** (RealComm-supplement Table S1; 7.52M utts, 21 datasets) | SpoofCeleb, Codecfake, SpeechFake, MLAAD v8, ASVspoof 2015, ASVspoof 5, DFADD, WaveFake, LibriSeVoc, ReplayDF, ADD 2022 (+adapt), FoR (`for-norm`), ADD 2023 trk1 & trk3, ASVspoof 2019 LA; bona fide: GigaSpeech, CN-Celeb, M-AILABS, LibriSpeech, VoxCeleb1, Common Voice, AISHELL-3, VCTK, LibriTTS, AISHELL-1. | **Leakage:** Overlaps Common Voice (multilingual!), SpeechFake (HI), MLAAD v8 (HI 12.9 h, TA 5.0 h), ReplayDF, FoR, ASVspoof. |

##### 1.2 Anchor Dataset Overlap & Leakage Checklist

| Anchor Dataset | Verified Provenance / Base Corpus | Cross-Dataset & Model Leakage Risks |
|---|---|---|
| **`SherryT997/IndicTTS-Deepfake-Challenge-Data`** | Official Kaggle `indic-tts-deepfake-challenge` (Mar 8–11, 2025). 16 Indian langs (incl. EN/HI/TA/TE), 33,737 rows (~63 h, 18.3 GB). Exact train real/fake breakdown & generator list not published on HF card. | **No known inclusion** in `MMS-300M-AntiDeepfake`, `DF_Arena_1B_V_1`, or `AASIST4`. **Caution:** Check possible speaker/utterance overlap with AI4Bharat `IndicTTS` / `Rasa` / `IndicVoices` (name implies IndicTTS-family audio; unverified). **HF `test` split (2,635 rows; card text erroneously says 2,664) has `is_tts = -1` (unlabeled!).** |
| **`InTheWild`** (`mueller91/In-The-Wild`) | 58 EN celebrities/politicians scraped from social/video platforms (31,779 clips / 37.9 h). | **Direct overlap** with **`IlyasDaoud/real-or-clone-data`** (uses ITW) and **`SpeechAntiSpoofingBenchmarks/InTheWild`**. Check **AASIST4** Table 36 (`Use` column: test/dev, commented out of `data.yaml`). Also **eval benchmark** in `MMS-300M-AntiDeepfake` (arXiv:2506.21090). **License conflict:** Fraunhofer page says Apache 2.0, HF page excerpt says CC-BY-SA-4.0, HF API cardData says CC-BY-NC-4.0! |
| **`ayush-shunyalabs/Indic_ASR_Eval` (Kathbath)** | Derived from **`ai4bharat/Kathbath` (`IndicSUPERB`)** read speech (12 Indic langs, 1,684 h, 1,218 speakers). | **CRITICAL speaker & waveform leakage** with: **`IndicSynth`** (explicitly built **only from Kathbath's training speakers!**), **`Indic-CodecFake (ICF)`** (built on IndicSUPERB!), **`SAS-CF`** (`ggirishg/SAS-CF` uses Kathbath HI/TA/ML!), and potentially **`SEA-Spoof`** (uses "Indic Speech Corpora [19]" for HI/TA — verify before combining!). Never put Kathbath train speakers in val/test if training on `IndicSynth`/`ICF`/`SAS-CF`. |
| **`IndicSynth`** (`vdivyasharma/IndicSynth`) | 4,000+ h **spoof-only** across 12 Indic langs (HI, TA, TE; no EN), XTTS-v2 (fine-tuned on 10 Indic langs) + VITS + FreeVC24, **989 Kathbath training speakers**. | **CRITICAL:** Spoof-only — must pair with **Kathbath / IndicSUPERB** bona fide (same-corpus speaker split mandatory!). Direct speaker overlap with **`Indic_ASR_Eval` (Kathbath)**, **`Indic-CodecFake`**, and **`SAS-CF`**. **NOT** in `MMS-300M-AntiDeepfake`, `DF_Arena_1B_V_1`, or `AASIST4` training. |
| **`ai-coustics/dawn_chorus_en`** | 450 eval pairs (~1.52 h, 280 MB), EN only, 19 recorded + 7 synth speakers, artificial mouth → real mobile (67% GSM, 16.5% WhatsApp, 16.5% Telegram), CC BY-NC 4.0. | **NOT** in `MMS-300M-AntiDeepfake`, `DF_Arena_1B_V_1`, or `AASIST4`. Unsuitable as binary deepfake test set (foreground mixes real+synth with background speech, designed for ASR/enhancement). |
| **`NISQA_TEST_FOR`** | 240 clips (~0.57 h, 80 Australian EN speakers) from *Forensic Voice Comparison Databases - Australian English*, live VoIP (WhatsApp/Zoom/Skype/Meet/Discord) + simulated degradations. | **NOT** in `MMS-300M-AntiDeepfake`, `DF_Arena_1B_V_1`, or `AASIST4`. **100% bona fide** — use strictly to measure **False Positive Rate (FPR)** under real WhatsApp/VoIP channels; **never** pair its clips with synthetic VCTK/IndicVoices clips in binary scoring (shortcut: Australian forensic phone vs clean/other!). |

---

#### §2. Flagged Gated, Empty/Stub, Renamed, Proprietary, Unsuitable & Non-Dataset Items (8 Extra Screened)

| Item | Status / Issue | Exact Details |
|---|---|---|
| **`IlyasDaoud/real-or-clone-data`** (in Master Table #5) | **EMPTY REPO (7.78 kB)** | README + rebuild recipe only; no audio hosted. Requires GPU + gated MLAAD + FLEURS + VoxPopuli + ITW. EN/FR only, simulated WhatsApp. |
| **`JayrajLakkad/MHTVDD`** (in Master Table #49) | **STUB / REDIRECT (7.39 kB)** | Metadata card only; real audio (~442k rows) hosted at **`https://huggingface.co/datasets/thesatyam12/MHTVDD`**. |
| **`prachii18088/Audiodeepfakedataset`** (in Master Table #51) | **UNVERIFIED / SUSPICIOUS (1.05 TB)** | 816,930 rows, 17 Indic langs (incl. HI/TA/TE), **empty README, `license: unknown`**, zero provenance. Do not use for research/publication without inspecting origin. |
| **`Shama AI 200M Voice Attack Dataset`** (in Master Table #13) | **PROPRIETARY / NOT PUBLIC** | Announced Nov 24, 2026 (`http://shama.ai/blog/200m-voice-attack-dataset`). FAQ explicitly confirms: *"No. It is proprietary and used to train and test VoiceDome®."* |
| **`DeepTrace-Bench`** (`deeptrace-bench`, Colombo HCI Lab) | **BENCHMARK HARNESS (NOT a dataset)** | Open harness to run audio/video detectors on regional South Asian datasets (`ivantha.com`, `deepfake-research.org`). |
| **`SpeechAntiSpoofingBenchmarks` org / `arena-manifest`** | **META-BENCHMARK WRAPPER (24 datasets)** | `https://huggingface.co/SpeechAntiSpoofingBenchmarks` standardizes 24 public eval sets (ASVspoof 19LA/21LA/21DF/5, ITW, ADD22/23, CFAD, CD-ADD, CVoiceFake, DeepVoice, LibriSeVoc, SONAR, ArAD, DECRO, J-SPAW, ODSS, HABLA, DFADD, PyAra, XMAD, EmoFake, EmoSpoofTTS, LRLspoof). Convenient Parquet format on HF, **does NOT include WhatsApp or HI/TA/TE-specific deepfake sets** (only via MLAAD/LRLspoof). |
| **`SpoofRadar`** (`https://tefficlabs.com/spoofradar`) | **LEADERBOARD (NOT a dataset)** | Teffic Labs leaderboard hosting `RealCommBench` & other robustness metrics. |
| **`ICFD-31k` / `FraudAlign-MCS` / `Ushaar` / `Seerie`** | **TEXT/SCAM DIALOGUE (NOT acoustic deepfake)** | `rishia2220/icfd-31k` (IJCAI 2026, 31k EN/Hinglish fraud transcripts, gated), `ggirishg/MultiFraudAlign` (28.7k dialogues, EN/HI/KO/Hinglish), `Kalv/ushaar-sms-scam` (SMS), `seerror-technologies/seerie-dataset` (144.5k scam-safety chats). Useful ONLY as **realistic Indian scam scripts** to synthesize TTS test audio! |
| **`NISQA_TEST_NSC`** | **REMOVED FROM PUBLIC ZENODO** | German conversational speech; removed from TU Berlin DepositOnce/Zenodo archive ("available for non-commercial research institutions" separately). |
| **`Indic-CodecFake (ICF)`** (in Master Table #43) | **CODE RELEASED / DATA LINK EMPTY** | ACL 2026 Findings (`arXiv:2604.19949`); project page `Dataset` anchor is currently empty (`[Dataset]()`) — must regenerate from IndicSUPERB + `CodeVault-girish/Neural-Codecs` unless authors upload it. |
| **`ADD 2026`** (in Master Table #25) | **RESTRICTED / CHALLENGE-ONLY** | Non-redistributable, non-commercial, Track 1 = live **human impersonation** (not TTS!), Track 2 = explainable ADD. |

*(Plus `OpenAI tts-1 / gpt-4o-mini-tts` deprecation note & `Resemble Chatterbox` Aug 2026 retirement notice in §3!)*

---


---

### Deep Research Report: Indic Audio Deepfake Datasets, Indic Phonetic Science & WhatsApp/MLow/Indian Telecom Forensics

> **Integrity note:** Every count, generator, metric, DOI, arXiv ID, and URL below comes directly from primary API responses, downloaded PDFs, Kaggle MCP metadata, or verified primary web pages checked in this session. Where a paywalled paper, gated README, or rate-limited API prevented reading a number, it is explicitly marked **Not verified / Not disclosed**—zero estimates or placeholders.

---

#### 1. `SherryT997/IndicTTS-Deepfake-Challenge-Data` Deep Dive

- **Source & Metadata (HF API + `README.md`, `lastModified: 2025-03-03`):**
  - License: `cc-by-4.0`, `gated: False`, `likes: 1`, `downloads: 874`.
  - Files: 35 train parquet shards (`data/train-00000-of-00035.parquet` … `00034`) + 4 test parquet shards (`data/test-00000-of-00004.parquet` … `00003`), total `18,318,102,787` bytes (`18.32 GB` download, `18.93 GB` dataset size).
  - Schema: `text` (`string`), `id` (`string`; README table erroneously says `int`), `language` (`string`), `is_tts` (`int64`: `0`=real, `1`=TTS, `-1`=hidden test), `audio` (`Audio(sampling_rate=16000)` in `dataset_info`).
  - **Split-size discrepancy (caught directly):** `README.md` prose claims **2,664** test samples; YAML `dataset_info` and `datasets-server/statistics` (`partial: false`) both report **2,635** exact test samples. Train = **31,102** exact samples (`19,467,008,033` decoded bytes; audio stats on first 8,890 rows: min `0.058s`, max `15.337s`, mean `6.688s`, median `6.653s`; test all 2,635 rows: min `0.313s`, max `18.790s`, mean `6.493s`, median `6.322s`).
- **Exact Test-Set Per-Language Counts (`datasets-server/statistics`, `partial: false`, sum = 2,635):**

| Language | Test `n` | Language | Test `n` | Language | Test `n` | Language | Test `n` |
|---|---:|---|---:|---|---:|---|---:|
| Assamese | 192 | English | 200 | Malayalam | 150 | Odia | 168 |
| Bengali | 177 | Gujarati | 57 | Manipuri | 200 | Sanskrit | 101 |
| Bodo | 185 | Hindi | 200 | Marathi | 191 | Tamil | 200 |
| Dogri | 91 | Kannada | 196 | Nepali | 127 | Telugu | 200 |

- **Train-Set Counts (`datasets-server/statistics`, `partial: true` only!):**
  - First 8,890 rows (sorted contiguously by language): **4,445 real (`0`) / 4,445 TTS (`1`)** (exact 50/50!). Languages in those 8,890 rows: `Assamese: 2000`, `Bodo: 2000`, `Dogri: 2000`, `Bengali: 1801`, `Kannada: 1089`.
  - **Not verified:** Exhaustive EN/HI/TA/TE `train` counts per class—HF `datasets-server/filter` timed out on all 16 languages and `/rows` hit HTTP 429 during binary search.
- **ID Forensics — Multi-Corpus Provenance (verified via sampled `/rows` across train & test):**
  The dataset is **NOT** a single-corpus dump; ID prefixes prove **4 distinct source-corpus naming schemes** corresponding to the real/reference text corpora:

| Languages | Sample Observed IDs | Source Corpus / Provenance |
|---|---|---|
| AS, BN, BRX, DOI, KAN, MAL, MAR, SAN, NEP, TAM | `ASM_F_ANGER_00342`, `BEN_M_CONV_02964`, `BRX_F_NEWS_00363`, `DOI_M_BB_00074`, `DOI_M_ALEXA_00055`, `KAN_M_CONV_01958`, `MAL_F_FEAR_00135`, `MAR_F_CONV_01269`, `MAR_M_NEWS_00437`, `SAN_M_WIKI_00890`, `NEP_F_FEAR_00171`, `TAM_F_FEAR_00791`, `TAM_F_SURPRISE_00144`, `BEN_F_DIGI_00112`, `BRX_F_DISGUST_00176`, `MAR_F_UMANG_00037` | **AI4Bharat Rasa** (`<LANG>_<M/F>_<EMOTION/DOMAIN>_<NNNNN>`; domains include `ANGER/FEAR/SAD/HAPPY/DISGUST/SURPRISE`, `CONV`, `NEWS`, `WIKI`, `BOOK`, `INDIC`, `ALEXA`, `BB` [BigBasket], `UMANG`, `DIGI`) |
| HI, TE | `hi_f_politics_03489`, `hi_f_books_02941`, `hi_m_books_04779`, `te_m_politics_02779`, `te_m_general_02000`, `te_m_health_00965` | **IITM IndicTTS Database** (`<lang>_<m/f>_<domain>_<NNNNN>`) |
| MNI, GU | `train_manipurimale_05987`, `train_manipurifemale_08177`, `train_gujaratimale_02958`, `train_gujaratimale_01158` | **IITM IndicTTS / Bhashini train export** (`train_<lang><gender>_<NNNNN>`) |
| EN | `en_f_lj_LJ034-0025`, `en_m_lj_LJ021-0143` (note `en_m_` on LJSpeech ID!), `en_f_EN_O_2405`, `en_m_EN_E_5486`, `en_m_EN_W_1947` | **LJSpeech** (`lj_LJ###-####`) + **IndicTTS English** (`EN_O/E/W`) |
| OR | `text3617`, `text0746`, `text3583`, `text3893` | Generic `textNNNN` Odia corpus |

- **Underlying AI4Bharat TTS / Rasa Specs (background — `SherryT997` card does NOT disclose exact TTS/vocoders or speaker counts used to generate `is_tts=1`!):**
  - *AI4Bharat Indic-TTS* (Kumar et al., ICASSP 2023, [arXiv:2211.09536](https://arxiv.org/abs/2211.09536)): **FastPitch + HiFi-GAN V1** (monolingual joint M+F, aligner loss off after 1,500/2,500 epochs, DCCRN post-enhancement, **22.05 kHz**), trained on **>272 h** across **13 languages** (2 speakers M+F each except Bodo F-only, ≥8 h/speaker). Note: Table 2 also benchmarked Glow-TTS, MB-MelGAN, WaveGrad, VITS.
  - *AI4Bharat Rasa* (Varadhan et al., Interspeech 2024, [arXiv:2407.14056v2](https://arxiv.org/abs/2407.14056)): Initial release 3 languages (**48 kHz, 16-bit mono WAV**, RØDE NT1 5th Gen): AS `17.1 h` (7,206 utts), BN `17.0 h` (8,611 utts), TA `28.2 h` (17,461 utts), 6 Ekman emotions + neutral reused from IndicTTS, Sangraha, BPCC-H-Wiki; later expanded on HF (`ai4bharat/Rasa`, `gated: auto`).
  - **What is NOT disclosed:** Exact TTS/vocoder models and exact speaker counts inside `SherryT997/IndicTTS-Deepfake-Challenge-Data`.
- **Kaggle Competition & Winning Solutions Status:**
  - Kaggle MCP `get_competition("indic-tts-deepfake-challenge")` returned `Permission 'competitions.get' was denied` (note: Kaggle MCP lacks `competitions.get` scope here, **and** `search_notebooks` returned `{}`). Independently, web search `site:kaggle.com "indic-tts-deepfake-challenge"` and Kaggle `search_datasets("indic-tts-deepfake")` both returned **zero hits**. No public Kaggle leaderboard, solution write-ups, or winning-team architectures were found on Kaggle, GitHub, Medium, or arXiv.
  - Only **1 HF model** is tagged with `SherryT997/IndicTTS-Deepfake-Challenge-Data`: `Khon198/indictts-deepfake-detector` (`ntu-spml/distilhubert` + `HubertForSequenceClassification`, frozen CNN extractor, trained on 10k random subset, 16 kHz 2 s windows, AdamW lr `1e-4`, 7 epochs, batch 4, Apache 2.0—template card with unfilled class-balance/date fields). HF discussions has only 1 bot thread (`[bot] Conversion to Parquet`).

---

#### 2. `SEA-Spoof` Exact Tables (`wu26m_interspeech.pdf`)

- **Venue & ID:** Interspeech 2026 (27 Sep–1 Oct 2026, Sydney), pp. 777–781, DOI `10.21437/Interspeech.2026-3019` (A*STAR / NTU / UNSW).
- **HF Repo (`Jack-ppkdczgx/SEA-Spoof`):** `audio` resampled to **16 kHz FLAC** (parquet shards). **Access / License:** `license: other`, **`gated: manual`**—strictly **non-commercial academic research only**; commercial companies, commercial products/training/evaluation/deployment, and redistribution prohibited; authors manually review HF username, email, name, affiliation, institution type, country, intended use, commercial-sharing declaration + 4 checkboxes.
- **Bona-fide Corpora (Sec. 2.3):** `B1` Mozilla Common Voice (all 6 langs), **`B2` IndicSpeech** (*N. Srivastava, R. Mukhopadhyay, P. K. R., and C. V. Jawahar, "IndicSpeech: Text-to-speech corpus for Indian languages," LREC 2020* — ref `[19]`, **used for Hindi & Tamil!**), `B3` GigaSpeech2 (ID), `B4` Malay Conversational Speech Corpus (MS), `B5` Malaysian YouTube Whisper-Large (`mesolitica`, MS), `B6` Thai Dialect Corpus (TH), `B7` VIVOS (VI). Over 1,800 speaker/reference identities.
- **Generators (Sec. 2.2):**
  - **10 Open-source (`A1`–`A10`):** `A1` VITS-MMS, `A2` Edge-TTS, `A3` XTTS-v2 (Coqui; plus lang-specific Coqui for TH/ID), `A4` FastSpeech2, `A5` Indic-TTS (`[19]`), `A6` F5-TTS, `A7` Tacotron2, `A8` MelGAN-FastSpeech2, `A9` FastPitch, `A10` Glow-TTS.
  - **4 Closed-source (`C1`–`C4`):** `C1` **HeyGen**, `C2` **ElevenLabs**, `C3` **MiniMax**, `C4` **ChatGPT-4o-mini-TTS**. (Note: Table 4 lists C1–C4 directly, plus Sec. 3.3.3 names HeyGen easiest and GPT-4o-mini-TTS / ElevenLabs hardest.)
- **Table 2 — Exact Per-Language × Split Hours (Open-Source / Closed-Source Spoof):**

| Language | Open Models | Closed Models | Train (h) Open / Closed | Val (h) Open / Closed | Test (h) Open / Closed | Sum Spoof (h) |
|---|---|---|---:|---:|---:|---:|
| Malay | A1, A4, A6, A8 | C1–C4 | 54.4 / 11.1 | 6.8 / 1.39 | 6.8 / 1.39 | 81.88 |
| Indonesian | A1, A4, A6 | C1–C4 | 48.0 / 13.36 | 6.0 / 1.67 | 6.0 / 1.67 | 76.70 |
| Thai | A1, A2, A3, A6 | C1–C4 | 44.8 / 14.0 | 5.6 / 1.75 | 5.6 / 1.75 | 73.50 |
| **Hindi** | **A1, A4, A5, A6, A7, A9** | **C1–C4** | **47.2 / 17.04** | **5.9 / 2.13** | **5.9 / 2.13** | **80.30** |
| **Tamil** | **A1, A5, A6, A7, A9, A10** | **C1–C4** | **44.8 / 13.6** | **5.6 / 1.7** | **5.6 / 1.7** | **73.00** |
| Vietnamese | A1, A4, A6 | C1–C4 | 40.0 / 8.0 | 5.0 / 1.0 | 5.0 / 1.0 | 60.00 |
| **Column Sum (checked)** | — | — | **279.20 + 77.10 = 356.30** | **34.90 + 9.64 = 44.54** | **34.90 + 9.64 = 44.54** | **445.38** |
| Paper `Total Bona-fide` | B1–B7 | — | 354.8 | 44.35 | 44.35 | 443.50 |
| Paper `Total Hours` | A1–A10, B1–B7 | C1–C4 | 711.1 | 88.89 | 88.89 | **888.88** |
| Paper `Total Utterances` | — | — | 439,718 | 57,245 | 57,302 | 554,265 |
| **HF API `num_examples`** | — | — | **439,362** (`64.66 GB`) | **57,158** (`8.59 GB`) | **57,226** (`8.29 GB`) | **553,746** (`81.54 GB`) |

> **Audit discrepancies caught:** (1) Paper abstract/Sec. 3.1 call **711.1 h** the "total" dataset (356.3 h spoof + 354.8 h bona-fide), whereas Table 2 clearly puts **711.1 h in Train (80%) alone**, so Train+Val+Test = **888.88 h**! (2) HF API lists **`en`** in `cardData.language` alongside `hi, id, ms, ta, th, vi` (likely English transcripts/reference voices or non-native cross-lingual cloning mentioned in Sec. 2.2.3). (3) HF row counts total 553,746 vs paper 554,265 (−519 utts). (4) **No Telugu** in SEA-Spoof. (5) Stratified **utterance-level** 8:1:1 split (Sec. 3.1)—speakers are NOT explicitly reported as disjoint across splits!

- **Table 3 & Table 4 — Exact Detector EER (%) (MoLEx = WavLM 12-layer backbone, 12 experts, LoRA rank 32, top-k=4; AUC NOT reported in paper!):**

| Benchmark / Subset | AASIST | AASIST3 | MoLEx (Zero-shot) | MoLEx-FT |
|---|---:|---:|---:|---:|
| ASVspoof5 | 35.5% | 34% | 1.25% | 5.6% |
| SEA-Spoof Full | 43.32% | 33.93% | 43.822% | **0.2%** |
| Open-Source subset | — | — | 35.80% | 0.19% |
| Closed-Source subset | — | — | 61.40% | 0.28% |
| **Closed: Hindi** | — | — | **64.50%** | **0.06%** |
| **Closed: Tamil** | — | — | **68.60%** | **0.08%** |
| Closed: Malay | — | — | 58.70% | 1.35% |
| Closed: Indonesian | — | — | 59.50% | 0.07% |
| Closed: Vietnamese | — | — | 48.50% | 0.01% |
| Closed: Thai | — | — | 63.60% | 0.11% |
| **C1 (HeyGen)** | — | — | 44.39% | 1.35% |
| **C2 (ElevenLabs)** | — | — | 65.50% | 0.17% |
| **C3 (MiniMax)** | — | — | 56.50% | 0.01% |
| **C4 (ChatGPT-4o-mini-TTS)** | — | — | **67.30%** | 0.08% |

---

#### 3. `IndicSynth` Exact Tables (`2025.acl-long.1070.pdf`, ACL 2025 Outstanding Paper)

- **Authors / Venue / License:** Divya V. Sharma, Vijval Ekbote, Anubha Gupta (SBILab, IIIT-Delhi), ACL 2025 Long Papers pp. 22037–22060. HF: `vdivyasharma/IndicSynth`, GitHub: `vdivyas/IndicSynth`. License: **`CC BY-NC 4.0`** (bona-fide source **IndicSUPERB / Kathbath** is **`CC0`**).
- **Scale:** ~4,000 h synthetic across 12 languages, 989 target speakers (456 F, 533 M). **Important:** `VITS` is **Bengali-only** (not HI/TA/TE)! `XTTS-v2` was fine-tuned on IndicSUPERB for **10 languages (`Mimicry`)**, **NOT Hindi or Sanskrit** (both labeled `Diversity`!). Tables 1 & 2 visually verified on PDF pp. 4–5 (high-res image).

| Language | Model | Subset | #F | #M | #Clips | Duration (hrs) | AASIST EER% | AASIST-L EER% | RawNet-2 EER% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Hindi** | XTTS-v2 | **Diversity** | 53 | 48 | 101,202 | 171.36 | 42.013 | 45.438 | 14.525 |
| **Hindi** | FreeVC24 | Diversity | 53 | 48 | 104,736 | 167.77 | **81.775** | **81.913** | **48.513** |
| **Tamil** | XTTS-v2 | **Mimicry** | 32 | 106 | 138,276 | 280.42 | 61.725 | 51.188 | 51.650 |
| **Tamil** | FreeVC24 | Diversity | 32 | 106 | 144,036 | 298.42 | **81.700** | **83.138** | **54.999** |
| **Telugu** | XTTS-v2 | **Mimicry** | 41 | 43 | 84,168 | 175.65 | 54.275 | 52.700 | 46.275 |
| **Telugu** | FreeVC24 | Diversity | 41 | 43 | 85,728 | 179.41 | **75.650** | **79.000** | **52.787** |

*(Additional Table 1–2 highlights verified visually: Marathi FreeVC24 `246.461` h & Sanskrit XTTS-v2 `422.862` h literally print 3 decimal places; Bengali VITS AASIST `93.200%`; Sanskrit XTTS-v2 RawNet-2 `7.95%`; Kannada FreeVC24 AASIST `73.30%`. All Table 2 test sets = 4,000 bona-fide F + 4,000 bona-fide M + 4,000 spoof F + 4,000 spoof M = 16,000 clips, **zero-shot ASVspoof19-LA-trained** detectors; Malayalam XTTS-v2 ROC Fig. 3: AASIST AUC `0.263569`, AASIST-L `0.413942`, RawNet-2 `0.542636`.)*
- **Kathbath / IndicSUPERB Speaker ID Split:** Appendix A confirms verbatim: *"The speaker IDs used in the IndicSynth are the same as those used in IndicSuperb."* Directory layout: `IndicSynth/<language>/<XTTS_v2|FreeVC24|VITS>/<Male|Female>/<speaker_id>/<clip_id>.wav` + `metadata.csv` (TTS: `target speaker ID`, bona-fide target clip ID, gender, transcript, synth clip ID; VC: source + target speaker/clip IDs, same-gender pairing). **No canonical speaker-disjoint train/val/test split** is defined in the IndicSynth paper itself—downstream users must join on `speaker_id` against IndicSUPERB/Kathbath splits to prevent leakage.
- **Speaker Verification Vulnerability (Table 4, 20k trials/set, combined EER%):** Tamil (`ECAPA-TDNN 23.84%`, `ResNet-TDNN 21.54%`, `X-Vector 30.07%`), Telugu (`26.93%`, `24.55%`, `32.18%`). Hindi excluded (no Mimicry subset!).

---

#### 4. `LRLspoof`, `MLAAD v12`, `SAS-CF`, `MSS` (+ Bonus Benchmarks)

##### 4a. `lab260/LRLspoof` ([arXiv:2603.02364v4](https://arxiv.org/abs/2603.02364), Interspeech 2026; `CC BY-NC 4.0`)
- **Structure & Storage (HF README + API):** **Spoof-only** (no bona-fide!). **1,304,455** utterances, **2,732.17 h**, **66 languages** (45 LRL per `<100 h` Common Voice 24.0 scripted), **24 open-source TTS systems**. Repacked losslessly into **61 plain tar shards** `audio/lrl_spoof-000000.tar` … `000060.tar` (≤5 GB each, **~304 GB total**, replacing removed 452 GB `.tar.gz.part_*`): `1,164,447` `.flac` + `117,844` 32-bit float `.wav` + `21,706` `.mp3` (`polish/outetts`) + `458` empty/unreadable `.wav`. `audio/manifest.jsonl` (`792.8 MB`) maps `utterance_id` (`<lang>/<tts_model>/<file>.wav`) ↔ shard/SHA-256/`sr`/`pcm_sha256`.
- **24 TTS Systems (Sec. 3):** eSpeak NG, RHVoice, AhoTTS; Silero, SpeechT5, FastPitch, Matcha-TTS, Parler-TTS, Piper, MeloTTS; MMS-TTS, **Indic-TTS**, TurkicTTS, IMS Toucan, QirimtatarTTS; XTTS, XTTS2, OuteTTS, Chatterbox, F5-TTS, CosyVoice, Zonos, Fish-Speech, Kokoro.
- **Exact Indic & English Language Coverage + Zero-Shot SRR (%) at Pooled-External EER Threshold (Table 2) — NOTE: Tamil (`ta`) IS ABSENT from LRLspoof!**

| Lang | Hrs | #Synth | aasist3 | df_arena_1b | df_arena_500 | res2tcn | rescapsguard | sls | ssl_aasist | tcm_add | nes2net | w2v2_1b | w2v2_300 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hindi** | **31.21** | **2** | 98.18 | 93.66 | 6.59 | 0.00 | 0.48 | 0.00 | 18.85 | 7.71 | 0.09 | 1.23 | 97.06 |
| **Telugu** | **22.12** | **1** | 73.68 | 76.38 | 8.45 | 3.28 | 0.56 | 0.01 | 0.55 | 0.73 | 0.00 | 0.02 | 100.00 |
| **English** | 56.89 | 4 | 93.33 | 87.11 | 40.00 | 0.81 | 13.34 | 11.31 | 10.56 | 12.89 | 5.78 | 7.91 | 62.27 |
| Odia | 45.69 | 1 | 100.00 | 65.90 | 81.79 | 71.06 | 84.67 | 30.66 | 68.14 | 55.54 | 40.92 | 38.14 | 99.83 |
| Marathi | 39.17 | 1 | 99.47 | 91.82 | 94.83 | 31.51 | 81.84 | 43.22 | 56.56 | 66.26 | 43.91 | 1.43 | 99.77 |
| Manipuri | 39.11 | 1 | 91.35 | 97.79 | 54.88 | 2.99 | 14.77 | 98.07 | 90.21 | 99.99 | 95.28 | 59.15 | 99.99 |
| Gujarati | 37.38 | 1 | 98.27 | 97.15 | 17.66 | 15.73 | 5.83 | 34.83 | 91.12 | 82.32 | 6.54 | 55.41 | 99.99 |
| Assamese | 32.32 | 1 | 33.62 | 100.00 | 94.52 | 0.02 | 4.76 | 6.33 | 37.18 | 28.40 | 97.78 | 0.00 | 99.08 |
| Malayalam | 31.50 | 1 | 100.00 | 54.31 | 92.95 | 0.60 | 54.60 | 37.30 | 14.46 | 50.65 | 0.95 | 1.80 | 99.51 |
| Nepali | 23.83 | 1 | 99.92 | 46.38 | 4.69 | 80.87 | 25.16 | 8.05 | 29.53 | 26.90 | 0.07 | 52.31 | 9.07 |
| Bodo | 20.03 | 1 | 55.02 | 39.43 | 64.70 | 9.97 | 36.67 | 17.24 | 13.17 | 31.98 | 12.33 | 1.78 | 99.86 |
| Rajasthani | 17.93 | 1 | 40.94 | 99.89 | 89.20 | 0.09 | 2.57 | 3.16 | 16.69 | 30.41 | 33.96 | 1.25 | 90.35 |

- **Exact per-language TTS mapping:** Paper Table 4 confirms **`Indic-TTS`** was used for `Hindi`, `Odia`, `Manipuri`, `Assamese`, and `Gujarati` (showing massive fixed-TTS language gaps: `Hindi–Odia` Indic-TTS = `59.22 pp` on `res2tcn`, `75.38 pp` on `rescapsguard`; `Hindi–Manipuri` Indic-TTS = `57.52 pp` on `ssl_aasist`, `87.88 pp` on `tcm_add`, `63.90 pp` on `w2v2_1b`). The **2nd synthesizer for Hindi** and the **1 synthesizer for Telugu** are not enumerated in the paper text (would require scanning `audio/manifest.jsonl`).
- **Arena Baseline (`submissions/aasist4.yaml`, [arXiv:2612.23279](https://arxiv.org/abs/2612.23279)):** `AASIST4` (W2V-BERT 2.0 580M + 8-branch AASIST, 26k h / 42 sources / 40+ langs) achieves `1 - SRR = 0.03788` (96.21% SRR, 286 skipped out of 1,304,455, calibrated on DeepVoice). Note: `Table 5` mean SRR across 66 langs: `aasist3 90.40%`, `w2v2_300 80.51%`, `df_arena_1b 71.07%`, `df_arena_500 63.47%`, `tcm_add 45.93%`, `ssl_aasist 45.62%`, `rescapsguard 41.29%`, `sls 36.04%`, `nes2net 34.23%`, `res2tcn 33.07%`, `w2v2_1b 26.79%`. (External pooled calibration EERs, Table 3: `tcm_add 5.983%`, `sls 16.346%`, `nes2net 16.485%`, `ssl_aasist 17.402%`, `w2v2_1b 24.935%`, `w2v2_300 32.985%`, `df_arena_500 33.443%`, `df_arena_1b 37.003%`, `res2tcn 38.798%`, `aasist3 41.094%`, `rescapsguard 45.085%`.) **77 YAML submissions** live in `submissions/`.

##### 4b. `mueller91/MLAAD` v12 ([arXiv:2401.09512v12](https://arxiv.org/abs/2401.09512), 8 Dec 2026; `CC BY-NC 4.0`, `gated: auto`)
- **Scale:** **1,565.7 h**, **242 TTS models**, **145 architectures**, **82 languages**, **741,000 files** (22,050 Hz 16-bit WAV, paired with M-AILABS real speech; note `deepfake-total.com/mlaad` web page lags at "version 9" text / "over 1000 h, 50+ langs, 175+ TTS"). **Caveat:** Table VI cross-dataset evaluations were **only run on MLAAD v1** (not re-run for v2–v12)!
- **Live HF Tree Verification (`fake/<lang>/<model>/`):** Every Hindi & Tamil generator dir hit the HF API listing cap of `1000` (so ≥1,000 files/generator, consistent with paper Sec. III-A).

| Lang | Table V Hours | # Generators (HF tree) | Exact Generator Folder Names (HF API) |
|---|---:|---:|---|
| **Hindi (`hi`)** | **26.6** | **11** | `Indri-TTS-0.1`, `Maya2-Native`, `OmniVoice`, `Paradee-8M-v1.3`, `Ringg Squirrel TTS v1.0`, `Veena`, `VoxCPM2`, `Voxtral`, `rumik-oss-1`, `tts_models_multilingual_multi-dataset_bark`, `tts_models_multilingual_multi-dataset_xtts_v2` |
| **Tamil (`ta`)** | **16.0** | **6** | `HeyGen-Voice-1`, `Higgs-Audio-V3`, `Maya2-Native`, `drama-3`, `mithi-v2-flash`, `rumik-oss-1` |
| **Telugu (`te`)** | **ABSENT** | **0** | **`fake/te` → HTTP 404** (absent from Table V & HF tree!) |
| English (`en`) | 336.0 | 168 | 168 models incl. ElevenLabs v2.5/v2/v3, HeyGen, OpenAI TTS-1 HD, MiniMax, Gemini-3.1-Flash-TTS, Indri, Maya1/2, Veena, rumik, Ringg, XTTS v1.1/v2, F5-TTS, Kokoro, MMS |
| Other Indic | BN `9.9`, GU `7.6`, KN `10.1`, ML `5.6`, MR `6.9`, NE `2.8`, OR `2.9`, PA `2.4`, UR `4.5` | BN 4, GU 3, KN 3, ML 3, MR 3, OR 1, PA 1, UR 2 | e.g., `bn`: Maya2-Native, mithi-v2-flash, coqui vits-female/male; `kn`: Edge-TTS, Higgs-Audio-V3, Maya2-Native; `gu`: Higgs-Audio-V3, Maya2-Native, mithi-v2-flash; `ml`: Edge-TTS, Maya2-Native, mithi-v2-flash; `mr`: Higgs-Audio-V3, drama-3, mithi-v2-flash; `or/pa`: Maya2-Native; `ur`: Edge-TTS, drama-3 |

*(Table IV global hours for Indic-focused architectures: `Maya2: 22.7 h`, `Mithi: 11.0 h`, `rumik: 6.3 h`, `Paradee: 4.4 h`, `Ringg Squirrel TTS: 3.9 h`, `Indri-TTS-0.1: 3.7 h`, `Veena: 3.5 h`, `Maya1 TTS: 2.1 h`.)*

##### 4c. `ggirishg/SAS-CF` (HF API, `lastModified: 2026-12-19`)
- **Access / License:** `cc-by-nc-sa-4.0`, **`gated: manual`** (Name, Affiliation, Intended use, non-commercial checkbox). README and datasets-server return **HTTP 401**.
- **Metadata (`cardData` + HF tree):** Languages = **`en, hi, ta, vi, ml, th`** (**no Telugu**). Tags: `audio-deepfake-detection`, `codec`, `anti-spoofing`, `acoustic-scene`. Size category: `100K<n<1M`, `downloads: 14,328`.
- **Exact Parquet Shards (375 files across 6 splits):** `data/train/` (`158` shards), `data/val/` (`53`), `data/test_seen/` (`53`), `data/test_unseen/` (`53`), `data/test_unseen_lang/` (`29`), `data/test_unseen_all/` (`29`).
- **Not verified:** Exact paper title, clip counts, generators, acoustic scenes, and baseline EERs (gated README; no public paper matching acronym `SAS-CF` indexed). Sibling repos under `ggirishg`: `HCFD` (gated manual), `Expressive_CodecFake` (public), `SafeCallAlign` (gated manual).

##### 4d. `MSS` (`mssdataset/mss-hindi`, `mss-urdu`, `mss-english`, Kaggle MCP verified)
- **Paper:** Hamza, M., Ilyas, H., Mir, J., Javed, A., Yousaf, M. H., & Zoha, A. (2025). *"MSS: A Multilingual Spoofed Speech Dataset with Code-Switching for Anti-Spoofing Measures."* *CBMI 2025*, pp. 1–7, DOI: [`10.1109/CBMI66578.2025.11339326`](https://doi.org/10.1109/CBMI66578.2025.11339326).
- **Generators (all 3 Kaggle releases):** 5 Voice Conversion systems — **`FreeVC`**, **`Diff-HierVC`** (protocol dir `HierVC`), **`HierSpeech++`** (`HierSpeechVC`), **`KNN-VC`** (`KnnVC`), **`SeedVC`** (`SeedVC`). License on Kaggle: `Unknown`.

| Subset (Kaggle Ref & Size) | Split | Bonafide | Spoofed | Male Spk | Female Spk |
|---|---|---:|---:|---:|---:|
| **`mssdataset/mss-hindi`** (`59.35 GB`, `134,369 .flac` + `8 .txt` protocols) | Train | 2,287 | 20,500 | 14 | 7 |
| | Dev | 2,520 | 21,000 | 14 | 7 |
| | Eval | 3,329 | 85,895 | 28 | 14 |
| *MSS Hindi total (table sum `135,531` vs `134,369` `.flac` → Δ = `1,162`)* | Total | **8,136** | **127,395** | — | — |
| `mssdataset/mss-urdu` (`42.46 GB`, updated `2025-10-27`) | Train / Dev / Eval | 3,418 / 3,857 / 5,431 | 15,300 / 13,600 / 59,500 | 11 / 11 / 21 | 7 / 6 / 14 |
| `mssdataset/mss-english` (`103.76 GB`, updated `2026-08-03`) | Train / Dev / Eval | 5,126 / 5,625 / 8,678 | 36,300 / 34,520 / 145,600 | 25 / 25 / 49 | 14 / 13 / 28 |

- **Protocols verified (`MSS_hindi`):** `cm.train.trn.txt` (`1.15 MB`), `cm.dev.trl.txt` (`1.18 MB`), `cm.eval.trl.txt` (`4.55 MB`), plus 5 attack-wise eval files under `MSS_hindi_cm_protocols_attack_wise/{FreeVC,HierSpeechVC,HierVC,KnnVC,SeedVC}/`.
- **Not verified:** Exact CBMI 2025 baseline detector EERs and Hindi code-switch error breakdown (IEEE Xplore PDF paywalled; not in Kaggle card).

##### 4e. Bonus High-Value Primary Indic Benchmarks Discovered
- **`Indic-CodecFake (ICF)` + `SATYAM`** (Girish et al., [arXiv:2604.19949v1](https://arxiv.org/abs/2604.19949), 21 Apr 2026): Real source = **IndicSUPERB** (12 langs). Seen NACs: DAC (16/24/44 kHz), EnCodec (24/48 kHz), SoundStream (16 kHz), SpeechTokenizer (16 kHz), FunCodec/AudioDec/SNAC/MIMI (wait: paper Sec. 3 puts FunCodec 16k, AudioDec 28k/48k, MIMI 24k as **Unseen** on `test-unknown` clean & noisy!). **Zero-shot CodecFake-trained AASIST collapses from `10.13%` EER (English CodecFake) → `40.32%` EER (ICF)!** Zero-shot Qwen2-audio-base = `88.57%` EER; **SATYAM** (Whisper-base + TRILLsson + hyperbolic Bhattacharyya + Qwen2-7B, 3.75M trainable params) = **`3.27%` EER** (ICF seen), `5.23%` (unseen clean), `7.41%` (unseen noisy). **Exact Language-wise SATYAM EERs (Appendix Table 3):** **Hindi `2.34%`**, Marathi `2.52%`, Kannada `2.69%`, Odia `2.85%`, Bengali `2.95%`, Gujarati `2.98%`, Punjabi `3.16%`, Urdu `3.38%`, Sanskrit `3.41%`, Malayalam `3.64%`, **Telugu `4.01%`**, **Tamil `4.11%`** (**Dravidian consistently hardest!** Cross-family: Indo-European→Dravidian AASIST `33.45%` vs SATYAM `8.48%`; Dravidian→Indo-European AASIST `38.73%` vs SATYAM `7.78%`).
- **`IndieFake (IFD)`** (Kumar, Verma & More, IIT Ropar, [arXiv:2506.19014v2](https://arxiv.org/abs/2506.19014), 26 Jun 2025): **27.17 h** (`11.3 h` / `8,164` bona-fide + `15.82 h` / `11,396` deepfake, 16 kHz WAV, avg 5 s), **50 Indian-English speakers** (38 M, 12 F, ages 18–75, CC YouTube + NPTEL2020 misc + Amazon Polly/Play.ht/ElevenLabs, subject-independent 80:20 split). **ASVspoof21-DF→IFD vs ITW zero-shot EER (Table II cols E vs F):** LFCC-LCNN `0.244` vs `0.233`, MFCC-LCNN `0.390` vs `0.340`, LFCC-MesoNet `0.505` vs `0.439`, RawNet3 `0.402` vs `0.497`. IFD-scratch RawNet3 = `0.061` EER (94% acc) on IFD, `0.21` EER on ITW!
- **`IndicFake` + `SAFARI-LLM`** (Ranjan, Vatsa & Singh, IIT Jodhpur, *TMLR* Nov 2025, OpenReview): >4.2M samples (~7,350 h), EN + 17 Indic languages (Indo-European, Dravidian, Sino-Tibetan), Jaccard overlap 0.00–0.06 vs prior corpora; Whisper + m-HuBERT + LoRA LLaMA-7B. (OpenReview PDF tables not fetched; abstract/review snippet only.)

---

#### 5. Indic Phonetics, Prosody & Code-Switching Deepfake Detection Science

> **Evidence boundary:** Cross-lingual anti-spoofing papers quantitatively establish **language-family, accent, and Dravidian-vs-Indo-Aryan EER gaps**, while peer-reviewed Indic phonetics / TTS papers establish the **articulatory & acoustic mechanisms**. **Important gap:** No peer-reviewed paper retrieved in this session runs a controlled phoneme-by-phoneme false-positive/false-negative audit specifically isolating retroflex stops vs voiced aspirates vs geminates vs Tenglish/Tanglish code-switch boundaries inside audio deepfake detectors.

1. **Cross-Lingual & Accent Mismatch (Quantitative Evidence):**
   - **Liu, Kukanov, Pan, Wang, Sailor & Lee (*IEEE SLT 2024*, [arXiv:2409.08346](https://arxiv.org/abs/2409.08346)):** English-trained CMs (7 SOTA models) jump **+20.1% mean relative EER** moving EN→EN+JA (WaveFake). Adding English-only multi-accent TTS data (`ACCENT`, 78 language accents + 14 EN accents) cuts average cross-lingual EER by **15.6%–28.5%** on `VC-CL3` (incl. **Tamil `ta`**, 3,335 bona / 3,335 spoof from FLEURS) and `TTS-CL`, proving **accent/phonetic distribution shift alone accounts for >15% relative error** (SCG-Res2Net `VC-CL3`: `33.54% → 25.34%`; Gemini-Res2Net: `35.68% → 25.21%`). Note WavLM-Large without augmentation *overfit* (`VC-CL3: 39.16% → 48.04%`).
   - **Moreno et al. (*5th SPSC Symposium 2024*, ISCA Archive):** Demonstrates systematic cross-lingual bias in synthetic speech detection under controlled conditions.
   - **Controlled Fixed-TTS Gaps (`LRLspoof` Table 4, `arXiv:2603.02364v4`):** Identical `Indic-TTS` model yields **59.22 pp–87.88 pp** SRR swings between Hindi, Odia, Manipuri, Assamese, and Gujarati across modern SSL/graph detectors—proving language phonetics/prosody independently drive CM failure.
   - **Dravidian > Indo-Aryan Error Pattern:** Both **`SEA-Spoof` Table 4** (zero-shot closed-source: **Tamil `68.60%` vs Hindi `64.50%`**) and **`Indic-CodecFake` Table 3** (in-domain SATYAM: **Tamil `4.11%`, Telugu `4.01%`, Malayalam `3.64%`** vs **Hindi `2.34%`, Marathi `2.52%`**) independently find **Dravidian languages harder to detect than Hindi**.
   - **Indian English (`IndieFake`, `arXiv:2506.19014v2`):** ASVspoof21-DF models drop sharply on Indian English (e.g., LFCC-MesoNet EER `0.505`, MFCC-LCNN `0.390`, RawNet3 `0.402`), consistent with Indian English's substrate-driven rhythm (traditionally described as syllable-timed rather than stress-timed; Sailaja 2009), retroflexion, and distinct VOT patterns conflicting with Western training priors.
2. **Indic Phonetic & Glottal/Prosodic Features Relevant to TTS/VC/Codec Artifacts:**
   - **4-Way Laryngeal Contrast & Voiced Aspirates / Murmur (Hindi `/p, pʰ, b, bʱ/`, `/t̪, t̪ʰ, d̪, d̪ʱ/`):** Manjari Ohala's foundational phonetic studies document the stop duration, VOT, and subglottal/glottal-airflow basis of Hindi's four-way contrast (absent natively in Tamil). Neural vocoders and RVQ/CodecFakes struggle to reproduce breathy-voiced glottal murmurs and physiological **Glottal Closure Instants (GCIs)**—a rationale motivating excitation/energy features like **TECC** (Teager Energy Cepstral Coefficients) and **CQCC** used by **Patel & Patil (Interspeech 2015; IEEE JSTSP 2016)** for anti-spoofing.
   - **Retroflex Consonants (`/ʈ, ɖ, ɳ, ɽ, ʂ/` in HI/TA/TE + Dravidian retroflex approximant/liquids):** Characterized by rapid F2 rise / F3–F4 lowering transitions and distinct burst spectra; mispredicted formant transitions can both soften synthetic retroflexes and mimic vocoder anomalies in noisy bona-fide speech.
   - **Gemination & Phonemic Vowel Length (critical in Dravidian TA/TE/ML & HI):** Consonant gemination is cued by closure-to-release duration ratios and preceding-vowel shortening; phonemic vowel quantity (`/a/ vs /aː/`, `/i/ vs /iː/`) governs rhythm. In `IndicTTS` (Kumar et al. ICASSP 2023, `arXiv:2211.09536`), **Telugu** required **0.77× tempo scaling** on the female speaker just to converge multi-speaker alignments because average utterance durations were nearly 2× male—direct proof that duration modeling is fragile in Indic TTS.
   - **Hinglish / Tanglish / Tenglish Code-Switching:** `MSS` (CBMI 2025, `10.1109/CBMI66578.2025.11339326`) targets Hindi/Urdu–English code-switching with 5 VC attacks; `Rasa` (Varadhan et al., `arXiv:2407.14056`) shows expressive emotions (fear/surprise) carry strained voice, irregular pauses, and stuttering causing higher synthesis CER (`0.116–0.132` vs `0.068–0.081` sad/angry) — directly overlapping with natural code-switch disfluency cues.

---

#### 6. Meta MLow + WhatsApp Android/iOS Forensic Measurements + Indian Telecom Codecs

> **Source tags:** `[1: WA-Verified]` Meta/WhatsApp official docs/engineering · `[2: Std/RFC/OS]` IETF/3GPP/OS official specs or peer-reviewed papers · `[3: Hypothesis]` engineering inference to test empirically · `[4: Unverified]` community reverse-engineering, blog, or unmeasured claim.

##### 6a. Meta MLow Codec — Official Specs vs Community RE
| Parameter | Official Meta Blog (`engineering.fb.com`, 2024-06-13) | Community RE (`wacrg.org/spec/encodings/mlow*`, 2026-06-21) |
|---|---|---|
| Codec family | `[1: WA-Verified]` **CELP-based split-band** (low + high band sharing side info) + **range encoder** | `[4: Unverified]` Split-band CELP (`"smpl"`) reusing **Opus/CELT range coder (RFC 6716 §4.1)** verbatim (symbols front, raw bits back) |
| Development & Rollout | `[1: WA-Verified]` Started **late 2021** (~2 yrs dev); by **June 13, 2024** fully launched on Instagram & Messenger, **actively rolling out on WhatsApp**. Rationale: **>20%** of Meta calls on ARMv7, **10s of millions** of daily WA calls on 10+ yr-old devices | `[4: Unverified]` Default for 1:1 WA calls; **interleaved per-frame with standard Opus** on the **same SRTP RTP stream & SSRC** (`(b & 0xC0) == 0xC0` → Opus, else MLow `"smpl"`) |
| Sampling rate / bandwidth | `[1: WA-Verified]` Delivers **SuperWideBand (32 kHz sampling)** at low bitrates; WB @ 6 kbps demonstrated vs Opus NB 6 kbps (0–4 kHz) | `[4: Unverified]` TOC bit 5: `0 → 16 kHz`, `1 → 32 kHz`; **live captures only observed `16 kHz`** (32 kHz open question!) |
| Frame size | Not disclosed in Meta blog | `[4: Unverified]` TOC bits 4:3 select `{10, 20, 60, 120} ms`; **captured active frames = 60 ms** (3 chained 20 ms / 320-sample internal frames @ 16 kHz, 4 subframes each) |
| Bitrate & Quality | `[1: WA-Verified]` **POLQA MOS 3.9 vs Opus 1.89 @ 6 kbps WB** ("2× better"); lower bitrates not tabularized in blog | `[4: Unverified]` Exact bitrate ladder not tabulated in fetched pages; VAD/SID/DTX flag in TOC bit 7 (`SID`) & bit 6 (`VAD`) |
| Complexity | `[1: WA-Verified]` **10% lower computational complexity than Opus** (vs heavy ML codecs like EnCodec) | `[4: Unverified]` Decoder runs 3 deterministic f32 post-filters (excitation harmonic comb, HP pitch comb, harmonic post-filter); neural companion post-filter is **optional** |
| FEC / Packet Loss | `[1: WA-Verified]` Enables **inband FEC at much lower bitrates**; demo @ **14 kbps w/ 30% RX packet loss**. Blog states **Opus cannot encode inband FEC below 19 kbps (at 10% loss)** | `[4: Unverified]` Optional **"SplitRed"** envelope (`mlow_red_redundancy_level > 0`): 2B redundant block headers (`1ttttttt` time_code + 8b size ≤255 B) + 1B `0...` main marker + payloads; Reed-Solomon FEC page title present |
| E2EE | `[1: WA-Verified]` Calls remain end-to-end encrypted | `[4: Unverified]` Carried inside SRTP-protected RTP |

##### 6b. WhatsApp Voice Notes (PTT), `OpusHead`/`OpusTags`, OS DSP & Forensic Literature
- **Standards & Peer-Reviewed Baselines:**
  - `[2: Std/RFC/OS]` **Opus (RFC 6716)**: 6–510 kbps, 48 kHz internal clock; NB (4 kHz), MB (6 kHz), WB (8 kHz), SWB (12 kHz), FB (20 kHz); frames 2.5–60 ms; SILK / Hybrid / CELT; supports DTX, in-band FEC, PLC.
  - `[2: Std/RFC/OS]` **Ogg Opus (RFC 7845)**: `OggS` magic bytes, mandatory `OpusHead` packet (version, channel count, pre-skip, input sample rate, output gain, channel mapping), followed by `OpusTags` packet (vendor string + user comments).
  - `[2: Std/RFC/OS]` **Karpisek, Baggili & Breitinger (2015)**, *"WhatsApp network forensics: Decrypting and understanding the WhatsApp call signaling messages,"* *Digital Investigation*, Vol. 15, pp. 110–118: reverse-engineered WhatsApp call signaling and identified **Opus at 8 kHz or 16 kHz** for WA VoIP calls (pre-MLow era!).
  - `[1: WA-Verified]` **WhatsApp Cloud API media spec:** `audio/ogg; codecs=opus`, **mono** required for native voice-note bubble rendering (note: Meta `developers.facebook.com` page timed out in `curl`; corroborated across Meta Cloud API references).
- **Android vs iOS Bitrates, `OpusTags`, DTX/NS/AGC Forensics:**
  - `[4: Unverified]` Typical reported WA voice-note bitrate range across forensic/developer sources is **~12–24 kbps** (mono, ~2 KB/s; Android `PTT-YYYYMMDD-WA####.opus`, iOS `00000046-AUDIO-YYYY-MM-DD-HH-MM-SS.opus`). **CRITICAL GAP:** **No peer-reviewed paper found in this session publishes controlled `opusinfo`/`ffprobe` measurement tables comparing modern Android vs iOS WhatsApp PTT `OpusHead` (exact input SR, pre-skip), `OpusTags` (exact `libopus` vendor string), VBR/CBR mode, or DTX packet rates!** → `[3: Hypothesis]` Direct empirical capture from both real Android & iOS WA clients (sending/forwarding/re-recording + inspecting `opusinfo`!) is required before claiming exact byte-level Android-vs-iOS forensic signatures.
  - `[2: Std/RFC/OS]` **Android capture/DSP path:** `AudioSource.VOICE_COMMUNICATION` engages AudioFlinger/HAL voice path (optional hardware `AcousticEchoCanceler`, `NoiseSuppressor`, `AutomaticGainControl`; OEM-dependent!).
  - `[2: Std/RFC/OS]` **iOS capture/DSP path:** `AVAudioSession` (`PlayAndRecord` / `VoiceChat`) + `kAudioUnitSubType_VoiceProcessingIO` (Apple uniform OS-level AEC/NS/AGC).
  - `[3: Hypothesis]` **Deepfake detection impact:** Hardware/OS-level NS/AGC/DTX + Opus low-bitrate lossy coding + WA forwarding re-encoding will disproportionately attenuate high-frequency vocoder phase artifacts, breathy murmurs (Hindi voiced aspirates), and micro-silence floors—creating a **false-negative & false-positive risk** distinct from clean studio 16 kHz benchmarks. (Note: `SWGDE` best practices emphasize original device-extracted `.opus` + SHA-256 + SQLite `msgstore.db` / `ChatStorage.sqlite` correlation; forwarding re-encodes media.)

##### 6c. Indian Telecom Cellular Call Codecs (Jio, Airtel, Vi) — Standard + Operator Deployments
| Operator / Std | Codecs & Bitrates | Bandwidth | Source / Verification Status |
|---|---|---|---|
| **3GPP TS 26.441 (EVS)** | Primary: **5.9** (SC-VBR NB/WB), **7.2, 8.0, 9.6, 13.2, 16.4, 24.4, 32.0, 48.0, 64.0, 96.0, 128.0 kbps**; AMR-WB IO mode: all 9 AMR-WB rates | NB 20–4k, WB 20–8k, SWB 20–16k, FB 20–20k Hz | `[2: Std/RFC/OS]` 3GPP TS 26.441 / TS 26.446 |
| **3GPP TS 26.171 (AMR-WB / G.722.2)** | **6.60, 8.85, 12.65, 14.25, 15.85, 18.25, 19.85, 23.05, 23.85 kbps** | WB (50–7,000 Hz nominal; 16 kHz SR) | `[2: Std/RFC/OS]` 3GPP TS 26.171 |
| **Reliance Jio** | All-IP 4G **VoLTE** & nationwide 5G SA **VoNR** (no 2G/3G fallback). **EVS** (`24.4 kbps` SWB reported on VoNR-to-VoNR; `13.2 kbps` WB) + **AMR-WB** fallback | WB / SWB | `[4: Unverified]` for exact Jio-negotiated `24.4`/`13.2` SDP rates (community telecom forums—not official Jio press release/SIP pcap!) |
| **Bharti Airtel** | Pan-India **VoLTE** commercial **EVS 13.2 kbps Channel-Aware mode WB** (partial redundancy for packet loss/indoor coverage; rolled out mid-2019, national by **Oct 2019**!) + **AMR-WB** (6.6–23.85 kbps) fallback | WB (EVS-WB 13.2 CA; AMR-WB) | **Official Fraunhofer IIS press release (2019)** (`fraunhofer.com`) `[2: Std/RFC/OS]` |
| **Vi (Vodafone Idea)** | Pan-India VoLTE primarily **AMR-WB** (6.6–23.85 kbps); selective EVS (`13.2 kbps`) in select circles | WB | `[4: Unverified]` (telecom trade/forum reports; no operator engineering spec sheet verified) |

> **Forensic implication for India `[3: Hypothesis]`:** A fraudster routing a deepfake over PSTN/VoLTE/VoNR (Airtel EVS 13.2 CA / Jio EVS 24.4 SWB / Vi AMR-WB) vs WhatsApp call (MLow 16 kHz / Opus) vs WhatsApp voice note (Ogg Opus mono ~12–24 kbps) subjects the detector to **completely different bandwidth ceilings, packet-loss concealment, and entropy-coding artifacts**—meaning **training augmentation MUST span AMR-NB, AMR-WB, EVS (13.2/24.4), Opus (8–24 kbps NB/WB/SWB), and CELP-like speech compression (proxy for closed-source MLow)**, plus real Android/iOS voice-note round-trips!

---

#### Key Open Gaps (Honest Summary)
1. `SherryT997/IndicTTS-Deepfake-Challenge-Data`: exact EN/HI/TA/TE `train` counts per class (HF `/filter` timeout + `/rows` 429), undisclosed TTS/vocoders/speaker counts, no public Kaggle page or winning write-ups found.
2. `LRLspoof`: 2nd Hindi synthesizer and sole Telugu synthesizer names (not in paper text; requires scanning `audio/manifest.jsonl`).
3. `SAS-CF`: gated README (HTTP 401), no public paper/EERs/generator list yet.
4. `MSS` CBMI 2025: IEEE Xplore paywall blocked exact baseline EERs & code-switch error table.
5. `WhatsApp` Android vs iOS `.opus` PTT bytes: no peer-reviewed `opusinfo`/`ffprobe` benchmark table found → needs empirical 2-device capture test (`PTT-*.opus` original vs forwarded!).
6. Controlled phoneme-level Indic deepfake error breakdown (retroflex vs voiced aspirate vs geminate vs Tenglish/Tanglish code-switch boundary): open research gap.

**Primary Local Scratch Files (if caller wants raw PDFs/JSONs):**
- `[session scratch artifact]` (`wu26m_interspeech.pdf`)
- `[session scratch artifact]` (`2025.acl-long.1070.pdf`)
- `[session scratch artifact]` (`arXiv:2603.02364v4`)
- `[session scratch artifact]` (`arXiv:2401.09512v12`)
- `[session scratch artifact]` (`arXiv:2604.19949v1`)
- `[session scratch artifact]` (`arXiv:2506.19014v2`)
- `[session scratch artifact]` (`arXiv:2211.09536v3`)
- `[session scratch artifact]` (`arXiv:2407.14056v2`)
- `[session scratch artifact]` (`arXiv:2409.08346v1`)
- `[session scratch artifact]` & `mlow_wacrg.txt`

### Verification Addendum (Direct Primary Checks Completed Post-Subagent)
- **`https://developers.facebook.com/docs/whatsapp/cloud-api/reference/media`** returned `1,719,193` B and directly confirms both `audio/ogg` and `codecs=opus` (`[1: WA-Verified]`).
- **`SherryT997/IndicTTS-Deepfake-Challenge-Data`** `data/` shard listing confirmed `39` parquet files totaling exactly `18,318,102,787` B (`test-00000-of-00004.parquet`: `356,130,247` B; `train-00034-of-00035.parquet`: `424,320,342` B).


---

## Appendix E — Verbatim T4 Implementation Verification: LoRA, VRAM, DSP, Codecs & Calibration Math

### Implementation-Verified Engineering Deep Dive (2× Tesla T4, 14.6 GiB usable VRAM each, SM 7.5, NO BF16)

Every module name, parameter count, CLI flag, byte calculation, license, and equation below was verified directly against fetched upstream source files (`transformers/main`, `peft/main`, `xiph/opus/main`, `FFmpeg/master`, `asvspoof-challenge/asvspoof5/main`, `lab260/AASIST4`, `Speech-Arena-2025/DF_Arena_1B_V_1`, `AustinXiao/VeriSpoof-Plus`), local `ffmpeg 8.0.1`, HF API safetensors metadata, and PyPI JSON API (as of 2026-12-31).

---

#### 1. Exact LoRA Target Modules, Parameter Counts & Byte-Level VRAM on T4 (14.6 GiB)

##### 1.1 Verified Upstream Architecture & Exact Leaf Module Names

###### A. `W2V-BERT 2.0` (`facebook/w2v-bert-2.0`) & `lab260/AASIST4`
- Verified config (`config.json`): `hidden_size=1024`, `intermediate_size=4096`, `num_hidden_layers=24`, `num_attention_heads=16` (`head_size=64`), `feature_projection_input_dim=160`, `hidden_act="swish"`, `conv_depthwise_kernel_size=31`, **`position_embeddings_type="relative_key"`**, `left_max_position_embeddings=64`, `right_max_position_embeddings=8`, `add_adapter=false`, **`layerdrop=0.1`**, `mask_time_prob=0.05`.
- Verified HF exact safetensors (`F32`):
  - `facebook/w2v-bert-2.0`: **`580,493,120` params** (`2,322,063,736` bytes = `2.162 GiB` FP32). Formula check against `modeling_wav2vec2_bert.py`: **`580,493,120` (`diff = 0`)**.
    - Per encoder layer: `24,180,288` (`ffn1`/`ffn2`: `8,393,728` each; `self_attn`: `4,203,072` incl. `distance_embedding(73, 64) = 4,672`; `conv_module`: `3,181,568`).
  - `lab260/AASIST4` (`CC BY-NC 4.0`): **`581,424,177` entries** (`2,325,890,468` bytes = `2.166 GiB` FP32).
    - Bridge+backend+`layer_logits`: `~928,367` trainable params (`layer_logits=25`, `MLPBridge=147,712`, `ConvNeXtEncoder=376,898`, `attention=16,832`, `pos_S/pos_T=53,888`, `GAT_S/T+pool=25,474`, `8×HSGALBranch=307,216`, `out_layer=322`; remaining `~2,690` is BN buffer accounting in safetensors).
- Verified `modeling_wav2vec2_bert.py` submodule tree inside `Wav2Vec2BertEncoderLayer`:
  - **WARNING**: `ffn1`, `ffn2`, `self_attn`, `conv_module` are **container** `nn.Module`s — you **cannot** pass them directly to PEFT `target_modules`. Use leaf names:
  - Self-attention (`Wav2Vec2BertSelfAttention`): `linear_q`, `linear_k`, `linear_v`, `linear_out` (`nn.Linear(1024, 1024, bias=True)`). Because `position_embeddings_type == "relative_key"`, **there is NO `linear_pos`** (only `distance_embedding = nn.Embedding(73, 64)`).
  - FFNs (`ffn1`, `ffn2` are `Wav2Vec2BertFeedForward`): `intermediate_dense` (`1024→4096`), `output_dense` (`4096→1024`).
  - Conv module (`Wav2Vec2BertConvolutionModule`): `pointwise_conv1` (`Conv1d(1024, 2048, k=1, bias=False)`), `depthwise_conv` (`Conv1d(1024, 1024, k=31, groups=1024, bias=False)`), `pointwise_conv2` (`Conv1d(1024, 1024, k=1, bias=False)`). **Verified quirk (line 216):** `depthwise_conv` uses **left-only causal padding** `F.pad(hidden_states, (kernel_size - 1, 0))`!
  - Recommended `target_modules`: `["linear_q", "linear_k", "linear_v", "linear_out", "intermediate_dense", "output_dense"]` (or add `"pointwise_conv1"`, `"pointwise_conv2"` — PEFT `0.22.0` implements `lora.layer.Conv1d`).
- Verified `AASIST4` preprocessing & gotchas (`model.py` + `benchmarks/throughput.md`):
  - 16 kHz mono → pre-emphasis `0.97` (`torchaudio.functional.preemphasis`) → window `64,600` samples (~4.04 s, shorter looped) → `SeamlessM4TFeatureExtractor` (`80` mel bins, `stride=2`) on first **`64,200` samples** → `T=200` frames.
  - `score` = class-1 (`bonafide`) logit (`DEFAULT_THRESHOLD = -0.8046875`, pooled dev EER 1.07%).
  - **FP16 verified parity:** On J-SPAW_LA, FP16 autocast vs FP32 gives Spearman `0.99996`, max logit diff `0.07`, EER unchanged.
  - **CPU bottleneck:** `SeamlessM4TFeatureExtractor` is numpy code (`2.97 ms/utt` = `337 utt/s` per core); use multiprocess DataLoader workers.
  - **ONNX Runtime CUDA EP gotcha:** MUST set `cudnn_conv1d_pad_to_nc1d=1`, otherwise W2V-BERT depthwise 1D conv drops to ~1 utt/s at batch 1.
  - **Attention bias gotcha:** `Wav2Vec2BertSelfAttention` computes `position_bias` of shape `(B, 16, T, T)` for `relative_key`, blocking FlashAttention and materializing full `T×T` matrices in SDPA/eager.
- Exact LoRA param counts on `W2V-BERT 2.0`:
  - `r=8`: attn `1,572,864` (0.27%) | attn+ffn1+ffn2 `5,505,024` (0.95%) | +pwconv1/2 `6,488,064` (1.12%)
  - `r=16`: attn `3,145,728` (0.54%) | attn+ffn1+ffn2 **`11,010,048` (1.90%)** | +pwconv1/2 `12,976,128` (2.24%)
  - `r=32`: attn `6,291,456` (1.08%) | attn+ffn1+ffn2 `22,020,096` (3.79%) | +pwconv1/2 `25,952,256` (4.47%)

###### B. `Wav2Vec2Model` (`facebook/mms-300m`, `facebook/wav2vec2-xls-r-300m`, `facebook/wav2vec2-xls-r-1b`, `XLSR-SLS`)
- Verified configs:
  - `facebook/mms-300m` & `facebook/wav2vec2-xls-r-300m`: `hidden_size=1024`, `intermediate_size=4096`, `num_hidden_layers=24`, `num_attention_heads=16`, `conv_dim=[512]*7`, `conv_kernel=[10,3,3,3,3,2,2]`, `conv_stride=[5,2,2,2,2,2,2]`, `feat_extract_norm="layer"`, `do_stable_layer_norm=true`, `num_conv_pos_embeddings=128`, `num_conv_pos_embedding_groups=16`, **`layerdrop=0.1`**. Computed exact params: **`315,438,720`** (`fe=4,210,176`, `fp=526,336`, `pos=8,389,760`, `enc=302,309,376`).
  - `facebook/wav2vec2-xls-r-1b`: `hidden_size=1280`, `intermediate_size=5120`, `num_hidden_layers=48`, `num_attention_heads=16`, same 7-layer CNN & `layerdrop=0.1`. Computed exact params: **`962,497,408`** (`fe=4,210,176`, `fp=657,664`, `pos=13,108,608`, `enc=944,517,120`).
- Verified `modeling_wav2vec2.py` leaf module names (`Wav2Vec2EncoderLayerStableLayerNorm`):
  - `attention.q_proj`, `attention.k_proj`, `attention.v_proj`, `attention.out_proj` (`nn.Linear(H, H, bias=True)`)
  - `feed_forward.intermediate_dense` (`H→4H`), `feed_forward.output_dense` (`4H→H`)
  - Recommended `target_modules`: `["q_proj", "k_proj", "v_proj", "out_proj", "intermediate_dense", "output_dense"]` (freeze `feature_extractor` CNN!).
  - Note: `pos_conv_embed.conv` uses `weight_norm(..., dim=2)` — leave frozen (PEFT wrapping weight-normed convs is fragile).
- **`XLSR-SLS` (`QiShanZhang/SLSforASVspoof-2021-DF`, `model.py`) warning:** Upstream repo loads **fairseq** `xlsr2_300m.pt` (NOT HF `Wav2Vec2Model`) and hardcodes `self.fc1 = nn.Linear(22847, 1024)` (coupled to 64,600 samples → `T=201`, `(201//3)*(1024//3) = 67*341 = 22847`!). Replace with HF `facebook/wav2vec2-xls-r-300m` + adaptive pooling for variable lengths. Also note `extract_feat` runs the backbone **TWICE** per forward pass (lines 38–39: once for `['x']`, once for `['layer_results']`) — refactor to a single call!
- Exact LoRA param counts:
  - `MMS-300M` / `XLS-R-300M`: `r=8`: attn `1,572,864` (0.50%), attn+ffn `3,538,944` (1.12%) | `r=16`: attn `3,145,728` (1.00%), attn+ffn **`7,077,888` (2.24%)** | `r=32`: attn `6,291,456` (1.99%), attn+ffn `14,155,776` (4.49%)
  - `XLS-R-1B`: `r=8`: attn `3,932,160` (0.41%), attn+ffn `8,847,360` (0.92%) | `r=16`: attn `7,864,320` (0.82%), attn+ffn **`17,694,720` (1.84%)** | `r=32`: attn `15,728,640` (1.63%), attn+ffn `35,389,440` (3.68%)

###### C. `Speech-Arena-2025/DF_Arena_1B_V_1` (`backbone.py` + `conformer.py`)
- Exact composition: `Wav2Vec2Model("facebook/wav2vec2-xls-r-1b")` (48 layers, `H=1280`) + SLS weighted-sum pooling (`attn_scores = Linear(1280,1,bias=False)`, `fc0 = Linear(1280,1)`, `first_bn = BatchNorm2d(1)`) + `FinalConformer(emb_size=1280, heads=4, ffmult=4, exp_fac=2, kernel_size=31, n_encoders=4)`.
- **Exact `conformer.py` leaf module paths** (note `Scale(0.5, PreNorm(dim, FeedForward(...)))` nesting!):
  - FFNs: `conformer.encoder_blocks.{0..3}.ff1.fn.fn.net.0` (`Linear(1280,5120)`), `.net.3` (`Linear(5120,1280)`), and same for `ff2.fn.fn.net.{0,3}`.
  - Attention (Head Token Attention, adds `4` head tokens → seq len `T+5`!):
    - `conformer.encoder_blocks.{0..3}.attn.fn.qkv` (`Linear(1280, 3840, bias=False)`)
    - `conformer.encoder_blocks.{0..3}.attn.fn.proj` (`Linear(1280, 1280, bias=True)`)
    - `conformer.encoder_blocks.{0..3}.attn.fn.ht_proj` (`Linear(320, 1280, bias=True)`)
  - Conv module: `conv.net.2` (`Conv1d(1280, 5120, 1)`), `conv.net.4.conv` (`Conv1d(2560, 2560, 31, groups=2560)`), `conv.net.7` (`Conv1d(2560, 1280, 1)`).
  - **CRITICAL BUG in `backbone.py` line 46:** `out_ssl = self.ssl_model(x.unsqueeze(0))` assumes unbatched 1D `x`! Must change to `self.ssl_model(x)` for batched training. Also `conformer.py` line 106 uses eager attention (`(q @ k.T)`).
  - **PEFT regex target tip:** Because `ff1`/`ff2` use unnamed `nn.Sequential` indices (`0`, `3`), use `target_modules=r".*(q_proj|k_proj|v_proj|out_proj|intermediate_dense|output_dense|attn\.fn\.qkv|attn\.fn\.proj|ff[12]\.fn\.fn\.net\.[03])$"` (optionally add `attn\.fn\.ht_proj` = `+102,400` params at `r=16`).
- Exact param counts:
  - `XLS-R-1B` backbone: `962,497,408`
  - `FinalConformer` trainable (excl. `sin_pe`): **`172,547,845`** (`4 × 43,135,360` + `6,405` pool/cls/fc5; each block: `ff1=13,113,600`, `ff2=13,113,600`, `attn=6,971,520`, `conv=9,926,400`).
  - `positional_emb` (`sinusoidal_embedding(10000, 1280)`, `requires_grad=False`): `12,800,000` (`24.4 MiB` FP16 / `48.8 MiB` FP32).
  - Grand total: **`1,147,845,253`** params.
  - LoRA `r=16`: SSL `17,694,720` + FinalConformer (`qkv+proj+ff1/ff2`) `2,129,920` = **`19,824,640`** (+ `6,405` head extras).

##### 1.2 Exact Byte-Level VRAM Tables on 14.6 GiB T4 (SM 7.5)

Assumptions (explicit & auditable):
- Frozen base stored in **FP16** (`2 B/param`). *If left in default HF **FP32** with `autocast(torch.float16)`, add exact `+2 B/param`: W2V-BERT 2.0 `+1.081 GiB`, MMS-300M `+0.588 GiB`, XLS-R-1B `+1.793 GiB`, DF_Arena_1B `+2.138 GiB`.*
- Trainable params (LoRA + head) in **FP32** with AdamW: `4 B` master + `4 B` grad + `4 B` `m` + `4 B` `v` = **`16 B/param`**.
- Activations in FP16 (`2 B/elem`), dropout masks `1 B/elem`, SDPA LSE `4 B/elem` (FP32).
- `W2V-BERT 2.0` includes materialized `relative_key` bias + attn weights (`2 × B × 16 × T² × 2 B`) + **all 25 hidden states** (`25 × B × T × 1024 × 2 B`) for AASIST4 layer sum.
- `DF_Arena_1B_V_1` includes **all 49 hidden states** (`49 × B × T × 1280 × 2 B`) for `fullfeature` + 4 eager `FinalConformer` blocks (`T+5`).
- Includes **`+1.50 GiB`** fixed reserve for PyTorch CUDA context + cuDNN/cuBLAS workspace + allocator fragmentation.
- `T` at 16 kHz (`320` samples/frame = 20 ms): `4.04 s` → `T=200` (W2V-BERT 2.0 on 64,200) / `T=201` (Wav2Vec2 on 64,600); `10.0 s` (160,000) → `T=499`.
- **GC** = per-encoder-layer `gradient_checkpointing` with `use_reentrant=False` (stores `L × (B, T, H) × 2 B` layer inputs + 1 active layer peak + head/hidden-state cache).

###### Table 1: `W2V-BERT 2.0 + AASIST4`, LoRA `r=16` (`attn+ffn1+ffn2`) + full AASIST4 head
Static: frozen FP16 `1.081 GiB` + trainable `11,938,415 × 16 B = 182.2 MiB` = **`1.259 GiB`** (`+1.081 GiB` if base FP32)
| Dur | B | T | Act (NoGC) | Total (NoGC) | Fit? | Act (GC) | Total (GC) | Fit? |
|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| 4.04 s | 1 | 200 | 0.444 GiB | 3.204 GiB | OK | 0.057 GiB | 2.816 GiB | OK |
| 4.04 s | 2 | 200 | 0.889 GiB | 3.648 GiB | OK | 0.113 GiB | 2.872 GiB | OK |
| 4.04 s | 4 | 200 | 1.778 GiB | 4.537 GiB | OK | 0.226 GiB | 2.986 GiB | OK |
| 4.04 s | 8 | 200 | 3.556 GiB | 6.315 GiB | OK | 0.453 GiB | 3.212 GiB | OK |
| 10.0 s | 1 | 499 | 1.343 GiB | 4.102 GiB | OK | 0.170 GiB | 2.930 GiB | OK |
| 10.0 s | 2 | 499 | 2.685 GiB | 5.445 GiB | OK | 0.341 GiB | 3.100 GiB | OK |
| 10.0 s | 4 | 499 | 5.371 GiB | 8.130 GiB | OK | 0.682 GiB | 3.441 GiB | OK |
| 10.0 s | 8 | 499 | 10.742 GiB | 13.501 GiB | OK* | 1.364 GiB | 4.123 GiB | OK |
*(Tight margin if base kept in FP32 → `14.58 GiB`, effectively OOM on T4 without GC!)*

###### Table 2: `MMS-300M / XLS-R-300M`, LoRA `r=16` (`attn+ffn`), linear head, SDPA, frozen CNN
Static: frozen FP16 `0.588 GiB` + trainable `7,079,938 × 16 B = 108.0 MiB` = **`0.693 GiB`** (`+0.588 GiB` if base FP32)
| Dur | B | T | Act (NoGC) | Total (NoGC) | Fit? | Act (GC) | Total (GC) | Fit? |
|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| 4.04 s | 1 | 201 | 0.175 GiB | 2.368 GiB | OK | 0.016 GiB | 2.210 GiB | OK |
| 4.04 s | 2 | 201 | 0.350 GiB | 2.543 GiB | OK | 0.033 GiB | 2.226 GiB | OK |
| 4.04 s | 4 | 201 | 0.700 GiB | 2.893 GiB | OK | 0.066 GiB | 2.259 GiB | OK |
| 4.04 s | 8 | 201 | 1.401 GiB | 3.594 GiB | OK | 0.132 GiB | 2.325 GiB | OK |
| 10.0 s | 1 | 499 | 0.435 GiB | 2.628 GiB | OK | 0.041 GiB | 2.234 GiB | OK |
| 10.0 s | 2 | 499 | 0.869 GiB | 3.062 GiB | OK | 0.082 GiB | 2.275 GiB | OK |
| 10.0 s | 4 | 499 | 1.739 GiB | 3.932 GiB | OK | 0.164 GiB | 2.357 GiB | OK |
| 10.0 s | 8 | 499 | 3.478 GiB | 5.671 GiB | OK | 0.328 GiB | 2.521 GiB | OK |

###### Table 3: `XLS-R-1B` standalone, LoRA `r=16` (`attn+ffn`), linear head, SDPA, frozen CNN
Static: frozen FP16 `1.793 GiB` + trainable `17,697,282 × 16 B = 270.0 MiB` = **`2.057 GiB`** (`+1.793 GiB` if base FP32)
| Dur | B | T | Act (NoGC) | Total (NoGC) | Fit? | Act (GC) | Total (GC) | Fit? |
|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| 4.04 s | 1 | 201 | 0.438 GiB | 3.994 GiB | OK | 0.032 GiB | 3.589 GiB | OK |
| 4.04 s | 2 | 201 | 0.875 GiB | 4.432 GiB | OK | 0.064 GiB | 3.621 GiB | OK |
| 4.04 s | 4 | 201 | 1.750 GiB | 5.307 GiB | OK | 0.128 GiB | 3.685 GiB | OK |
| 4.04 s | 8 | 201 | 3.501 GiB | 7.058 GiB | OK | 0.257 GiB | 3.813 GiB | OK |
| 10.0 s | 1 | 499 | 1.086 GiB | 4.643 GiB | OK | 0.080 GiB | 3.636 GiB | OK |
| 10.0 s | 2 | 499 | 2.173 GiB | 5.729 GiB | OK | 0.159 GiB | 3.716 GiB | OK |
| 10.0 s | 4 | 499 | 4.346 GiB | 7.902 GiB | OK | 0.319 GiB | 3.875 GiB | OK |
| 10.0 s | 8 | 499 | 8.692 GiB | 12.248 GiB | OK* | 0.638 GiB | 4.194 GiB | OK |
*(If base kept in FP32 → `14.04 GiB` without GC, right on the OOM edge.)*

###### Table 4: `DF_Arena_1B_V_1` — (a) LoRA `r=16` on BOTH SSL + FinalConformer vs (b) LoRA SSL + FULL FinalConformer head (`172.5M`)
- (a) Static: frozen FP16 `2.138 GiB` + trainable `19,831,045 × 16 B = 302.6 MiB` = **`2.434 GiB`** (`+2.138 GiB` if base FP32)
- (b) Static: frozen FP16 `1.817 GiB` + trainable `190,242,565 × 16 B = 2.835 GiB` = **`4.651 GiB`** (`+1.817 GiB` if base FP32)

| Dur | B | T | Act (NoGC) | (a) Tot NoGC | (b) Tot NoGC | Act (GC) | (a) Tot GC | (b) Tot GC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.04 s | 1 | 201 | 0.500 GiB | 4.434 GiB | 6.652 GiB | 0.095 GiB | 4.028 GiB | 6.246 GiB |
| 4.04 s | 2 | 201 | 1.001 GiB | 4.934 GiB | 7.152 GiB | 0.190 GiB | 4.123 GiB | 6.341 GiB |
| 4.04 s | 4 | 201 | 2.001 GiB | 5.935 GiB | 8.153 GiB | 0.379 GiB | 4.313 GiB | 6.531 GiB |
| 4.04 s | 8 | 201 | 4.003 GiB | 7.936 GiB | 10.154 GiB | 0.759 GiB | 4.692 GiB | 6.910 GiB |
| 10.0 s | 1 | 499 | 1.247 GiB | 5.181 GiB | 7.399 GiB | 0.241 GiB | 4.174 GiB | 6.392 GiB |
| 10.0 s | 2 | 499 | 2.495 GiB | 6.428 GiB | 8.646 GiB | 0.481 GiB | 4.415 GiB | 6.633 GiB |
| 10.0 s | 4 | 499 | 4.990 GiB | 8.923 GiB | 11.141 GiB | 0.963 GiB | 4.896 GiB | 7.114 GiB |
| 10.0 s | 8 | 499 | 9.979 GiB | 13.913 GiB* | **16.131 GiB (OOM)** | 1.926 GiB | 5.859 GiB | 8.077 GiB |

*Note on practical overhead:* `torch.amp.GradScaler("cuda")` backward peak + PyTorch caching allocator can add `1–2.5 GiB` above idealized layer-activation math; enable `GC (use_reentrant=False)` whenever running `B>=4` at `10 s` on `1B` models (or keeping frozen bases in FP32). Note also: **full-model LoRA on all 4 models fits cleanly on a single 14.6 GiB T4 with GC even at `B=8, 10 s`**, leaving headroom for DDP across 2× T4!

##### 1.3 Verified `peft 0.22.0` + `gradient_checkpointing` + `DDP` Pitfalls
1. **MUST set `config.layerdrop = 0.0` before training** (`facebook/w2v-bert-2.0`, `mms-300m`, `xls-r-1b` all ship with `"layerdrop": 0.1`!). Under DDP with `find_unused_parameters=False`, stochastic layer skipping leaves LoRA parameters without grads on random steps → `RuntimeError: Expected to have finished reduction in the prior iteration`.
2. **Use `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`**: both `Wav2Vec2BertEncoderLayer` and `Wav2Vec2EncoderLayerStableLayerNorm` inherit from `ActivationCheckpointingLayer`. With `use_reentrant=False` + frozen base weights, gradients flow correctly to LoRA params without the old re-entrant hook bug. Still call `model.enable_input_require_grads()` (or verify `hidden_states.requires_grad` on a 1-step backward check — note `Wav2Vec2FeatureEncoder.forward()` only sets `hidden_states.requires_grad = True` when `self._requires_grad and self.training`, so **if you freeze the CNN via `_freeze_parameters()`, you MUST attach a forward hook on `feature_projection` output setting `requires_grad_(True)`** when using re-entrant GC or frozen feature extractor + GC!).
3. **`modules_to_save` + DDP**: `ModulesToSaveWrapper` keeps both `original_module` and `modules_to_save["default"]`. Set `ddp_find_unused_parameters=True` (or `DDP(..., find_unused_parameters=True)`) if using `modules_to_save` or any conditionally bypassed head/layer, OR train custom heads (`AASIST4`, `FinalConformer` pool/fc, `SLS`) as plain `nn.Module` parameters outside PEFT with `requires_grad_(True)` and verify zero unused params via a single-step grad check.
4. **Keep trainable LoRA/head params in FP32** when using `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")`. Do NOT train FP16 master weights with AdamW on T4 (underflow!).

##### 1.4 `AustinXiao/VeriSpoof-Plus` (2.85B) Exact Footprint & T4 Compatibility Audit
- Verified HF tree (`sha: ef5b12112da17e0949b5e19fe0f9f198c9570fd9`, **`CC BY-NC 4.0`**, requires **`transformers>=5.13`** for `transformers.models.qwen3_asr.modeling_qwen3_asr`, `llm/config.json` built with `5.19.0`):
  - `llm/model.safetensors`: `5,033,557,128` B (`4.688 GiB`, **`2,516,756,480` BF16 params**, `LlamaForCausalLM`: `H=2048, I=6144, L=42, n_heads=16, n_kv=2, head_dim=128, vocab=130560, tie_word_embeddings=false` — exact formula check **`diff = 0`**!)
  - `audio_encoder.safetensors`: `1,257,354,856` B (`1.171 GiB`, F32, ~`314.3M` params, `Qwen/Qwen3-ASR-1.7B-hf` audio tower: 24 layers, `d_model=1024, ffn=4096, heads=16, mels=128`, `n_window=50`)
  - `audio_tokenizer.safetensors`: `71,415,368` B (`68.1 MiB`, F32, ~`17.85M` params)
  - `token_head.safetensors`: `24,868` B (`24.3 KiB`, F32, `6,145` params: `LN(2048)+Linear(2048,1)`)
  - Total on disk: **`2,848,944,819` params = `6,362,352,220` B (`5.925 GiB`)**.
- **CRITICAL T4 (SM 7.5, NO BF16) BLOCKER IN UPSTREAM CODE!**
  Upstream **hardcodes `bfloat16`** in 4 places:
  1. `config.json`: `"llm_dtype": "bfloat16"`
  2. `verispoof/encoder.py` lines 52 & 64: `torch.autocast("cuda", dtype=torch.bfloat16)` and `.to(torch.bfloat16)` (while loading `self.encoder.float()`!)
  3. `verispoof/model.py` lines 77 & 85: `torch.autocast("cuda", dtype=torch.bfloat16)`
  4. `verispoof/inference.py` lines 154, 169, 190, 198: `torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.net.amp)`
  5. `verispoof/vllm_backend.py`: passes `dtype="bfloat16"` → **vLLM refuses BF16 on compute capability < 8.0 (T4 = 7.5)!** Must patch to `"float16"` everywhere (and validate `Qwen3ASREncoder` activations don't overflow FP16 `>65504`!).
- **Exact Memory Footprint on 14.6 GiB T4**:
  - KV cache (FP16, GQA 16:2, `L=42, hd=128`): **`43,008 B/tok` (`42.0 KiB/tok`)** → `seq=512`: `21.0 MiB` (`B=1`), `168 MiB` (`B=8`), `336 MiB` (`B=16`); `seq=2048`: `84 MiB` (`B=1`), `672 MiB` (`B=8`).
  - **Inference (weights only)**:
    - Upstream as-is (enc/tok/th F32 + LLM BF16 — slow software emul on T4!): `5.925 GiB`
    - **Patched FP16 (recommended for T4 inference!)**: **`5.307 GiB`** → easily fits on 14.6 GiB T4 with ~7.5+ GiB free for KV cache/batches!
    - LLM 8-bit (`bitsandbytes` `LLM.int8()`, `embed_tokens` + `lm_head` = `534.8M` kept FP16): **`3.461 GiB`**
    - LLM 4-bit NF4 + double-quant (`embed_tokens` + `lm_head` kept FP16, `1.982B` linear @ `0.53 B/p`): **`2.593 GiB`**
  - **QLoRA (`bitsandbytes 0.51.0` NF4, `bnb_4bit_compute_dtype=torch.float16` — works natively on SM 7.5, NO bf16!)**:
    - `LoRA r=16` on all MiniCPM5-2B linears (`q,k,v,o,gate,up,down`): `25,116,672` trainable params (`383.2 MiB` FP32 AdamW / `~239.5 MiB` `paged_adamw_8bit`).
    - Total static (NF4+DQ LLM + FP16 enc + FP32 tok/head + LoRA + `paged_adamw_8bit`): **`2.860 GiB`** (+`1.5 GiB` CUDA ctx + ~`1.5 GiB` GC acts at `seq=512, B=4` ≈ **`~5.86 GiB`** on 14.6 GiB T4!).
    - Even unquantized **FP16 LoRA `r=16` + GC** is `5.574 GiB` static (~`8.57 GiB` w/ ctx+acts) — fits on a single T4 without quantization if `max_seq<=512` and GC is on!
  - **Score sign convention warning**: `VeriSpoof-Plus` outputs `score = log p(spoof) - log p(bona fide)` (`>0` = spoof, calibrated `P(spoof) = sigmoid(0.930*score - 0.872)`). **Negate it** for ASVspoof 5 metrics!

---

#### 2. Verified Codec, Packet-Loss PLC, WebRTC APM, VAD & Quality Estimator Recipes

##### 2.1 Opus / WhatsApp-PTT: Exact Verified `ffmpeg` vs `opus_demo` Flags
- **FFmpeg (`libopus`, verified via `ffmpeg 8.0.1 -h encoder=libopus`)**:
  - Exposed AVOptions ONLY: `-application {voip|audio|lowdelay}`, `-frame_duration <2.5..120>` (default `20`), `-packet_loss <0..100>`, `-fec <bool>` (**requires `-packet_loss > 0`!**), `-vbr {off|on|constrained}` (CBR=`off`, VBR=`on`, CVBR=`constrained`), `-mapping_family`, `-apply_phase_inv`.
  - **Verified catch:** FFmpeg's `libopus` encoder **does NOT expose `-dtx`, `-bandwidth`, or `-complexity`!**
  - WhatsApp-like PTT recipe (Ogg/Opus, mono, 16 kHz, 16–20 kbps, VoIP mode):
    ```bash
    ffmpeg -i in.wav -vn -c:a libopus -application voip -ar 16000 -ac 1 \
      -b:a 16k -vbr on -frame_duration 20 out.ogg
    # Sweeps: -b:a {6k,8k,12k,16k,20k,24k,32k} -vbr {off,on,constrained}
    #         -frame_duration {20,60} [-packet_loss 10 -fec 1]
    ```
  - **Opus RFC 6716 `code 3` repacketization note:** In RFC 6716, TOC byte bits 6–7 (`c=3`) denote arbitrary-frame-count packing followed by a frame-count byte (`|v|p|M|`, total duration ≤ **120 ms**; frames must share mode, bandwidth, channels, and frame size). Built via `libopus` `opus_repacketizer_cat()` / `opus_repacketizer_out()`. Note: treating "code 3" specifically as a universal WhatsApp PTT invariant is **unverified** unless checked against captured client `.opus` packets (public analyses consistently confirm Ogg/Opus mono, 16 kHz, ~16–20 kbps SILK, typically 20–60 ms frames).
- **`opus_demo` (`xiph/opus`, `src/opus_demo.c` lines 122–156, 620–724 — NOTE different flag names!)**:
  - Exact flags: `-e` / `-d`, `-cbr`, `-cvbr` (default unconstrained VBR), `-bandwidth <NB|MB|WB|SWB|FB>`, `-framesize <2.5|5|10|20|40|60|80|100|120>`, `-complexity <0..10>`, `-dec_complexity <0..10>`, **`-inbandfec`** (NOT `-fec 1`), **`-dtx`** (no arg!), **`-loss <perc>`** (NOT `-packet_loss`), `-sim_loss <perc>` (bursty, requires `ENABLE_LOSSGEN`), `-lossfile <file>`, `-dred <frames>`, `-enc_loss`, `-forcemono`, `-delayed-decision`.
  - Example (SWB/WB + DTX + burst loss + in-band FEC, raw s16le input):
    ```bash
    opus_demo voip 16000 1 16000 -bandwidth WB -framesize 20 -cvbr -dtx \
      -inbandfec -loss 10 -complexity 10 in_16k.pcm out_16k.pcm
    ```

##### 2.2 Real Packet-Drop PLC & Jitter Buffer Options
- **Direct `libopus` via `ctypes` (exact & zero-build on Linux if `libopus.so.0` installed)**:
  ```python
  libopus.opus_decode.argtypes = [c_void_p, c_char_p, c_int32, c_void_p, c_int, c_int]
  libopus.opus_decode.restype = c_int
  # Packet lost -> data=None (C NULL), len=0, frame_size = EXACT missing samples/ch (multiple of 2.5 ms!)
  # e.g., 20 ms @ 16 kHz => 320 samples (NOT buffer max!). Mismatch desynchronizes PLC state.
  n = libopus.opus_decode(dec_state, None, 0, pcm_buf, 320, 0)  # decode_fec=0 (or 1 using next packet)
  ```
- Python packages (PyPI verified): `opuslib 3.0.1`, `PyOgg 0.6.14a1`, `aiortc 1.18.1` (`aiortc.jitterbuffer.JitterBuffer` + PyAV/libopus).
- **WebRTC NetEq exact simulator:** `modules/audio_coding/neteq/tools/neteq_rtpplay.cc` inside Chromium WebRTC (`depot_tools` → `fetch webrtc` → `gn gen out/Default --args='is_debug=false'` → `ninja -C out/Default neteq_rtpplay`). Heavy build, best for realistic adaptive jitter-buffer + PLC/CNG/accelerate artifacts.

##### 2.3 Telephony / Narrowband / Wideband Codecs (Verified Against FFmpeg C Source)
*(Build caveat verified locally: Ubuntu `ffmpeg 8.0.1` here includes `libopus`, `g722`, `libgsm`, `libgsm_ms`, `pcm_alaw`, `pcm_mulaw`, `libspeex`, but **NOT** `libopencore_amrnb` or `libvo_amrwbenc` — install/build with `--enable-libopencore-amrnb --enable-libvo-amrwbenc --enable-version3`.)*

| Codec | FFmpeg Encoder | Sample Rate | Verified Allowed Bitrates (bps) | Key Flags / Notes |
|---|---|---:|---|---|
| AMR-NB | `libopencore_amrnb` | 8000 Hz, mono | `4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200` | Verified in `libavcodec/libopencore-amr.c`; output `.amr` |
| AMR-WB | `libvo_amrwbenc` | 16000 Hz, mono | `6600, 8850, 12650, 14250, 15850, 18250, 19850, 23050, 23850` | Verified in `libavcodec/libvo-amrwbenc.c`; has `-dtx 0\|1`; output `.awb` |
| GSM FR | `libgsm` / `libgsm_ms` | 8000 Hz, mono | `13000` (`libgsm`), `13200` (`libgsm_ms`) | Fixed rate |
| G.711 A/µ-law | `pcm_alaw` / `pcm_mulaw` | 8000 Hz, mono | Fixed `64000` (8 bit × 8 kHz) | No `-b:a` needed |
| G.722 | `g722` | 16000 Hz, mono | `64000` (default), `56000`, `48000` | Native FFmpeg ADPCM |
| Speex | `libspeex` | 8k / 16k / 32k Hz | NB `2.4–25.6k`, WB `4–43.2k`, UWB `4.4–45.2k` | Verified AVOptions: `-abr 0\|1`, `-cbr_quality 0..10`, `-frames_per_packet 1..8`, `-vad 0\|1`, `-dtx 0\|1` |
| EVS (3GPP TS 26.442/26.443) | `EVS_cod` / `EVS_dec` | 8/16/32/48 kHz | SC-VBR `~5.9k`; Primary `7.2, 8.0, 9.6, 13.2, 16.4, 24.4, 32, 48, 64, 96, 128k`; AMR-WB IO `6.60–23.85k` | Mirrors: `wanglihe/3gpp-evs`, `old6ix/EVS_codec`, `vipchengrui/EVS-codec`. Exact CLI: `EVS_cod -max_band WB 13200 16 in.raw out.192` / `EVS_dec 16 out.192 out.raw` *(use `32` for `SWB`, `48` for `FB`!)* |

##### 2.4 WebRTC Audio Processing Module (APM) Python Bindings
- **Recommended: `pywebrtc-audio 0.2.0`** (`https://github.com/strands-labs/pywebrtc-audio`): pybind11 bindings, pre-built wheels for Linux (`x86_64`, `aarch64`), macOS, Windows, Python 3.10–3.14; exposes `AudioProcessor(sample_rate=16000, noise_suppression=True, echo_cancellation=True, auto_gain_control=True, stream_delay_ms=40)`, `ap.process(near, far)`, `ap.speech_probability`, `ap.gain_db`. README benchmark: all features combined run at ~`146×` real-time (`686 µs` per 10 ms frame).
- Alternatives: `webrtc-audio-processing 0.1.3` (`xiongyihui/python-webrtc-audio-processing`, older SWIG source build); `aec-audio-processing 1.0.1`; Rust crate `tonarino/webrtc-audio-processing` (bundled C++).

##### 2.5 Silero-VAD & Acoustic / Non-Intrusive MOS Quality Estimators
- **`silero-vad 6.3`** (`https://github.com/snakers4/silero-vad`, `pip install silero-vad` or `silero-vad[audio]`):
  - `sampling_rate=16000` → **`window_size_samples=512`** (32 ms); `8000` → **`256`** (32 ms); default `threshold=0.5`; call `torch.set_num_threads(1)`.
- **Effective bandwidth (spectral rolloff 95% / 99% energy)**:
  - Compute Hann-windowed power spectrum $P(f_k)$ over VAD-active frames only; let $E_{\text{cum}}(k) = \sum_{j\le k} P(f_j) / \sum_j P(f_j)$. $f_{95} = \min\{f_k : E_{\text{cum}}(k) \ge 0.95\}$ and $f_{99}$ analogously (cleanly separates NB ~3.4–3.8 kHz, WB ~7–7.8 kHz, low-bitrate Opus/AMR cutoffs!).
- **SNR estimators**:
  - **VAD RMS ratio:** $\text{SNR}_{\text{VAD}} = 20 \log_{10}(\text{RMS}_{\text{speech}} / (\text{RMS}_{\text{non-speech}} + \epsilon))$.
  - **WADA-SNR** (Kim & Stern, Interspeech 2008; Gamma clean-speech assumption $\alpha = 0.4$ + zero-mean Gaussian noise): peak-normalize $z = x / \max|x|$, clamp $|z| \ge 10^{-10}$, compute $v_3 = \ln(\mathbb{E}[|z|]) - \mathbb{E}[\ln|z|]$, linearly interpolate against the 121-point precomputed `db_vals = -20..100` vs `g_vals = [0.40974774, ..., 1.63204102]` table (LabROSA `snreval` curve).
- **PLC / discontinuity features** (cheap DSP indicators of dropped/concealed frames):
  - Frame-boundary step energy ratio: $\max_n |x[n] - x[n-1]| / \text{RMS}(x)$ at 10/20 ms boundaries; zero-run / near-silence dropout fraction within VAD-active spans; spectral flux spikes (cosine/L2 jump between consecutive 20 ms log-magnitude frames).
- **Non-intrusive MOS models (all HTTP 200 verified!)**:
  - **DNSMOS** (`microsoft/DNS-Challenge`, native ONNX, tiny!):
    - P.835 (`SIG/BAK/OVR`): `https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx` (**1,157,965 B**)
    - P.808: `https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/model_v8.onnx` (**224,860 B**)
  - **NISQA v2.0** (`gabrielmittag/NISQA`, MIT code, **CC BY-NC-SA 4.0 weights**; outputs MOS + Noisiness, Coloration, Discontinuity, Loudness!):
    - `https://raw.githubusercontent.com/gabrielmittag/NISQA/master/weights/nisqa.tar` (**1,051,663 B**)
    - `nisqa_mos_only.tar` (**907,215 B**), `nisqa_tts.tar` (**1,237,159 B**)
    - ONNX export: `https://huggingface.co/OpenVoiceOS-Model-Exports/nisqa-onnx` (`CC BY-NC-SA 4.0`)
  - **UTMOS22** (`sarulab-speech/UTMOS22`, ONNX export: `https://huggingface.co/OpenVoiceOS-Model-Exports/utmost-onnx`, `CC BY-NC 4.0`).

---

#### 3. Exact Mathematical Spec: Evaluation, Quality-Aware Calibration, Fusion & Selective Decisions

##### 3.1 Official `ASVspoof 5` Metrics (Verbatim from `asvspoof-challenge/asvspoof5/evaluation-package`)
- **Score sign convention:** higher = `bonafide` (`target`), lower = `spoof` (`non-target`).
- **Track 1 (`calculate_metrics.py`, `calculate_modules.py`):**
  - `Pspoof = 0.05`, `Ptar = 1 - Pspoof = 0.95`, `Cmiss = 1`, `Cfa = 10`.
  - $\beta = \frac{C_{\text{miss}}(1 - P_{\text{spoof}})}{C_{\text{fa}} P_{\text{spoof}}} = \frac{0.95}{0.50} = \mathbf{1.90}$, Bayes-optimal LLR threshold $\tau^* = -\ln(\beta) = \mathbf{-0.6418539}$, default cost $C_{\text{def}} = \min(0.95, 0.50) = \mathbf{0.50}$.
  - $\text{DCF}(\tau) = \frac{C_{\text{miss}}(1-P_{\text{spoof}})P_{\text{miss}}(\tau) + C_{\text{fa}}P_{\text{spoof}}P_{\text{fa}}(\tau)}{C_{\text{def}}} = \mathbf{1.90\,P_{\text{miss}}(\tau) + P_{\text{fa}}(\tau)}$.
  - $\text{minDCF} = \min_\tau \text{DCF}(\tau)$ (sweep sorted scores); $\text{actDCF} = \text{DCF}(\tau^*)$.
  - **$C_{\text{llr}}$ (in bits, BOSARIS / Brümmer & de Villiers 2013):**
    $$C_{\text{llr}} = \frac{1}{2 \ln 2} \left[ \frac{1}{N_{\text{bon}}} \sum_{i \in \text{bon}} \ln(1 + e^{-s_i}) + \frac{1}{N_{\text{spf}}} \sum_{j \in \text{spf}} \ln(1 + e^{s_j}) \right]$$
    (`minC_llr` = $C_{\text{llr}}$ evaluated after non-parametric monotonic **PAV / isotonic regression** mapping of scores to LLRs; calibration loss $C_{\text{llr}}^{\text{cal}} = C_{\text{llr}} - C_{\text{llr}}^{\min}$.)
- **Track 2 `a-DCF` (Odyssey 2024, `shimhz/a_DCF`, overrides in `calculate_metrics.py`):**
  - **GOTCHA:** `a_dcf.py`'s `CostModel` defaults (`Ptrg=0.9, Pnontrg=0.05, Pspf=0.05, Cfa_cm=20`) do **NOT** match ASVspoof 5! Explicitly pass:
    `Ptrg = 0.9405` (`0.95×0.99`), `Pnontrg = 0.0095` (`0.95×0.01`), `Pspf = 0.05`, `Cmiss = 1`, `Cfa_asv = 10`, `Cfa_cm = 10`.
  - $a\text{-DCF}_{\text{norm}}(\tau) = \frac{C_{\text{miss}} P_{\text{trg}} P_{\text{frr}}(\tau) + C_{\text{fa,asv}} P_{\text{nontrg}} P_{\text{fa,asv}}(\tau) + C_{\text{fa,cm}} P_{\text{spf}} P_{\text{fa,cm}}(\tau)}{\min(C_{\text{miss}} P_{\text{trg}},\; C_{\text{fa,asv}} P_{\text{nontrg}} + C_{\text{fa,cm}} P_{\text{spf}})}$ (`norm_denom = min(0.9405, 0.5950) = 0.5950`).
  - Default ASV error rates hardcoded in `calculate_metrics.py`: `Pfa_non_ASV_org = 0.01881016557566423`, `Pmiss_ASV_org = 0.01880141010575793`, `Pfa_spf_ASV_org = 0.4607082907604729`.

##### 3.2 Quality-Conditioned / Trial-Dependent Calibration & Non-Negative LLR Fusion
- References: **Cumani, Ferrer, Nandwana, Lawson & McLaren, IEEE/ACM TASLP 31:2204–2219 (2023)** (*generative model for domain mismatch & trial-dependent calibration*); **Ferrer, McLaren & Brümmer, Computer Speech & Language 71:101258 (2022)** (*condition-aware logistic-regression backend*).
- Given $M$ detector scores $\mathbf{s} \in \mathbb{R}^M$ (oriented `+` = bonafide) and standardized quality vector $\mathbf{q} \in \mathbb{R}^D$ (e.g. $f_{95}$, WADA-SNR, PLC discontinuity, $\log(\text{dur})$, NISQA/DNSMOS):
  $$\ell(\mathbf{s}, \mathbf{q}) = (b_0 + \mathbf{b}_q^\top \mathbf{q}) + \sum_{m=1}^{M} (w_m + \mathbf{u}_m^\top \mathbf{q})\, s_m$$
  (or the low-DoF variance-shrinkage version for small OOD calibration splits: $\ell = b_0 + \mathbf{b}_q^\top \mathbf{q} + \exp(\mathbf{v}^\top \mathbf{q}) \sum_{m=1}^{M} w_m s_m$, which guarantees strictly positive detector weights and monotonic scaling for every quality state $\mathbf{q}$!).
- **Prior-weighted regularized logistic loss** (matching $C_{\text{llr}}$ at balanced prior $\pi=0.5$, or ASVspoof 5 effective prior $\pi_{\text{eff}} = \frac{1}{1+\beta} = \frac{0.50}{1.45} \approx 0.3448$):
  $$\mathcal{L}(\theta) = \frac{\pi_{\text{eff}}}{N_{\text{bon}}} \sum_{i \in \text{bon}} \ln(1 + e^{-(\ell_i + \eta)}) + \frac{1 - \pi_{\text{eff}}}{N_{\text{spf}}} \sum_{j \in \text{spf}} \ln(1 + e^{\ell_j + \eta}) + \frac{\lambda_w}{2}\|\mathbf{w}\|_2^2 + \frac{\lambda_q}{2}\big(\|\mathbf{b}_q\|_2^2 + \|\mathbf{v}\|_2^2\big)$$
  where $\eta = \operatorname{logit}(\pi_{\text{eff}})$. Setting **$\lambda_q \gg \lambda_w$** (selected by speaker-grouped nested CV on $C_{\text{llr}}$) shrinks quality terms to 0 on tiny OOD splits, recovering global affine calibration gracefully.
- **Non-negative fusion solver:** `scipy.optimize.minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * M + [(None, None)] * n_rest)` — strictly enforces $w_m \ge 0$ (no pathological sign-flipping under collinearity!).

##### 3.3 Speaker-Grouped Cluster Bootstrap, Risk-Coverage / AURC & 3-Way Selective Decisions
- **Cluster bootstrap (speaker-grouped):** Let speakers be $g \in \{1,\dots,G\}$. In each bootstrap replicate $b = 1,\dots,B$ (e.g., `B=2000`): sample $G$ speakers **with replacement**, pool all utterances belonging to the sampled speakers (keeping speaker multiplicity!), and recompute metric $M^{(b)}$ (`minDCF`, `actDCF`, `C_llr`, `EER`, `AURC`). Report percentile 95% CI `[q_2.5, q_97.5]`; for model comparisons, use **paired** bootstrap over the identical sampled speaker multisets (`ΔM^(b) = M_A^(b) - M_B^(b)`).
- **Risk-Coverage & AURC** (Geifman & El-Yaniv, NeurIPS 2017; ICML 2019):
  - Confidence score $c_i$ (e.g., $|\ell_i - \tau^*|$ or expected-cost margin); sort descending by $c_{\sigma(1)} \ge \dots \ge c_{\sigma(N)}$.
  - Selective risk at coverage $\kappa_k = k/N$: $r(k/N) = \frac{1}{k}\sum_{i=1}^k \text{loss}(\hat{y}_{\sigma(i)}, y_{\sigma(i)})$ (use 0-1 error for classification or cost-weighted DCF loss for operational security!).
  - $\text{AURC} = \frac{1}{N} \sum_{k=1}^{N} r(k/N)$; $\text{E-AURC} = \text{AURC} - \text{AURC}^*$ (subtracting oracle ranking of errors).
- **3-way Bayes selective decision (bona fide / uncertain-escalate / spoof):**
  - Given calibrated posterior $p_i = \sigma(\ell_i + \operatorname{logit}(1-P_{\text{spoof}}))$ and abstention/human-review cost $C_{\text{abs}}$ with $0 < C_{\text{abs}} < \frac{C_{\text{miss}} C_{\text{fa}}}{C_{\text{miss}} + C_{\text{fa}}}$:
    - Predict **bonafide** if $C_{\text{fa}}(1 - p_i) \le \min(C_{\text{miss}} p_i,\; C_{\text{abs}})$ $\iff p_i \ge 1 - C_{\text{abs}}/C_{\text{fa}}$
    - Predict **spoof** if $C_{\text{miss}} p_i \le \min(C_{\text{fa}}(1 - p_i),\; C_{\text{abs}})$ $\iff p_i \le C_{\text{abs}}/C_{\text{miss}}$
    - Else **abstain / escalate** (`C_abs/C_miss < p_i < 1 - C_abs/C_fa`).

---

#### 4. Duplicate & Leakage Tooling (Verified Packages & Licenses)
1. **Acoustic duplicate detection (Chromaprint):**
   - `sudo apt install libchromaprint-tools` + `pip install pyacoustid==1.3.1`.
   - Extract raw 32-bit int arrays via `fpcalc -raw -json <file>` or `chromaprint.decode_fingerprint(acoustid.fingerprint_file(path)[1])[0]`.
   - Compare with **sliding-window offset alignment** (handles trimmed/shifted clips) using XOR popcount BER = `sum(bit_count(a[i] ^ b[i+d])) / (32 * overlap_len)` (Python 3.10+: `int.bit_count()`). Flag pairs with `BER < 0.15` across codecs/re-encodes (verify threshold empirically on your codec-augmented positive pairs!).
2. **Speaker overlap / train-eval leakage check:**
   - **`speechbrain/spkrec-ecapa-voxceleb`** (`speechbrain 1.1.2`, **`Apache-2.0`**) — 192-d L2-normalized ECAPA-TDNN embeddings; cosine similarity threshold calibrated on target-language bonafide pairs (check VoxCeleb domain shift on Indian/telephony audio!).
   - **`Resemblyzer 0.1.4`** (`https://github.com/resemble-ai/Resemblyzer`, **`Apache-2.0`**) — lighter 256-d d-vector alternative.
3. **Transcript fuzzy deduplication (Whisper / Indic ASR transcripts):**
   - **`rapidfuzz 4.0.1`** (**MIT**, C++-accelerated; PyPI latest): normalize (Unicode NFKC, lowercase, strip punctuation/diacritics where appropriate for Indic scripts), then run `rapidfuzz.fuzz.ratio`, `fuzz.partial_ratio` (catches truncated clips!), and `fuzz.token_set_ratio` (catches word-reordered/repeated overlaps!). Use `rapidfuzz.process.cdist(..., workers=-1)` for fast batched pairwise blocking.

*(No workspace files were modified; scratch downloads stayed under `[session scratch artifact]`.)*

---

## Appendix F — Handoff Checklist & 10 Sanity Checks for the Analyzing Agent

If you are an independent agent reviewing this dossier, verify and challenge these 10 points first:

1. **License Track Consistency:** Never mix NC-licensed checkpoints/datasets (`AASIST4`, `DF_Arena_1B`, `MMS-300M`, `VeriSpoof-Plus`, `SEA-Spoof`, `IndicSynth`, `LRLspoof`, `MLAAD v12`, `SAS-CF`, `NISQA` weights, `RealCommBench`, `RTCFake`, `WHAM!`) into a commercial-deployment plan. Confirm whether the project intends **research-only** or **commercial launch** before approving any training script.
2. **Shortcut Elimination vs. Model Capacity:** Check `DeepTrace-Bench` shortcut probes (`IndicSynth` `probe_auc = 1.0000`, `audible_auc = 0.787–0.909`) and `runs/stage1_dev` shard counts (TA = 100% single female speaker `TAM_F_*`). Re-check whether proposed Stage 4 RMS jitter + 16 kHz resampling + speaker-disjoint splitting completely removes corpus shortcuts (`audible_auc < 0.60`).
3. **Calibration vs. Representation Ceiling:** Audit Chapter 2.3 (`dawn_chorus_en`: `AUC = 0.73934`, `d' = 0.9070`, oracle `~67.5%`, frozen `53.84%`, `z_TPR - z_FPR = 0.4685`). Verify you do not claim threshold tuning alone can solve real-call detection.
4. **`NISQA` Causal Claim:** Audit the exact `NISQA_TEST_FOR` CSV (`con 42`: `0/4` FP vs. `con 43–45`: `11/12` FP) and note **sample size is tiny (`n=20`, 18 speakers, AU EN, genuine-only)** — verify Stage 4 tests the untested `NISQA_TEST_P501` (`con 54–56`, 12 UK EN clips) before generalizing.
5. **WhatsApp Voice Note vs. Live Call Separation:** Do not conflate reliable TCP Ogg/Opus PTT voice notes with SRTP live calls (MLow/Opus + PLC + jitter buffer + AEC/NS/AGC). Note also the empirical gap on modern Android vs. iOS `OpusHead`/`OpusTags` bytes (requires 2-device capture!).
6. **Gated / Inaccessible Items Flagged Honestly (Do NOT Fabricate):** Kaggle `validation/by_source.csv` & `validation/validation.json` (HTTP 403); `RealComm` Supplementary Sections S2–S4; gated READMEs of `SAS-CF`, `Pellav2/v3`, `RTCFake`; paywalled `MSS` CBMI 2025 PDF; private `Speech-DF-Arena` CSV DB; path-only SVG bar heights in `AASIST4` Figs. 13–14 & `RTCFake` Fig. 6 (`λ`); `IndicTTS` exact undisclosed TTS/vocoders/speaker counts; `LRLspoof` 2nd HI + sole TE synth names; unverified `arXiv:2103.00560` (dropped).
7. **Known Upstream Bugs Before Writing Code:** `config.layerdrop=0.0` for DDP; `DF_Arena_1B` `backbone.py` L46 `x.unsqueeze(0)`; `VeriSpoof-Plus` 5 hardcoded `bfloat16` sites; `AASIST4` `Augmentor.forward()` silent `None` return; `SLSforASVspoof-2021-DF` 6 severe bugs (do not copy!); `XLSR-Mamba` double forward pass; `backend/app/services/preprocessor.py` L1296 `np.clip`; Stage 2 `np.resize` hard looping.
8. **Kaggle Hardware Realism:** Remaining quota as of `2026-12-31` is **`58.0 min`** (resets `2027-01-02T00:00:00Z`). Verify every proposed training batch/duration against Appendix E's byte-level `14.6 GiB` T4 (`SM 7.5`, NO BF16!) tables + `1–2.5 GiB` allocator slack.
9. **Telugu Blind Spot:** Check that any final plan directly covers **Telugu (`te`)**, which is **ABSENT** from `SEA-Spoof`, `MLAAD v12` (HTTP 404), `SAS-CF`, and `MSS` — and is `AASIST4`'s sole major `LRLspoof` weak spot (**`62.6%`** SRR)!
10. **Anti-Leakage & Consent Discipline:** Verify `FLEURS` is never used to evaluate `MMS-300M`, `Kathbath` speakers are strictly grouped across `IndicSynth`/`ICF`/`SAS-CF`/`Indic_ASR_Eval`, `Deepfake-Eval-2024` is eval-only, `prachii18088/Audiodeepfakedataset` is excluded, and Ch. 11's consent-based real WhatsApp set stays locked as `BLIND_TEST` (never tuned on!).

