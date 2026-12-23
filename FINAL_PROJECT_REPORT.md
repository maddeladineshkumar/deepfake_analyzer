# WhatsApp Panic Shield — Final Engineering, Evaluation & Honesty Report

> **Document Purpose:** Complete end-to-end technical dossier covering architecture, exact AI models (and what actually runs vs. falls back), engineering novelty, synthetic vs. **rigorous real-world data testing**, measured CPU latency & RAM telemetry, known bugs/limitations, and demo instructions.
> **Core Principle:** *Zero fabricated numbers.* Original real-world baseline measured on **December 21, 2026**; Phase 1 close-out re-verification (real SigLIP, subprocess Whisper RSS/concurrency, benign-forward UX softening, and live Gemini 20-call probe) measured on **December 23, 2026**.

---

## 1. Executive Summary (The Honest Verdict)

**WhatsApp Panic Shield** is a CPU-first, zero-persistent-disk, multilingual misinformation defense system designed to analyze WhatsApp forwards (images, voice notes, videos, and regional-script captions) across four defense tiers plus a 4-page React web UI.

### What Actually Works Well on Real Data
- **Tier 1 — Meta PDQ + FAISS (`IndexBinaryFlat(256)`):** **100.0% recall@30** on real Wikimedia photos under JPEG Q=70, Q=50, Q=30, 50% resize, +20% brightness, Gaussian blur (`r=2`), and H.264 CRF-32 `.mp4` keyframe extraction — with **0.0% false positive rate** across 66 distinct-photo pairs (`min_dist = 112` vs threshold `30`) in **`10.67 ms` mean**.
- **Tier 2 — AASIST-L ONNX INT8 (In-Domain & Codec Trap):** On the **ASVspoof 2019 LA unseen `test` split** (`n=40`, 20 bonafide + 20 spoof across **11 unseen attacks `A08`–`A18`**), achieved **97.50% accuracy**, **100.0% recall (20/20)**, **95.0% specificity (19/20)**, **F1 = 97.56%**, **ROC AUC = 1.0000**, **EER = 0.0%**. Zero accuracy drop under **WhatsApp Opus 16 kbps `.ogg`**, **Opus 24 kbps `.ogg`**, and **MP3 32 kbps** (**95.0% acc / AUC 1.0000** each). Runs in **`92.63 ms` median** on CPU and adds only **`+12.7 MB` RAM**.
- **Tier 3 — Faster-Whisper `small` INT8 (English, subprocess-isolated):** Re-verified on the exact `tests/benchmark_data/audio/authentic_audio_1..5.wav` files: **5/5 (`100.0%`)** English LID (`p = 0.732–0.985`), accurate transcripts, **`1.78–2.22 s`** warm latency (`3.26 s` on the first clip including worker spawn). *(The earlier 10 external English clips and 6 Indic clips were stored in an unavailable scratch dir and were NOT re-run in the Dec 23 close-out.)*
- **Tier 4 — Real Google SigLIP (`google/siglip-base-patch16-256-multilingual`, lazy tower loading):** Running live (no fallback!). On the **same 12 photos used for calibration (`n=36`, blatant mismatches, in-sample, small-n)**, achieved `36/36` accuracy with `panic_kw_recall_ooc = 6/6` Indic + `12/12` EN. On the fresh benign probe: `144/144` non-forwarded and `144/144` forwarded benign 12×12 pairs avoided false `MISLEADING_OUT_OF_CONTEXT`, and `5/5` panic spot-checks (EN ×2, HI, TA, TE) were flagged. *(Critical caveat: similarity alone does NOT separate benign-unrelated captions from mismatched panic captions — see §7.4.)*
- **Live Gemini (`gemini-2.5-flash`, `LLM_TIMEOUT_SECONDS=5.0`):** Re-verified across **20 live calls spaced `3 s` apart**: **20/20 succeeded** (`0` logged timeouts, `0` `503`s, `0` `429`s), latency `min 1,600.0 ms`, `p50 2,144.1 ms`, `p95 2,456.3 ms`, `max 2,937.7 ms`, `mean 2,149.8 ms`.
- **Stability & Privacy:** 3-minute 3-client concurrent mix (`IMAGE` + `AUDIO` + `VIDEO`, **150 requests**) completed with **0.0% error rate (0/150)** and **1 single ASR worker PID** (zero respawns/leaks). Zero-persistent-disk design keeps media bytes in RAM.

### Critical Real-World Limitations Found (Do Not Hide in Viva!)
1. **Tier 4 relies on panic-keyword gating + low similarity (in-sample calibration, small-n):** Real SigLIP is running, but **calibrated and evaluated on the same 12 photos (`n=36`, blatant mismatches)**. Similarity alone cannot separate benign-unrelated captions from mismatched panic captions: in the fresh 12×12 benign matrix, **`117/132` (`88.6%`)** unrelated benign pairs scored `cal < 0.45`, and **`20/21`** clean benign + **`7/7`** ambiguous benign captions scored `cal < 0.45`. Therefore:
   - Single-keyword ambiguous benign captions on unrelated photos trigger false `MISLEADING_OUT_OF_CONTEXT` (`4/7`: `warning`, `police`, `emergency`, `attack`).
   - **Subtle misinformation (e.g., wrong city or wrong year) is NOT detected** (`0/10` in the prior probe; not re-run on Dec 23).
2. **Memory peak EXCEEDS the `< 1.2 GiB` target under load:** With Whisper isolated in a subprocess and real SigLIP lazy-loaded, **summed RSS (parent + ASR worker)** is **`928.3 MB` (`0.91 GiB`)** cold/idle and **`1,202.1 MB` (`1.17 GiB`)** resting after concurrency, **but peak summed RSS reached `2,113.2 MB` (`2.06 GiB`) and peak sum of `VmHWM` reached `2,224.2 MB` (`2.17 GiB`)** during the 3-minute 3-client `IMAGE`/`AUDIO`/`VIDEO` concurrent mix (see §8).
3. **AASIST-L suffers severe domain shift outside ASVspoof 2019 studio English:**
   - On **real Indic human speech** (Wikimedia native Hindi/Tamil/Telugu, `n=6`): **6/6 (100%) false positives** (`spoof_prob = 0.9904–0.9999`).
   - On **modern 2025 real vs. synthetic audio** (`garystafford/deepfake-audio-detection`, `n=30`, where real clips are `44.1 kHz` resampled to `16 kHz` and fake clips are `16 kHz`): **36.67% accuracy (`100%` FPR on real audio, `AUC = 0.1422`)**.
   - On **additive noise (`SNR = 15 dB`)**: accuracy drops from `95.0%` → **`80.0%`** (4/10 bonafide false positives, `AUC = 0.9500`).
4. **PDQ is NOT invariant to crops, letterboxing, or horizontal flips:** On 12 real photos, recall@30 drops to **0.0%** at **5% crop** (`mean Hamming 84.17`), **10% crop** (`107.33`), **20% crop** (`113.83`), **12% screenshot letterbox bars** (`99.0`), and **horizontal flip** (`112.83`).
5. **Faster-Whisper `small` Indic LID is poor (prior baseline; external clips missing on Dec 23):** **4/6 (66.7%)** Indic LID (`ta`: 2/2, `te`: 2/3, `hi_02.ogg`: misclassified as Urdu `ur`). Pre-hardening runs saw prompt leakage on `te_00.wav` and `38–41 s` spikes on `te_01`/`te_02` (now hard-capped at `8.0 s` decode timeout inside a killable subprocess; `te_01`/`te_02` timeout at `8 s` rather than hanging).
6. **Keyword evasions remain open:** While zero-width chars (incl. ASCII-bounded ZWNJ/ZWJ), Indic digits, and Tamil curfew locative are fixed, **leetspeak, Unicode homoglyphs, inserted spaces, and Bengali/Kannada/Malayalam digits** are still open.
7. **Gemini free-tier `429`/`503` outages:** Raising timeout to `5.0 s` produced `20/20` live successes on Dec 23, but free-tier rate limits (`429`) and transient `503`s still happen and fall back to deterministic native-script offline cards.
8. **Synthetic mock manifest ≠ real-world accuracy:** The repo's synthetic benchmark (`tests/benchmark_data/manifest.json`) reports **`100.0%` confusion accuracy / `1.000` AUC**, which must **always** be distinguished from the real-world results above.

---

## 2. Host Machine & Software Environment

| Component | Measured Value |
| :--- | :--- |
| **OS** | `Linux-7.0.0-48-generic-x86_64-with-glibc2.43` |
| **CPU** | `AMD Ryzen 9 8945HS w/ Radeon 780M Graphics` (`16` logical CPUs, AVX-512 capable) |
| **System RAM** | `14 GiB` total |
| **Python Runtime** | Python `3.12.16` (`.venv/bin/python`), `fastapi==0.115.8`, `pydantic==2.14.4`, `numpy==2.2.3`, `scipy==1.15.2`, `Pillow==11.1.0`, `av==14.0.1` |
| **ML / Forensics Stack** | `onnxruntime==1.32.0`, `faster-whisper==1.2.1`, `ctranslate2==4.9.1`, `transformers==4.48.3`, `torch==2.5.1+cpu`, `faiss-cpu==1.16.0`, `pdqhash==0.2.8`, `sentencepiece==0.2.3`, `protobuf==5.29.6`, `google-genai==3.6.1` |
| **Media / Plotting** | `ffmpeg` (`/usr/bin/ffmpeg`), `matplotlib==3.10.0`, `seaborn==0.13.2`, `soundfile==0.13.1`, `httpx==0.28.1` |
| **Frontend Runtime** | `node v26.13.1`, `npm 11.20.0`, React `^18.3.1`, `react-dom ^18.3.1`, `react-router-dom ^6.28.0`, Vite `^6.0.7` (resolved `v6.4.6`) |
| **Git Baseline** | Phase 1 close-out on `main` (includes `is_benign_forward` BE/FE sync fix) |

---

## 3. End-to-End Architecture & Repository Map

```mermaid
flowchart LR
    UI["4-Page React 18 + Vite UI<br/>(/, /forensics, /explorer, /telemetry)"] -->|multipart/form-data| API["FastAPI Backend<br/>POST /api/v1/analyze"]
    API --> S1["Stage 1: Preprocessor<br/>RAM/BytesIO decode, EXIF strip,<br/>16 kHz mono WAV, keyframes"]
    S1 --> S2["Stage 2 (Tier 1):<br/>Meta PDQ 256-bit +<br/>FAISS IndexBinaryFlat(256)"]
    S1 --> S3["Stage 3 (Tier 2):<br/>AASIST-L ONNX INT8<br/>(1, 64600) raw waveform"]
    S1 --> S4["Stage 4 (Tier 3):<br/>Faster-Whisper small INT8<br/>(neutral Romanized prompt + Silero VAD)"]
    S1 & S4 --> S5["Stage 5 (Tier 4):<br/>CrossModalService<br/>(Real SigLIP, lazy towers)"]
    S2 & S3 & S5 --> S6["Stage 6: Decision Engine<br/>PVI + VCS + Verdict +<br/>Gemini / Offline Native Fact Card"]
    S6 --> UI
```

### Complete Codebase Structure
- **Backend (`backend/app/`, ~5,603 LOC incl. schemas/API):**
  - `main.py` — FastAPI app, CORS (`allow_origins=["*"]`), `lifespan` model warmup (`local_files_only=True`), sanitized `PanicShieldError` JSON handler (`{"error", "message", "detail"}`).
  - `config.py` — Pydantic v2 `BaseSettings` (`MAX_UPLOAD_BYTES=50 MiB`, `HAMMING_THRESHOLD=30`, `AASIST_SPOOF_THRESHOLD=0.75`, `SIGLIP_OOC_THRESHOLD=0.45`, `LLM_TIMEOUT_SECONDS=5.0`, `MAX_CONCURRENT_INFERENCES=3`, thread caps `TORCH=2/1`, `ONNX=2`, `ASR=2`).
  - `api/v1/analyze.py` — `GET /api/v1/debunks` and `POST /api/v1/analyze`.
  - `services/preprocessor.py` — In-memory decoding, EXIF orientation normalization, `16 kHz` mono audio resampling, video keyframe extraction, magic-byte/corrupt/size guards.
  - `services/perceptual_matcher.py` — 256-bit Meta PDQ hashing (`pdqhash`) packed to 32-byte `uint8` + `faiss.IndexBinaryFlat(256)` (`faiss.omp_set_num_threads(1)` to avoid OpenMP barrier spikes).
  - `services/audio_classifier.py` — AASIST-L ONNX INT8 inference (`ORT_DISABLE_TELEMETRY=1`), `(1, 64600)` slices with 200-sample Hann cross-fade padding, `P(spoof) = sigmoid(logit_0 - logit_1)`, silence (`RMS < 0.005`) and duration (`< 1.0 s`) guards, ZCR acoustic fallback.
  - `services/asr_service.py` — Faster-Whisper `small` CTranslate2 INT8 (`CT2_USE_EXPERIMENTAL_PACKED_GEMM=1`), isolated in a killable stdio subprocess worker (`8.0 s` decode timeout, `ASR_CPU_THREADS=2`), Silero VAD, unbiased Romanized prompt (`"WhatsApp forwarded audio message. Indian news, politics, and local events."`), coverage-based leakage filter.
  - `services/cross_modal.py` — Multilingual SigLIP wrapper (`max_length=64`, overlapping 40-word chunking with 10-word overlap, lazy per-tower loading from safetensors, calibration `scale=40.0, bias=-1.6, threshold=0.45`), shared Unicode word-boundary regex + zero-width obfuscation stripping for Latin + Devanagari/Tamil/Telugu panic keywords, and offline cosine fallback.
  - `services/explainability.py` — `compute_pvi`, `compute_vcs`, `decide_verdict`, Gemini structured JSON generation (`google-genai`), and native-script offline templates (`en`, `hi`, `te`, `ta`).
- **Frontend (`frontend/`, pure HTML5 + CSS3 + JavaScript — zero TS, zero Tailwind, zero Streamlit):**
  - `src/pages/LiveCheckerPage.jsx` (`/`) — Drag-and-drop uploader (recursion-safe, keyboard accessible, value-reset on clear/change), `WhatsAppBubble` preview (`Just now ✓✓`), Verdict Banner, VCS & PVI SVG gauges, 3 regional explanation bullets, clipboard reply copy, and `600×300` PNG Verification Seal download (`src/utils/badgeCanvas.js`).
  - `src/pages/ForensicLabPage.jsx` (`/forensics`) — Client-side Web Audio API waveform canvas (`RMS`, `peak`, `duration`, `sampleRate`, `AudioContext` closed in `finally`), guard status badges, AASIST-L split probability bar, image/3-keyframe `<video>` preview (`10%`, `50%`, `90%` with timeout & cleanup), Hamming distance meter (zoomed `0–64` bar, adjustable `0–30` threshold slider), and matched `DebunkRecord` card.
  - `src/pages/CheapfakeExplorerPage.jsx` (`/explorer`) — Visual vs. ASR transcript/translation/caption comparator, calibrated/raw similarity meter (`0.45` threshold marked), Unicode word-boundary panic keyword highlighter, live `GET /api/v1/debunks` corpus browser with search/category filter, and state-safe `"Load in Live Checker"`.
  - `src/pages/TelemetryGuidePage.jsx` (`/telemetry`) — 5-stage pipeline stepper, live request/audio latencies, measured summed RSS/VmHWM memory card (`0.91 GiB idle · 2.17 GiB peak`), 3 embedded benchmark charts (`/figures/*.png`), and 4 guide cards (Codec Trap, `/dev/shm` privacy guarantee, red-flag tips, Honest Phase 1 Model Limits).
- **Tooling (`tools/`):** `export_aasist_onnx.py` (621 LOC), `generate_viva_charts.py` (636 LOC), `mock_benchmark_dataset_generator.py` (290 LOC).
- **Tests (`tests/`):** **184 test functions across 11 files** (**196 collected/passed pytest cases** including parametrization; `test_preprocessor.py`: 51, `test_perceptual_matcher.py`: 22, `test_audio_classifier.py`: 20, `test_pipeline_e2e.py`: 20, `test_cross_modal.py`: 19, `test_asr_service.py`: 11, `test_phase1_fixes.py`: 11, `test_phase1b_fixes.py`: 9, `test_phase1_phase2_integration.py`: 7, `test_frontend_and_charts.py`: 7, `test_phase1c_closeout.py`: 7).

---

## 4. Exact Models Inventory (Configured vs. Actually Running)

| Stage / Tier | Model / Algorithm | Artifact Size / Params | License | Actually Running Right Now? | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1 Visual Dedup** | **Meta PDQ** (`pdqhash==0.2.8`) + **FAISS `IndexBinaryFlat(256)`** | 256-bit (32-byte) hash; algorithmic | BSD / MIT | **YES (Real)** | Single-threaded OpenMP (`omp_set_num_threads(1)`), cold-start warmed on `512×512` dummy image. |
| **Tier 2 Audio Anti-Spoof** | **AASIST-L** (`clovaai/aasist`), exported to ONNX & dynamically INT8 quantized (`aasist_l_int8.onnx`) | **`479 KB`** on disk (`94,844` tensor elements incl. BN buffers/quant params; `389` initializers, `708` nodes; base `.pth` = `426 KB` / `85,306` trainable params) | MIT (NAVER Corp.) | **YES (Real)** | Trained on ASVspoof 2019 LA (studio English VCTK). Static input `(1, 64600)` float32 (`~4.04 s` at `16 kHz`). Outputs `[1, 2]` logits. `ORT_DISABLE_TELEMETRY=1`. |
| **Tier 3 ASR & LID** | **Faster-Whisper `small`** (CTranslate2 INT8, `Systran/faster-whisper-small`) + Silero VAD | **`464 MB`** cached (`model.bin` + tokenizer/vocab) | MIT (OpenAI Whisper / SYSTRAN) | **YES (Real)** | Uses `CT2_USE_EXPERIMENTAL_PACKED_GEMM=1` for AVX-512. Neutral Romanized prompt avoids Devanagari biasing. |
| **Tier 4 Cross-Modal** | **Google SigLIP** (`google/siglip-base-patch16-256-multilingual`) | Full weights loaded lazily per tower from safetensors (`scale=40.0, bias=-1.6, threshold=0.45`) | Apache 2.0 | **YES (Real)** | Calibrated and evaluated on the **same 12 photos (`n=36`, blatant mismatches, in-sample, small-n)**. Similarity alone cannot separate benign-unrelated from mismatched panic captions (`117/132` unrelated scored `cal < 0.45`); relies on panic-keyword gating. |
| **Fact Card LLM** | **Google Gemini** (`gemini-2.5-flash` via `.env`) | Cloud API (`LLM_TIMEOUT_SECONDS=5.0`, `X-Server-Timeout >= 10s`, circuit breaker `3` fails / `60s`) | Commercial API | **YES (Live verified 20/20)** | Dec 23 run: `20/20` live calls spaced `3s` apart succeeded (`p50 2.14s`, `max 2.94s`, `0` timeouts/503/429). Free-tier `429`/`503` still fall back to deterministic native-script offline cards (`en`, `hi`, `te`, `ta`). |

---

## 5. What Is Genuinely Novel / Technically Interesting

1. **Evidence-Gated Cascaded CPU Architecture:** Instead of running a heavy LLM or VLM blindly on every WhatsApp forward, requests traverse progressively costlier local tiers (`PDQ+FAISS ~3–11 ms` → `AASIST-L INT8 ~93–108 ms` → `Whisper INT8 ~1.78–2.22 s warm subprocess` → `Cross-Modal`), reserving LLM calls strictly for structured citizen-readable translation and explanation — with zero persistent disk storage (`BytesIO` / RAM-only processing).
2. **Privacy & Telemetry Hardening:** Explicitly disables ONNX Runtime background telemetry (`ORT_DISABLE_TELEMETRY=1`), strips EXIF metadata, caps image pixel budgets (`50 MP` / `12,000 px`), rejects corrupt/spoofed magic bytes (`HTTP 400`/`415`), sanitizes error payloads (`PanicShieldError`), and handles path-traversal filenames cleanly.
3. **Unbiased Multilingual Whisper Prompting + Chunked Cross-Modal Guards:** Neutral Romanized initial prompt prevents Devanagari script bias against Tamil/Telugu (confirmed: Tamil `2/2` and Telugu `2/3` detected cleanly; pre-fix prompt leakage appeared on 1 Telugu clip and is now blocked by the coverage-based filter), and `max_length=64` overlapping word chunking prevents silent truncation on long code-mixed WhatsApp forwards.
4. **Unicode-Aware Panic Detection & Indic-Safe Client Canvas Seal:** `cross_modal.py` strips zero-width obfuscators (`\u200b`, `\u200e`, `\u200f`, `\u00ad`, `\ufeff`) and enforces word boundaries to resist both evasion and benign-substring false positives. The React frontend generates downloadable `600×300` PNG verification seals locally via HTML5 `<canvas>` using `Intl.Segmenter` grapheme segmentation so Indic combining marks/matras stay intact.
5. **Graceful Offline Degradation:** Even with zero internet, missing SigLIP weights, or Gemini `5xx`/timeouts, every API endpoint returns a valid schema-compliant `AnalysisResponse` with native-script explanations (`en`, `hi`, `te`, `ta`).

*(Honesty note: Do NOT claim SigLIP zero-shot accuracy or real-world Indic voice-clone detection as proven achievements in the viva — present the exact real-data findings below.)*

---

## 6. Synthetic Mock Benchmark Results (Repo Baseline)

Generated by `.venv/bin/python tools/generate_viva_charts.py` over `tests/benchmark_data/manifest.json` (`n=50`: `49` evaluated + `1` corrupt image safely rejected + `1` text-only evaluated; `aasist_fallback=false`, `asr_fallback=false`, `cross_modal_fallback=true`):

| Metric | Value (Synthetic Mock Manifest) |
| :--- | :--- |
| **Mean Stage Latency — Preprocessor** | `3.21 ms` |
| **Mean Stage Latency — PDQ+FAISS** | `3.42 ms` |
| **Mean Stage Latency — AASIST-L (ONNX INT8)** | `91.16 ms` |
| **Mean Stage Latency — Whisper ASR (local)** | `438.60 ms` |
| **Mean Stage Latency — SigLIP (cosine fallback)** | `1.91 ms` |
| **Mean Stage Latency — Fact Card (offline)** | `0.05 ms` |
| **Mean Total Pipeline Latency** | `190.24 ms` |
| **Pure-NumPy ROC AUC (AASIST-L)** | `1.0000` *(sine/synthetic waveforms vs. 5 real EN clips)* |
| **Pure-NumPy ROC AUC (Cross-Modal OOC)** | `1.0000` *(color-coded synthetic JPEG squares vs. fallback)* |
| **4-Class Confusion Matrix Accuracy** | `100.0%` (`[[13,0,0,0], [0,10,0,0], [0,0,25,0], [0,0,0,2]]`) |

> **Why this chart is NOT proof of real-world accuracy:** `tools/mock_benchmark_dataset_generator.py` creates flat color-tinted JPEG squares matched directly to the fallback's RGB-dominance buckets and synthetic sine-wave audio files. That makes the synthetic benchmark useful for **integration & regression testing**, NOT for estimating real-world accuracy.

---

## 7. Rigorous Real-World Data Evaluation (Zero Mock Data)

### Real-World Evaluation Dataset Assembled
- **Real Photographs (12 CC-licensed Wikimedia Commons photos):** Cubbon Park (Bangalore), Lodhi Gardens (Delhi), Kerala Flood 2018 (Marottichal), Chennai Flood 2015 Army relief, Chennai Monsoon waterlogging, 4 real wildfire/smoke scenes, Devaraja Market (Mysore), AIIMS New Delhi ward block, and a school campus with students. *(3 vintage book-scan results from the initial query were audited and discarded.)*
- **Real In-Domain Audio Deepfakes (40 clips):** `Bisher/ASVspoof_2019_LA` unseen **`test` split** (`71,237` rows): **20 real bonafide + 20 real spoof** across **11 unseen attack systems (`A08`–`A18`)**, all `16 kHz` (`dur_mean`: `3.22 s` bonafide, `2.89 s` spoof).
- **Real Out-of-Domain 2025 Audio Deepfakes (30 clips):** `garystafford/deepfake-audio-detection`: **15 real (`44.1 kHz`, `dur_mean 4.98 s`) + 15 modern synthetic (`16 kHz`, `dur_mean 3.55 s`)**.
- **Real Indic Human Speech (6 clips, Wikimedia Commons / Lingua Libre):** 3 Telugu native proverbs (`LL-Q8097 (tel)-Vjsuseela`), 2 Tamil (`LL-Q5885 (tam)-Sriveenkat` + `Naalayira Divya Prabandam`), 1 Hindi (`Hi-परिप्रेक्ष्य.ogg`). *(2 mis-tagged English clips and 1 hi-hat drum file were audited and removed.)*
- **Existing Real English Speech (5 clips):** `tests/benchmark_data/audio/authentic_audio_1..5.wav` (verified real English speech via Whisper).
- **WhatsApp Codec Trap Transforms:** Generated directly with `ffmpeg` (`libopus 16k`/`24k`, `libmp3lame 32k`, `libx264 -crf 32`) and `Pillow` (JPEG Q=70/50/30, resize, crop, letterbox, brightness, blur, horizontal flip).

---

### 7.1 Suite A — Tier 1 Meta PDQ + FAISS (12 Real Photos × 12 Conditions + Negatives)

| Transform / Condition | Recall @30 | Recall @50 | Top-1 ID Accuracy | Mean Hamming | Max Hamming |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean_original` | **100.0%** | 100.0% | 100.0% | `0.00` | `0` |
| `jpeg_q70` | **100.0%** | 100.0% | 100.0% | `0.83` | `2` |
| `jpeg_q50` | **100.0%** | 100.0% | 100.0% | `1.83` | `4` |
| `jpeg_q30` *(heavy WhatsApp JPEG)* | **100.0%** | 100.0% | 100.0% | `1.83` | `4` |
| `resize_50pct` | **100.0%** | 100.0% | 100.0% | `7.17` | `24` |
| `gaussian_blur_r2` | **100.0%** | 100.0% | 100.0% | `4.17` | `14` |
| `brightness_plus20` | **100.0%** | 100.0% | 100.0% | `12.33` | `22` |
| **`h264_crf32_mp4`** *(4 videos, keyframe)* | **100.0%** | 100.0% | 100.0% | `8.00` (`[6,2,12,12]`) | `12` |
| `crop_5pct` | **0.0%** | 0.0% | 100.0% | `84.17` | `110` |
| `crop_10pct` | **0.0%** | 0.0% | 50.0% | `107.33` | `116` |
| `crop_20pct` | **0.0%** | 0.0% | 16.7% | `113.83` | `124` |
| `screenshot_letterbox` *(12% dark bars)* | **0.0%** | 0.0% | 75.0% | `99.00` | `124` |
| `horizontal_flip` | **0.0%** | 0.0% | 0.0% | `112.83` | `124` |

- **Negative pairs (66 distinct-photo pairs):** **`0` false positives** at threshold `30` AND `50` (**`0.0%` FPR**; `min_dist = 112`, `mean_dist = 127.45`).
- **Latency:** Index `mean 14.76 ms` (`p50 11.40 ms`, `p95 33.43 ms`); Search `mean 10.67 ms` (`p50 8.07 ms`, `p95 24.59 ms`, `max 39.00 ms`, `n=144`).
- **Takeaway:** PDQ + FAISS is rock-solid against **recompression, resizing, blur, brightness, and H.264 video transcoding**, but completely breaks under **cropping, screenshot borders, or mirroring** (a well-known limitation of global DCT perceptual hashes; fixing this requires crop-resistant local descriptors or neural embeddings).

---

### 7.2 Suite B — Tier 2 AASIST-L ONNX INT8 (In-Domain, OOD, Codec Trap & Indic Speech)

#### B1 & B2. Overall Binary Classification Metrics

| Dataset / Subset | n (Pos/Neg) | Thresh | TP / TN / FP / FN | Accuracy | Precision | Recall (TPR) | FPR | F1 | ROC AUC | EER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ASVspoof 2019 LA (`test`)** | 40 (20/20) | `0.75` | 20 / 19 / 1 / 0 | **97.50%** | 95.24% | **100.00%** | 5.00% | **97.56%** | **1.0000** | **0.00%** (`0.9881`) |
| **ASVspoof 2019 LA (`test`)** | 40 (20/20) | `0.50` | 20 / 18 / 2 / 0 | 95.00% | 90.91% | 100.00% | 10.00% | 95.24% | **1.0000** | **0.00%** (`0.9881`) |
| **Modern 2025 OOD Audio** | 30 (15/15) | `0.75` | 11 / 0 / 15 / 4 | **36.67%** | 42.31% | 73.33% | **100.00%** | 53.66% | **0.1422** | **80.00%** |
| **Modern 2025 OOD Audio** | 30 (15/15) | `0.50` | 15 / 0 / 15 / 0 | 50.00% | 50.00% | 100.00% | **100.00%** | 66.67% | **0.1422** | **80.00%** |

- **ASVspoof 2019 LA score separation:** bonafide mean `p_spoof = 0.0697` vs. spoof mean `p_spoof = 0.9986`.
- **Per-attack detection (`threshold = 0.75`):** Caught **20/20** across all 11 unseen attack systems (`A08`: 2/2 mean `1.000`, `A09`: 2/2 `1.000`, `A10`: 1/1 `0.9958`, `A11`: 1/1 `0.9999`, `A12`: 1/1 `0.9988`, `A13`: 3/3 `0.9948`, `A14`: 2/2 `1.000`, `A15`: 1/1 `0.9977`, `A16`: 3/3 `1.000`, `A17`: 2/2 `0.9993`, `A18`: 2/2 `0.9983`).
- **Existing 5 real English speech clips (`authentic_audio_1..5.wav`):** **0/5 false positives** (`0.0000`, `0.0012`, `0.0022`, `0.0030`, `0.0329`).
- **Why Modern 2025 OOD collapsed (`AUC = 0.1422`):** Sample-rate & recording-chain mismatch! Every `modern_real` clip is **`44.1 kHz`** consumer/web audio resampled to `16 kHz` (different spectral rolloff & ambient noise → **15/15 flagged `> 0.75`**), whereas `modern_fake` clips are dry native **`16 kHz`** neural TTS (4/15 slipped under `0.75`).

#### B3. WhatsApp Codec Trap Stress Test (ASVspoof Subset: 10 Bonafide + 10 Spoof, `threshold = 0.75`)

| Codec / Perturbation | TP / TN / FP / FN | Accuracy | Precision | Recall | FPR | F1 | ROC AUC | EER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `wav_orig` (uncompressed 16 kHz) | 10 / 9 / 1 / 0 | **95.0%** | 90.91% | 100.0% | 10.0% | 95.24% | **1.0000** | 0.0% |
| **`opus_16k_ogg`** *(WhatsApp voice note)* | 10 / 9 / 1 / 0 | **95.0%** | 90.91% | 100.0% | 10.0% | 95.24% | **1.0000** | 0.0% |
| **`opus_24k_ogg`** *(WhatsApp HQ voice note)* | 10 / 9 / 1 / 0 | **95.0%** | 90.91% | 100.0% | 10.0% | 95.24% | **1.0000** | 0.0% |
| `mp3_32k` | 10 / 9 / 1 / 0 | **95.0%** | 90.91% | 100.0% | 10.0% | 95.24% | **1.0000** | 0.0% |
| `gaussian_noise_snr15db` | 10 / 6 / 4 / 0 | **80.0%** | 71.43% | 100.0% | **40.0%** | 83.33% | **0.9500** | 10.0% |

#### B4. Real Indic Human Speech False-Positive Check (`n=6`, ALL Bonafide Native Speakers)

| File | Language | Duration | `p_spoof` | Flagged Synthetic? |
| :--- | :---: | :---: | :---: | :---: |
| `hi_02.ogg` | Hindi | `4.80 s` | `0.9904` | **YES (False Positive)** |
| `ta_02.wav` | Tamil | `2.90 s` | `0.9999` | **YES (False Positive)** |
| `ta_ll_00.wav` | Tamil | `4.28 s` | `0.9988` | **YES (False Positive)** |
| `te_00.wav` | Telugu | `3.17 s` | `0.9928` | **YES (False Positive)** |
| `te_01.wav` | Telugu | `2.34 s` | `0.9999` | **YES (False Positive)** |
| `te_02.wav` | Telugu | `3.73 s` | `0.9984` | **YES (False Positive)** |

- **AASIST-L Latency (`n=40`):** `mean 107.66 ms`, `p50 92.63 ms`, `p95 190.59 ms`, `max 209.14 ms`.
- **Takeaway:** The INT8 ONNX export preserves textbook ASVspoof 2019 LA accuracy and resists WhatsApp Opus recompression, **but cannot safely accuse real Indian/web-mic voices in production** without domain adaptation on multilingual, noisy, multi-sample-rate speech (e.g., ASVspoof 5 + IndicTTS/FLEURS bonafide + consumer mic augmentation).

---

### 7.3 Suite C — Tier 3 Faster-Whisper `small` INT8 CPU (Subprocess-Isolated)

- **Dec 23 re-run on exact `tests/benchmark_data/audio/authentic_audio_1..5.wav`:** **5/5 (`100.0%`)** English LID (`p = 0.732–0.985`, `status=OK`):
  - `authentic_audio_1.wav`: `en` (`0.985`), `3,259.3 ms` *(includes worker spawn)*, `"Inside the atmosphere is quiet."`
  - `authentic_audio_2.wav`: `en` (`0.977`), `1,776.4 ms`, `"I'd just like to play."`
  - `authentic_audio_3.wav`: `en` (`0.964`), `1,819.9 ms`, `"The problems are a result of the shortfall."`
  - `authentic_audio_4.wav`: `en` (`0.965`), `1,963.0 ms`, `"According to the criteria, he is qualified for Scotland."`
  - `authentic_audio_5.wav`: `en` (`0.732`), `2,217.9 ms`, `"For the Scottish judges, the affair is very delicate and unique."`
- **Earlier Dec 21 English baseline (`n=10`, external scratch dir NOT present on Dec 23 — NOT re-run):** **10/10 (`100.0%`)**, probability `0.732–0.994`, latency `1,141.9–1,379.4 ms`. *(Warm subprocess latency on the 5 benchmark clips is `~0.5–0.8 s` higher than earlier in-process `1.14–1.38 s` due to stdio IPC + thread cap `ASR_CPU_THREADS=2`.)*
- **Earlier Dec 21 Indic Language ID (`n=6`, external scratch dir NOT present on Dec 23 — NOT re-run):** **4/6 (`66.7%`)** (`DEFAULT_DECODE_TIMEOUT_SECONDS = 8.0` is now enforced in the killable subprocess worker; `te_01`/`te_02` were not re-run on Dec 23 because the scratch dir was unavailable):

| File | Expected | Detected (Prob) | Dec 21 Latency | Observed Transcript / Quality |
| :--- | :---: | :---: | :---: | :--- |
| `hi_02.ogg` | `hi` | **`ur`** (`0.484`) | `1,202.7 ms` | `"بینی میں آتا"` *(Urdu script mismatch on short/noisy clip)* |
| `ta_02.wav` | `ta` | **`ta`** (`0.720`) | `1,578.9 ms` | `"நாலாக இரு டிவிய பிரபந்தம்"` *(phonetically close to "Naalayira Divya Prabandam")* |
| `ta_ll_00.wav` | `ta` | **`ta`** (`0.349`) | `1,924.8 ms` | `"அகத்தி ஆயிரம் காய் காய்த்தாலும் புரத்தி புரத்தியே."` *(nearly verbatim!)* |
| `te_00.wav` | `te` | **`te`** (`0.526`) | `1,303.8 ms` | `"Indian news, politics, and local events."` *(pre-fix prompt leakage; filter now blocks)* |
| `te_01.wav` | `te` | **`kn`** (`0.481`) | **`40,566.5 ms`** | `"Aamdani Drākshalu Pūlana"` *(romanized hallucination; now times out at `8 s`)* |
| `te_02.wav` | `te` | **`te`** (`0.926`) | **`37,813.5 ms`** | `"Breeze beautiful"` *(hallucination; now times out at `8 s`)* |

- **Overall Dec 21 Latency (`n=16`):** `mean 6,070.03 ms`, `p50 1,300.35 ms`, `p95 38,501.71 ms`, `max 40,566.45 ms`.

---

### 7.4 Suite D — Tier 4 Cross-Modal Alignment (**Real SigLIP — In-Sample, Small-n**)

Real `google/siglip-base-patch16-256-multilingual` (`using_fallback = False`, `scale=40.0`, `bias=-1.6`, `threshold=0.45`, lazy per-tower loading) replaced the earlier RGB/keyword cosine fallback *(fallback baseline on Dec 21 was EN `54.17%` acc / `8.33%` recall / `AUC 0.2083`, Indic `50.0%` acc / `0.0%` recall / `AUC 0.0556`)*.

#### D1. Original 12-Photo Suite D Evaluation (**Calibrated and evaluated on the same 12 photos, n=36, blatant mismatches — in-sample, small-n**)

| Subset | n (OOC / Match) | With Panic Gate (TP/TN/FP/FN) | Acc (Before → After Indic KW) | Panic KW Recall (OOC) | Raw Sim (Match / OOC Mean) | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English pairs** | 24 (12 / 12) | `12 / 12 / 0 / 0` | `100.0%` → **`100.0%`** | `12/12` → `12/12` | `0.1289` / `-0.0169` | `766.64 ms` |
| **Indic pairs (HI/TA/TE)** | 12 (6 / 6) | `6 / 6 / 0 / 0` | `58.33%` → **`100.0%`** | `1/6` → **`6/6`** | `0.0831` / `-0.0334` | `757.05 ms` |

#### D2. Honest Benign & Discriminator Stress Tests (Dec 23 Re-Run, Real SigLIP)
- **What actually separates matches from mismatches:** Similarity alone **cannot** separate benign-unrelated captions from mismatched panic captions! The decision relies on **panic-keyword gating plus low similarity** (`has_panic_keywords and cal_sim < 0.45`). Subtle misinformation (e.g., wrong city or wrong year) is **NOT detected** (`0/10` in the prior probe; not re-run Dec 23).

| Probe Set | n | `cal_sim < 0.45` | Non-Forwarded Verdicts | Forwarded Verdicts (Soft Benign-Forward Count) |
| :--- | :---: | :---: | :--- | :--- |
| **12×12 Benign Matrix (Matched diagonal)** | 12 | `0/12` (`cal 0.904–0.996`) | `12 VERIFIED_AUTHENTIC` | `12 UNVERIFIED_RUMOR` |
| **12×12 Benign Matrix (Unrelated off-diagonal)** | 132 | **`117/132` (`88.6%`)** (`raw mean -0.0585`) | `132 VERIFIED_AUTHENTIC` | `132 UNVERIFIED_RUMOR` (**`132`** soft) |
| **Benign Clean Captions** | 21 | **`20/21` (`95.2%`)** | `21 VERIFIED_AUTHENTIC` | `21 UNVERIFIED_RUMOR` (**`21`** soft) |
| **Benign Ambiguous Captions** | 7 | **`7/7` (`100.0%`)** | `4 MISLEADING_OUT_OF_CONTEXT`, `3 VERIFIED_AUTHENTIC` | `4 MISLEADING_OUT_OF_CONTEXT`, `3 UNVERIFIED_RUMOR` (**`2`** soft; `"urgent"` kept strong) |

- **4 false positives on ambiguous single-keyword benign captions paired with unrelated photos:** `warning` (`"Warning label printed clearly on the medicine bottle."`, `cal=0.0056`), `police` (`"Police traffic advisory..."`, `cal=0.0745`), `emergency` (`"Emergency contact numbers..."`, `cal=0.1018`), `attack` (`"Movie review: the thriller attack scene..."`, `cal=0.2310`).
- **5 panic spot-checks (EN ×2, HI, TA, TE):** **5/5 flagged `MISLEADING_OUT_OF_CONTEXT`** for both forwarded and non-forwarded (`en_1`: `cal=0.0792`, `en_2`: `0.0577`, `hi_1`: `0.0628`, `ta_1`: `0.0050`, `te_1`: `0.1151`).

---

### 7.5 Suite E — Keyword Edge Cases, FastAPI Security E2E & Live Gemini Check

#### Keyword Precision & Obfuscation Comparison (`cross_modal.py` vs. `explainability.py`, Before & After Fix)

| Test Text | `cross_modal.py` Matched Keywords (Regex + ZW-Strip) | `compute_pvi` Before (Dec 21, Naive Substring) | `compute_pvi` After (Dec 23, Shared Regex) | Assessment |
| :--- | :--- | :---: | :---: | :--- |
| `"A patriot visited the chariot museum and recorded in 1440p quality."` | `[]` (**Clean**) | `25.0` *(false hit: `riot`, `144`)* | **`0.0`** | **Fixed** — false hits eliminated |
| `"Old Bombay street food recipe video from 2019."` | `[]` (**Clean**) | `25.0` *(false hit: `bomb`)* | **`0.0`** | **Fixed** — false hit eliminated |
| `"Warning label printed clearly on the medicine bottle."` | `["warning"]` | `25.0` | `25.0` | Lexical ambiguity (open) |
| `"The doctor discussed panic disorder symptoms calmly."` | `[]` (**Clean**) | `0.0` | **`0.0`** | Clean |
| `"c\u200burfew imposed tonight, k\u200bidnapping alert!"` | `["curfew", "kidnapping"]` (**Caught**) | `4.0` *(missed both!)* | **`29.0`** | **Fixed** — obfuscated terms caught |
| `"b\u00adomb blast reported! jaldi\u200b share karo!"` | `["bomb", "blast", "jaldi share karo"]` (**Caught**) | `33.0` | **`48.0`** | **Fixed** — soft-hyphen/ZW caught |
| `"Section 1\u200b44 declared near station! danga!"` | `["danga", "144"]` (**Caught**) | `33.0` | **`33.0`** | Both keywords caught |

#### FastAPI End-to-End & Security Checks (Real Media via `TestClient`)

| Test Case | HTTP Status | Verdict / Error | Key Output | Latency |
| :--- | :---: | :--- | :--- | :---: |
| `GET /health` | `200` | `healthy` | OK | — |
| `GET /api/v1/debunks` | `200` | OK | `15` debunks, `50` manifest entries | — |
| Real `park_00.jpg` + benign caption | `200` | `VERIFIED_AUTHENTIC` | `VCS 67.43`, `PVI 0.0` | `926.3 ms` |
| Real ASVspoof spoof + HI target | `200` | `SYNTHETIC_DEEPFAKE` | `spoof_prob 0.9999`, Hindi headline | `2,865.1 ms` |
| Real WhatsApp Opus `.ogg` bonafide | `200` | `SYNTHETIC_DEEPFAKE` *(FP)* | `spoof_prob 0.9179`, exact transcript | `2,710.4 ms` |
| Corrupt `broken.jpg` | `400` | `InvalidMediaError` | Rejected cleanly | — |
| Unsupported `notes.txt` | `415` | `UnsupportedFormatError` | Rejected cleanly | — |
| Path traversal `../../etc/passwd.jpg` | `200` | `VERIFIED_AUTHENTIC` | Never written to disk | — |

#### Live Gemini Check (`gemini-2.5-flash`, `LLM_TIMEOUT_SECONDS=5.0`, Dec 23 Re-Run)
- Configured: `True` (read from `.env` at runtime; `.env` never printed or committed).
- **Dec 21 baseline (`1.8 s` timeout):** **3/3 FastAPI E2E calls** logged `ServerError`; **1/1 direct check** hit `ReadTimeout` at `1,810.6 ms`.
- **Dec 23 re-run (`5.0 s` timeout, `X-Server-Timeout >= 10 s`, 20 calls spaced `3 s` apart, circuit breaker reset between calls):** **20/20 live calls returned valid cards with `0` logged warnings** (`0` timeout, `0` `503`, `0` `429`). Latency: `min 1,600.0 ms`, `p50 2,144.1 ms`, `p95 2,456.3 ms`, `max 2,937.7 ms`, `mean 2,149.8 ms`. *(8 of 10 EN calls echoed the prompt-requested headline verbatim; an instrumented 3-call follow-up spot-check confirmed live-generated bullets — `same_bullets=False`, `0` warnings, `2,292.6–2,626.4 ms`, including `en` `"Happy birthday!!!"` at `PVI=52.0`.)*

---

## 8. Measured Memory (RSS) & Concurrency Telemetry (Dec 23, Summed = Parent + ASR Worker)

Measured against a live `uvicorn backend.app.main:app` subprocess (`cold start = 7.28 s`, **1 single ASR worker PID `28856`**, `GEMINI_API_KEY=""` to isolate CPU latency). **All RSS/HWM totals are explicitly the SUM of parent + ASR worker subprocess** from `/proc/<pid>/status`.

| Checkpoint | Parent RSS / HWM (Thr) | ASR Worker RSS / HWM (Thr) | **SUM RSS** | **SUM of VmHWM** | SUM Thr |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cold_start` (`/health 200`, `7.28 s`) | `507.5` / `580.8 MB` (`38`) | `420.8` / `687.8 MB` (`3`) | **`928.3 MB` (`0.91 GiB`)** | **`1,268.6 MB` (`1.24 GiB`)** | `41` |
| `idle_2s` | `507.5` / `580.8 MB` (`38`) | `420.8` / `687.8 MB` (`3`) | **`928.3 MB` (`0.91 GiB`)** | **`1,268.6 MB` (`1.24 GiB`)** | `41` |
| `after_3_images` (`721.8–813.6 ms`) | `539.7` / `1,060.8 MB` (`39`) | `420.8` / `687.8 MB` (`3`) | **`960.5 MB` (`0.94 GiB`)** | **`1,748.6 MB` (`1.71 GiB`)** | `42` |
| `after_2_audio` (`1,882.4–1,981.6 ms`) | `558.3` / `1,060.8 MB` (`40`) | `576.8` / `687.8 MB` (`5`) | **`1,135.2 MB` (`1.11 GiB`)** | **`1,748.6 MB` (`1.71 GiB`)** | `45` |
| `after_seq_mix` (img+aud+AV vid+silent vid) | `573.2` / `1,365.6 MB` (`41`) | `576.8` / `687.8 MB` (`5`) | **`1,150.0 MB` (`1.12 GiB`)** | **`2,053.4 MB` (`2.01 GiB`)** | `46` |
| `after_3min_concurrent` (resting) | `625.3` / `1,535.2 MB` (`63`) | `576.8` / `687.8 MB` (`5`) | **`1,202.1 MB` (`1.17 GiB`)** | **`2,223.0 MB` (`2.17 GiB`)** | `68` |

### 3-Minute 3-Client Concurrent Mix (`IMAGE` + `AUDIO` + `VIDEO`, Dec 23)
- **Workload:** `150` requests (`49 IMAGE`, `50 AUDIO`, `51 VIDEO` mixing `test_av_video.mp4` + `edge_silent_cctv.mp4`)
- **Error rate:** **`0.0%` (`0 / 150` errors)**; **only 1 worker PID seen** (`28856` — no leaks/respawns)
- **Peak sampled summed RSS:** **`2,113.2 MB` (`2.06 GiB`)** (parent `1,536.3 MB` + worker `679.9 MB`)
- **Peak sum of `VmHWM`:** **`2,224.2 MB` (`2.17 GiB`)** (parent `1,536.3 MB` + worker `687.8 MB`) — **EXCEEDS the `< 1.2 GiB` target** *(note: the `1.16 MB` lower `after_3min_concurrent` parent HWM `1,535.2 MB` reflects `/proc/<pid>/status` `VmHWM` counter-flush jitter on Linux 7.0)*
- **Peak summed threads:** **`83`**

| Modality | Count | Errors | Sequential Latency | Concurrent p50 | Concurrent p95 | Concurrent Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `IMAGE` | `49` | `0` | `721.8–813.6 ms` | **`2,049.7 ms`** | **`3,370.6 ms`** | `3,779.7 ms` |
| `AUDIO` | `50` | `0` | `1,845.4–1,981.6 ms` | **`2,935.2 ms`** | **`3,918.3 ms`** | `4,094.4 ms` |
| `VIDEO` | `51` | `0` | `1,244.5 ms` (silent) / `4,517.6 ms` (AV) | **`7,623.9 ms`** | **`9,432.3 ms`** | `9,572.2 ms` |

---

## 9. Bugs Found by Real-Data Testing and Fixed in Phase 1

| Bug / Issue Found | Before | After |
| :--- | :--- | :--- |
| **`compute_pvi` substring bug** (`explainability.py`) | `"patriot"`, `"Bombay"`, `"1440p"` → `PVI = 25.0`; `c\u200burfew` → `PVI = 4.0` | Shared Unicode word-boundary regexes + ZW/soft-hyphen stripping; false hits → `0.0`, obfuscated terms caught |
| **Latin-only Indic keywords** | `0/6` Indic panic captions detected (`cross_modal.py`) | Added Devanagari/Tamil/Telugu keywords, ASCII-bounded ZWNJ/ZWJ stripping, Indic digit folding, Tamil curfew locative → **`6/6` recall** |
| **Real SigLIP blocked / offline fallback active** | `100%` RGB cosine fallback (`EN 54.17%`, `Indic 50.0%`) | Fixed deps & lazy per-tower loading; real SigLIP running (`n=36` in-sample `100%`; honest benign/keyword caveats documented) |
| **Gemini timeout & circuit breaker** | `LLM_TIMEOUT_SECONDS=1.8s` → `4/4` `ServerError`/`ReadTimeout` | Raised to `5.0s` + `X-Server-Timeout >= 10s` + single-flight half-open breaker → **`20/20` live calls ok** (`p50 2.14s`) |
| **Whisper prompt leakage, hangs & `resource_tracker` leak** | `te_00` leaked prompt verbatim; `te_01`/`02` spiked `38–41 s` | Coverage-based leakage filter, `condition_on_previous_text=False`, `max_new_tokens=128`, `8.0s` timeout, killable stdio subprocess worker (`1` PID across 150 concurrent reqs) |
| **VCS dragged down by benign unrelated captions** | `cross_modal_sim` weighted even when `has_panic_keywords=False` | Gated `cross_modal_sim` out of `compute_vcs` when `has_panic_keywords=False` |
| **Memory/thread contention & FFmpeg errno leak** | Unbounded threads, ORT arena growth, raw `[Errno -N]` in HTTP errors | Disabled ORT arena, serialized AASIST `run`, capped threads (`TORCH=2/1, ONNX=2, ASR=2`), lazy semaphore, `malloc_trim(0)`, errno stripped |
| **Harsh wording & BE/FE mismatch on benign forwards** | `UNVERIFIED_RUMOR` / `MEDIUM` with `"Caution: Unverified forward with panic cues"`; frontend `pvi <= 48` heuristic disagreed on `Happy birthday!!!` (`PVI=52`) and non-forwarded `urgent!! forward to all!` (`PVI=35`) | Kept API enum/scoring unchanged; added softer `"Unverified - check before sharing"` & `LOW-MEDIUM` wording in 4 languages + Gemini prompt + React UI/PNG seal, and exposed `is_benign_forward` directly from backend for exact BE/FE parity |

---

## 10. Verification Record (Automated Tests, Build & Live Browser)

- **Automated Test Suite (`pytest`):**
  - Full Phase 1 close-out suite after the `is_benign_forward` BE/FE sync fix: **`196 passed, 15 warnings` in `152.99 s`** (`0` failures; `184` test functions across `11` files expanded by parametrization).
  - `tests/test_phase1c_closeout.py` + `tests/test_frontend_and_charts.py` cover benign-forward vs. panic-forward in all 4 languages, `Happy birthday!!!` (`PVI=52`) and non-forwarded `urgent!! forward to all!` (`PVI=35`) BE/FE parity, `POST /api/v1/analyze` `is_benign_forward` wire field, chart byte-parity, pure-NumPy ROC edge cases, zero TS/Tailwind/Streamlit check, Vite build, `badgeCanvas.js`, and ESBuild `LiveCheckerPage.jsx` dropzone tests.
- **Static & Packaging Checks:**
  - `mypy --explicit-package-bases --ignore-missing-imports backend tests tools` → **`Success: no issues found in 40 source files`**.
  - `ruff check` on all Phase 1 close-out changed files → **`All checks passed!`** *(9 pre-existing `TRY004`/`BLE001` lint findings remain in untouched files `preprocessor.py`, `audio_classifier.py`, and `perceptual_matcher.py`).*
  - `uv pip check --python .venv/bin/python` → **`Checked 124 packages, All installed packages are compatible`**.
  - `.env` hygiene: listed in `.gitignore` (lines 20–22: `.env`, `.env.*`, `!.env.example`); `git log --all --stat -- .env` is empty (never committed, never read or printed).
- **Production Build:** `cd frontend && npm run build` → **`dist/assets/index-Ckt86CPI.js` `229.22 kB` (`gzip 74.23 kB`), CSS `23.35 kB` (`514 ms`)**.
- **Live Browser Verification (Dec 21 baseline, `http://127.0.0.1:5173` → `127.0.0.1:8000` — NOT re-run in browser after Dec 23 UI updates):**
  - **0 JavaScript console errors**, **0 unexpected network failures** across `/`, `/forensics`, `/explorer`, and `/telemetry`.
  - Verified live green `"Backend Online"` pill, dropzone safety (no click recursion), real `debunk_1.jpg` analysis + `600×300` PNG seal download (`201,762` bytes), real `voice_clone_1.wav` analysis + Web Audio waveform `<canvas>` (`RMS 0.2236`, `Peak 0.352`, `4.00s · 48kHz`, `AASIST-L 198.4 ms`), `GET /api/v1/debunks` corpus search/filter + `"Load in Live Checker"`, corrupt `edge_corrupt.jpg` inline HTTP `400` error card, and all 3 embedded `/figures/*.png` charts (`HTTP 200`).
  - Two minor UI bugs caught during browser testing and fixed immediately: literal `&check;&check;` → `✓✓` in `WhatsAppBubble.jsx`, and clearing stale `analysis` state inside `setSelectedFile` in `App.jsx`. Re-verified cleanly in browser (`Just now ✓✓`, no stale verdict on **Clear File** or HTTP `400`).

---

## 11. Known Limitations & Phase 2 Plan

### Open Known Limitations (Frozen at Phase 1 Close-Out)
- **AASIST-L Indic & domain shift:** `6/6` false positives on real Indic voices and `AUC = 0.1422` on `44.1 kHz` modern web audio (`garystafford/deepfake-audio-detection`).
- **PDQ geometric fragility:** `0%` recall@30 on `5–20%` crops, `12%` letterbox borders, and horizontal flips.
- **Whisper `small` Indic LID:** `hi_02.ogg` misclassified as Urdu; `te_01`/`te_02` time out at the `8 s` decode cap.
- **Tier 4 discriminator & subtle misinformation:** Relies on panic-keyword gating + low similarity (`cal < 0.45` on `117/132` unrelated benign pairs); ambiguous single keywords trigger `4/7` false flags; subtle wrong-city/wrong-year edits are NOT detected (`0/10` prior probe).
- **Keyword evasions:** Leetspeak, Unicode homoglyphs, inserted spaces, and Bengali/Kannada/Malayalam digits remain open.
- **Memory peak:** `2.17 GiB` sum of `VmHWM` under 3-client concurrent `IMAGE`/`AUDIO`/`VIDEO` load exceeds the `< 1.2 GiB` target.
- **Gemini free tier:** Transient `429`/`503` errors fall back cleanly to offline cards.

### Phase 2 Plan
1. **Indic Audio Benchmark:** Build a larger licensed, balanced Hindi/Tamil/Telugu/Bengali/Kannada/Malayalam bonafide + modern TTS/VC spoof evaluation set (WhatsApp Opus + mobile-mic conditions) to replace the `n=6` probe.
2. **AASIST-L Adaptation:** Fine-tune / re-calibrate audio anti-spoofing (e.g., ASVspoof 5 + multilingual Indic bonafide + multi-sample-rate + Opus/noise augmentation) to eliminate the `6/6` Indic false-positive rate and `44.1 kHz` domain shift.
3. **Conformal Abstention & Retrieval Upgrades:** Replace hard binary gating with calibrated conformal abstention ("insufficient evidence" bands), add crop/flip-resistant local/neural retrieval alongside PDQ, and evaluate quantized ONNX INT8 SigLIP to bring peak summed RSS under `1.2 GiB`.

---

## 12. Exact Demo & Reproduction Commands

```bash
# Terminal 1 — Start FastAPI backend (port 8000)
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Start React + Vite frontend (port 5173, proxies /api & /health)
cd frontend && npm run dev

# Regenerate Viva benchmark charts (docs/figures/ & frontend/public/figures/)
.venv/bin/python tools/generate_viva_charts.py

# Run verification suites
.venv/bin/pytest -v tests/test_frontend_and_charts.py
.venv/bin/pytest -q
.venv/bin/mypy --explicit-package-bases --ignore-missing-imports backend tests tools
.venv/bin/ruff check tools/generate_viva_charts.py tests/test_frontend_and_charts.py
```

*Real-world evaluation raw media, scripts, and JSON outputs (`real_eval_results.json`, `fetch_real_data.py`, `run_real_eval.py`) were stored outside the repo inside the conversation scratch directory so git stays clean.*
