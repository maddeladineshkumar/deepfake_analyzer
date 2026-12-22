# WhatsApp Panic Shield — Final Engineering, Evaluation & Honesty Report

> **Document Purpose:** Complete end-to-end technical dossier covering architecture, exact AI models (and what actually runs vs. falls back), engineering novelty, synthetic vs. **rigorous real-world data testing**, measured CPU latency & RAM telemetry, known bugs/limitations, and demo instructions.
> **Core Principle:** *Zero fabricated numbers.* Every metric, failure mode, and limitation below was measured directly on this machine on **December 21, 2026**.

---

## 1. Executive Summary (The Honest Verdict)

**WhatsApp Panic Shield** is a CPU-first, zero-persistent-disk, multilingual misinformation defense system designed to analyze WhatsApp forwards (images, voice notes, videos, and regional-script captions) across four defense tiers plus a 4-page React web UI.

### What Actually Works Well on Real Data
- **Tier 1 — Meta PDQ + FAISS (`IndexBinaryFlat(256)`):** **100.0% recall@30** on real Wikimedia photos under JPEG Q=70, Q=50, Q=30, 50% resize, +20% brightness, Gaussian blur (`r=2`), and H.264 CRF-32 `.mp4` keyframe extraction — with **0.0% false positive rate** across 66 distinct-photo pairs (`min_dist = 112` vs threshold `30`) in **`10.67 ms` mean**.
- **Tier 2 — AASIST-L ONNX INT8 (In-Domain & Codec Trap):** On the **ASVspoof 2019 LA unseen `test` split** (`n=40`, 20 bonafide + 20 spoof across **11 unseen attacks `A08`–`A18`**), achieved **97.50% accuracy**, **100.0% recall (20/20)**, **95.0% specificity (19/20)**, **F1 = 97.56%**, **ROC AUC = 1.0000**, **EER = 0.0%**. Zero accuracy drop under **WhatsApp Opus 16 kbps `.ogg`**, **Opus 24 kbps `.ogg`**, and **MP3 32 kbps** (**95.0% acc / AUC 1.0000** each). Runs in **`92.63 ms` median** on CPU and adds only **`+12.7 MB` RAM**.
- **Tier 3 — Faster-Whisper `small` INT8 (English):** **10/10 (100.0%)** English language ID and accurate transcripts on real speech in **`1.14–1.38 s`**.
- **Privacy, Resilience & Full-Stack Engineering:** Single live FastAPI server holds **`1,084.0 MB` (`1.06 GiB`) RSS** after real requests (within `< 1.2 GiB` target). Handles corrupt files (`HTTP 400`), unsupported formats (`HTTP 415`), path-traversal filenames, and live LLM outages/timeouts (`ServerError` / `ReadTimeout`) gracefully without crashing. Zero-persistent-disk design keeps media bytes in RAM.

### Critical Real-World Limitations Found (Do Not Hide in Viva!)
1. **Google SigLIP is NOT running in this environment:** `CrossModalService` falls back **100% of the time** to its deterministic RGB-color/keyword cosine-projection fallback because (a) only **`36 MB`** of config/tokenizer files are cached in `~/.cache/huggingface/hub/` (the model weights are absent), and (b) `AutoProcessor` crashes with `google.protobuf.runtime_version.VersionError: gencode 7.36.1 runtime 5.29.6` (`sentencepiece==0.2.3` vs `protobuf==5.29.6`). That fallback scores only **54.17% accuracy / 8.33% recall (`AUC = 0.2083`)** on real English photo×caption pairs and **50.0% accuracy / 0.0% recall (`AUC = 0.0556`)** on Indic pairs.
2. **AASIST-L suffers severe domain shift outside ASVspoof 2019 studio English:**
   - On **real Indic human speech** (Wikimedia native Hindi/Tamil/Telugu, `n=6`): **6/6 (100%) false positives** (`spoof_prob = 0.9904–0.9999`).
   - On **modern 2025 real vs. synthetic audio** (`garystafford/deepfake-audio-detection`, `n=30`, where real clips are `44.1 kHz` resampled to `16 kHz` and fake clips are `16 kHz`): **36.67% accuracy (`100%` FPR on real audio, `AUC = 0.1422`)**.
   - On **additive noise (`SNR = 15 dB`)**: accuracy drops from `95.0%` → **`80.0%`** (4/10 bonafide false positives, `AUC = 0.9500`).
3. **PDQ is NOT invariant to crops, letterboxing, or horizontal flips:** On 12 real photos, recall@30 drops to **0.0%** at **5% crop** (`mean Hamming 84.17`), **10% crop** (`107.33`), **20% crop** (`113.83`), **12% screenshot letterbox bars** (`99.0`), and **horizontal flip** (`112.83`).
4. **Faster-Whisper `small` struggles on short/rare Indic audio:** **4/6 (66.7%)** Indic LID (`ta`: 2/2, `te`: 2/3, `hi`: 0/1 misclassified as `ur`). Observed **prompt leakage** on `te_00.wav` (returned the neutral initial prompt `"Indian news, politics, and local events."` verbatim!) and **38–41 s latency spikes** on two Telugu clips (`te_01.wav`: `40,566 ms`, `te_02.wav`: `37,813 ms`).
5. **Bug discovered in `explainability.py` (`compute_pvi`):** Unlike `cross_modal.py` (which uses word-boundary regexes + zero-width stripping), `compute_pvi` uses naive substring matching (`in`). As a result, `"patriot"`, `"chariot"`, `"1440p"`, and `"Bombay"` falsely trigger **`PVI = 25.0`**, while zero-width obfuscated `"c\u200burfew"` / `"k\u200bidnapping"` drops to **`PVI = 4.0`**.
6. **Live Gemini API (`gemini-2.5-flash`) timed out / returned `ServerError` under `1.8 s`:** All live smoke calls fell back seamlessly to the deterministic native-script offline fact-card templates (good resilience, tight timeout budget).
7. **Synthetic mock manifest ≠ real-world accuracy:** The repo's synthetic benchmark (`tests/benchmark_data/manifest.json`) reports **`100.0%` confusion accuracy / `1.000` AUC**, which must **always** be distinguished from the real-world results above.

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
| **Git Baseline** | Commit `c8f13c3` on `main` (Phases 1–4 committed & pushed; Phase 5 files currently untracked/local) |

---

## 3. End-to-End Architecture & Repository Map

```mermaid
flowchart LR
    UI["4-Page React 18 + Vite UI<br/>(/, /forensics, /explorer, /telemetry)"] -->|multipart/form-data| API["FastAPI Backend<br/>POST /api/v1/analyze"]
    API --> S1["Stage 1: Preprocessor<br/>RAM/BytesIO decode, EXIF strip,<br/>16 kHz mono WAV, keyframes"]
    S1 --> S2["Stage 2 (Tier 1):<br/>Meta PDQ 256-bit +<br/>FAISS IndexBinaryFlat(256)"]
    S1 --> S3["Stage 3 (Tier 2):<br/>AASIST-L ONNX INT8<br/>(1, 64600) raw waveform"]
    S1 --> S4["Stage 4 (Tier 3):<br/>Faster-Whisper small INT8<br/>(neutral Romanized prompt + Silero VAD)"]
    S1 & S4 --> S5["Stage 5 (Tier 4):<br/>CrossModalService<br/>(SigLIP configured; fallback active)"]
    S2 & S3 & S5 --> S6["Stage 6: Decision Engine<br/>PVI + VCS + Verdict +<br/>Gemini / Offline Native Fact Card"]
    S6 --> UI
```

### Complete Codebase Structure
- **Backend (`backend/app/`, ~5,603 LOC incl. schemas/API):**
  - `main.py` — FastAPI app, CORS (`allow_origins=["*"]`), `lifespan` model warmup (`local_files_only=True`), sanitized `PanicShieldError` JSON handler (`{"error", "message", "detail"}`).
  - `config.py` — Pydantic v2 `BaseSettings` (`MAX_UPLOAD_BYTES=50 MiB`, `HAMMING_THRESHOLD=30`, `AASIST_SPOOF_THRESHOLD=0.75`, `SIGLIP_OOC_THRESHOLD=0.25`, `LLM_TIMEOUT_SECONDS=1.8`, `MAX_CONCURRENT_INFERENCES=3`).
  - `api/v1/analyze.py` — `GET /api/v1/debunks` and `POST /api/v1/analyze`.
  - `services/preprocessor.py` — In-memory decoding, EXIF orientation normalization, `16 kHz` mono audio resampling, video keyframe extraction, magic-byte/corrupt/size guards.
  - `services/perceptual_matcher.py` — 256-bit Meta PDQ hashing (`pdqhash`) packed to 32-byte `uint8` + `faiss.IndexBinaryFlat(256)` (`faiss.omp_set_num_threads(1)` to avoid OpenMP barrier spikes).
  - `services/audio_classifier.py` — AASIST-L ONNX INT8 inference (`ORT_DISABLE_TELEMETRY=1`), `(1, 64600)` slices with 200-sample Hann cross-fade padding, `P(spoof) = sigmoid(logit_0 - logit_1)`, silence (`RMS < 0.005`) and duration (`< 1.0 s`) guards, ZCR acoustic fallback.
  - `services/asr_service.py` — Faster-Whisper `small` CTranslate2 INT8 (`CT2_USE_EXPERIMENTAL_PACKED_GEMM=1`), Silero VAD, unbiased Romanized prompt (`"WhatsApp forwarded audio message. Indian news, politics, and local events."`).
  - `services/cross_modal.py` — Multilingual SigLIP wrapper (`max_length=64`, overlapping 40-word chunking with 10-word overlap, temperature scaling `scale=10.0, bias=-2.5`), word-boundary regex + zero-width obfuscation stripping for 16 panic keywords, and deterministic 768-dim RGB/vocabulary cosine fallback.
  - `services/explainability.py` — `compute_pvi`, `compute_vcs`, `decide_verdict`, Gemini structured JSON generation (`google-genai`), and native-script offline templates (`en`, `hi`, `te`, `ta`).
- **Frontend (`frontend/`, pure HTML5 + CSS3 + JavaScript — zero TS, zero Tailwind, zero Streamlit):**
  - `src/pages/LiveCheckerPage.jsx` (`/`) — Drag-and-drop uploader (recursion-safe, keyboard accessible, value-reset on clear/change), `WhatsAppBubble` preview (`Just now ✓✓`), Verdict Banner, VCS & PVI SVG gauges, 3 regional explanation bullets, clipboard reply copy, and `600×300` PNG Verification Seal download (`src/utils/badgeCanvas.js`).
  - `src/pages/ForensicLabPage.jsx` (`/forensics`) — Client-side Web Audio API waveform canvas (`RMS`, `peak`, `duration`, `sampleRate`, `AudioContext` closed in `finally`), guard status badges, AASIST-L split probability bar, image/3-keyframe `<video>` preview (`10%`, `50%`, `90%` with timeout & cleanup), Hamming distance meter (zoomed `0–64` bar, adjustable `0–30` threshold slider), and matched `DebunkRecord` card.
  - `src/pages/CheapfakeExplorerPage.jsx` (`/explorer`) — Visual vs. ASR transcript/translation/caption comparator, calibrated/raw similarity meter (`0.25` threshold marked), Unicode word-boundary panic keyword highlighter, live `GET /api/v1/debunks` corpus browser with search/category filter, and state-safe `"Load in Live Checker"`.
  - `src/pages/TelemetryGuidePage.jsx` (`/telemetry`) — 5-stage pipeline stepper, live request/audio latencies, honest RSS note, 3 embedded benchmark charts (`/figures/*.png`), and 3 citizen safety cards (Codec Trap, `/dev/shm` privacy guarantee, red-flag tips).
- **Tooling (`tools/`):** `export_aasist_onnx.py` (621 LOC), `generate_viva_charts.py` (636 LOC), `mock_benchmark_dataset_generator.py` (290 LOC).
- **Tests (`tests/`):** **154 total test functions** across 8 files (`147` Phase 1–4 backend + `7` Phase 5 frontend/chart/Node tests; `test_pipeline_e2e.py`: 21, `test_preprocessor.py`: 51, `test_perceptual_matcher.py`: 22, `test_audio_classifier.py`: 20, `test_cross_modal.py`: 15, `test_asr_service.py`: 11, `test_phase1_phase2_integration.py`: 7, `test_frontend_and_charts.py`: 7).

---

## 4. Exact Models Inventory (Configured vs. Actually Running)

| Stage / Tier | Model / Algorithm | Artifact Size / Params | License | Actually Running Right Now? | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1 Visual Dedup** | **Meta PDQ** (`pdqhash==0.2.8`) + **FAISS `IndexBinaryFlat(256)`** | 256-bit (32-byte) hash; algorithmic | BSD / MIT | **YES (Real)** | Single-threaded OpenMP (`omp_set_num_threads(1)`), cold-start warmed on `512×512` dummy image. |
| **Tier 2 Audio Anti-Spoof** | **AASIST-L** (`clovaai/aasist`), exported to ONNX & dynamically INT8 quantized (`aasist_l_int8.onnx`) | **`479 KB`** on disk (`94,844` tensor elements incl. BN buffers/quant params; `389` initializers, `708` nodes; base `.pth` = `426 KB` / `85,306` trainable params) | MIT (NAVER Corp.) | **YES (Real)** | Trained on ASVspoof 2019 LA (studio English VCTK). Static input `(1, 64600)` float32 (`~4.04 s` at `16 kHz`). Outputs `[1, 2]` logits. `ORT_DISABLE_TELEMETRY=1`. |
| **Tier 3 ASR & LID** | **Faster-Whisper `small`** (CTranslate2 INT8, `Systran/faster-whisper-small`) + Silero VAD | **`464 MB`** cached (`model.bin` + tokenizer/vocab) | MIT (OpenAI Whisper / SYSTRAN) | **YES (Real)** | Uses `CT2_USE_EXPERIMENTAL_PACKED_GEMM=1` for AVX-512. Neutral Romanized prompt avoids Devanagari biasing. |
| **Tier 4 Cross-Modal** | **Google SigLIP** (`google/siglip-base-patch16-256-multilingual`) | **Only `36 MB` config/tokenizer cached — weights missing!** | Apache 2.0 | **NO (Fallback active 100%)** | Blocked by (1) missing weights in HF cache, and (2) `google.protobuf.runtime_version.VersionError` (`gencode 7.36.1` vs `runtime 5.29.6` between `sentencepiece==0.2.3` and `protobuf==5.29.6`). Runs 768-dim RGB/keyword cosine fallback. |
| **Fact Card LLM** | **Google Gemini** (`gemini-2.5-flash` via `.env`, default in `config.py` is `gemini-2.0-flash`) | Cloud API (`LLM_TIMEOUT_SECONDS=1.8`) | Commercial API | **Configured, degraded to offline** | Live probe hit `ServerError` (`5xx`) on 3 FastAPI calls and `ReadTimeout` (`1810.6 ms > 1800 ms`) on 1 direct call; gracefully served native-script offline template (`en`, `hi`, `te`, `ta`). |

---

## 5. What Is Genuinely Novel / Technically Interesting

1. **Evidence-Gated Cascaded CPU Architecture:** Instead of running a heavy LLM or VLM blindly on every WhatsApp forward, requests traverse progressively costlier local tiers (`PDQ+FAISS ~3–11 ms` → `AASIST-L INT8 ~93–108 ms` → `Whisper INT8 ~1.3 s` → `Cross-Modal`), reserving LLM calls strictly for structured citizen-readable translation and explanation — with zero persistent disk storage (`BytesIO` / RAM-only processing).
2. **Privacy & Telemetry Hardening:** Explicitly disables ONNX Runtime background telemetry (`ORT_DISABLE_TELEMETRY=1`), strips EXIF metadata, caps image pixel budgets (`50 MP` / `12,000 px`), rejects corrupt/spoofed magic bytes (`HTTP 400`/`415`), sanitizes error payloads (`PanicShieldError`), and handles path-traversal filenames cleanly.
3. **Unbiased Multilingual Whisper Prompting + Chunked Cross-Modal Guards:** Neutral Romanized initial prompt prevents Devanagari script bias against Tamil/Telugu (confirmed: Tamil `2/2` and Telugu `2/3` detected cleanly, though prompt leakage appeared on 1 Telugu clip), and `max_length=64` overlapping word chunking prevents silent truncation on long code-mixed WhatsApp forwards.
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

### 7.3 Suite C — Tier 3 Faster-Whisper `small` INT8 CPU

- **English Language ID (`n=10`):** **10/10 (`100.0%`)**, probability `0.732–0.994`, latency **`1,141.9–1,379.4 ms`**, accurate verbatim transcripts (e.g., `"He has already suffered a good deal of unwanted attention."`, `"It's always nice to play on center court."`).
- **Indic Language ID (`n=6`):** **4/6 (`66.7%`)**:

| File | Expected | Detected (Prob) | Latency | Observed Transcript / Quality |
| :--- | :---: | :---: | :---: | :--- |
| `hi_02.ogg` | `hi` | **`ur`** (`0.484`) | `1,202.7 ms` | `"بینی میں آتا"` *(Urdu script mismatch on short/noisy clip)* |
| `ta_02.wav` | `ta` | **`ta`** (`0.720`) | `1,578.9 ms` | `"நாலாக இரு டிவிய பிரபந்தம்"` *(phonetically close to "Naalayira Divya Prabandam")* |
| `ta_ll_00.wav` | `ta` | **`ta`** (`0.349`) | `1,924.8 ms` | `"அகத்தி ஆயிரம் காய் காய்த்தாலும் புரத்தி புரத்தியே."` *(nearly verbatim!)* |
| `te_00.wav` | `te` | **`te`** (`0.526`) | `1,303.8 ms` | `"Indian news, politics, and local events."` *(**prompt leakage bug!**)* |
| `te_01.wav` | `te` | **`kn`** (`0.481`) | **`40,566.5 ms`** | `"Aamdani Drākshalu Pūlana"` *(romanized hallucination + **40.6 s spike**)* |
| `te_02.wav` | `te` | **`te`** (`0.926`) | **`37,813.5 ms`** | `"Breeze beautiful"` *(hallucination + **37.8 s spike**)* |

- **Overall Latency (`n=16`):** `mean 6,070.03 ms`, `p50 1,300.35 ms`, `p95 38,501.71 ms`, `max 40,566.45 ms`. *(Driven purely by those 2 Telugu decoder-loop outliers; English median is ~1.25 s.)*

---

### 7.4 Suite D — Tier 4 Cross-Modal Alignment (**Actual Running Offline Fallback**)

Evaluated `CrossModalService` (`using_fallback = True`) on 12 real Wikimedia photos paired with truthful matching vs. mismatched panic captions:

| Subset | n (OOC / Match) | TP / TN / FP / FN | Accuracy | Precision | Recall | F1 | Score ROC AUC | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **English pairs** | 24 (12 / 12) | 1 / 12 / 0 / 11 | **54.17%** | 100.0% | **8.33%** | **15.38%** | **0.2083** | `2.91 ms` |
| **Indic pairs (HI/TA/TE)** | 12 (6 / 6) | 0 / 6 / 0 / 6 | **50.00%** | 0.0% | **0.00%** | **0.00%** | **0.0556** | `2.91 ms` |

- **Root cause #1 (false similarity):** The fallback maps *both* panic/urgency tokens and visual RGB-dominance buckets onto overlapping feature dimensions, producing **`cal_sim = 0.7006–0.9987`** on 10 of 12 blatantly mismatched English panic captions (e.g., Cubbon Park green trees + `"Child kidnapping gang caught near station! Curfew imposed!"` → **`cal_sim = 0.9987`**!).
- **Root cause #2 (missing Indic panic tokens):** `PANIC_KEYWORDS` in `cross_modal.py` only contains Latin/Hinglish terms, so `has_panic_keywords` returned **`False` on 6/6** native Devanagari/Tamil/Telugu panic captions.
- **Root cause #3 (real SigLIP unavailable):** Full `google/siglip-base-patch16-256-multilingual` weights are missing from cache **and** `protobuf==5.29.6` rejects `sentencepiece==0.2.3`'s generated `7.36.1` descriptor.

---

### 7.5 Suite E — Keyword Edge Cases, FastAPI Security E2E & Live Gemini Check

#### Keyword Precision & Obfuscation Comparison (`cross_modal.py` vs. `explainability.py`)

| Test Text | `cross_modal.py` Matched Keywords (Regex + ZW-Strip) | `explainability.py` `compute_pvi` (Naive Substring) | Assessment |
| :--- | :--- | :---: | :--- |
| `"A patriot visited the chariot museum and recorded in 1440p quality."` | `[]` (**Clean**) | **`25.0`** *(false hit: `riot`, `144`)* | Bug in `compute_pvi` |
| `"Old Bombay street food recipe video from 2019."` | `[]` (**Clean**) | **`25.0`** *(false hit: `bomb`)* | Bug in `compute_pvi` |
| `"Warning label printed clearly on the medicine bottle."` | `["warning"]` | `25.0` | Lexical ambiguity |
| `"The doctor discussed panic disorder symptoms calmly."` | `[]` (**Clean**) | `0.0` | Clean |
| `"c\u200burfew imposed tonight, k\u200bidnapping alert!"` | `["curfew", "kidnapping"]` (**Caught**) | **`4.0`** *(missed both!)* | Bug in `compute_pvi` |
| `"b\u00adomb blast reported! jaldi\u200b share karo!"` | `["bomb", "blast", "jaldi share karo"]` (**Caught**) | `33.0` | Partially caught |
| `"Section 1\u200b44 declared near station! danga!"` | `["danga", "144"]` (**Caught**) | `33.0` | Partially caught |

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

#### Live Gemini Check (`gemini-2.5-flash`, `LLM_TIMEOUT_SECONDS=1.8`)
- Configured: `True` (read from `.env` at runtime; `.env` never printed or committed).
- Observed: **3/3 FastAPI E2E calls** logged `Unexpected Gemini SDK error (ServerError); using offline fallback.`; **1/1 direct check** logged `ReadTimeout` at **`1,810.6 ms`** (vs. `1,800.0 ms` budget) and served the native-script Hindi fallback card cleanly (`bullets_count = 3`).

---

## 8. Measured Memory (RSS) Telemetry

| Measurement Point | `VmRSS` | `VmHWM` (Peak) | Notes |
| :--- | :---: | :---: | :--- |
| Clean Python baseline | `45.4 MB` | `45.4 MB` | Fresh interpreter |
| After importing `backend.app.main` | `420.8 MB` | `420.8 MB` | Includes numpy/scipy/torch/onnx/faiss imports |
| **Clean single-server cold startup** (after FastAPI `lifespan`) | **`807.7 MB` (`0.79 GiB`)** | **`987.6 MB` (`0.96 GiB`)** | Single instance of PDQ + AASIST-L + Whisper `small` INT8 + CrossModal fallback |
| **Live running `uvicorn` (PID `175031`, after real browser requests)** | **`1,084.0 MB` (`1.06 GiB`)** | **`1,084.0 MB` (`1.06 GiB`)** | **Within `< 1.2 GiB` target** *(without full SigLIP weights loaded)* |
| Incremental standalone breakdown | PDQ+FAISS `419.4 MB` → +AASIST-L `432.1 MB` (**`+12.7 MB`**) → +Whisper `708.9 MB` (`972.5 MB` peak) → +CrossModal fallback `773.7 MB` | — | Note: loading real SigLIP weights (~`1.5 GB`) would push RSS well above `1.2 GiB` unless quantized to ONNX INT8! |

---

## 9. Verification Record (Automated Tests, Build & Live Browser)

- **Automated Test Suite (`pytest`):**
  - Full Phase 1–5 suite prior to final targeted dropzone/ROC-label polish: **`152 passed`** (`147` backend + `5` initial Phase 5 tests).
  - Updated Phase 5 suite (`tests/test_frontend_and_charts.py`): **`7 passed`** (regenerates & byte-compares all 3 PNGs in `docs/figures/` & `frontend/public/figures/`, pure-NumPy ROC edge cases, zero TS/Tailwind/Streamlit check, Vite production build, `badgeCanvas.js` wrapping/truncation checks, dynamic ROC subtitle branch tests, and `esbuild`-transformed `LiveCheckerPage.jsx` dropzone recursion/re-upload tests).
- **Static Checks:** `mypy --explicit-package-bases --ignore-missing-imports backend tests tools` → **`0 errors` (33 files)**; `ruff check tools/generate_viva_charts.py tests/test_frontend_and_charts.py` → **`All checks passed!`**.
- **Production Build:** `cd frontend && npm run build` → **`dist/assets/index-CRHq2Dk9.js` `227.30 kB` (`gzip 73.60 kB`), CSS `23.27 kB`**, built in **`551 ms`**.
- **Live Browser Verification (`http://127.0.0.1:5173` → `127.0.0.1:8000`):**
  - **0 JavaScript console errors**, **0 unexpected network failures** across `/`, `/forensics`, `/explorer`, and `/telemetry`.
  - Verified live green `"Backend Online"` pill, dropzone safety (no click recursion), real `debunk_1.jpg` analysis + `600×300` PNG seal download (`201,762` bytes), real `voice_clone_1.wav` analysis + Web Audio waveform `<canvas>` (`RMS 0.2236`, `Peak 0.352`, `4.00s · 48kHz`, `AASIST-L 198.4 ms`), `GET /api/v1/debunks` corpus search/filter + `"Load in Live Checker"`, corrupt `edge_corrupt.jpg` inline HTTP `400` error card, and all 3 embedded `/figures/*.png` charts (`HTTP 200`).
  - Two minor UI bugs caught during browser testing and fixed immediately: literal `&check;&check;` → `✓✓` in `WhatsAppBubble.jsx`, and clearing stale `analysis` state inside `setSelectedFile` in `App.jsx`. Re-verified cleanly in browser (`Just now ✓✓`, no stale verdict on **Clear File** or HTTP `400`).

---

## 10. Prioritized Remediation Roadmap (To Make It Production-Ready)

1. **Fix `compute_pvi` in `backend/app/services/explainability.py`:** Reuse `cross_modal.py`'s Unicode word-boundary regexes + zero-width obfuscation stripping, and add native Devanagari/Tamil/Telugu panic terms (quick 1-file fix eliminating `"patriot"`/`"Bombay"`/`"1440p"` false positives and `\u200b` evasion).
2. **Enable Real Multilingual SigLIP (ONNX INT8):** Resolve `protobuf` / `sentencepiece` version mismatch (upgrade `protobuf` or use fast tokenizer / ONNX export), download full weights (or export INT8 ONNX to fit RAM budget), and replace the RGB-color cosine fallback.
3. **Retrain / Replace Audio Anti-Spoofing Backbone for India & Web Audio:** Fine-tune or swap to a multi-lingual, multi-rate, noise-augmented checkpoint (e.g., ASVspoof 5 + Indic speech bonafide + Opus/mobile-mic augmentation) to eliminate the **100% false-positive rate on bonafide Indic voices** and **44.1 kHz domain shift**.
4. **Harden Faster-Whisper for Indic Audio:** Add `condition_on_previous_text=False`, explicit decode timeout / `max_new_tokens` cap, and remove/suppress prompt-leakage echoes (`te_00.wav` returning the initial prompt verbatim, `te_01/02` taking `38–41 s`).
5. **Add Crop- & Mirror-Resistant Visual Retrieval:** Complement Meta PDQ with multi-crop querying or quantized neural image embeddings (e.g., CLIP/SigLIP/DINOv2 INT8 in FAISS) to fix the `0%` recall@30 on 5–20% crops, screenshot borders, and flips.
6. **Tune Live LLM Timeout:** Raise `LLM_TIMEOUT_SECONDS` (e.g., `4.0–5.0 s`) or add circuit-breaking so `gemini-2.5-flash` succeeds reliably instead of timing out at `1.8 s`.

---

## 11. Exact Demo & Reproduction Commands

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
