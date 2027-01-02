# SignalTrace
![In Development](https://img.shields.io/badge/status-In%20Development-9A4D00?style=for-the-badge)

**Multimodal media verification for forwarded photos, videos and voice notes.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB) ![FastAPI](https://img.shields.io/badge/API-FastAPI-00796B) ![React 18](https://img.shields.io/badge/React-18-166088) ![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-574B90)

> [!IMPORTANT]
> **SignalTrace is under active development.** Model evaluation, reliability testing and feature development are ongoing. The prototype can miss synthetic speech and flag genuine recordings. Treat every result as evidence for human review. It is unsuitable for production decisions or accusations.

[Walkthrough](#application-walkthrough) · [Architecture](#system-architecture) · [Evaluation](#evaluation-and-results) · [Run locally](#getting-started) · [Roadmap](#roadmap)

![Analyzer with media upload, optional caption, language selector and forwarding control](docs/screenshots/upload.jpg)

*SignalTrace Analyzer · Upload a forward, add context and choose a report language.*

## Project overview

A flood photo can be genuine and still mislead when someone shares it as news from another city. A voice note can sound unfamiliar after compression. By the time either reaches a group chat, the sender may have lost the original source, date and surrounding conversation.

SignalTrace lets a reviewer ask three separate questions. **Have we seen these pixels before? Does the caption fit the scene? Does the audio contain patterns associated with synthetic speech?** A video can provide evidence for all three. Transcribing speech also lets the system compare what someone says with what the frames show, even when the forward has no written caption.

The distinction matters across languages. A reviewer can read a Hindi explanation while inspecting an English caption. The quality of transcription, keyword matching and acoustic classification can vary independently.

## Core capabilities

| Capability | Available today | Scope |
|---|---|---|
| Media intake | Upload JPG, JPEG, PNG, WebP, MP4, WAV, OGG or MP3 with an optional caption and forwarding flag | Implemented · 50 MiB API limit by default |
| Visual retrieval | Search image and video frame fingerprints against an indexed reference set | Implemented · local fixtures only by default |
| Voice notes | Inspect waveform, energy, duration and synthetic speech score | Dashboard implemented · classification experimental |
| Transcription | Detect speech, infer language and transcribe locally with cached Whisper weights | Implemented · accuracy varies |
| Caption consistency | Compare visuals with a caption, speech transcript or both | Experimental · urgency rules affect the warning |
| Video analysis | Sample frames and analyze the audio track when available | Partial · no face-swap or lip-sync detector |
| Evidence review | Explore matches, comparison scores and localized report cards | Implemented · interface localization is partial |

## Application walkthrough

We captured all five views in SignalTrace against the local API using [generated test fixtures](tools/mock_benchmark_dataset_generator.py). The Analyzer’s **Try a sample** reports are separate, predefined demonstrations. The mock reference records and source links below do not document real events.

| 1 · Find a visual match | 2 · Compare the caption |
|---|---|
| [![Forensic Lab showing a zero-bit match](docs/screenshots/imagelab.jpg)](docs/screenshots/imagelab.jpg) | [![Explorer comparing geometric shapes with the supplied caption](docs/screenshots/context.jpg)](docs/screenshots/context.jpg) |
| Upload `debunk_1.jpg`. The same image exists in the fixture index, so the distance is zero. | Enter “Colorful geometric shapes” and open **Explorer → Compare context**. The caption fits the drawing. |
| **3 · Read the report** | **4 · Inspect audio separately** |
| [![Hindi explanation within the English report interface](docs/screenshots/image.jpg)](docs/screenshots/image.jpg) | [![Forensic Lab waveform and classification for a generated tone](docs/screenshots/audiolab.jpg)](docs/screenshots/audiolab.jpg) |
| Selecting Hindi produces Hindi evidence bullets. The reference match takes precedence over the aligned caption, illustrating how strongly the index influences the report. | Upload `voice_clone_1.wav`. This fixture contains generated tones and noise. Its high score illustrates why a confident display cannot establish voice cloning. |

## How it works

1. **Decode and normalize.** [Preprocessing](backend/app/services/preprocessor.py) checks media limits, corrects image orientation, scales visual inputs to a maximum side of 512 pixels and prepares mono 16 kHz audio. MP4 processing samples frames so the visual pipeline can reuse the image analysis code.
2. **Look for reused imagery.** The [matcher](backend/app/services/perceptual_matcher.py) turns each frame into a 256-bit PDQ fingerprint. FAISS searches a binary index by counting differing bits. The default match limit is 30 bits. The index comes from a manifest and does not automatically remember every upload or search the web.
3. **Run two audio tasks concurrently.** The [AASIST-L classifier](backend/app/services/audio_classifier.py) checks silence and duration, conditions audio into 64,600-sample windows and retains the highest spoof score. In parallel, [faster-whisper](backend/app/services/asr_service.py) uses speech activity filtering and the multilingual small model to produce text. The transcript feeds the context check. The classifier operates on the waveform alone.
4. **Compare meaning.** [Multilingual SigLIP](backend/app/services/cross_modal.py) encodes frames and text into vectors. The service pools visual features, takes the strongest cosine match across text chunks and rescales it. The default mismatch warning requires **both** similarity below 0.45 and a recognized panic keyword. A calm but false caption can pass.
5. **Assemble evidence.** [Decision rules](backend/app/services/explainability.py) prioritize a reference match, then a spoof score above 0.75, then a context warning. Urgency terms and forwarding metadata contribute to the Panic Virality Index. The displayed confidence and authenticity scores are heuristics. Local templates or optional Gemini generation explain a decision already made by the backend.

## System architecture

```mermaid
flowchart TD
    UI["React Analyzer"] -->|Multipart upload| API["FastAPI · POST /api/v1/analyze"]
    API --> Decode["PyAV and Pillow"]
    Decode --> Frames["Image or sampled frames"]
    Decode --> Audio["Mono audio at 16 kHz"]
    Frames --> PDQ["PDQ fingerprints"]
    Manifest["Local reference manifest"] --> Index["FAISS binary index"]
    PDQ --> Index
    Audio --> Classifier["AASIST-L · ONNX Runtime"]
    Audio --> ASR["Whisper small · CTranslate2"]
    API -->|Caption| Text["Caption and transcript"]
    ASR --> Text
    Text --> Align["SigLIP alignment and keyword check"]
    Frames --> Align
    Index --> Rules["Evidence scores and ordered decision rules"]
    Classifier --> Rules
    Align --> Rules
    Text --> Rules
    API -->|Forwarding flag| Rules
    Rules --> Card["Localized templates or optional Gemini"]
    Card --> Response["Analysis response"]
    Rules --> Response
    Response --> Views["Report · Forensic Lab · Explorer"]
```

Branches run only when their inputs exist. The API performs visual lookup before launching the parallel audio tasks. **GET** `/api/v1/debunks` supplies the Explorer library. **GET** `/health` checks service availability and cannot establish model readiness.

## Technology stack

| Category | Technology | Purpose |
|---|---|---|
| Interface | React 18, React Router, Vite, Lucide | Uploads, report navigation and evidence views |
| API | Python 3.12, FastAPI, Pydantic, Uvicorn | Multipart requests, response schemas and inference orchestration |
| Media | PyAV, Pillow, SoundFile, NumPy, SciPy | Decode, resize, resample and condition media |
| Speech | AASIST-L, ONNX Runtime, faster-whisper, CTranslate2 | CPU anti-spoofing and transcription |
| Vision | PDQ, FAISS CPU, SigLIP, Transformers, PyTorch | Near-copy retrieval and image–text comparison |
| Reporting and tests | Local templates, optional Gemini, pytest, HTTPX | Explanations and API verification |

## Language support

| Language | Interface and report | Whisper transcription | Synthetic speech | Semantic analysis |
|---|---|---|---|---|
| English | English controls and card | `en` | Shared AASIST-L | Multilingual SigLIP + English cues |
| Hindi | English controls, Hindi card | `hi` | Shared AASIST-L | Same model + Hindi and Hinglish cues |
| Telugu | English controls, Telugu card | `te` | Shared AASIST-L | Same model + Telugu cues |
| Tamil | English controls, Tamil card | `ta` | Shared AASIST-L | Same model + Tamil cues |

The report selector also supplies a transcription hint. **Auto-detect** uses detected speech language and defaults to English when no speech language is available. Whisper accepts additional languages, while [report templates](backend/app/services/explainability.py) cover these four. [Keyword lists](backend/app/services/_text_utils.py) have limited coverage. The project has no established four-language parity result for transcription or caption matching.

## Evaluation and results

### Compression changed 23 of 160 audio decisions

The [four-language field study](docs/ACCURACY_FIELD_STUDY.md) tested the bundled ONNX detector at a fixed cutoff above 0.75. Each language contributed 20 human and 20 text-to-speech clips from the public IndicTTS Challenge training split. Each clip was scored after decoding and again after simulated 12 kb/s Opus VoIP compression.

| Language | Fakes caught / 20 | Humans flagged / 20 | Decoded accuracy | Opus accuracy | Decisions changed / 40 |
|---|---:|---:|---:|---:|---:|
| English | 17 | 18 | 47.5% | 47.5% | 4 |
| Hindi | 1 | 3 | 45% | 47.5% | 13 |
| Telugu | 18 | 20 | 45% | 50% | 2 |
| Tamil | 13 | 19 | 35% | 45% | 4 |

The first two count columns describe decoded audio. Across languages the detector caught **49 of 80 synthetic clips** and flagged **60 of 80 genuine clips**. From those counts, synthetic-class precision was **45.0%**, recall **61.3%** and F1 **51.9%**. Overall accuracy was 43.1% decoded and 47.5% after Opus. Every compressed Telugu clip was flagged.

These are small, balanced samples with uncertain speaker independence. The codec simulation does not measure actual WhatsApp delivery. In particular, catching most Telugu fakes offers little reassurance when every genuine Telugu clip also triggers a warning.

### Mixed speech in the experimental voice ensemble

The [Stage 4F audit](docs/stage4f/RESULTS.md) found that the research ensemble detected **106 of 156** synthetic English foreground clips but only **6 of 156** after mixing. Its 97.62% mean balanced accuracy on four-language transmission simulations did not carry over to mixed calls. The bundled ONNX detector above is a separate model.

### Image retrieval and research checkpoints

- **Copy retrieval.** In [two COCO panels](docs/ACCURACY_FIELD_STUDY.md#image-matching-on-unseen-photos), each with 50 known and 50 unknown originals, PDQ recovered 50/400 positive queries and raised 0/400 false alerts per panel. It recovered JPEG-only copies and missed the other transformations. An [experimental SIFT and geometry comparison](tools/accuracy_retrieval.py) recovered 395/400 and 400/400, with six and zero false alerts respectively. Variants share originals. The API still uses PDQ.
- **Training experiments.** Across three seeds, the [Stage 0.5 silence augmentation runs](docs/stage05/RESULTS.md) averaged 53.3% fake recall on Eval40 and 15.6% on a separate 30-clip modern set at validation-selected thresholds. These research checkpoints have not replaced the bundled model.
- **Caption alignment.** The [SigLIP evaluator](tools/eval_siglip_real.py) compares matching and mismatched prompts against photos. A curated prompt check cannot establish real-world claim accuracy. The [benchmark manifest](tests/benchmark_data/manifest.json) primarily exercises integration and rule behavior.

## Technical challenges

| Challenge | Implemented response | Remaining risk |
|---|---|---|
| Compressed or short recordings | Silence guards, resampling, fixed windows and paired codec tests | A single anomalous window can dominate the score |
| Language and speaker variation | Per-language evaluation and ASR hints | Shared thresholds produce different false alarm and miss rates |
| Crops, overlays and resizing | Resize inputs and measure fingerprint distance | Heavy edits break retrieval and similar scenes can be confused |
| Plausible captions | Compare pooled frames with text and inspect urgency cues | Scores cannot verify dates, locations or identities |
| CPU and memory constraints | Quantized audio inference, bounded concurrency and locally cached weights | Latency depends on hardware and load. Fallbacks can look like model outputs |

## Current development status

| Status | Scope |
|---|---|
| **Implemented** | Local upload and API flow, preprocessing, reference lookup, transcription, evidence views and four report languages |
| **Experimental** | Synthetic speech scores, caption mismatch decisions, aggregate risk labels and research checkpoints |
| **In development** | Model evaluation, compression robustness, multilingual reliability testing and evidence presentation |
| **Planned** | Independent validation, stronger copy retrieval and criteria for withholding uncertain classifications |

## Getting started

Use Linux x86-64, Python 3.12, [uv](https://github.com/astral-sh/uv), Node.js 22 or newer and npm. The documented path runs on CPU. Allow network access for package installation and the initial model downloads. Run backend commands from the repository root so relative model and manifest paths resolve.

### 1. Install the backend

```bash
git clone https://github.com/maddeladineshkumar/deepfake_analyzer.git
cd deepfake_analyzer
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r backend/requirements.txt
```

No API key is required for local report templates. Leave `GEMINI_API_KEY` unset for local-only reporting. Setting it in the backend environment enables optional external explanation generation. Keep credentials out of frontend code and version control.

### 2. Prepare and check the models

The [AASIST-L ONNX file](backend/app/models/aasist_l_int8.onnx) is tracked. The API loads Whisper and SigLIP from the local cache. Populate it once under the same account that will run Uvicorn.

```bash
python - <<'PY'
from faster_whisper.utils import download_model
from huggingface_hub import snapshot_download

download_model("small")
snapshot_download("google/siglip-base-patch16-256-multilingual",
                  allow_patterns=["*.json", "*.model", "model.safetensors"])
PY
```

Check the same service configuration the API uses before starting the server.

```bash
python - <<'PY'
from backend.app.api.v1.analyze import _build_services

services = _build_services()
for name in ("audio_classifier", "asr_service", "cross_modal_service"):
    print(name, "using fallback =", getattr(services, name).using_fallback)
PY
```

Expect three `False` values. A `True` can mean an acoustic heuristic, placeholder transcription or a local feature comparison has replaced model inference. Check startup logs, weights and cache paths before interpreting results.

### 3. Start both services

In the activated terminal, start the API and wait for startup to complete.

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal at the repository root, start Vite.

```bash
cd frontend
npm ci
npm run dev
```

Open [Analyzer](http://localhost:5173/) or [FastAPI’s interactive docs](http://127.0.0.1:8000/docs). Vite proxies `/api` and `/health` to port 8000. For backend development, add `--reload` to Uvicorn and allow time for models to reload.

### 4. Exercise the API and run tests

From the repository root with the virtual environment active, reproduce the image walkthrough.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/api/v1/analyze \
  -F file=@tests/benchmark_data/images/debunk_1.jpg \
  -F 'caption=Colorful geometric shapes' \
  -F target_language=hi -F is_forwarded=false | python -m json.tool
```

Run focused checks, the full test suite or the frontend build as needed.

```bash
python -m pytest -q tests/test_preprocessor.py tests/test_perceptual_matcher.py tests/test_audio_classifier.py
python -m pytest -q
npm --prefix frontend run build
```

Latency assertions depend on machine load. For separate research runs, see the [evaluation data notes](eval_data/README.md) and [Stage 0.5 training guide](tools/README_stage05.md). Research datasets and notebook dependencies are separate from the local application setup.

## Project structure

| Path | Responsibility |
|---|---|
| [frontend/src/pages](frontend/src/pages) | Analyzer, Forensic Lab, Explorer and telemetry guide |
| [frontend/src/services/api.js](frontend/src/services/api.js) | HTTP requests, failures and demo samples |
| [backend/app/api/v1/analyze.py](backend/app/api/v1/analyze.py) | Service initialization, request orchestration and corpus endpoints |
| [backend/app/services](backend/app/services) | Media decoding, inference, retrieval, language rules and explanations |
| [backend/app/schemas](backend/app/schemas) · [config.py](backend/app/config.py) | Typed results, resource limits and thresholds |
| [tests](tests) | Unit tests, pipeline checks and benchmark fixtures |
| [tools](tools) | Evaluation probes, training notebooks, model export and dataset preparation |
| [docs](docs) | Architecture reviews, field studies, research plans and screenshots |

For historical context, see the [project report](FINAL_PROJECT_REPORT.md) and [architecture blueprint](PRD_AND_ARCHITECTURE_MASTER_BLUEPRINT.md). Earlier plans and names may differ from the running code.

## Limitations and responsible use

- **Verify the source independently.** Visual similarity can reveal reuse. It cannot establish whether the current claim is misleading. Check original publication dates, locations and corroborating reports.
- **Do not infer identity or deception from a score.** Synthetic speech scores can be wrong in either direction. Even a reassuring label cannot authenticate a recording. Confirm important requests through a trusted channel.
- **Protect private media.** Use consented or generated samples. Uploads reach the configured backend. Optional Gemini reporting can send evidence metadata and up to 1,500 characters of caption and transcript text externally. Review reports before sharing.

## Roadmap

- [ ] Evaluate paired original and received voice notes across languages, speakers, codecs and unseen generators.
- [ ] Compare multilingual speech models with the CPU baseline and define when the system should withhold a classification.
- [ ] Test geometrically verified image retrieval on cropped, mirrored and overlaid copies alongside visually similar negatives.
- [ ] Evaluate native-language captions that change only a date, person or location, including calm false claims and urgent true ones.
- [ ] Make model availability and uncertainty visible alongside each result.

See the [accuracy research](docs/ACCURACY_RESEARCH.md), [next experiment](docs/stage05/RESEARCH_PLAN.md) and [release criteria](docs/stage05/SECURITY.md).

## Author

**M. Dinesh Kumar**<br>
B.Tech in Artificial Intelligence and Data Science<br>
Amrita Vishwa Vidyapeetham

[GitHub](https://github.com/maddeladineshkumar) · [LinkedIn](https://www.linkedin.com/in/maddeladineshkumar/)
