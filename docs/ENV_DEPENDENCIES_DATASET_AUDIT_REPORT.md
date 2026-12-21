# Environment, Dependencies & Benchmark Dataset Audit Report

**Audit Target:** `backend/requirements.txt`, `tools/mock_benchmark_dataset_generator.py`, `tools/export_aasist_onnx.py`, and `tests/benchmark_data/manifest.json`  
**Auditor:** `env_auditor`  
**System Profile:** Linux x86_64, Python 3.12.16, AMD Zen 4 architecture with AVX-512 VNNI support  

---

## 1. Package Dependencies Audit (`backend/requirements.txt`)

### Resolution Verification
- Executed `pip install --dry-run -r backend/requirements.txt` under Python 3.12.16.
- **Result:** Successfully resolved all 31 pinned packages and their subdependencies with zero version conflicts (exit code 0).
- Key resolved packages include:
  - `fastapi==0.115.8`, `uvicorn[standard]==0.34.0`, `pydantic==2.14.4`, `pydantic-settings==2.7.1`
  - `faster-whisper==1.2.1`, `ctranslate2==4.9.1`, `webrtcvad-wheels==2.0.14`
  - `onnxruntime==1.32.0`, `faiss-cpu==1.16.0`, `pdqhash==0.2.8`, `imagehash==4.3.2`, `pyacoustid==1.3.1`
  - `torch==2.5.1+cpu` (via PyTorch CPU wheel index), `transformers==4.48.3`, `tokenizers==0.21.0`, `sentencepiece==0.2.3`
  - `Pillow==11.1.0`, `numpy==2.2.3`, `scipy==1.15.2`, `soundfile==0.13.1`, `av==14.0.1`
  - `google-genai==3.6.1`, `openai==1.63.2`
  - `matplotlib==3.10.0`, `seaborn==0.13.2`, `pytest==8.3.4`, `pytest-asyncio==0.25.3` (React HTML/CSS/JS frontend lives separately in `frontend/`)

### Finding & Fix: Missing ONNX Schema Requirement
- **Issue:** `tools/export_aasist_onnx.py` attempts dynamic INT8 quantization via `onnxruntime.quantization.quantize_dynamic`, which directly imports the `onnx` package. While `onnxruntime` was pinned, `onnx` was absent from `backend/requirements.txt`. Without `onnx`, execution fell back to FP32 export.
- **Fix Applied:** Added `onnx==1.17.0` to `backend/requirements.txt` under Neural Runtime. Validated that `onnx==1.17.0` cleanly resolves with all other dependencies.

---

## 2. Model Exporter Script Audit (`tools/export_aasist_onnx.py`)

### Architecture & Numerical Validity
- **Model Stub:** `AASISTLStub` implements SincNet `Conv1d(1, 70, kernel_size=128)` + `MaxPool1d(kernel_size=323, stride=323)` mapping `(1, 64600)` raw 16kHz audio waveforms to 2 output logits: `[logit_spoof, logit_bonafide]`.
- **Logit Convention Alignment:** Index 0 represents Spoof, Index 1 represents Bonafide. This is directly aligned with the classifier's formula $\sigma(\text{logit}_0 - \text{logit}_1)$ tested in Phase 2.

### Finding & Fix: CLI Argument Discrepancy
- **Issue:** `docs/ENVIRONMENT_AND_HARDWARE_SETUP.md` (lines 50–55) documents running:
  ```bash
  python tools/export_aasist_onnx.py \
    --checkpoint SpeechAntiSpoofingBenchmarks/AASIST-L \
    --output backend/app/models/aasist_l_int8.onnx \
    --sample_rate 16000 \
    --samples 64600 \
    --opset 17
  ```
  However, `tools/export_aasist_onnx.py`'s `argparse` configuration only defined `--output`, `--samples`, and `--opset`. Executing the documented command caused `argparse` to crash with `unrecognized arguments: --checkpoint ... --sample_rate 16000`.
- **Fix Applied:** Updated `tools/export_aasist_onnx.py` to accept `--checkpoint` (default: `"SpeechAntiSpoofingBenchmarks/AASIST-L"`) and `--sample_rate` / `--sample-rate` (default: `16000`).

---

## 3. Mock Benchmark Dataset Generator & Manifest Audit

### Coverage & Schema Verification
- **Total Samples:** 50 items strictly following the Pydantic schema in `tests/benchmark_data/manifest.json`.
- **Class Breakdown:**
  1. **15 Known Debunks (`sample_01`–`sample_15`):** `KNOWN_DEBUNK`, `MISLEADING_OUT_OF_CONTEXT`. Includes full metadata (`factcheck_source: "AltNews"`, `original_date`, `debunk_url`).
  2. **10 Out-of-Context Cheapfakes (`sample_16`–`sample_25`):** `OUT_OF_CONTEXT_CHEAPFAKE`, `MISLEADING_OUT_OF_CONTEXT`. Emergency bomb/disaster captions paired with synthetic mock images.
  3. **10 Synthetic Voice Clones (`sample_26`–`sample_35`):** `SYNTHETIC_VOICE`, `SYNTHETIC_DEEPFAKE`. Audio generated with high-frequency 440/880Hz harmonic artifacts simulating phase discontinuities.
  4. **10 Authentic Controls (`sample_36`–`sample_45`):**
     - 5 Audio (`sample_36`–`sample_40`): Natural voice harmonic envelope, `VERIFIED_AUTHENTIC`.
     - 5 Images (`sample_41`–`sample_45`): Natural community scene mock images, `VERIFIED_AUTHENTIC`.
  5. **5 Rigorous Edge Cases (`sample_46`–`sample_50`):**
     - `EDGE_SILENT_VIDEO` (`sample_46`): 2-second H.264 MP4 (`edge_silent_cctv.mp4`) with zero audio streams. Verified via `ffprobe`. Verdict: `VERIFIED_AUTHENTIC`.
     - `EDGE_CORRUPT_IMAGE` (`sample_47`): Truncated binary JFIF header (`edge_corrupt.jpg`). Verified triggering `PIL.UnidentifiedImageError` on `.load()`. Verdict: `UNVERIFIED_RUMOR`.
     - `EDGE_ULTRA_SHORT_AUDIO` (`sample_48`): 0.3s audio (`edge_short_audio.wav`, 4800 samples < 0.5s threshold). Verdict: `VERIFIED_AUTHENTIC`.
     - `EDGE_SILENT_AUDIO` (`sample_49`): 3.0s zero-amplitude audio (`edge_silent_audio.wav`, max amplitude 0.0, RMS 0.0). Verdict: `VERIFIED_AUTHENTIC`.
     - `EDGE_LONG_CODEMIXED_TEXT` (`sample_50`): 106-word Hinglish emergency forward (> 100 words requirement verified). Verdict: `UNVERIFIED_RUMOR`.

### Finding & Fix: Orphan Media Files & Directory Cleanup
- **Issue:** An earlier run left 15 unreferenced orphan files on disk (5 images `debunk_16.jpg`–`debunk_20.jpg` and 10 audio files `voice_clone_21.wav`–`voice_clone_30.wav`), which could corrupt glob-based evaluation counts. In addition, `sample_50`'s caption was previously only 51 words despite the comment stating `> 100 words`.
- **Fix Applied:**
  1. Updated `tools/mock_benchmark_dataset_generator.py` to automatically purge stale files from `tests/benchmark_data/{audio,images,videos}` before regenerating.
  2. Expanded `sample_50` Hinglish caption to 106 words.
  3. Re-ran generator and verified:
     - 50 manifest entries.
     - Exactly 49 media files on disk (sample 50 is text-only).
     - **0 missing referenced files.**
     - **0 orphan unreferenced files.**

---

## 4. Summary & Readiness Verdict

| Audit Component | Status | Fixes Applied |
|---|---|---|
| `backend/requirements.txt` | **READY** | Added `onnx==1.17.0`; validated zero-conflict pip resolution |
| `tools/export_aasist_onnx.py` | **READY** | Added missing `--checkpoint` & `--sample_rate` CLI flags |
| `tools/mock_benchmark_dataset_generator.py` | **READY** | Added directory cleanup; expanded `sample_50` text to >100 words |
| `tests/benchmark_data/manifest.json` | **READY** | 50 balanced samples; 100% path & schema alignment |

All dependencies, scripts, and mock benchmark datasets are verified and ready for execution.
