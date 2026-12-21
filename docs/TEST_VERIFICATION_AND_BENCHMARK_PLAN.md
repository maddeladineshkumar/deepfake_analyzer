# Test Verification & Benchmark Plan

**Project:** Regional-Language Deepfake, Voice-Clone & Out-of-Context WhatsApp Panic Shield  
**Hardware Baseline:** AMD Ryzen 9 8945HS (Zen 4 AVX-512, 14.0 GiB RAM, Zero Discrete GPU)  

---

## 1. Automated Test Suites

| Test Suite | File Location | Target Functionality | Pass Criteria |
| :--- | :--- | :--- | :--- |
| **Media Preprocessing** | `tests/test_preprocessor.py` | MP4 demuxing, Opus decoding, `/dev/shm` unlinking | 16kHz mono WAV produced; zero lingering files in `/dev/shm` |
| **Perceptual Matcher** | `tests/test_perceptual_hash.py` | PDQ 256-bit + FAISS `IndexBinaryFlat` | Matching distance $\tau \le 30$; rejection of random images $> 100$ |
| **Audio Spoof Classifier**| `tests/test_audio_classifier.py`| AASIST-L logit calibration & VAD pre-filter | Correct classification: natural speech $< 0.25$, synthetic clone $> 0.75$ |
| **Indic ASR Engine** | `tests/test_asr_service.py` | Indic language identification & translation | WER $< 25\%$ on clean audio; silent audio handled with 0.0 confidence |
| **Cross-Modal Grounding** | `tests/test_cross_modal.py` | SigLIP vision-text alignment | Calibrated probability $P_{\text{match}} < 0.25$ triggers out-of-context flag |
| **Fact Card Synthesis** | `tests/test_explainability.py` | Gemini 2.0 Flash JSON validation | Output strictly matches `VernacularFactCard` Pydantic schema |

---

## 2. Latency & Resource SLAs on AMD Ryzen 9 8945HS

- Total Pipeline Latency (Audio Forward $\le 30$s): **$\le 2.2$ seconds**
- Total Pipeline Latency (Video Forward $\le 45$s): **$\le 2.5$ seconds**
- Peak RAM Usage: **$< 1.2$ GiB**
- Zero Disk Leakage: `find /dev/shm -name "panic_shield_*" | wc -l == 0`
