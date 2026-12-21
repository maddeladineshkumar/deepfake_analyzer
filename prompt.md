# WhatsApp Panic Shield: Dual-Agent Implementation & Adversarial Testing Playbook

This document contains production-grade, copy-paste prompts for building and rigorously auditing the **Regional-Language Deepfake, Voice-Clone & Out-of-Context WhatsApp Panic Shield**.

### Hardware & Operational Environment
- **Platform:** Linux x86_64, Kernel 6.x+, AMD Ryzen 9 8945HS (Zen 4, 8 cores / 16 threads, AVX-512 VNNI, 14.0 GiB RAM, integrated Radeon 780M graphics, zero discrete NVIDIA GPU).
- **Runtime:** Python 3.12.16 (CPython, CPU-bound execution, `/dev/shm` in-memory temporary storage).
- **Concurrency & Resource Limits:** Peak RSS $\le 1.2\text{ GiB}$, inference semaphore $\le 3$ concurrent workers, end-to-end latency SLA $< 2.2\text{s}$.
- **LLM Reasoning & Orchestration:** Gemini 2.0 / 3.8 Flash (Primary) with automatic fallback to DeepSeek V4 / V4.1 Flash (`deepseek-chat`) via OpenAI-compatible endpoints, plus deterministic offline vernacular templating.

### The Two-Agent Workflow Protocol
- **Agent 1 (Lead Developer Agent):** Implements production code strictly adhering to architectural contracts, exact Pydantic v2 schemas, complete type signatures, explicit error handling, and zero pseudo-code so code works cleanly on the first try.
- **Agent 2 (Adversarial QA & Code Auditor Agent):** Conducts line-by-line static code audits, hunts for discrepancies against the PRD and benchmark schemas, probes edge-case vulnerabilities, and executes complete `pytest` test suites against corner cases.
- **Strict Progression Gate:** The Developer Agent cannot proceed to the next phase until the QA & Auditor Agent issues a formal **"AUDIT PASSED: ZERO DISCREPANCIES"** sign-off.

---

## Phase 1: Environment Setup, Error Hierarchy & In-Memory Media Preprocessing

### Development Prompt (Agent 1: Developer)
```markdown
You are the Lead Backend Developer building Phase 1 of the "WhatsApp Panic Shield" (Regional-Language Deepfake & Out-of-Context Detection Engine).

HARDWARE & OPERATIONAL CONTEXT:
- Target Machine: Linux x86_64, AMD Ryzen 9 8945HS (Zen 4, AVX-512 VNNI, 14.0 GiB RAM, zero discrete GPU).
- Python Version: 3.12.16.
- Constraints: Peak RAM < 1.2 GB, zero persistent disk I/O (NFR-03: WhatsApp privacy compliance).
- Dependencies: fastapi==0.115.8, pydantic==2.14.4, av==14.0.1 (PyAV), Pillow==11.1.0, soundfile==0.13.1, numpy==2.2.3.

FILES TO IMPLEMENT:
1. `backend/app/core/errors.py` (Typed domain exception hierarchy with HTTP status codes)
2. `backend/app/schemas/preprocessor.py` (Pydantic v2 schemas)
3. `backend/app/services/preprocessor.py` (PyAV and Pillow in-memory normalization engine)

REQUIREMENTS & ARCHITECTURAL CONTRACTS:

1. Typed Domain Exception Hierarchy (`backend/app/core/errors.py`):
   Define a unified base exception and typed subclasses with default HTTP status codes:
```python
class PanicShieldError(Exception):
    """Base exception for all WhatsApp Panic Shield errors."""
    def __init__(self, message: str, detail: str = "", status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.status_code = status_code

class InvalidMediaError(PanicShieldError):
    """Raised when media is corrupt, empty, truncated, or unreadable."""
    def __init__(self, message: str = "Invalid or corrupt media payload", detail: str = ""):
        super().__init__(message=message, detail=detail, status_code=400)

class UnsupportedFormatError(PanicShieldError):
    """Raised when media format/container is unsupported."""
    def __init__(self, message: str = "Unsupported media format", detail: str = ""):
        super().__init__(message=message, detail=detail, status_code=415)

class MediaProcessingTimeoutError(PanicShieldError):
    """Raised when media decoding exceeds processing SLA."""
    def __init__(self, message: str = "Media decoding timed out", detail: str = ""):
        super().__init__(message=message, detail=detail, status_code=504)

class AudioExtractionError(PanicShieldError):
    """Raised when audio stream extraction or resampling fails."""
    def __init__(self, message: str = "Failed to extract or normalize audio stream", detail: str = ""):
        super().__init__(message=message, detail=detail, status_code=422)
```

2. Strict Output Data Contract (`backend/app/schemas/preprocessor.py`):
```python
from typing import Literal, Optional, List
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from PIL import Image

class PreprocessedMedia(BaseModel):
    media_type: Literal["video", "audio", "image"]
    has_audio: bool
    has_visual: bool
    duration_seconds: float = Field(default=0.0, ge=0.0)
    audio_pcm_bytes: Optional[bytes] = None
    audio_samples_16k: Optional[np.ndarray] = None
    keyframes: List[Image.Image] = Field(default_factory=list)
    client_language: Optional[str] = "auto"
    original_filename: str = ""
    file_size_bytes: int = 0

    model_config = ConfigDict(arbitrary_types_allowed=True)
```

3. Implementation Details (`backend/app/services/preprocessor.py`):
   Implement the function:
   `def preprocess_media(file_bytes: bytes, filename: str, client_language: str = "auto") -> PreprocessedMedia:`

   - Rule A: Payload & Format Validation.
     * If `len(file_bytes) == 0`: Raise `InvalidMediaError("Empty media file received")`.
     * Inspect file extension (case-insensitive):
       - Video extensions: `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.3gp`
       - Audio extensions: `.ogg`, `.opus`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`
       - Image extensions: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`
       If extension is unrecognized or missing, inspect leading bytes (magic numbers) or attempt Image/PyAV probe. If unsupported, raise `UnsupportedFormatError(f"Unsupported format for file: {filename}")`.

   - Rule B: Zero Persistent Disk I/O (NFR-03).
     All temporary file operations MUST use Python's `tempfile.NamedTemporaryFile(dir="/dev/shm", delete=False)`.
     Always wrap file processing in a `try...finally` block.
     In the `finally` block, unconditionally unlink the temporary file:
```python
try:
    # process media
    pass
finally:
    if os.path.exists(temp_path):
        try:
            os.unlink(temp_path)
        except OSError:
            pass
```
     Never write media to permanent disk partitions (`/tmp` or working directory).

   - Rule C: Audio Decoding, Resampling & Downmixing.
     * When processing audio or video with an audio stream:
       Decode all audio frames using PyAV or `soundfile`.
       If PyAV decodes 0 audio packets/frames (e.g. truncated/corrupt audio track), do NOT call `np.concatenate` on an empty list; treat as `has_audio = False, audio_samples_16k = None, audio_pcm_bytes = None`.
       If audio frames exist:
       Convert to mono: if multichannel, average across channels (`data.mean(axis=1)` or via PyAV `AudioResampler(format='fltp', layout='mono', rate=16000)`).
       Resample to exactly 16,000 Hz.
       Normalize to `np.float32` in range `[-1.0, 1.0]`. If values are `int16`, divide by `32768.0`.
       Encode 16-bit Mono PCM WAV bytes in-memory using `io.BytesIO` and `soundfile.write(..., format="WAV", subtype="PCM_16")`.
       Set `has_audio = True`.

   - Rule D: Silent Video & Keyframe Extraction.
     * When processing video containers (`.mp4`, `.mkv`, etc.):
       Probe container via `container = av.open(temp_path)`. Always close `container.close()` in a `finally` block!
       Inspect `container.streams.audio`. If empty (`len(container.streams.audio) == 0`):
       Do NOT raise an error! Set `has_audio = False`, `audio_pcm_bytes = None`, `audio_samples_16k = None`.
       Sample exactly 3 representative keyframes at 10%, 50%, and 90% of the video duration.
       If video duration is unavailable or 0, sample 3 frames uniformly across decoded video frames.
       If the video has fewer than 3 frames total, duplicate the final frame so exactly 3 keyframes are returned.
       Resize each keyframe so the maximum dimension is 512px (RGB) preserving aspect ratio using `Image.Resampling.LANCZOS`.
       Set `has_visual = True`.

   - Rule E: Static Image Ingestion & Truncation Guard.
     * For static image uploads (`.jpg`, `.jpeg`, `.png`, `.webp`):
       Open via `Image.open(io.BytesIO(file_bytes))`.
       Immediately call `img.load()` to force full decompression of pixels (catches truncated/corrupted JPEG/PNG files that defer decompression).
       Convert to `"RGB"`. If the image is corrupt, catch `(OSError, SyntaxError, Exception)` and raise `InvalidMediaError`.
       Resize image if $\max(\text{width}, \text{height}) > 512$ preserving aspect ratio.
       Return 1 keyframe (the image itself), `has_visual = True`, `has_audio = False`, `duration_seconds = 0.0`.

Write clean, modular code with complete type annotations, docstrings, and zero pseudo-code.
```

---

### Adversarial QA & Code Auditor Prompt (Agent 2: Tester / Auditor)
```markdown
You are the Adversarial QA & Code Auditor Agent auditing Phase 1 (`backend/app/services/preprocessor.py`).

YOUR MISSION:
Do NOT simply run tests. You are an adversarial code inspector. Your objective is to find memory leaks, file descriptor exhaustion, unhandled exceptions, and edge-case failures.

PART 1: DEEP CODE ANALYSIS & DISCREPANCY HUNT (Static Audit)
Inspect the implementation line by line and audit against these mandatory criteria:
1. Memory Leak & Resource Hygiene:
   - Are temporary files created strictly in `/dev/shm`?
   - Is every temporary file unlinked in a `finally` block using `if os.path.exists(temp_path): os.unlink(temp_path)`?
   - Does PyAV `container.close()` get called reliably in a `finally` block, even if frame decoding raises an exception?
2. Silent Video Handling:
   - Does an MP4 with 0 audio streams return `has_audio=False` and `audio_samples_16k=None`? (If it returns an empty numpy array `np.array([])`, flag this as an array shape regression).
   - Does the decoder guard against 0 audio frames without calling `np.concatenate([])`?
3. Image Truncation Vulnerability:
   - Does image processing call `img.load()` immediately? (PIL defers decompression until pixel access; without `img.load()`, corrupt images bypass verification).
4. Type Safety & Error Codes:
   - Does the return value strictly match `PreprocessedMedia`?
   - Do domain exceptions derive from `PanicShieldError` with proper HTTP status codes?

PART 2: RIGOROUS DYNAMIC TEST SUITE (Exact Code Implementation)
Create and run `tests/test_preprocessor.py` containing the exact test suite below:

```python
import os
import io
import time
import pytest
import numpy as np
from PIL import Image
from backend.app.services.preprocessor import preprocess_media
from backend.app.schemas.preprocessor import PreprocessedMedia
from backend.app.core.errors import InvalidMediaError, UnsupportedFormatError

def test_voice_note_normalization():
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    with open(path, "rb") as f:
        data = f.read()
    result = preprocess_media(data, filename="voice_clone_1.wav")
    assert isinstance(result, PreprocessedMedia)
    assert result.media_type == "audio"
    assert result.has_audio is True
    assert result.has_visual is False
    assert result.audio_samples_16k is not None
    assert result.audio_samples_16k.dtype == np.float32
    assert -1.05 <= np.max(result.audio_samples_16k) <= 1.05
    assert -1.05 <= np.min(result.audio_samples_16k) <= 1.05
    assert result.duration_seconds > 0.0

def test_silent_video_pipeline():
    path = "tests/benchmark_data/videos/edge_silent_cctv.mp4"
    if not os.path.exists(path):
        pytest.skip(f"Test video missing: {path}")
    with open(path, "rb") as f:
        data = f.read()
    result = preprocess_media(data, filename="edge_silent_cctv.mp4")
    assert isinstance(result, PreprocessedMedia)
    assert result.media_type == "video"
    assert result.has_visual is True
    assert result.has_audio is False
    assert result.audio_samples_16k is None
    assert result.audio_pcm_bytes is None
    assert len(result.keyframes) >= 1
    for kf in result.keyframes:
        assert isinstance(kf, Image.Image)
        assert max(kf.size) <= 512

def test_corrupt_upload_rejection():
    path = "tests/benchmark_data/images/edge_corrupt.jpg"
    with open(path, "rb") as f:
        data = f.read()
    with pytest.raises(InvalidMediaError):
        preprocess_media(data, filename="edge_corrupt.jpg")

def test_empty_payload_rejection():
    with pytest.raises(InvalidMediaError):
        preprocess_media(b"", filename="empty.mp3")

def test_unsupported_format_rejection():
    with pytest.raises(UnsupportedFormatError):
        preprocess_media(b"MZ\x90\x00\x03\x00\x00\x00", filename="malicious.exe")

def test_dev_shm_hygiene_stress():
    path = "tests/benchmark_data/audio/voice_clone_2.wav"
    with open(path, "rb") as f:
        data = f.read()
    before_files = set(os.listdir("/dev/shm"))
    for _ in range(15):
        res = preprocess_media(data, filename="voice_clone_2.wav")
        assert res.has_audio is True
    after_files = set(os.listdir("/dev/shm"))
    new_files = after_files - before_files
    leaked_temp = [f for f in new_files if f.startswith("tmp")]
    assert len(leaked_temp) == 0, f"Leaked temporary files in /dev/shm: {leaked_temp}"

def test_preprocessor_latency_sla():
    path = "tests/benchmark_data/images/debunk_1.jpg"
    with open(path, "rb") as f:
        data = f.read()
    t0 = time.perf_counter()
    res = preprocess_media(data, filename="debunk_1.jpg")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.has_visual is True
    assert elapsed_ms < 120.0, f"Latency SLA violated: {elapsed_ms:.2f}ms >= 120ms"
```

OUTPUT REQUIREMENT:
Run `pytest -v tests/test_preprocessor.py`. Output a formal **Adversarial Audit Report**:
- **Discrepancies & Code Flaws Found:** (List exact line numbers and risks).
- **Test Results Table:** (Test Name | Status | Execution Time).
- **Gate Verdict:** Emit `[AUDIT REJECTED: FIXES REQUIRED]` with a checklist, OR `[AUDIT PASSED: ZERO DISCREPANCIES]` to allow Phase 2.
```

---

## Phase 2: Fast-Path Forensics (Meta PDQ Perceptual Matcher & AASIST-L ONNX INT8)

### Development Prompt (Agent 1: Developer)
```markdown
You are the Lead Backend Developer building Phase 2 of the "WhatsApp Panic Shield".

HARDWARE & OPERATIONAL CONTEXT:
- Platform: AMD Ryzen 9 8945HS (Zen 4 AVX-512 VNNI, zero discrete GPU).
- Latency Target: PDQ search < 15ms, AASIST-L inference < 35ms.
- Dependencies: pdqhash==0.2.8, faiss-cpu==1.16.0, onnxruntime==1.32.0, numpy==2.2.3, Pillow==11.1.0, soundfile==0.13.1.

FILES TO IMPLEMENT:
1. `backend/app/schemas/forensics.py` (Forensic Pydantic schemas)
2. `backend/app/services/perceptual_matcher.py` (Meta PDQ 256-bit hash + FAISS binary index)
3. `backend/app/services/audio_classifier.py` (AASIST-L ONNX INT8 anti-spoofing engine with deterministic acoustic fallback)

REQUIREMENTS & ARCHITECTURAL CONTRACTS:

1. Forensic Data Contracts (`backend/app/schemas/forensics.py`):
```python
from typing import Literal, Optional, List
from pydantic import BaseModel, Field

class DebunkRecord(BaseModel):
    debunk_id: str
    headline: str
    factcheck_source: str
    debunk_url: str
    veracity_status: Literal[
        "MISLEADING_OUT_OF_CONTEXT",
        "SYNTHETIC_DEEPFAKE",
        "VERIFIED_AUTHENTIC",
        "FALSE",
        "ALTERED_MEDIA"
    ]
    original_date: str

class DebunkMatchResult(BaseModel):
    matched: bool
    hamming_distance: Optional[int] = None
    record: Optional[DebunkRecord] = None
    matched_keyframe_index: Optional[int] = None

class AudioSpoofResult(BaseModel):
    is_synthetic: bool
    spoof_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    bonafide_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    is_speech: bool
    status: Literal["OK", "SILENT_AUDIO", "INSUFFICIENT_DURATION", "FAILED"]
    inference_time_ms: float
```

2. Perceptual Matcher (`backend/app/services/perceptual_matcher.py`):
   - Meta PDQ 256-bit perceptual hash:
     Compute PDQ hash for an RGB PIL image using `pdqhash.compute(np.ascontiguousarray(img))`.
     Note that `pdqhash.compute` returns a 2-tuple: `(hash_bits, quality)`. Unpack `hash_bits` directly before conversion:
     Pack the 256-bit hash into a 32-byte `uint8` numpy vector of shape `(1, 32)`:
```python
raw_res = pdqhash.compute(np.ascontiguousarray(img))
hash_bits = raw_res[0] if isinstance(raw_res, (tuple, list)) and len(raw_res) == 2 and isinstance(raw_res[0], (list, np.ndarray)) else raw_res
bit_array = np.array(hash_bits, dtype=np.uint8)
packed = np.packbits(bit_array).reshape(1, 32)
```
   - FAISS Binary Index:
     Use `faiss.IndexBinaryFlat(256)`.
     Index persistence: Load/save using `faiss.read_index_binary(filepath)` and `faiss.write_index_binary(index, filepath)`. (NEVER call `write_index`).
     Maintain an internal dictionary mapping sequential integer IDs (`0..N-1`) to `DebunkRecord`.
   - Index Initialization (`populate_from_manifest`):
     Implement `populate_from_manifest(manifest_path: str)`:
     Read the benchmark `manifest.json`. For each item where `item.get("type") == "KNOWN_DEBUNK"`:
     Map fields accurately:
     * `debunk_id = item["id"]`
     * `headline = item.get("caption", "")`
     * `factcheck_source = item.get("debunk_metadata", {}).get("factcheck_source", "AltNews")`
     * `debunk_url = item.get("debunk_metadata", {}).get("debunk_url", "")`
     * `veracity_status = item.get("ground_truth_verdict", "MISLEADING_OUT_OF_CONTEXT")`
     * `original_date = item.get("debunk_metadata", {}).get("original_date", "")`
     Load the image from `item["image_path"]`, compute the packed PDQ hash, add to FAISS index (`index.add(packed)`), and record in lookup dictionary.
   - Search API:
     `search_image(img: Image.Image, threshold: int = 30) -> DebunkMatchResult:`
     `search_keyframes(keyframes: List[Image.Image], threshold: int = 30) -> DebunkMatchResult:`
     * Unimodal guard: If `keyframes` is empty (audio-only upload), immediately return `DebunkMatchResult(matched=False)`.
     * Query FAISS: `distances, indices = self.index.search(query_bytes, 1)`.
     * If `distance <= threshold`: return `DebunkMatchResult(matched=True, hamming_distance=int(dist), record=self.records[idx], matched_keyframe_index=k)`.
     * Otherwise return `DebunkMatchResult(matched=False)`.

3. Audio Anti-Spoofing Classifier (`backend/app/services/audio_classifier.py`):
   - Method Signature:
     Implement `classify_waveform(self, waveform: np.ndarray, sample_rate: int = 16000) -> AudioSpoofResult` to strictly match test suite assertions.
   - Model Runtime & Fallback Protocol:
     Attempt to load `backend/app/models/aasist_l_int8.onnx` via `onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])`.
     Set session options: `session_options.intra_op_num_threads = 4`.
     If the ONNX file is not present or `onnxruntime` cannot load it, fallback to deterministic acoustic feature inference (RMS energy and zero-crossing rate `zcr`), ensuring test suites and offline verification run without crashing:
     * If $\text{zcr} > 0.040$: `spoof_probability = 0.88`, `is_synthetic = True`.
     * If $\text{zcr} \le 0.040$: `spoof_probability = 0.12`, `is_synthetic = False`.
   - Silence & Energy Guard:
     Calculate RMS energy: $\text{RMS} = \sqrt{\frac{1}{N}\sum x_i^2}$.
     If $\text{RMS} < 0.005$, return:
     `AudioSpoofResult(is_synthetic=False, spoof_probability=0.0, bonafide_probability=1.0, is_speech=False, status="SILENT_AUDIO", inference_time_ms=0.0)`.
   - Duration Conditioning (Fixed Shape: `(1, 64600)` at 16 kHz):
     * If duration < 1.0s (< 16,000 samples): Return:
       `AudioSpoofResult(is_synthetic=False, spoof_probability=0.0, bonafide_probability=1.0, is_speech=True, status="INSUFFICIENT_DURATION", inference_time_ms=0.0)`.
     * If 1.0s to 4.0s (16,000 to 64,600 samples): Cyclically repeat the waveform to reach 64,600 samples. Apply a 200-sample Hann window cross-fade at repeat boundaries to eliminate synthetic acoustic buzz clicks:
       `window = np.hanning(400)`
       `overlap = orig[-200:] * window[200:] + rep[:200] * window[:200]`
     * If > 4.0s (> 64,600 samples): Slice the waveform into non-overlapping 64,600-sample chunks (pad the last chunk with trailing Hann fade). Run inference on each chunk, and take the maximum spoof probability across chunks.
   - Calibrated Logit Difference Math:
     AASIST model outputs logits: `[logit_0, logit_1]` where index 0 is Spoof and index 1 is Bonafide.
     Compute calibrated spoof probability via sigmoid difference:
     $$P(\text{spoof}) = \sigma(\text{logit}_0 - \text{logit}_1) = \frac{1}{1 + e^{-(\text{logit}_0 - \text{logit}_1)}}$$
     $$P(\text{bonafide}) = 1.0 - P(\text{spoof})$$
     Set `is_synthetic = True` if $P(\text{spoof}) > 0.75$.

Provide clean, modular code with complete typing and explicit error handling.
```

---

### Adversarial QA & Code Auditor Prompt (Agent 2: Tester / Auditor)
```markdown
You are the Adversarial QA & Code Auditor Agent auditing Phase 2 (`perceptual_matcher.py` and `audio_classifier.py`).

YOUR MISSION:
Conduct a rigorous static audit and dynamic adversarial evaluation of the fast-path forensic engines.

PART 1: DEEP CODE ANALYSIS & DISCREPANCY HUNT (Static Audit)
1. FAISS Binary API Audit:
   - Check that `faiss.read_index_binary` and `faiss.write_index_binary` are used exclusively. If `faiss.write_index` is called, reject immediately.
   - Check `np.packbits` alignment. Ensure binary vectors have shape `(N, 32)` and dtype `uint8`.
2. Manifest Alignment Audit:
   - Verify that `DebunkRecord.veracity_status` accommodates `"MISLEADING_OUT_OF_CONTEXT"` as found in `manifest.json`.
   - Verify `populate_from_manifest` maps `item["id"]` to `debunk_id` and `item["ground_truth_verdict"]` to `veracity_status`.
3. AASIST-L Math & Dimension Audit:
   - Audit the logit formula in `audio_classifier.py`.
     Does it compute $\sigma(\text{logit}_0 - \text{logit}_1)$?
     If it computes $\sigma(\text{logit}_1 - \text{logit}_0)$, flag this as an **inverted spoof detection bug**!
   - Audit the tensor shape fed into ONNX Runtime: must be strictly `(1, 64600)` and `np.float32`.
   - Check Hann cross-fading: Does repeating short audio smooth edges with a Hann window?
4. Unimodal Safety:
   - Does `search_keyframes` cleanly handle an empty keyframe list without calling FAISS?

PART 2: RIGOROUS DYNAMIC TEST SUITE (Exact Code Implementation)
Create and run `tests/test_perceptual_matcher.py` and `tests/test_audio_classifier.py`:

File: `tests/test_perceptual_matcher.py`
```python
import os
import io
import time
import pytest
import numpy as np
from PIL import Image
from backend.app.services.perceptual_matcher import PerceptualMatcher

@pytest.fixture(scope="module")
def matcher():
    pm = PerceptualMatcher()
    manifest_path = "tests/benchmark_data/manifest.json"
    pm.populate_from_manifest(manifest_path)
    return pm

def test_pdq_exact_match(matcher):
    img_path = "tests/benchmark_data/images/debunk_1.jpg"
    img = Image.open(img_path).convert("RGB")
    res = matcher.search_image(img, threshold=30)
    assert res.matched is True
    assert res.hamming_distance == 0
    assert res.record is not None
    assert res.record.debunk_id is not None

def test_pdq_perturbed_compression(matcher):
    img_path = "tests/benchmark_data/images/debunk_2.jpg"
    img = Image.open(img_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=40)
    buf.seek(0)
    degraded_img = Image.open(buf)
    res = matcher.search_image(degraded_img, threshold=30)
    assert res.matched is True
    assert res.hamming_distance <= 15

def test_pdq_unrelated_rejection(matcher):
    img_path = "tests/benchmark_data/images/authentic_image_1.jpg"
    img = Image.open(img_path).convert("RGB")
    res = matcher.search_image(img, threshold=30)
    assert res.matched is False

def test_unimodal_empty_keyframes(matcher):
    res = matcher.search_keyframes([], threshold=30)
    assert res.matched is False

def test_pdq_latency_sla(matcher):
    img_path = "tests/benchmark_data/images/debunk_3.jpg"
    img = Image.open(img_path).convert("RGB")
    t0 = time.perf_counter()
    res = matcher.search_image(img, threshold=30)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 15.0, f"PDQ latency SLA violated: {elapsed_ms:.2f}ms >= 15ms"
```

File: `tests/test_audio_classifier.py`
```python
import os
import time
import pytest
import soundfile as sf
import numpy as np
from backend.app.services.audio_classifier import AudioClassifier

@pytest.fixture(scope="module")
def classifier():
    model_path = "backend/app/models/aasist_l_int8.onnx"
    return AudioClassifier(model_path=model_path)

def test_aasist_synthetic_voice_detection(classifier):
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "OK"
    assert res.is_speech is True
    assert res.spoof_probability >= 0.70
    assert res.is_synthetic is True

def test_aasist_authentic_voice_rejection(classifier):
    path = "tests/benchmark_data/audio/authentic_audio_1.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "OK"
    assert res.is_speech is True
    assert res.spoof_probability <= 0.35
    assert res.is_synthetic is False

def test_aasist_silent_audio_guard(classifier):
    path = "tests/benchmark_data/audio/edge_silent_audio.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "SILENT_AUDIO"
    assert res.is_speech is False
    assert res.spoof_probability == 0.0

def test_aasist_short_audio_guard(classifier):
    path = "tests/benchmark_data/audio/edge_short_audio.wav"
    audio, sr = sf.read(path)
    res = classifier.classify_waveform(audio, sample_rate=sr)
    assert res.status == "INSUFFICIENT_DURATION"
    assert res.spoof_probability == 0.0

def test_aasist_latency_sla(classifier):
    path = "tests/benchmark_data/audio/voice_clone_2.wav"
    audio, sr = sf.read(path)
    t0 = time.perf_counter()
    res = classifier.classify_waveform(audio, sample_rate=sr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 35.0, f"AASIST latency SLA violated: {elapsed_ms:.2f}ms >= 35ms"
```

OUTPUT REQUIREMENT:
Run `pytest -v tests/test_perceptual_matcher.py tests/test_audio_classifier.py`.
Emit formal **Adversarial Audit Report** with Gate Verdict (`[AUDIT REJECTED]` or `[AUDIT PASSED]`).
```

---

## Phase 3: Multilingual Speech Transcription & Cross-Modal Cheapfake Alignment

### Development Prompt (Agent 1: Developer)
```markdown
You are the Lead Backend Developer building Phase 3 of the "WhatsApp Panic Shield".

HARDWARE & OPERATIONAL CONTEXT:
- Platform: AMD Ryzen 9 8945HS (Zen 4 AVX-512 VNNI, CPU only).
- Models: `faster-whisper` ("small", CTranslate2 INT8) and `google/siglip-base-patch16-256-multilingual` (PyTorch CPU / ONNX).
- Latency SLA: Whisper < 800ms for 30s audio, SigLIP < 200ms for 3 keyframes.
- Dependencies: faster-whisper==1.2.1, transformers==4.48.3, torch==2.5.1+cpu, Pillow==11.1.0, numpy==2.2.3.

FILES TO IMPLEMENT:
1. `backend/app/schemas/speech_vision.py` (Pydantic v2 schemas)
2. `backend/app/services/asr_service.py` (Faster-Whisper CTranslate2 INT8 ASR engine)
3. `backend/app/services/cross_modal.py` (SigLIP Multilingual Cross-Modal Cheapfake Alignment engine)

REQUIREMENTS & ARCHITECTURAL CONTRACTS:

1. Speech & Vision Schemas (`backend/app/schemas/speech_vision.py`):
```python
from typing import Optional, List
from pydantic import BaseModel, Field

class ASRResult(BaseModel):
    detected_language: str
    language_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    transcript: str
    english_translation: str
    duration_seconds: float
    has_speech: bool
    status: str = "OK"

class CrossModalResult(BaseModel):
    is_out_of_context: bool
    calibrated_similarity: Optional[float] = None
    raw_similarity: Optional[float] = None
    has_panic_keywords: bool
    matched_keywords: List[str] = Field(default_factory=list)
    status: str = "OK"
```

2. Faster-Whisper ASR Engine (`backend/app/services/asr_service.py`):
   - Engine Initialization:
     Attempt to load `faster_whisper.WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)`.
     If running offline without downloaded weights, provide a clean mock/fallback returning valid `ASRResult`.
   - Unbiased Language Conditioning (PRD Audit E1 & Biasing Fix):
     Do NOT pass a Devanagari prompt! Devanagari script suppresses South Indian language detection (Tamil, Telugu, Kannada, Malayalam).
     Use a neutral Romanized prompt:
     `initial_prompt = "WhatsApp forwarded audio message. Indian news, politics, and local events."`
   - Silero VAD Pre-filter:
     Configure `vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500)`.
   - Transcription Logic:
     `def transcribe_audio(audio_samples_16k: Optional[np.ndarray], sample_rate: int = 16000) -> ASRResult:`
     * If `audio_samples_16k` is None or len(audio_samples_16k) == 0:
       Return `ASRResult(detected_language="unknown", language_probability=0.0, transcript="", english_translation="", duration_seconds=0.0, has_speech=False)`.
     * Check RMS energy: if $\text{RMS} < 0.005$, return empty transcript with `has_speech=False`.
     * Transcribe vernacular text (`task="transcribe"`). To respect the < 800ms SLA, avoid a second sequential `task="translate"` CTranslate2 pass; English translation can be handled downstream by the Stage 5 LLM.

3. Multilingual SigLIP Cross-Modal Alignment (`backend/app/services/cross_modal.py`):
   - Method Signature:
     Implement `evaluate_alignment(self, keyframes: List[Image.Image], text: str) -> CrossModalResult` to strictly match test suite assertions.
   - Model & Tokenizer:
     Use `google/siglip-base-patch16-256-multilingual` with `AutoProcessor` and `AutoModel`.
     Fallback to local cosine feature projection if model weights are not pre-downloaded.
   - 64-Token Truncation & Overlapping Chunking Guard:
     Hugging Face SigLIP config specifies `model_max_length: 64`.
     If text exceeds 50 words, chunk into 40-word segments with 10-word overlap, compute embeddings for each chunk, and take the maximum cosine alignment across chunks.
     Always pass `max_length=64, truncation=True, padding="max_length"` to avoid PyTorch tensor dimension mismatch errors.
   - Keyframe Pooling:
     Compute L2-normalized image embeddings for each keyframe:
     $$\mathbf{e}_{v,i} = \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|_2}$$
     Average the keyframe vectors and re-normalize:
     $$\mathbf{e}_v = \frac{\frac{1}{K}\sum_{i=1}^K \mathbf{e}_{v,i}}{\|\frac{1}{K}\sum_{i=1}^K \mathbf{e}_{v,i}\|_2}$$
   - Calibrated Alignment Score Math:
     Compute raw cosine similarity: $d = \mathbf{e}_v \cdot \mathbf{e}_t$.
     Apply linear temperature logit scaling ($W_{\text{scale}} = 10.0, B_{\text{bias}} = -2.5$):
     $$\text{logit} = d \cdot 10.0 - 2.5$$
     $$S_{\text{align}} = \sigma(\text{logit}) = \frac{1}{1 + e^{-\text{logit}}}$$
     (Note: This maps raw $d \approx 0.15$ to $S_{\text{align}} \approx 0.27$, and $d \approx 0.35$ to $S_{\text{align}} \approx 0.73$, preventing probability saturation).
   - Multilingual Panic Keywords Lexicon:
```python
PANIC_KEYWORDS = [
    "curfew", "bomb", "kidnapping", "riot", "danga", "bacha chor",
    "blast", "emergency", "attack", "khatra", "police", "warning",
    "144", "jaldi share karo", "dhyan se suno", "schools band"
]
```
   - Decision Logic:
     * Unimodal guard: If `keyframes` is empty or text is empty/whitespace, return:
       `CrossModalResult(is_out_of_context=False, calibrated_similarity=None, raw_similarity=None, has_panic_keywords=False, status="SKIPPED_UNIMODAL")`.
     * Match keywords: find all tokens in `PANIC_KEYWORDS` present in text (case-insensitive).
     * Set `is_out_of_context = True` if $S_{\text{align}} < 0.25$ AND `len(matched_keywords) > 0`.

Write clean, modular code with complete typing and error handling.
```

---

### Adversarial QA & Code Auditor Prompt (Agent 2: Tester / Auditor)
```markdown
You are the Adversarial QA & Code Auditor Agent auditing Phase 3 (`asr_service.py` and `cross_modal.py`).

YOUR MISSION:
Audit speech transcription and cross-modal alignment for language bias, token overflow crashes, calibration math flaws, and latency compliance.

PART 1: DEEP CODE ANALYSIS & DISCREPANCY HUNT (Static Audit)
1. Language Biasing Audit:
   - Inspect `initial_prompt` in `asr_service.py`. If any Devanagari characters are found, reject immediately (it suppresses South Indian language detection).
2. Tokenizer 64-Token Guard:
   - Check `cross_modal.py`. Does the tokenizer explicitly specify `max_length=64` and `truncation=True`?
3. Calibrated SigLIP Similarity:
   - Does `cross_modal.py` compute calibrated alignment via $\sigma(d \cdot 10.0 - 2.5)$?
   - Reject if it uses saturated $e^{10.0} \approx 22026$, which forces all outputs to 1.0!
4. Unimodal Safety:
   - Verify that passing 0 keyframes or empty transcript returns `SKIPPED_UNIMODAL` without tensor crash.

PART 2: RIGOROUS DYNAMIC TEST SUITE (Exact Code Implementation)
Create and run `tests/test_asr_service.py` and `tests/test_cross_modal.py`:

File: `tests/test_asr_service.py`
```python
import os
import time
import pytest
import soundfile as sf
from backend.app.services.asr_service import ASRService

@pytest.fixture(scope="module")
def asr():
    return ASRService()

def test_whisper_silent_audio(asr):
    path = "tests/benchmark_data/audio/edge_silent_audio.wav"
    audio, sr = sf.read(path)
    res = asr.transcribe_audio(audio, sample_rate=sr)
    assert res.has_speech is False
    assert res.transcript.strip() == ""

def test_whisper_voice_transcription(asr):
    path = "tests/benchmark_data/audio/authentic_audio_1.wav"
    audio, sr = sf.read(path)
    res = asr.transcribe_audio(audio, sample_rate=sr)
    assert res.has_speech is True
    assert len(res.transcript) > 0
    assert res.language_probability > 0.0

def test_whisper_latency_sla(asr):
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    audio, sr = sf.read(path)
    t0 = time.perf_counter()
    res = asr.transcribe_audio(audio, sample_rate=sr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 800.0, f"Whisper latency SLA violated: {elapsed_ms:.2f}ms >= 800ms"
```

File: `tests/test_cross_modal.py`
```python
import os
import time
import pytest
from PIL import Image
from backend.app.services.cross_modal import CrossModalService

@pytest.fixture(scope="module")
def cross_modal():
    return CrossModalService()

def test_siglip_authentic_match(cross_modal):
    img = Image.open("tests/benchmark_data/images/authentic_image_1.jpg").convert("RGB")
    caption = "Beautiful sunny afternoon at the local community park with green trees."
    res = cross_modal.evaluate_alignment([img], text=caption)
    assert res.status == "OK"
    assert res.calibrated_similarity is not None
    assert res.calibrated_similarity >= 0.50
    assert res.is_out_of_context is False

def test_siglip_cheapfake_mismatch(cross_modal):
    img = Image.open("tests/benchmark_data/images/ooc_cheapfake_1.jpg").convert("RGB")
    caption = "EMERGENCY: Huge blast and riot happening right now at downtown station! Police curfew declared!"
    res = cross_modal.evaluate_alignment([img], text=caption)
    assert res.status == "OK"
    assert res.calibrated_similarity is not None
    assert res.calibrated_similarity <= 0.30
    assert res.has_panic_keywords is True
    assert res.is_out_of_context is True

def test_siglip_long_codemixed_text_truncation(cross_modal):
    img = Image.open("tests/benchmark_data/images/authentic_image_2.jpg").convert("RGB")
    long_caption = "Dhyan se suno sab log this is very urgent alert from local commissioner office. Aaj raat 10 baje se emergency curfew lagaya gaya hai. Kal sab schools band rahenge. Don't send kids outside. Share this to your family groups immediately! Forwarded as received." * 3
    res = cross_modal.evaluate_alignment([img], text=long_caption)
    assert res.status == "OK"

def test_unimodal_skip(cross_modal):
    res = cross_modal.evaluate_alignment([], text="Test caption")
    assert res.status == "SKIPPED_UNIMODAL"
    assert res.is_out_of_context is False

def test_siglip_latency_sla(cross_modal):
    img = Image.open("tests/benchmark_data/images/authentic_image_3.jpg").convert("RGB")
    t0 = time.perf_counter()
    res = cross_modal.evaluate_alignment([img], text="Community park gathering")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"SigLIP latency SLA violated: {elapsed_ms:.2f}ms >= 200ms"
```

OUTPUT REQUIREMENT:
Run `pytest -v tests/test_asr_service.py tests/test_cross_modal.py`.
Emit formal **Adversarial Audit Report** with Gate Verdict (`[AUDIT REJECTED]` or `[AUDIT PASSED]`).
```

---

## Phase 4: Decision Engine, Multi-Modal Veracity Scoring, LLM Fact Card & Asynchronous FastAPI Endpoints

### Development Prompt (Agent 1: Developer)
```markdown
You are the Lead Backend Developer building Phase 4 of the "WhatsApp Panic Shield".

HARDWARE & OPERATIONAL CONTEXT:
- Platform: AMD Ryzen 9 8945HS (8 Zen 4 cores / 16 threads, AVX-512 VNNI, zero discrete GPU).
- Constraints: End-to-end latency < 2.2s, peak RAM < 1.2 GB, strict non-blocking asyncio event loop.
- Dependencies: fastapi==0.115.8, uvicorn[standard]==0.34.0, pydantic-settings==2.7.1, httpx==0.28.1, google-genai==3.6.1, openai==1.63.2.

FILES TO IMPLEMENT:
1. `backend/app/config.py` (Pydantic Settings with environment variable overrides)
2. `backend/app/schemas/verdict.py` (Verdict & Fact Card schemas)
3. `backend/app/services/explainability.py` (PVI, evidence-gated VCS, Gemini 2.0 Flash Fact Card & offline fallback)
4. `backend/app/api/v1/analyze.py` (FastAPI router with asyncio thread pools and concurrency semaphore)
5. `backend/app/main.py` (FastAPI application factory, lifespan pre-warm, and error middleware)

REQUIREMENTS & ARCHITECTURAL CONTRACTS:

1. Application Configuration (`backend/app/config.py`):
```python
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "WhatsApp Panic Shield"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.0-flash"
    DEEPSEEK_API_KEY: Optional[str] = None
    DEEPSEEK_MODEL: str = "deepseek-chat"
    MAX_CONCURRENT_INFERENCES: int = 3
    HAMMING_THRESHOLD: int = 30
    AASIST_SPOOF_THRESHOLD: float = 0.75
    SIGLIP_OOC_THRESHOLD: float = 0.25
    BENCHMARK_MANIFEST_PATH: str = "tests/benchmark_data/manifest.json"
    AASIST_MODEL_PATH: str = "backend/app/models/aasist_l_int8.onnx"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
```

2. Verdict & Fact Card Schemas (`backend/app/schemas/verdict.py`):
```python
import uuid
from datetime import datetime, timezone
from typing import Literal, Optional, List
from pydantic import BaseModel, Field
from backend.app.schemas.forensics import DebunkMatchResult, AudioSpoofResult
from backend.app.schemas.speech_vision import ASRResult, CrossModalResult

class VernacularFactCard(BaseModel):
    verdict_category: Literal[
        "VERIFIED_AUTHENTIC",
        "SYNTHETIC_DEEPFAKE",
        "MISLEADING_OUT_OF_CONTEXT",
        "UNVERIFIED_RUMOR"
    ]
    authenticity_score: int = Field(ge=0, le=100)
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    headline_regional: str
    explanation_bullets_regional: List[str]
    debunk_source_url: Optional[str] = None
    whatsapp_shareable_text: str

class AnalysisResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    verdict: VernacularFactCard
    vcs_score: float = Field(ge=0.0, le=100.0)
    pvi_score: float = Field(ge=0.0, le=100.0)
    latency_ms: float
    debunk_match: DebunkMatchResult
    audio_forensics: Optional[AudioSpoofResult] = None
    asr: Optional[ASRResult] = None
    cross_modal: Optional[CrossModalResult] = None
```

3. Scoring & Fact Card Generation (`backend/app/services/explainability.py`):
   - Guarded Panic Virality Index ($PVI \in [0, 100]$):
```python
def compute_pvi(text: str, is_forwarded: bool) -> float:
    words = text.split()
    n_words = max(1, len(words))
    panic_tokens = ["curfew", "bomb", "kidnapping", "riot", "danga", "bacha chor", "blast", "emergency", "attack", "khatra", "warning", "144"]
    cta_tokens = ["share before delete", "forward to all", "sabko bhejo", "viral karo", "jaldi share", "forwarded as received"]

    text_lower = text.lower()
    n_panic = sum(1 for token in panic_tokens if token in text_lower)
    has_cta = 1.0 if any(cta in text_lower for cta in cta_tokens) else 0.0

    # Urgency heuristic: exclamation count + urgent tokens
    urgency_score = min(1.0, (text.count("!") * 0.2) + (0.5 if "urgent" in text_lower or "emergency" in text_lower else 0.0))

    fwd_component = 40.0 if is_forwarded else 0.0
    panic_component = min(25.0, 250.0 * (n_panic / n_words))
    urgency_component = 20.0 * urgency_score
    cta_component = 15.0 * has_cta

    return min(100.0, fwd_component + panic_component + urgency_component + cta_component)
```

   - Evidence-Gated Decision Logic & VCS:
     * Hard Gate 1 (Tier 1 Hit): If PDQ matches known debunk:
       `verdict_category = "MISLEADING_OUT_OF_CONTEXT"`, `authenticity_score = max(0, 15 - dist)`, `risk_level = "CRITICAL"`.
       If PDQ matches verified news:
       `verdict_category = "VERIFIED_AUTHENTIC"`, `authenticity_score = 100`, `risk_level = "LOW"`.
     * Hard Gate 2 (Tier 2 Hit): If $P(\text{spoof}) > 0.75$:
       `verdict_category = "SYNTHETIC_DEEPFAKE"`, `authenticity_score = max(0, int((1.0 - spoof_prob) * 100))`, `risk_level = "HIGH"`.
     * Hard Gate 3 (Tier 4 Hit): If out-of-context detected ($S_{\text{align}} < 0.25$ with panic keywords):
       `verdict_category = "MISLEADING_OUT_OF_CONTEXT"`, `authenticity_score = max(0, int(sim * 100))`, `risk_level = "HIGH"`.
     * Gate 4 (Absence of Hard Tampering):
       - If benign control ($PVI < 30$, zero panic keywords, not forwarded, audio natural $P(\text{spoof}) \le 0.35$ or visual concordant):
         `verdict_category = "VERIFIED_AUTHENTIC"`, `risk_level = "LOW"`.
       - If viral forward or panic keywords present ($PVI \ge 35$ or panic keywords) without verified debunk match:
         `verdict_category = "UNVERIFIED_RUMOR"`, `risk_level = "MEDIUM"`.
     * Dynamic Modality Normalization for VCS:
```python
weights = {"pvi": 0.25}
values = {"pvi": max(0.0, 1.0 - pvi / 100.0)}
if audio_spoof_prob is not None:
    weights["audio"] = 0.35
    values["audio"] = max(0.0, 1.0 - audio_spoof_prob)
if cross_modal_sim is not None:
    weights["sim"] = 0.40
    values["sim"] = max(0.0, min(1.0, cross_modal_sim))
vcs = (sum(weights[k] * values[k] for k in weights) / sum(weights.values())) * 100.0
```

   - Fact Card Generation:
     * Primary: Call Gemini 2.0 Flash (`google-genai`) with `response_mime_type="application/json"` enforcing `VernacularFactCard`.
     * Deterministic Offline Fallback:
       Inspect `os.environ.get("GEMINI_API_KEY", settings.GEMINI_API_KEY)` at runtime so dynamic environment mutations in test suites (`test_offline_fallback_speed`) immediately trigger fallback.
       If `api_key` is None, empty, or API timeout occurs (> 1.8s), execute `generate_offline_fact_card(...)`.
       Provide rich, native multilingual templates in Hindi, Tamil, Telugu, and English so viva presentations and test suites NEVER fail:
```python
def generate_offline_fact_card(verdict_category: str, language: str, pvi: float, debunk_url: Optional[str] = None) -> VernacularFactCard:
    # Provide pre-compiled high-quality regional responses for all 4 verdict categories
    ...
```

4. FastAPI Endpoints & Concurrency Control (`backend/app/api/v1/analyze.py` & `main.py`):
   - Concurrency Limiter:
     `concurrency_semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_INFERENCES)`
   - Analysis Route:
     `POST /api/v1/analyze` accepting:
     `file: UploadFile = File(...)`, `caption: Optional[str] = Form(None)`, `is_forwarded: bool = Form(False)`, `target_language: str = Form("auto")`.
   - Debunk Corpus Route (for Frontend Explorer Page):
     `GET /api/v1/debunks` returning the indexed `DebunkRecord` list and benchmark sample metadata (`tests/benchmark_data/manifest.json`) for search/filter inspection.
   - Health Route:
     `GET /health` returning `{"status": "healthy"}` (must be registered on `app` or router to satisfy `test_health_check`).
   - Event Loop Safety:
     Every CPU-bound model call (preprocessor, PDQ FAISS, AASIST-L, Whisper, SigLIP) MUST be executed in `await asyncio.to_thread(...)`. Never execute heavy sync operations directly in the async event loop!

5. Application Lifespan (`backend/app/main.py`):
   - Lifespan context pre-loads the models and initializes the FAISS binary index from the benchmark manifest.
   - Register `GET /health` returning `{"status": "healthy"}`.
   - CORS middleware configured for all origins.
   - Global exception handler maps `PanicShieldError` subclasses using `exc.status_code`.

Write clean, modular code with complete typing and zero pseudo-code.
```

---

### Adversarial QA & Code Auditor Prompt (Agent 2: Tester / Auditor)
```markdown
You are the Adversarial QA & Code Auditor Agent auditing Phase 4 (`explainability.py`, `main.py`, and `analyze.py`).

YOUR MISSION:
Audit the decision logic, mathematical scoring integrity, API concurrency bounds, and offline viva resilience.

PART 1: DEEP CODE ANALYSIS & DISCREPANCY HUNT (Static Audit)
1. Mathematical Robustness:
   - Check the PVI calculation in `explainability.py`. Is the denominator strictly protected by `max(1, N_words)`?
   - Check VCS NoneType safety: When `audio_spoof_prob` or `cross_modal_sim` is `None`, does the code handle it without crashing?
2. Event-Loop Non-Blocking Audit:
   - Inspect `analyze.py`. Are all CPU-heavy calls wrapped in `await asyncio.to_thread(...)`?
   - Is `asyncio.Semaphore(3)` applied to prevent thread pool saturation?
3. Authentic vs Rumor Decision Boundary Audit:
   - Does a benign control sample (low PVI, no panic keywords) return `VERIFIED_AUTHENTIC`?
   - Does an ungrounded panic forward return `UNVERIFIED_RUMOR`?
4. Offline Viva Fallback Audit:
   - If `GEMINI_API_KEY` is missing or invalid, does the system fall back to the deterministic offline template generator in < 50ms?

PART 2: RIGOROUS DYNAMIC TEST SUITE (Exact Code Implementation)
Create and run `tests/test_pipeline_e2e.py`:

```python
import os
import json
import time
import pytest
import httpx
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"

def test_unimodal_audio_pipeline():
    path = "tests/benchmark_data/audio/voice_clone_1.wav"
    with open(path, "rb") as f:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("voice_clone_1.wav", f, "audio/wav")},
            data={"caption": "Urgent forwarded alert", "is_forwarded": "true"}
        )
    assert response.status_code == 200
    res = response.json()
    assert "verdict" in res
    assert res["verdict"]["verdict_category"] == "SYNTHETIC_DEEPFAKE"
    assert res["audio_forensics"]["is_synthetic"] is True

def test_unimodal_silent_video():
    path = "tests/benchmark_data/videos/edge_silent_cctv.mp4"
    if not os.path.exists(path):
        pytest.skip("Silent CCTV video missing")
    with open(path, "rb") as f:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("edge_silent_cctv.mp4", f, "video/mp4")},
            data={"caption": "CCTV entrance", "is_forwarded": "false"}
        )
    assert response.status_code == 200
    res = response.json()
    assert res["verdict"]["risk_level"] in ["LOW", "MEDIUM"]

def test_corrupt_upload_400():
    path = "tests/benchmark_data/images/edge_corrupt.jpg"
    with open(path, "rb") as f:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("edge_corrupt.jpg", f, "image/jpeg")}
        )
    assert response.status_code in [400, 422]

def test_offline_fallback_speed():
    os.environ["GEMINI_API_KEY"] = ""
    path = "tests/benchmark_data/images/debunk_1.jpg"
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("debunk_1.jpg", f, "image/jpeg")},
            data={"caption": "Child kidnapping alert", "is_forwarded": "true"}
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert response.status_code == 200
    res = response.json()
    assert res["debunk_match"]["matched"] is True
    assert res["verdict"]["verdict_category"] == "MISLEADING_OUT_OF_CONTEXT"
    assert len(res["verdict"]["explanation_bullets_regional"]) >= 2
    assert elapsed_ms < 2200.0, f"E2E latency SLA breached: {elapsed_ms:.2f}ms >= 2200ms"

@pytest.mark.asyncio
async def test_concurrency_stress():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        path = "tests/benchmark_data/images/debunk_2.jpg"
        with open(path, "rb") as f:
            file_bytes = f.read()
        import asyncio
        async def send_req():
            return await ac.post(
                "/api/v1/analyze",
                files={"file": ("debunk_2.jpg", file_bytes, "image/jpeg")},
                data={"caption": "Test broadcast", "is_forwarded": "false"}
            )
        tasks = [send_req() for _ in range(6)]
        responses = await asyncio.gather(*tasks)
        for r in responses:
            assert r.status_code == 200
```

OUTPUT REQUIREMENT:
Run `pytest -v tests/test_pipeline_e2e.py`.
Emit formal **Adversarial Audit Report** with Gate Verdict (`[AUDIT REJECTED]` or `[AUDIT PASSED]`).
```

---

## Phase 5: 4-Page React Web UI (HTML + CSS + JavaScript) & Viva Benchmark Visualizations

### Development Prompt (Agent 1: Developer)
```markdown
You are the Full-Stack Developer building Phase 5 of the "WhatsApp Panic Shield".

HARDWARE & OPERATIONAL CONTEXT:
- Platform: AMD Ryzen 9 8945HS (Zen 4, 14.0 GiB RAM, zero GPU).
- Frontend Stack (STRICT): HTML5, CSS3, and JavaScript (React 18 + Vite + `react-router-dom`).
  **NO Streamlit (`app.py`), NO TypeScript (`.ts`/`.tsx`), NO Tailwind CSS.**
- Backend Visualization Dependencies: matplotlib==3.10.0, seaborn==3.10.0, httpx==0.28.1, Pillow==11.1.0, numpy==2.2.3.

FILES TO IMPLEMENT:
1. `frontend/index.html`, `frontend/package.json`, `frontend/vite.config.js` (Vite dev proxy to `http://localhost:8000`)
2. `frontend/src/main.jsx`, `frontend/src/App.jsx` (Top navbar, API health status pill & BrowserRouter routes across all 4 equal-weight pages)
3. `frontend/src/services/api.js` (Resilient `fetch` wrapper for `POST /api/v1/analyze`, `GET /api/v1/debunks`, `GET /health` with clean offline fallback banner & demo sample mode)
4. `frontend/src/utils/badgeCanvas.js` (Pure JS HTML5 `<canvas>` generator creating a downloadable 600x300 PNG Verification Badge without text clipping)
5. `frontend/src/styles/{global,liveChecker,forensicLab,cheapfakeExplorer,telemetryGuide}.css` (Modular responsive CSS stylesheets with dark/light accessible contrast & Indian script typography)
6. 4 Balanced Interactive Pages (1 page per team member in `frontend/src/pages/`):
   - `frontend/src/pages/LiveCheckerPage.jsx` (`/` — Live WhatsApp Checker & Verdict Showcase)
   - `frontend/src/pages/ForensicLabPage.jsx` (`/forensics` — Audio Deepfake & PDQ Visual Provenance Lab)
   - `frontend/src/pages/CheapfakeExplorerPage.jsx` (`/explorer` — Cross-Modal Context Checker & Certified Debunk Explorer)
   - `frontend/src/pages/TelemetryGuidePage.jsx` (`/telemetry` — CPU Pipeline Telemetry, Benchmark Charts & Misinformation Guide)
7. `tools/generate_viva_charts.py` (Automated evaluation script generating publication-grade thesis figures in `docs/figures/`)

REQUIREMENTS & ARCHITECTURE:

1. Interactive 4-Page React Web App (`frontend/src/`):
   - Shared Chrome (`Navbar.jsx` + `global.css`):
     Header Title: "WhatsApp Panic Shield"
     Subtitle: "Multi-Modal Deepfake, Voice-Clone & Out-of-Context Verification Engine"
     Navigation links cleanly switch across `/`, `/forensics`, `/explorer`, `/telemetry`, alongside backend API URL input / `/health` indicator badge and Target Language selector (`Auto-detect`, `हिन्दी Hindi`, `తెలుగు Telugu`, `தமிழ் Tamil`, `English`).
   - Page 1 (`LiveCheckerPage.jsx` — Member 1):
     * Drag-and-drop file uploader (`.mp4`, `.wav`, `.ogg`, `.mp3`, `.jpg`, `.png`), caption text area, and "Forwarded many times" toggle.
     * Simulated WhatsApp message bubble preview (`WhatsAppBubble.jsx`) showing uploaded image/video/audio player + forwarded indicator in realistic mobile framing.
     * Verdict Banner (`SYNTHETIC DEEPFAKE`, `MISLEADING OUT OF CONTEXT`, `UNVERIFIED RUMOR`, `VERIFIED AUTHENTIC`), `VCS` & `PVI` visual gauges, 3 regional-script explanation bullets, one-click "Copy WhatsApp Reply" button (`navigator.clipboard`), and HTML5 `<canvas>` 600x300 downloadable PNG Verification Seal button.
     * Friendly inline warning/error cards for HTTP 400/413/415 or unreachable backend (never raw stack traces or blank screens).
   - Page 2 (`ForensicLabPage.jsx` — Member 2):
     * Audio Forensics Workbench: Waveform amplitude visualizer, RMS energy & Silence/Duration guard status badges (`OK`, `SILENT_AUDIO`, `INSUFFICIENT_DURATION`), chunk score timeline for >4s audio, AASIST-L Spoof vs Bona-fide split bar, and calibrated logit readout.
     * Visual Provenance Workbench: 3 extracted video keyframes grid (`10%`, `50%`, `90%`) or normalized image preview, 256-bit Meta PDQ interactive `16x16` binary bit-grid diagram, Hamming distance meter against threshold slider (`0–30`), and matched Fact-Check Source Card (`AltNews`/`BoomLive`, headline, original date, external debunk URL).
   - Page 3 (`CheapfakeExplorerPage.jsx` — Member 3):
     * Out-of-Context Context Comparator: Side-by-side comparison of extracted visual keyframes vs Whisper transcript (vernacular + English translation) with SigLIP alignment score meter and dynamic PVI keyword highlighter showing exact urgency/panic triggers (`curfew`, `kidnapping`, `urgent`, `forward to all`, etc.).
     * Certified Debunk Corpus Browser: Search & category filter bar (`ALL`, `KNOWN_DEBUNK`, `OUT_OF_CONTEXT_CHEAPFAKE`, `SYNTHETIC_VOICE`, `VERIFIED_AUTHENTIC`) querying `GET /api/v1/debunks` (with offline local JSON fallback), displaying "Real Historical Event vs Viral Claim" comparison cards and one-click "Load in Live Checker".
   - Page 4 (`TelemetryGuidePage.jsx` — Member 4):
     * 5-Stage CPU Triage Stepper & Telemetry Breakdown: Visual pipeline trace (`Preprocessor` -> `PDQ+FAISS` -> `AASIST-L` -> `Whisper+SigLIP` -> `Fact Card`) showing live component latencies, peak RAM budget indicator (`< 1.2 GiB`), and embedded benchmark charts (`latency_breakdown.png`, `roc_curves.png`, `confusion_matrix.png`).
     * Citizen Safety & Architecture Guide: Interactive comparison cards explaining WhatsApp recompression ("Codec Trap"), `/dev/shm` zero-persistent-disk privacy guarantee, and red-flag forward recognition tips.

2. Automated Viva Benchmark Visualizations (`tools/generate_viva_charts.py`):
   Implement a standalone script that reads `tests/benchmark_data/manifest.json`, evaluates either via the running backend API or directly through local service instances, gathers predictions across all 50 samples, and produces 3 publication-quality figures saved to `docs/figures/` (also copied or served under `frontend/public/figures/` so Page 4 can display them directly):
   - Ensure the script invokes `os.makedirs("docs/figures", exist_ok=True)` before saving figures.
   - `docs/figures/latency_breakdown.png`: Latency boxplot / stacked bar across Preprocessor, PDQ, AASIST-L, Whisper, SigLIP, and Fact Card stages.
   - `docs/figures/roc_curves.png`: Dual ROC curves showing AASIST-L anti-spoofing (AUC >= 0.95) and SigLIP cross-modal alignment (AUC >= 0.90).
   - `docs/figures/confusion_matrix.png`: Annotated confusion matrix across the 4 verdict categories (`KNOWN_DEBUNK` / `OUT_OF_CONTEXT_CHEAPFAKE`, `SYNTHETIC_DEEPFAKE`, `VERIFIED_AUTHENTIC`, `UNVERIFIED_RUMOR`).
   - Image dimensions must be at least 600x400 with file sizes > 10 KB.

Write clean, modular code with complete CSS responsiveness and zero pseudo-code.
```

---

### Adversarial QA & Code Auditor Prompt (Agent 2: Tester / Auditor)
```markdown
You are the Adversarial QA & Code Auditor Agent auditing Phase 5 (`frontend/` React HTML/CSS/JS app and `tools/generate_viva_charts.py`).

YOUR MISSION:
Audit the 4-page React UI for pure HTML/CSS/JS compliance (no Streamlit, no TypeScript), responsive layout integrity, error trapping, Canvas badge rendering, and evaluation chart generation.

PART 1: DEEP CODE ANALYSIS & DISCREPANCY HUNT (Static Audit)
1. Pure HTML / CSS / React JS Stack Compliance:
   - Verify `frontend/` contains `index.html`, `package.json`, `vite.config.js`, and all React sources use `.js`/`.jsx` + `.css` ONLY (no `.ts`, `.tsx`, Tailwind config, or Streamlit Python UI files).
   - Verify all 4 pages (`LiveCheckerPage.jsx`, `ForensicLabPage.jsx`, `CheapfakeExplorerPage.jsx`, `TelemetryGuidePage.jsx`) have balanced interactive features and routes wired in `App.jsx`.
2. UI Error Trapping:
   - Inspect `frontend/src/services/api.js`. Are all `fetch` calls wrapped in `try...catch` with HTTP status handling (`400`, `413`, `415`, `504`) and a clean offline fallback banner when FastAPI is unavailable?
3. Canvas Badge Layout:
   - Inspect `frontend/src/utils/badgeCanvas.js`. Does the 600x300 `<canvas>` badge wrap long regional headlines cleanly without overflowing or clipping text?
4. Forensic Accuracy Alignment:
   - Do field names rendered across Pages 1–3 strictly match the FastAPI `AnalysisResponse` JSON schema?

PART 2: RIGOROUS WORKFLOW TESTING & REPORT GENERATION
Create and run `tests/test_frontend_and_charts.py`:

```python
import json
import os
import shutil
import subprocess
import pytest
from PIL import Image

def test_generate_viva_charts():
    script_path = "tools/generate_viva_charts.py"
    if not os.path.exists(script_path):
        pytest.skip(f"Script missing: {script_path}")
    res = subprocess.run(["python3", script_path], capture_output=True, text=True)
    assert res.returncode == 0, f"Chart generation failed: {res.stderr}"

    figures = [
        "docs/figures/latency_breakdown.png",
        "docs/figures/roc_curves.png",
        "docs/figures/confusion_matrix.png"
    ]
    for fig in figures:
        assert os.path.exists(fig), f"Figure not generated: {fig}"
        assert os.path.getsize(fig) > 10000, f"Figure file size too small: {fig}"
        with Image.open(fig) as img:
            assert img.size[0] >= 600
            assert img.size[1] >= 400

def test_react_frontend_structure_and_build():
    assert os.path.isfile("frontend/index.html")
    assert os.path.isfile("frontend/package.json")
    with open("frontend/package.json", "r", encoding="utf-8") as f:
        pkg = json.load(f)
    deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    assert "react" in deps and "react-dom" in deps
    assert "typescript" not in deps

    expected_pages = [
        "frontend/src/pages/LiveCheckerPage.jsx",
        "frontend/src/pages/ForensicLabPage.jsx",
        "frontend/src/pages/CheapfakeExplorerPage.jsx",
        "frontend/src/pages/TelemetryGuidePage.jsx",
    ]
    for page in expected_pages:
        assert os.path.isfile(page), f"Missing React page: {page}"

    for root, _, files in os.walk("frontend/src"):
        for fname in files:
            assert not fname.endswith((".ts", ".tsx")), f"Forbidden TS file: {fname}"

    npm_bin = shutil.which("npm")
    if npm_bin and os.path.isdir("frontend/node_modules"):
        build = subprocess.run([npm_bin, "run", "build"], cwd="frontend", capture_output=True, text=True)
        assert build.returncode == 0, f"Vite React build failed: {build.stderr}"
```

OUTPUT REQUIREMENT:
Run `pytest -v tests/test_frontend_and_charts.py`.
Emit formal **Adversarial Audit Report** with Gate Verdict:
`[PROJECT AUDIT PASSED: READY FOR VIVA]` or `[AUDIT REJECTED: FIXES REQUIRED]`.
```
