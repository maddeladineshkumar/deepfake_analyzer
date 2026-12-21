# Prompt Playbook Audit & Cross-Consistency Report

**Audited Document:** `prompt.md` (1,144 lines across all 5 phases)  
**Auditors & Agents:** Lead Prompt Auditor (`@prompt_auditor`)  
**Target:** Developer & Adversarial QA Prompts (Phases 1 through 5)  
**Verification Baseline:** AMD Ryzen 9 8945HS (Zen 4 AVX-512 VNNI, CPU-only, 14.0 GiB RAM), Python 3.12.16, `manifest.json` (50 samples), `backend/requirements.txt`

---

## 1. Executive Summary & Verdict

`prompt.md` provides an exceptionally well-engineered dual-agent playbook. The contracts, strict gating mechanism, hardware constraints (Zen 4 AVX-512, peak RAM $\le 1.2\text{ GiB}$, inference semaphore $\le 3$), and test suites are largely self-consistent and production-ready.

However, a line-by-line static audit across all 5 phases revealed **3 interface / naming gaps**, **1 missing HTTP endpoint in the Developer prompt**, **1 environment variable lifecycle nuance**, and **2 directory/file initialization prerequisites**. These must be acknowledged and guarded against during code implementation to prevent false test failures.

**Playbook Verdict: [CONDITIONAL PASS — READY WITH 6 IMPLEMENTATION GUARDS]**

---

## 2. Phase-by-Phase Line-by-Line Consistency Matrix

| Phase | Component / File | Schemas & Exceptions | Error Handling & Guards | Test Alignment | Discrepancies / Actions Needed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | `errors.py`, `preprocessor.py` | `PanicShieldError`, `PreprocessedMedia` with `ConfigDict(arbitrary_types_allowed=True)` | Silent video (`has_audio=False, audio=None`), `/dev/shm` tmpfs unlinking, `img.load()` | `tests/test_preprocessor.py` (7 tests) matches contracts | Minor: `NamedTemporaryFile` prefix should default to `tmp` or match cleanup pattern. |
| **Phase 2** | `perceptual_matcher.py`, `audio_classifier.py` | `DebunkRecord`, `DebunkMatchResult`, `AudioSpoofResult` | FAISS binary flat index, AASIST silence (RMS < 0.005), short audio (< 1s), Hann cross-fade | `tests/test_perceptual_matcher.py`, `tests/test_audio_classifier.py` | **Gap:** `classify_waveform` method name not explicitly stated in Dev prompt; `pdqhash.compute()` returns `(hash_bits, quality)` tuple requiring unpacking. |
| **Phase 3** | `asr_service.py`, `cross_modal.py` | `ASRResult`, `CrossModalResult` | Romanized neutral ASR prompt (no Devanagari), SigLIP 64-token truncation, unimodal skip | `tests/test_asr_service.py`, `tests/test_cross_modal.py` | **Gap:** `evaluate_alignment` method name not explicitly declared in Dev prompt. Latency note: sequential translate pass should be avoided. |
| **Phase 4** | `config.py`, `explainability.py`, `analyze.py`, `main.py` | `Settings`, `VernacularFactCard`, `AnalysisResponse` | Denominator guard in PVI, NoneType checks in VCS, semaphore=3, offline fact card fallback | `tests/test_pipeline_e2e.py` (6 tests) | **Critical:** `GET /health` endpoint is tested in QA but omitted from Dev prompt. Dynamic `os.environ["GEMINI_API_KEY"]` must be read at runtime. |
| **Phase 5** | `frontend/src/{App,pages/*}.jsx`, `styles/*.css`, `generate_viva_charts.py` | 4-page React 18 (HTML5 + CSS3 + JS) layout, Matplotlib/Seaborn thesis figures | `try...catch` `fetch` resilience, HTML5 `<canvas>` 600x300 badge, pure `.js`/`.jsx`/`.css` | `tests/test_frontend_and_charts.py` | **Action:** Keep pure HTML/CSS/JS React stack (zero TypeScript/Streamlit) and call `os.makedirs("docs/figures", exist_ok=True)`. |

---

## 3. Detailed Audit Findings & Resolution Playbook

### Finding 1 (Phase 4): Omission of `GET /health` in Developer Prompt
- **Location:** `prompt.md` lines 760–903 (Developer Prompt Phase 4) vs line 941 (`tests/test_pipeline_e2e.py`).
- **Issue:** `tests/test_pipeline_e2e.py` executes:
  ```python
  def test_health_check():
      response = client.get("/health")
      assert response.status_code == 200
      data = response.json()
      assert data["status"] == "healthy"
  ```
  Developer Prompt Phase 4 specifies implementing `POST /api/v1/analyze`, but does not explicitly instruct the developer to create `GET /health`. An agent reading only the Developer prompt will omit this endpoint, causing `test_health_check` to fail with HTTP 404.
- **Resolution for Developer Agent:** In `backend/app/main.py` or router, define:
  ```python
  @app.get("/health")
  def health_check():
      return {"status": "healthy"}
  ```

---

### Finding 2 (Phase 2 & Phase 3): Implicit Method Signatures in Developer Prompts
- **Location:** Phase 2 (`audio_classifier.py`, line 359) and Phase 3 (`cross_modal.py`, line 593).
- **Issue:**
  1. In Phase 2 QA test (`tests/test_audio_classifier.py` line 488), the test invokes `classifier.classify_waveform(audio, sample_rate=sr)`. Developer Prompt Phase 2 describes the classification logic but omits the explicit function header `classify_waveform`. If the developer names it `classify` or `predict`, an `AttributeError` results.
  2. In Phase 3 QA test (`tests/test_cross_modal.py` line 703), the test invokes `cross_modal.evaluate_alignment([img], text=caption)`. Developer Prompt Phase 3 omits the explicit function header `evaluate_alignment`.
- **Resolution for Developer Agent:** Standardize on exact signatures:
  - `AudioClassifier.classify_waveform(self, waveform: np.ndarray, sample_rate: int = 16000) -> AudioSpoofResult`
  - `CrossModalService.evaluate_alignment(self, keyframes: List[Image.Image], text: str) -> CrossModalResult`

---

### Finding 3 (Phase 2): `pdqhash.compute` Return Type & Tuple Unpacking Hazard
- **Location:** `prompt.md` lines 325–335.
- **Issue:** Python `pdqhash.compute(img_np)` returns a 2-tuple: `(hash_bits, quality)`, where `hash_bits` is a list of 256 bits and `quality` is an integer.
  Prompt snippet shows:
  ```python
  if isinstance(raw_hash, (list, tuple)):
      bit_array = np.array(raw_hash, dtype=np.uint8)
      packed = np.packbits(bit_array).reshape(1, 32)
  ```
  If `raw_hash` is assigned directly from `pdqhash.compute(img)`, `raw_hash` is a tuple of length 2 `(bits, quality)`. Running `np.array(raw_hash)` on a 2-element tuple yields an invalid array of size 2 instead of 256, throwing an error during `np.packbits().reshape(1, 32)`.
- **Resolution for Developer Agent:** Unpack explicitly:
  ```python
  hash_bits, quality = pdqhash.compute(np.ascontiguousarray(img))
  bit_array = np.array(hash_bits, dtype=np.uint8)
  packed = np.packbits(bit_array).reshape(1, 32)
  ```

---

### Finding 4 (Phase 4): Dynamic `os.environ` Lifecycle vs Pydantic Settings
- **Location:** `prompt.md` line 985 (`tests/test_pipeline_e2e.py`).
- **Issue:** `test_offline_fallback_speed` simulates an offline/fallback scenario by mutating `os.environ["GEMINI_API_KEY"] = ""` at runtime. In Pydantic Settings, `settings = Settings()` is evaluated once at module import. If `explainability.py` checks only `if not settings.GEMINI_API_KEY:`, it will not detect the runtime environment change if `GEMINI_API_KEY` was populated from a `.env` file at startup.
- **Resolution for Developer Agent:** In `explainability.py`, inspect dynamic `os.environ` first:
  ```python
  api_key = os.environ.get("GEMINI_API_KEY", settings.GEMINI_API_KEY)
  if not api_key or not api_key.strip():
      return generate_offline_fact_card(...)
  ```

---

### Finding 5 (Phase 5): Frontend React Build & Figure Directory Prerequisites
- **Location:** `prompt.md` Phase 5 Developer & QA Prompts.
- **Issue:**
  1. `docs/figures/` must exist before saving Matplotlib/Seaborn thesis charts in `tools/generate_viva_charts.py`.
  2. `frontend/` uses pure HTML5 (`index.html`), CSS3 (`src/styles/*.css`), and JavaScript React (`.jsx`/`.js`) with zero TypeScript or Streamlit.
- **Resolution for Developer Agent:**
  - In `tools/generate_viva_charts.py`, always invoke `os.makedirs("docs/figures", exist_ok=True)`.
  - Ensure all 4 balanced React page components (`LiveCheckerPage.jsx`, `ForensicLabPage.jsx`, `CheapfakeExplorerPage.jsx`, `TelemetryGuidePage.jsx`) are wired into `App.jsx` using pure `.js`/`.jsx`/`.css`.

---

### Finding 6 (Phases 1–5): Mathematical & Model Alignment Verification
- **AASIST Logit Formulation:**
  `prompt.md` lines 377–382 define $P(\text{spoof}) = \sigma(\text{logit}_0 - \text{logit}_1)$ under the stated convention that index 0 is Spoof and index 1 is Bonafide. This strictly matches `tools/export_aasist_onnx.py` line 44 (`logits = self.out(h) # [logit_spoof, logit_bonafide]`) and QA static audit line 404. It is self-consistent across prompt and code.
- **SigLIP Calibration:**
  $\text{logit} = d \cdot 10.0 - 2.5$ and $S_{\text{align}} = \sigma(\text{logit})$ correctly maps authentic similarity ($d \approx 0.35$) to $\sim 0.73$ (passing $\ge 0.50$ test assertion) and cheapfake similarity ($d \approx 0.15$) to $\sim 0.27$ (passing $\le 0.30$ test assertion).
- **Panic Virality Index ($PVI$):**
  Guarded denominator `max(1, len(words))` prevents zero-division on empty captions or audio-only forwards.
- **Veracity Confidence Score ($VCS$):**
  Dynamic modality normalization handles missing audio (`audio_spoof_prob is None`) or missing keyframes (`cross_modal_sim is None`) without `TypeError` or zero-division.

---

## 4. Verification Checklists for Developer & QA Agents

Before Developer Agent 1 begins each phase, apply these verified signatures and contracts:
1. **Phase 1:** Ensure `NamedTemporaryFile(dir="/dev/shm")` uses default `tmp` prefix so `test_dev_shm_hygiene_stress` validates cleanup cleanly.
2. **Phase 2:** Implement `classify_waveform(waveform, sample_rate=16000)` and unpack `pdqhash.compute(...)` as a 2-tuple `(hash_bits, quality)`.
3. **Phase 3:** Implement `evaluate_alignment(keyframes, text)` and keep faster-whisper on `task="transcribe"` only to meet the 800ms SLA.
4. **Phase 4:** Add `GET /health` returning `{"status": "healthy"}`, check `os.environ.get("GEMINI_API_KEY")` dynamically for fallback triggering, and wrap sync model calls in `asyncio.to_thread`.
5. **Phase 5:** Implement 4 balanced React pages strictly in HTML5/CSS3/JS (no TypeScript/Streamlit) and call `os.makedirs("docs/figures", exist_ok=True)`.
