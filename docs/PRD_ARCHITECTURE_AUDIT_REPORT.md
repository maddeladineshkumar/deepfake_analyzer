# Architectural, PRD, Mathematical & Contract Audit Report

**Audited Documents:**
1. `PRD_AND_ARCHITECTURE_MASTER_BLUEPRINT.md` (723 lines)
2. `docs/ENVIRONMENT_AND_HARDWARE_SETUP.md`
3. `docs/EVALUATOR_RUBRIC_ALIGNMENT.md`
4. Target Host: AMD Ryzen 9 8945HS (Zen 4, 8C/16T, AVX-512 VNNI), Linux x86_64, Python 3.12.16

---

## 1. Executive Summary & Verdict

The architectural blueprint establishes an effective and domain-accurate premise: real-world Indian WhatsApp misinformation is overwhelmingly composed of recycled out-of-context (OOC) media and low-barrier synthetic audio notes ("cheapfakes"), making a **Tier 1 perceptual-hashing fast filter** the highest leverage mechanism.

However, the architecture and PRD contain critical **mathematical formulation bugs, scale inconsistencies, schema contract divergences, SLA contradictions, and CPU thread oversubscription risks** that must be resolved before backend implementation begins.

---

## 2. Mathematical Formulations Audit

### 2.1 Veracity Confidence Score ($VCS$) — PRD §5.4
$$\text{Current Formula: } VCS = \begin{cases} 
0.0 & \text{if PDQ matched with known false debunk} \\
100.0 & \text{if PDQ matched with verified official news} \\
(1.0 - S_{\text{audio}}) \cdot 0.35 + \text{sim}(v, t) \cdot 0.40 + (1.0 - PVI/100) \cdot 0.25 & \text{otherwise}
\end{cases}$$

**Discrepancies & Flaws:**
1. **Scale Mismatch & Factor of 100 Missing:** 
   - While the first two branches return $[0.0, 100.0]$, the fallback expression computes values in $[0.0, 1.0]$ (e.g. $0.35 + 0.10 + 0.25 = 0.70$). It is missing a $\times 100$ multiplier to map to the target $[0, 100]$ integer score.
2. **Ghost Entity ("Verified Official News"):**
   - The second branch references a "verified official news" index, but Tier 1 only indexes certified debunked media (AltNews, BoomLive, Factly). There is no official news hash corpus in the design.
3. **Flawed Penalty on Urgency:**
   - The term $(1.0 - PVI/100)$ treats urgency as evidence of falsehood. Authentic emergency announcements (earthquakes, flash floods, active curfews) naturally exhibit high PVI, which causes the formula to misclassify real warnings as fake.
4. **Absence of Evidence Fallacy:**
   - A benign forwarded message with no debunk match, natural voice, decent caption alignment, and low panic keywords will score near 100, which prompts "VERIFIED_AUTHENTIC". Without positive provenance verification, absence of a debunk match only warrants an `UNVERIFIED_RUMOR` or `UNVERIFIED` status.
5. **Raw SigLIP Cosine Similarity Distribution:**
   - Raw cosine similarity $\text{sim}(v, t)$ in SigLIP typically falls in the range $[0.10, 0.35]$. Directly weighting uncalibrated cosine similarity by 0.40 artificially depresses scores.

**Corrected Formulation:**
```python
def compute_vcs(
    pdq_match: Optional[DebunkRecord],
    s_audio: float,      # [0.0, 1.0]
    sim_vt: float,       # raw SigLIP cosine similarity
    pvi: float,          # [0.0, 100.0]
    calibrated_sim_min: float = 0.15,
    calibrated_sim_max: float = 0.35
) -> Tuple[float, str]:
    if pdq_match is not None:
        # Match against debunk DB: 0 to 15 authenticity
        return 5.0, "MISLEADING_OUT_OF_CONTEXT"
    
    # Normalize SigLIP similarity to [0.0, 1.0]
    norm_sim = max(0.0, min(1.0, (sim_vt - calibrated_sim_min) / (calibrated_sim_max - calibrated_sim_min)))
    
    if s_audio > 0.75:
        score = (1.0 - s_audio) * 30.0
        return score, "SYNTHETIC_DEEPFAKE"
        
    if norm_sim < 0.25:
        score = norm_sim * 40.0
        return score, "MISLEADING_OUT_OF_CONTEXT"
        
    # Unverified / benign forward
    # Cap score at 65 max; never return 100 "AUTHENTIC" without provenance corroboration
    score = 40.0 + (norm_sim * 25.0)
    return score, "UNVERIFIED_RUMOR"
```

---

### 2.2 Panic Virality Index ($PVI$) — PRD §5.4
$$\text{Current Formula: } PVI = \min\left(100, \; 40 \cdot \mathbf{1}_{\text{forwarded}} + 25 \cdot \frac{N_{\text{panic}}}{N_{\text{total\_words}}} \cdot 10 + 20 \cdot S_{\text{urgency}} + 15 \cdot \mathbf{1}_{\text{call\_to\_action}}\right)$$

**Discrepancies & Flaws:**
1. **Forwarded Bias:** 
   - $40 \cdot \mathbf{1}_{\text{forwarded}}$ awards 40 points purely for the presence of the forwarded tag, yet $>80\%$ of benign Indian WhatsApp messages (greetings, family photos) are forwarded.
2. **Denominator Instability & Ratio Overflow:**
   - $25 \cdot \frac{N_{\text{panic}}}{N_{\text{total\_words}}} \cdot 10 = 250 \cdot \frac{N_{\text{panic}}}{N_{\text{total\_words}}}$.
   - For a 4-word message containing 2 panic words, the ratio is $0.50 \implies 250 \times 0.5 = 125$, blowing past the allocated 25-point sub-budget.
   - Zero-word or audio-only messages cause a division-by-zero if $N_{\text{total\_words}} = 0$.
3. **Metadata Assumption vs Reality:**
   - FR-09 assumes "forwarding frequency metadata", but WhatsApp webhooks only provide a boolean (`forwarded` or `frequently_forwarded`), not a continuous forwarding frequency.

**Corrected Formulation:**
$$PVI = \min\left(100, \; 20 \cdot \mathbf{1}_{\text{forwarded}} + 15 \cdot \mathbf{1}_{\text{frequently\_forwarded}} + 30 \cdot \min\left(1.0, \frac{N_{\text{panic}}}{\max(1, N_{\text{total\_words}}) \times 0.15}\right) + 20 \cdot S_{\text{urgency}} + 15 \cdot \mathbf{1}_{\text{call\_to\_action}}\right)$$

---

### 2.3 AASIST-L Spoof Probability — `docs/EVALUATOR_RUBRIC_ALIGNMENT.md` §2
$$\text{Current Rubric Formula: } P(\text{spoof}) = \sigma(\text{logit}_0 - \text{logit}_1)$$

**Discrepancy (Sign Inversion Bug):**
- In AASIST-L, logit 0 corresponds to bona fide (natural) and logit 1 corresponds to spoof.
- The softmax probability of spoof is:
  $$P(\text{spoof}) = \frac{e^{\text{logit}_1}}{e^{\text{logit}_0} + e^{\text{logit}_1}} = \frac{1}{1 + e^{-(\text{logit}_1 - \text{logit}_0)}} = \sigma(\text{logit}_1 - \text{logit}_0)$$
- The rubric formula $\sigma(\text{logit}_0 - \text{logit}_1)$ computes $P(\text{bonafide})$! This must be corrected to $\sigma(\text{logit}_1 - \text{logit}_0)$ or `softmax(logits)[1]`.

---

## 3. Data Contracts & Schema Consistency Audit

| Field / Model | Blueprint §7.1 JSON Contract | Blueprint §8 Prompts (Pydantic) | Impact & Action Required |
| :--- | :--- | :--- | :--- |
| **Pydantic PIL Type** | N/A | `PreprocessedMedia.keyframes: List[Image.Image]` | **Runtime Error:** Pydantic v2 rejects `Image.Image` without `model_config = ConfigDict(arbitrary_types_allowed=True)`. |
| **Headline Field** | `"headline": "..."` | `VernacularFactCard.headline_regional: str` | Rename to `headline` or provide alias generator. |
| **Explanation Bullets** | `"bullet_points": [...]` | `VernacularFactCard.explanation_regional: List[str]` | Field name mismatch. Standardize on `bullet_points: List[str]`. |
| **Audio Classification** | `"classification": "BONA_FIDE_NATURAL"` | Absent in `AudioForensicResult` (only has `is_synthetic: bool`) | Add `classification: str` (`"BONA_FIDE_NATURAL"` vs `"SYNTHETIC_SPOOF"`) to `AudioForensicResult`. |
| **Verdict Enums** | `"category": "MISLEADING_OUT_OF_CONTEXT"` | `DebunkRecord.veracity_status`: `"MISLEADING_CONTEXT"`; `VernacularFactCard.verdict_category`: `"MISLEADING_OUT_OF_CONTEXT"` | Standardize verdict enums across all models: `VERIFIED_AUTHENTIC`, `SYNTHETIC_DEEPFAKE`, `MISLEADING_OUT_OF_CONTEXT`, `UNVERIFIED_RUMOR`. |
| **AASIST Model ID** | `"model": "AASIST-L-v1"` | `model_version: str = "AASIST-L-ONNX-INT8"` | Standardize to `"AASIST-L-ONNX-INT8"`. |

---

## 4. Latency SLAs & Hardware Profile Audit

### 4.1 Latency SLO Conflicts Across Documents
- **Blueprint §1.2:** `< 3.0 seconds`
- **Blueprint NFR-01:** `≤ 2.5 seconds` (for audio $\le 30$s, video $\le 60$s)
- **Evaluator Rubric §3 & Test Plan:** `≤ 2.2 seconds`
- **Reconciliation:** Adopt **$\le 2.2$ seconds for audio forwards** and **$\le 2.5$ seconds for video forwards** as the single canonical SLA.

### 4.2 Per-Stage SLA Violations
- **Stage 3 (faster-whisper):** §1.2 SLA specifies `< 800 ms`, but §4.2 table lists `650 – 820 ms` (upper bound breaches SLA).
  - *Critical Discovery:* Blueprint §8 Prompt 4 specifies executing both `task="transcribe"` and `task="translate"` "simultaneously". CTranslate2 executes these as **two separate sequential decodes**, doubling latency to 1.3–1.6s!
  - *Fix:* Perform **only** `task="transcribe"` locally. Delegate English pivot translation to the Stage 5 LLM prompt, keeping local ASR under 750 ms.
- **Stage 4 (SigLIP):** §1.2 SLA specifies `< 200 ms`, but §4.2 table lists `140 – 210 ms`.
  - *Fix:* Restrict keyframes to max 3 frames per video to guarantee inference under 160 ms.
- **Stage 5 Fallback:** Prompt 6 triggers fallback to DeepSeek when Gemini latency exceeds 1.8s. A secondary network call will cause total latency to exceed 3.5s.
  - *Fix:* Maintain an offline deterministic template generator that constructs the fact card locally if Gemini exceeds 1.5s, guaranteeing compliance with the $\le 2.2$s SLA.

### 4.3 RAM Budget Reconciliation
- Stated across documents as: `< 950 MB` (§4.2), `< 1.2 GiB` (Rubric §2), and `< 1.5 GB` (NFR-02).
- **Concurrency Arithmetic:** A single in-flight request consumes ~850–950 MB (faster-whisper INT8 weights + SigLIP INT8 weights + audio PCM buffers). Handling "50 concurrent requests" (NFR-05) concurrently in RAM is impossible on a 14 GB system.
- *Fix:* Gate model inference behind an `asyncio.Semaphore(2)` queue. Accept 50 concurrent incoming connections, but serialize inference across 2 workers.

---

## 5. AMD Zen 4 CPU Execution Flags Audit

### 5.1 Host Profile Verified
- **CPU:** AMD Ryzen 9 8945HS (Zen 4, 8 Cores / 16 Threads)
- **Vector Instruction Flags:** `avx512f`, `avx512_vnni`, `avx512bw`, `avx512vl`, `avx512_bf16`
- **Host Python:** `Python 3.12.16`

### 5.2 Threading & Oversubscription Conflicts
- `docs/ENVIRONMENT_AND_HARDWARE_SETUP.md` specifies:
  ```bash
  export OMP_NUM_THREADS=4
  export MKL_NUM_THREADS=4
  export CT2_USE_EXPERIMENTAL_PACKED_GEMM=1
  export OPENBLAS_NUM_THREADS=4
  ```
- But PRD §8 Prompt 4 hardcodes: `cpu_threads=8, num_workers=2` in faster-whisper ($8 \times 2 = 16$ threads), while Prompt 3 sets `intra_op_num_threads = 4`.
- **Resolution:**
  - Set `cpu_threads=4, num_workers=1` for faster-whisper.
  - Set `intra_op_num_threads=4` and `inter_op_num_threads=1` in ONNX Runtime.
  - Keep `OMP_NUM_THREADS=4` and `CT2_USE_EXPERIMENTAL_PACKED_GEMM=1`.
  - This avoids core thrashing and reserves CPU cores for OS, FFmpeg subprocesses, and the FastAPI event loop.

---

## 6. Model Limitations & Architectural Edge Cases

1. **SigLIP Tokenizer Truncation (64 Tokens):**
   - `google/siglip-base-patch16-256-multilingual` tokenizer enforces `model_max_length: 64`. A 30s Indic transcript often contains 80–140 subword tokens.
   - *Fix:* Truncate or extract the primary claim sentence (or use head+tail 32 tokens) before passing to SigLIP text encoder.
2. **RawBoost Misapplication:**
   - Blueprint §4.1 Stage 2 and §8 Prompt 3 mention applying "RawBoost codec compensation pre-filter" at inference. RawBoost is an additive noise training augmentation; applying it at test time degrades accuracy.
   - *Fix:* Do not apply RawBoost at inference.
3. **Whisper-Small Indic Limitations:**
   - Whisper-small exhibits elevated WER on conversational Indic dialects (>40% on rural Hindi, >95% on Telugu/Bengali). Prompt conditioning with Indic language ID must precede transcription, and the hardcoded Hindi prompt must not be applied to non-Hindi audio.
