# Independent Audit: PRD, Architecture, Model Selection & Benchmark Plan

**Audited artefacts**
- `PRD_AND_ARCHITECTURE_MASTER_BLUEPRINT.md` (723 lines)
- `docs/ENVIRONMENT_AND_HARDWARE_SETUP.md`
- `docs/TEST_VERIFICATION_AND_BENCHMARK_PLAN.md`
- `docs/EVALUATOR_RUBRIC_ALIGNMENT.md`
- `tools/mock_benchmark_dataset_generator.py`
- `backend/requirements.txt`
- All 13 PDFs in `Research Papers/`

**Purpose:** an adversarial second opinion for the agent currently building this. Everything below is either
*(a) verified against the source PDFs / PyPI / the Hugging Face model config / executed code*, or
*(b) explicitly labelled as my judgement.* Do not accept a claim of mine without checking it — Section 12 is a prompt
written to force that check.

---

## 1. Verdict in one paragraph

The **problem framing is genuinely strong** and the **thesis of the architecture is right**: in India the dominant
threat is recycled out-of-context media and cheap voice clones, not Sora-grade generative video, and a
perceptual-hash-first triage is the correct high-leverage design. The AASIST-L and SigLIP choices are defensible;
the PDQ-first tiering is the best idea in the document.

But the document is **not yet safe to build from**. It contains one misread table column, one metric
misattribution, two unsourced statistics presented as findings, at least four internal contradictions in its own
success criteria, and — most seriously — **the benchmark it proposes cannot measure anything**, because it contains
no authentic samples and 30 items instead of the promised 50. As written, the system will look excellent in a demo
and collapse under questioning, because every threshold in it (0.75, 0.22, τ≤30, the VCS weights) is a magic number
with no calibration set behind it.

**Feasibility:** the theory is feasible. The 14-day schedule in §10 of the PRD is not — it is roughly a 4-week
solo build. **Accuracy if built exactly as specified:** I would forecast ~55–70% end-to-end accuracy on a balanced
real-world mix, with high precision only inside the narrow slice Tier 1 actually catches. Details in Section 10.

---

## 2. What is correct (do not "fix" these)

Credit where due — these survived verification.

| Claim | Verified? | Evidence |
| :--- | :--- | :--- |
| AASIST-L = 85K params, min t-DCF **0.0309**, EER **0.99%** | ✅ | AASIST Table 2, line-for-line: `Ours 85K AASIST-L 0.0309 0.99`. Full AASIST = 297K / 0.0275 / 0.83%. |
| India **82.2%** of misinformation *shares* occur after debunk; Brazil 40.7% | ✅ | Reis et al. abstract + Table 1: India 205 images / 2,944 shares / 82.2%; Brazil 135 / 2,209 / 40.7%; 71.7% excluding one outlier. |
| COSMOS equation is `S_IC = max_i(b_iᵀc)` + max-margin ranking loss; test time needs **two** captions, `IoU(B1,B2) > t_i` and `SBERT(C1,C2) < t_s` | ✅ | COSMOS §3: USE → 300-dim, Mask R-CNN boxes, Eq. 2 `max(0, (S_IC − S_IC^rand) + margin)`, and the exact IoU/SBERT rule. The correction in PRD §3 row 2 is right. |
| COSMOS needs 2 captions but a WhatsApp forward has 1 — a real limitation | ✅ | Correct and well diagnosed. |
| Whisper-small is 244M params; AASIST-L ≈340 KB FP32 / 85 KB INT8 | ✅ | Arithmetic is right (85K × 4 B = 340 KB). |
| IndicWhisper/Vistaar Gramvaani Hindi WER: Google 59.9 / IndicWav2Vec 42.1 / IndicWhisper 26.8; 59 benchmarks, 12 languages, >10,700 h | ✅ | Vistaar Table 4 and §1. All three numbers are exact. |
| Whisper is weak on Indic; a fine-tuned Indic ASR is required | ✅ | Confirmed and actually **worse** than the PRD says — see Error E1. |
| Paper 11: "up to 13% of shared images are known misinformation" | ✅ | Eckles & Garimella, abstract + §1. |
| Paper 12: tipline covers 67% of popular **images** | ✅ | Tiplines abstract bullet: 67% of popular images, **23%** of popular text. |
| Paper 07: humans are fooled ~65% of the time by OOC pairs | ✅ | NewsCLIPpings Table 6: human accuracy on **falsified** pairs = **0.350**. The PRD's "64%" is a rounding of 65.0% — conclusion right, citation imprecise (see E4). |
| WhatsApp E2EE makes in-chat bot interception impossible → forward-to-tipline is the only compliant model | ✅ | Correct, and the single most important product constraint in the document. |
| All `requirements.txt` pins exist on PyPI | ✅ | Checked via `pip index versions`: `onnxruntime 1.32.0`, `faiss-cpu 1.16.0`, `pdqhash 0.2.8`, `google-genai 3.6.1` are all real and current. No fabricated version numbers. |
| `google/siglip-base-patch16-256-multilingual` exists, 256px, ~203M params, 768-d | ✅ | HF `config.json` confirmed (`image_size: 256`, `vocab_size: 250000`). |

**The Tier-1-first insight is right and under-sold.** If the project leaned harder into "we resolve what is already
known-bad in O(1), and *abstain* honestly on everything else", it would be both more accurate and more honest than
the current 5-tier "we detect everything" framing.

---

## 3. Hard errors — wrong numbers and wrong attributions

These are factual defects I verified against the papers. They are the ones a jury can destroy you with.

### E1. "Whisper-small, Bengali: 39.4%" — that is the **Bosnian** column 🔴

Whisper paper Table 13 (Fleurs WER), row `Whisper small`:

```
Afrikaans Amharic Arabic Assamese Azerbaijani Belarusian Bulgarian Bengali Bosnian Catalan ...
   61.1    120.2   30.6    108.0       49.1        75.1      37.3   104.4   39.4   16.2
```

`39.4` is **Bosnian**. **Bengali is 104.4%.** The agent read one column too far to the left.

This matters because the conclusion was *right for the wrong reason*, and the real numbers are far worse than the
document claims. Verified whisper-small Fleurs WER for the six headline languages:

| Language | whisper-small Fleurs WER | Usable for claim extraction? |
| :--- | :--- | :--- |
| Hindi | **38.4%** | Marginal |
| Tamil | **35.2%** | Marginal |
| Telugu | **98.2%** | No |
| Bengali | **104.4%** | No |
| Marathi / Kannada | (verify exact column) | Implied unusable for these too |

>90–105% WER means the decoder output is effectively unrelated to the speech. And Fleurs is **clean read speech**;
>WhatsApp Opus voice notes will be worse. **FR-04 ("6 Indian languages + Hinglish") is not achievable with
>whisper-small.** For reference, even AI4Bharat's fine-tuned IndicWhisper averages ~14% (Hindi) to ~48% (Sanskrit)
>on Vistaar read speech, and 26.8% on *telephone-quality* Hindi — that is the realistic ceiling for a good system,
>and it is not reachable with an off-the-shelf small model.

### E2. LipForensics "94.2% **AUC**" — it is 94.2% **accuracy**, and the AUC is 98.1% 🟠

LipForensics Table 4 ("Learning on compressed data", FF++):

```
LipForensics (ours)   acc: Raw 98.9  HQ 98.8  LQ 94.2      AUC: Raw 99.9  HQ 99.7  LQ 98.1
```

So: LQ = c40 ✅ correct dataset, but **94.2 is video-level accuracy, not AUC**, and the same row's AUC is **98.1**.
The claim "where spatial CNN detectors fail completely" is also an overstatement — Xception still gets LQ AUC 92.0
in that table. This is exactly the class of error the PRD's own §3 audit table was written to catch, so it will look
bad that it is in there.

### E3. PDQ "τ ≤ 30 gives >98% recall across re-encodings, **cropping**, and compression borders" — false for cropping 🔴

The PDQ report's own results:

| Transformation | Report's actual finding |
| :--- | :--- |
| Format change (container re-encode) | 94.85% at distance 0, +5.01% at distance 2 → **~99.9%** ✅ |
| **Watermark / text overlay** | "**just over half** of all watermarked images would be missed if the hamming distance threshold of 30 was strictly adhered to" |
| **Crop** | "a small (**<5%**) removal of an image will result in hamming distances **beyond** our working threshold", "nearing random distributions by around 20% removal" |
| **Rotation** | "we would also need to set a threshold nearing **60**" |

The ">98%" figure is real but applies to **format changes only**. The document takes that single number and
applies it to "re-encodings, aspect ratio cropping, and compression borders" — three of which the paper says
break the threshold. **This is the load-bearing claim for the entire Tier 1 design**, and it is wrong as stated.

Consequence for FR-02/NFR-04: the ">95% stability across WhatsApp re-encoding" NFR should be **scoped to images**,
and video matching via 3–5 keyframes is much weaker still (see A3).

On the other side: the missing false-positive number is not a problem. For 256-bit hashes, the number of codes
within Hamming distance 30 is ≈2^134, so a random pair collides with p ≈ 2^−122. τ≤30 is *conservatively* safe on
false positives — the binding constraint is **recall**, not FPP. Recommend saying that instead of the unsourced
"<10⁻¹⁰" (which is true but meaningless here, because real collisions come from near-duplicate memes/templates, not
random pairs).

### E4. "Humans are deceived 64% of the time" — direction right, precision wrong 🟡

I initially flagged this as fabricated. **On closer reading it is essentially supported**, and I'm recording the
correction against my own draft. NewsCLIPpings Table 6 (200-sample subset, 5 AMT workers, no search allowed):

```
              All   Pristine  Falsified
Average      0.656    0.962     0.350
Optimistic   0.845    1.000     0.690
```

Human accuracy on **falsified** pairs is **0.350** → humans are fooled **65.0%** of the time. So "64%" is a
rounding of a real finding. Two residual problems: (a) the exact digits `64` never appear — cite `65.0% (1 − 0.350)`
so it is traceable; (b) "entity-matched cheapfakes" is a narrowing the paper doesn't make — 0.350 is the average
across the falsified subset of Merged/Balanced, and difficulty varies sharply by mismatch type (Person is hardest).
Wording to use: *"humans average 96.2% accuracy on pristine pairs but only 35.0% on falsified ones — i.e. they are
deceived ~65% of the time."* That is both stronger and exact.

### E5. RawBoost does not "simulate Opus, AAC and telephony codecs" 🔴

PRD §2.2 item 3, and §5 Stage 2 ("RawBoost codec compensation pre-filter"). Two problems:

1. **RawBoost is a training-time augmentation** (convolutive noise, impulsive signal-dependent and stationary
   additive noise). The paper uses it "to add nuisance variability **on-the-fly to the existing training data**".
   It does **not** simulate codecs. What the paper actually says about codecs is that the LA data "contains codec and
   transmission variability" while the DF data is compressed — i.e. the *benchmark* has codecs, not the augmenter.
2. **Applying RawBoost at inference is a category error.** It *adds noise*. Running it on a user's forwarded voice
   note at serving time injects nuisance into the input and will make AASIST-L *less* accurate, not more. Same for
   the "pre-emphasis filter `y[n] = x[n] − 0.97x[n−1]` to mitigate Opus smearing" — pre-emphasis *amplifies*
   high-frequency content (including codec noise); it does not recover what Opus discarded, and it shifts the input
   distribution away from what AASIST was trained on.

**Fix:** drop both from the inference path. Use RawBoost (and ideally explicit Opus/AAC re-encoding augmentation)
**only when fine-tuning** AASIST-L on codec-degraded data. At inference, do nothing to the waveform beyond
16 kHz mono decode, and handle codec degradation by **retraining**, not by filtering.

### E6. ">300% error-rate spike under compression" and "92% false-positive rate" — unsourced 🟠

I grepped all 13 papers' full text. **"92%" appears in none of them.** Neither does "over 90% … cheapfakes", nor
"8.2x speedup", nor "530 million". These read as invented precision.

The good news: **you don't need to invent a number, the real one is stronger and directly citable.**
ASVspoof 2021 Table VI (DF track, compressed/in-the-wild, all compressors pooled):

- Best challenge system: **15.63% EER** — versus **0.99% EER** for AASIST-L on ASVspoof 2019 LA.
- A trivial VAD-only "detector" scores **37.59% EER** on that track.

That is a ~16× absolute degradation from lab to compressed-field audio, from the paper itself. Use it.

### E7. `Gemini 3.8 Flash` vs `Gemini 2.0 Flash` vs `deepseek-chat` — three names, one model slot 🟠

Internal inconsistency that will bite in code:
- PRD §4.1/§6.2/§8: `Gemini 3.8 Flash`, SDK call `model="gemini-3.8-flash"`.
- `docs/TEST_VERIFICATION_AND_BENCHMARK_PLAN.md`: "Gemini **2.0** Flash JSON validation".
- PRD header: "**DeepSeek V4 / V4.1 Flash**"; §8 Prompt 6 code: `model="deepseek-chat"`.
- PRD §8.1 also says "Gemini 3.8 Flash SDK" but `requirements.txt` pins `google-genai==3.6.1` (a real, current
  package — not evidence of a "3.8" model).

I can't validate model IDs for a provider's catalogue from here, and I won't assert which IDs are live. **The
defensible position:** do not hard-code a model string in a design doc. Read it from config, verify it against the
provider's current `models.list()`, and make the doc say "current Flash-tier Gemini model (verify ID at build time)".

---

## 4. Internal contradictions (the docs disagree with each other)

These are free to fix and a jury *will* notice them. The pattern is characteristic of documents generated in
separate passes and never reconciled.

| # | What conflicts | Where |
| :--- | :--- | :--- |
| C1 | **End-to-end latency target is 3 different numbers**: "< 3.0 s", "≤ 2.5 s", "≤ 2.2 s" | §1.2 / NFR-01 / rubric + test plan |
| C2 | **RAM ceiling is 4 different numbers**: "< 950 MB", "< 1.5 GB", "< 1.2 GiB" | §4.2 table / NFR-02 / rubric, test plan, Phase 4 |
| C3 | **A stage violates its own SLA**: Tier 3 "**< 800 ms**" but the table says **650–820 ms**; Tier 4 "**< 200 ms**" but table says **140–210 ms** | §1.2 vs §4.2 |
| C4 | **Totals don't match the stated range**: 70+5+20+650+140+850 = **1,735 ms**; 110+12+32+820+210+1150 = **2,334 ms**. Stated "~1.7–2.3 s" ✅, but NFR-01's 2.5 s must also absorb FastAPI overhead, keyframe extraction on 60 s video, and retries — no headroom | §1.2 vs §4.2 |
| C5 | **AASIST-L latency**: "under 25 ms" (§2.1, §6.2) vs "20–32 ms" (§4.2) vs "**< 35 ms**" (§1.2) | three sections |
| C6 | **The LLM fallback cannot meet the SLO**: fallback triggers at "> 1.8 s", then DeepSeek adds its own latency — guaranteed breach of a 2.5 s budget | §8 Prompt 6 vs NFR-01 |
| C7 | **VCS = 100 for "PDQ matched with verified official news"** — but no such index exists anywhere in the architecture. Tier 1 only indexes *debunks* | §5.4 vs §4.1 |
| C8 | **FR-09 uses "forwarding frequency metadata"** — the bot receives at most a forwarded/frequently-forwarded boolean, not frequency. The 40-point weight on that boolean is arbitrary | FR-09 vs §9.1 |
| C9 | **Tier 1 claims a Chromaprint "64-bit" fingerprint.** Chromaprint emits a sequence of 32-bit sub-fingerprints, not a 64-bit hash, and no Python binding (`pyacoustid`) is in `requirements.txt` | §4.1 Stage 1 vs requirements |
| C10 | **"Thread-safe FAISS `IndexBinaryFlat`"** — the document also lists a `faiss_store.py` "thread-safe persistence" layer, but FAISS indexes are not safe for concurrent `add`; and no `sqlalchemy`/`duckdb` is pinned despite `database/models.py` being described as an ORM | §8.1 vs requirements |
| C11 | **Privacy NFR says zero persistent retention**, yet Stage 5 ships the full transcript to Gemini/DeepSeek. That is third-party retention of user-derived content and needs an explicit DPDP-Act note + consent, or it contradicts NFR-03 | NFR-03 vs Stage 5 |
| C12 | **Threat model includes vernacular lip-sync (Wav2Lip/SadTalker) in §1.1, but no component detects it.** §9.1.3 then reasons about "LipForensics temporal mouth features" and frame-rate-based weighting — for a model that is not in the pipeline | §1.1 / §9.1.3 vs §4.1 |
| C13 | **"50 concurrent requests" vs "< 1.5 GB peak RAM"** — arithmetically impossible; see A6 | NFR-05 vs NFR-02 |
| C14 | **`OMP_NUM_THREADS=4` in the env guide, `cpu_threads=8` in the ASR prompt, `intra_op_num_threads=4` in the ONNX prompt, torch left at 16.** On a 16-thread laptop this oversubscribes and *increases* latency | env doc §4 vs §8 Prompts 3–4 |
| C15 | **Python "3.11+"** in PRD §6.1 vs **3.12.16** everywhere else | §6.1 vs env doc |
| C16 | **Test plan says "WER < 25% on clean audio"** — unachievable for whisper-small on Indic (Tamil 35.2, Telugu 98.2, Bengali 104.4 on *clean read Fleurs*) | test plan vs Table 13 |

---

## 5. Architectural flaws (the ones that actually matter)

These are design-level, not typos. Fixing the numbers will not fix these.

### A1. Tier 4 does not solve the problem it is assigned 🔴

Out-of-context (OOC) misinformation is defined by **temporal and geographic mismatch**: an authentic 2018 Haryana
drill presented as "happening now in Sector 4". SigLIP measures **semantic image↔text alignment**. Consider:

- Real 2018 riot footage + "riot in Bangalore right now" → **high** SigLIP similarity (both about riots) → the
  detector *misses* the cheapfake. This is precisely the dominant Indian case.
- Authentic video + long panicky caption full of extra urgency words → **lower** similarity → *false alarm*.

SigLIP alignment is close to orthogonal to the thing being detected. Where it *can* help is "image shows a cricket
match, audio claims a chemical leak" — a small subset. **OOC detection fundamentally requires provenance**
(*where/when did this media first appear?), not pixel-text similarity.

**Fix (pick one, in order of value):**
1. **Provenance tier** — reverse-image/video search against a dated news corpus (Google Lens / Bing Visual Search /
   TinEye API), which returns "this image first appeared 2018-08-14". This is the *real* answer to cheapfakes.
2. **Claim-vs-evidence retrieval** — extract the claim (`when`, `where`, `who`), retrieve dated fact-check/news
   articles, and let the LLM compare *dates and places*. Cheap, and directly targets the failure mode.
3. Demote SigLIP to a **weak prior / sanity check** with a graded score, never a decision boundary.

### A2. Every threshold is uncalibrated — and the test plan tests them against themselves 🔴

`S_audio > 0.75`, `max_sim < 0.22`, `τ ≤ 30`, `PVI` weights `40/25/20/15`, `VCS` weights `0.35/0.40/0.25`,
`IoU > t_i`, `SBERT < t_s`. Not one has a calibration procedure or a calibration set. Worse:

- `0.22` is presented with two decimal places as though derived. It is presumably invented. SigLIP's similarity
  scale depends on the model, the language, and the text length — a single global constant is meaningless, and
  `config.json` shows `model_max_length: 64` (see A4).
- The test plan's pass criterion is *"P_match < 0.25 triggers out-of-context flag"* — that asserts the code does
  what the code does. It tests nothing about correctness.

**Fix:** define one held-out calibration split, pick thresholds by maximising F1 or constraining FPR on *it*, and
report the operating point with a confidence interval. Even 50 labelled items per class makes this defensible;
zero makes it indefensible.

### A3. Video matching by 3–5 PDQ keyframes will mostly miss 🔴

Tier 1 hashes "3–5 keyframes at 1 fps", but a 30 s forward is 30 candidate frames, and the indexed debunk has its
own unknown frames. For a match you need the *same* frame within Hamming 30. With uniform sampling this is a
low-probability coincidence, and A1-scale evidence (E3: <5% crop breaks the threshold) makes it worse, because
WhatsApp's 480p H.264 re-encode reshapes the frame.

**The document cites the TMK+PDQF paper but only uses PDQ.** Meta's video solution is `vPDQ`/TMK+PDQF precisely
because per-frame PDQ over sampled frames is unreliable. Either (a) adopt vPDQ/TMK for video, or (b) sample far more
frames (10–20) and accept the latency/FP trade-off, or (c) scope Tier 1 to images/audio only and be explicit that
video is handled by the (weak) Tier 4.

### A4. SigLIP truncates at 64 tokens — the transcript will not fit 🔴

Verified from the model's own `tokenizer_config.json`: `"model_max_length": 64`.

A 30-second Indic voice-note transcript is easily 80–150 tokens (and Indic scripts tokenise worse than English).
**Tier 4 will silently embed only the first ~64 tokens of the transcript** and then compare that fragment to the
image. This is a real, silent bug in the design, not a nuance.

**Fix:** summarise/chunk the transcript to ≤64 tokens before embedding, or embed 3 overlapping 64-token chunks and
aggregate, or use an encoder with a longer context. Pick one and state it in the contract.

### A5. The VCS formula is not a verdict — it is a random-number generator with weights 🟠

```
VCS = (1 − S_audio)·0.35 + sim(v,t)·0.40 + (1 − PVI/100)·0.25
```

Three problems:
1. **It rewards absence of evidence.** A benign message that is not synthetic, has decent image-text similarity,
   and is not panicky scores **100 = "authentic"** — with *no* provenance check whatsoever. A fact-checking tool
   must never output "VERIFIED AUTHENTIC" for "we found nothing wrong". That is the single most dangerous output
   in the product.
2. **`(1 − PVI/100)` treats urgency as evidence of falsity.** A genuine flood warning, a real curfew notice, a real
   kidnapping alert are all high-PVI. This systematically mislabels true emergencies — the worst possible error for
   a public-safety tool in India.
3. The weights are unnormalised magic; `S_audio` and `sim` live on different, uncalibrated scales.

**Fix:** make the verdict **evidence-gated**, not score-gated:

| Evidence found | Verdict |
| :--- | :--- |
| PDQ hit on a known debunk | `FALSE` / `MISLEADING_CONTEXT` — high confidence |
| Voice-clone score above a *calibrated* FPR budget | `SYNTHETIC_SPEECH` |
| Contradicted by retrieved dated evidence | `MISLEADING_CONTEXT` |
| **Nothing found** | **`UNVERIFIED` — never `AUTHENTIC`** |

Report the component scores as *forensics*, not as a fused percentage. A four-class verdict where one class is
"we don't know" is more accurate *and* more defensible than a fake 0–100.

### A6. "50 concurrent requests" cannot coexist with "1.5 GB peak RAM" 🟠

Per request: whisper-small int8 ≈ 240 MB of weights, SigLIP ≈ 200 MB int8 (≈800 MB fp32), plus runtime. Even with
models loaded once and shared, every concurrent generation allocates activations and buffers. The table's own
numbers (480 MB + 310 MB) imply that ~2–3 in-flight requests saturate 14 GB.

**Fix:** an explicit `asyncio.Semaphore(1..2)` around inference, a bounded queue, and a stated p95 latency *under
load*. Claim "50 concurrent connections accepted; inference serialised to 2 workers" — that is true, honest, and
still impressive.

### A7. The LLM is the last line of defence and the least constrained 🟠

- "**Fluent generation … with zero hallucinations**" (§6.2) is a false absolute, in a fact-checking product.
- The LLM receives the forensic dict and emits `verdict_category` + `authenticity_score` + `regional_explanation`
  + `whatsapp_shareable_text`. **Nothing constrains the explanation to the evidence.** It can invent a debunk
  date, a source, or an "AltNews Fact Check #8491" — the sample response literally shows a fabricated citation
  format. If that reaches a WhatsApp group, the tool becomes a misinformation amplifier.
- The system prompt asks it to be a "fact-checking journalist" — that framing invites free composition.

**Fix:** (a) the verdict must be computed by deterministic code from evidence, never by the LLM; (b) the LLM gets a
*template* with slots filled from retrieved records, and is only allowed to rewrite tone/language; (c) hard rule:
if no `debunk_url` is present in the input, the output may not contain a source name or URL; (d) validate with the
Pydantic schema *and* a citation-grounding check (every proper noun / URL in the output must appear in the input).

### A8. No offline/demo fallback for the cloud tier 🟠

Stage 5 is a cloud API. A capstone viva happens on campus wifi. One timeout and the demo shows a stack trace.
AASIST has a "fallback dummy inference" in Prompt 3 but the *most visible* tier has none.

**Fix:** a deterministic template generator (verdict + 3 bullets + shareable text, from evidence only) that runs
when the API is unavailable. **Build this first, not last** — it is also the fallback that makes A7 safe.

### A9. Abstention, uncertainty and "I don't know" are absent from the product 🟠

Low ASR confidence + low image quality + no hash hit is the *modal* case for real forwards. The schema has no
`UNVERIFIED`/"insufficient evidence" state with a calibrated confidence, and no user-facing way to say "send more
context". For a public-safety tool in a low-literacy context, "we cannot verify this" delivered clearly is more
valuable than a confident wrong answer — and it is trivially implementable.

### A10. Naming/positioning risk in the pitch 🟠

The project calls itself a "Deepfake Detector" while the evidence (Papers 05, 11, 12) says the dominant threat is
*recycled authentic media*. That is a strength — but the document tries to cover deepfake video (Sora/Runway,
lip-sync), voice clones, OOC images, OOC video, and vernacular ASR simultaneously, with a 5-tier pipeline on a
laptop CPU. **The scope is the biggest risk to the project, not any single model.** See Section 11.

---

## 6. Model selection, component by component

| Component | Verdict | Reasoning |
| :--- | :--- | :--- |
| **AASIST-L** | ✅ Good choice, ⚠️ wrong operating context | Best accuracy-per-KB in anti-spoofing, and a real paper-backed justification for CPU. But 0.99% EER is ASVspoof-2019-LA *lab* data. On compressed in-the-wild audio the field's best is ~15.6% EER (ASVspoof 2021 DF). An unmodified 2019-LA checkpoint on WhatsApp Opus is likely **25–40% EER**. Choose it — but (a) fine-tune with codec augmentation, (b) evaluate on ASVspoof 2021 DF, (c) remove the fake "RawBoost at inference" step (E5). |
| **faster-whisper-small** | ⚠️ Wrong size, wrong model family | The *engine* choice is right (CTranslate2 INT8 on Zen 4 is a good CPU decision). The *model* is wrong: whisper-small is unusable for te/bn and marginal for hi/ta (E1). Use `whisper-large-v3-turbo` (much better Indic, still CPU-feasible with int8) or an AI4Bharat Indic checkpoint, and **evaluate on Gramvaani-style telephone speech**, not Fleurs. Also: `initial_prompt` in Hindi (Prompt 4) actively harms non-Hindi audio — Whisper's prompt biases decoding and can force hallucination into Hindi. Language-ID first, *then* a language-matched prompt. |
| **SigLIP multilingual** | ⚠️ Keep, demote | Reasonable encoder, and the "no translation pivot needed" argument is genuinely nice. But: uncalibrated global threshold (A2), 64-token truncation (A4), and it does not detect OOC (A1). Also note the paper validates on XM3600's 36 languages; Indic retrieval quality is well below English, so **any threshold must be per-language**. |
| **Meta PDQ + FAISS** | ✅ Right, with a wrong recall claim | Correct primitive, correct index choice, correct threshold direction. Fix the recall claim (E3), add vPDQ for video (A3), and add `imagehash` only as a *secondary* signal (its own recall across crops is worse). |
| **Gemini/DeepSeek for the fact card** | ⚠️ Fine for prose, fatal for verdicts | As a vernacular *re-phraser* it is a good, cheap choice and avoids 8 GB of local weights. As a *verdict generator* it is unacceptable (A7). Also removes the offline demo (A8). |
| **Skipped: no visual deepfake detector** | ⚠️ Acceptable but must be stated | Not building LipForensics is the right call for 14 days on CPU. But then **remove lip-sync from the threat model** — do not claim coverage you don't have (C12). |

**Selection rationale quality:** the *alternatives-considered* column in §6.2 is a genuine strength (AASIST-L vs
Wav2Vec2 at 317M params is exactly the right comparison). Keep that table; fix its numbers.

---

## 7. Dataset & evaluation — the weakest part of the project

This is where a capstone lives or dies, and it is currently the thinnest section.

### D1. The "50-sample benchmark" does not exist 🔴 (executed and confirmed)

I ran `tools/mock_benchmark_dataset_generator.py`. The docstring promises 20 debunk + 10 cheapfake + 10 voice-clone
+ 5 authentic + 5 edge = **50**. Actual output:

```
TOTAL SAMPLES: 30
Counter({'KNOWN_DEBUNK': 20, 'SYNTHETIC_VOICE': 10})
```

- **30 items, not 50.** The cheapfake, authentic, and edge-case loops are simply absent from the code.
- **Zero authentic samples.** You cannot compute precision, specificity, or false-positive rate without true
  negatives. The single most important number for this product (how often it wrongly flags a genuine family video)
  is **unmeasurable** with this dataset.
- `is_silent` is defined but never called; the declared type `SYNTHETIC_VOICE` doesn't match its own
  `ground_truth_verdict` of `SYNTHETIC_VOICE_CLONE`.
- **The samples are semantically void.** The "images" are solid-colour 512×512 canvases with text drawn on them, and
  the "synthetic voices" are 440/880 Hz sine tones. PDQ on a solid colour is a constant; AASIST-L on a sine sweep
  produces whatever the network feels like. **Any pass/fail from this set is noise.** It verifies that code runs,
  not that it detects. Do not put its results in the report.

### D2. No authentic/negative class anywhere in the plan

The test plan's pass criteria are all one-sided ("synthetic > 0.75", "flag when < 0.25"). A detector that flags
everything passes every one of those tests. **Every metric must be reported with both FPR and recall.**

### D3. No WhatsApp-simulation protocol

NFR-04 asserts ">95% stability across WhatsApp re-encoding", but nothing in the repo defines the transform. This is
easy, cheap, and would substantially raise the credibility of everything else: publish one `ffmpeg` recipe used to
degrade every test file, e.g.

```
audio: ffmpeg -i in.wav -c:a libopus -b:a 24k -ar 16000 -ac 1 out.ogg
video: ffmpeg -i in.mp4 -vf scale=-2:480 -c:v libx264 -crf 32 -r 25 -c:a aac -b:a 64k out.mp4
```

and report every metric at both "clean" and "WhatsApp-simulated". This is the difference between "we think it
works" and "we measured it under the deployment condition".

### D4. n=50 cannot support any claim

Each sample is 2 percentage points; the 95% Wilson interval on 45/50 correct is roughly ±9 points. State n, state
the CI, and never say "95% accurate" from a 50-item set. If the goal is a defensible demo, aim for **≥100 per
class** from public sources.

### D5. Where the real data should come from

| Need | Public source | Note |
| :--- | :--- | :--- |
| Compressed audio spoofing | **ASVspoof 2021 DF** | Exactly the codec/in-the-wild condition; free, and the honest number to report |
| Lab baseline | ASVspoof 2019 LA | For the "we reproduce 0.99% EER" sanity check |
| OOC image/text pairs | **NewsCLIPpings** | Purpose-built, with entity-swap protocols |
| Indic ASR in the wild | Vistaar / Gramvaani | Telephone Hindi is the closest analogue to voice notes |
| Indian debunks | AltNews / BoomLive / Factly (attribution + ToS check) | Must be *dated*; that date is what makes OOC detectable (A1) |

Also: the doc references a "TakHemlata/**SSL_Anti-spoofing**" checkpoint as the source for exporting **AASIST-L**.
That is the wrong repo — SSL_Anti-spoofing is the wav2vec2 system; AASIST weights live in `clovaai/aasist`. Fix
before someone loses a day to it.

---

## 8. Engineering, packaging, ops

- **There is no code.** `backend/` contains one file: `requirements.txt`. All 14 modules, 7 test files, the React
  app, the Dockerfile and the `tools/export_aasist_onnx.py` referenced by the env guide **do not exist**. The
  project's real status is "design complete, implementation 0%". The other agent must be told this plainly.
- **`requirements.txt` gaps** (verified as *absent*): `sentencepiece` (**required** — the SigLIP multilingual
  tokenizer is `sp_model_kwargs`/SentencePiece based, per the HF `tokenizer_config.json`), any VAD
  (`silero-vad`/`webrtcvad` — the test plan references a "VAD pre-filter" that no dependency provides), any
  Chromaprint binding (`pyacoustid`) despite Stage 1 promising it, `sqlalchemy`/`duckdb` despite an ORM being
  specified, and any observability/retry/rate-limit library.
- **`--extra-index-url https://download.pytorch.org/whl/cpu`** in a requirements file is a **dependency-confusion
  risk**: every package in the file becomes resolvable from that index. Use `--index-url` for torch plus an
  explicit `--extra-index-url https://pypi.org/simple`, or split the torch install into its own step.
- **No lock file, no resolution test.** Pins are all real (good), but nothing proves they coexist. Add
  `pip install --dry-run -r backend/requirements.txt` to CI.
- **File-upload attack surface**: untrusted media → `ffmpeg`/PyAV is a well-known RCE/DoS surface. No upload size
  cap, no content sniffing, no sandboxing, no rate limiting is specified. Add size limits, a hard `ffprobe`-gated
  whitelist, and per-IP rate limits.
- **`/dev/shm` fallback to `tempfile.TemporaryDirectory`** is disk — it silently violates NFR-03. Make the fallback
  explicit and fail-closed.
- **Missing entirely:** README, `.env.example`, CI, model card / datasheet, licence and data-provenance statement,
  risk register, and any cost model for the LLM tier.

---

## 9. Documentation hygiene (matters for the viva)

The master blueprint is **leaking the generating agent's own scaffolding** into a deliverable:

- Line 1: `DeepInvestigator pipeline completed.` / `**Investigation Findings**:`
- Final line: `Thoroughly review the findings above. Carefully check if they fully address every single aspect of
  the user's question … Iterate if necessary following the **Workflow** in your system prompt.`
- Citations point to `file:///run/media/dinesh/ACBCCA5CBCCA20A6/...` — a local absolute path that resolves nowhere
  on any other machine, with meaningless `#L1-L1` anchors, and the claim that they were "byte-verified against their
  official arXiv/IEEE/ACM releases" is unsupported by a link to a local file.
- **§3 "Critical Review & Corrections of Prior Attempt"** is an internal audit artefact. Tone aside ("misquoted the
  primary metric by nearly 3x!", "The prior author hallucinated the equation"), handing a jury a table of your own
  model's past errors is a gift to the examiner. Move it to an appendix, or delete it — and note that **it contains
  two of the errors in Section 3 itself** (E1 Bosnian/Bengali, E2 accuracy/AUC).
- Size claims drift: "45.5 MB total" — actual `Research Papers/` is ~44.0 MB (`Base Papers/` = 15,632,849 B ≈ 15.6 MB
  ✅, top level 28.4 MB, total ≈ 44.0 MB).

---

## 10. Feasibility and realistic accuracy

### 10.1 Schedule

The 14-day plan (Phase 1–4) is **~3–4 weeks of solo work compressed into 14 days**. Underestimates:

| Task | Doc's estimate | My estimate |
| :--- | :--- | :--- |
| AASIST-L → ONNX → INT8, verified numerically vs PyTorch | Days 1–3 (shared) | **2–3 days alone** (graph-attention + slicing ops need debugging; wrong source repo referenced) |
| Curate 500 real debunk hashes from AltNews/BoomLive | Day 1 | **2–3 days** (scraping, ToS, dedup, dating) |
| SigLIP ONNX INT8 export + numeric parity | Days 4–8 | **2–3 days** — or **skip it**, use torch CPU fp32 |
| 6 services + FastAPI + webhook | Days 4–8 | 4–5 days |
| React simulator + inspector | Days 9–11 | 3 days |
| Evaluation with real labels + report | Days 12–14 | **not budgeted at all** — needs 2–3 days minimum |

**Also note the plan has no slack for evaluation, which is the part that earns marks.** Reallocate: Phase 1 → 4 days,
and *move benchmark construction to Phase 2*, not Phase 4.

### 10.2 Latency (my forecast, unmeasured)

The doc's per-stage numbers sum to 1,735–2,334 ms **before** the costs it omits:

- **ASR runs twice.** The doc asks for both `task="transcribe"` *and* `task="translate"` "simultaneously". CTranslate2
  supports one task per call — this is **two full decodes**, not one. Expect ~1.3–1.6 s, not 650–820 ms. (Better:
  drop the translate pass and translate from the transcript in Stage 5.)
- **ffmpeg on a 60 s 480p forward** is realistically 250–800 ms, not 70–110 ms.
- Model loading/warm-up, Pydantic validation, JSON serialisation, and network to the LLM.

**Realistic total first-request: 3.5–5 s.** Warm, audio-only, Hindi: **~2.5–3.5 s**. So NFR-01 (≤2.5 s) is likely
**not** met for video. Either loosen the SLO to ≤4 s and say so, or cap video length and keyframes.

### 10.3 Accuracy (my forecast, with reasoning)

| Tier | Realistic performance on genuine WhatsApp forwards | Why |
| :--- | :--- | :--- |
| **1. PDQ/debunk hit** | **Precision very high** (>95%) when matched; **recall 40–60%** for images already in the index, **much lower for video** | E3: format re-encode is fine (~99.9%), but crops/overlays/watermarks break τ≤30; A3: sampled keyframes miss |
| **2. AASIST-L** | 2019-LA checkpoint, no codec fine-tune: **EER 25–40%** on Opus audio. With codec-augmented fine-tuning: **10–20%** | ASVspoof-2021-DF best = 15.63% EER; trivial VAD baseline = 37.59% |
| **3. whisper-small ASR** | Hindi/Tamil **~45–60% WER** after Opus; Telugu/Bengali/Marathi/Kannada **>100% (unusable)** | E1; Fleurs is the *clean* upper bound |
| **4. SigLIP OOC** | **Near-chance** on the actual OOC task; useful only for gross mismatch | A1 (semantic ≠ temporal/geographic), A2, A4 |
| **5. LLM card** | Fluent and on-brand; **verdict correctness gated by tiers 1–4**; adds hallucinated-citation risk | A7 |

**End-to-end verdict accuracy, balanced real-world mix, as specified: I'd forecast 55–70%**, dominated by Tier 1.
Precision on "we found a known debunk" would be high; precision on "this is out of context" would be poor.

### 10.4 The reframing that fixes the accuracy story

Do not sell it as a detector. Sell it as a **triage system with an honest abstain class**:

> "Of forwards matching our dated debunk index, we resolve them in <100 ms at ~99% precision. Everything else is
> returned as `UNVERIFIED` with the forensic signals attached, so a human fact-checker spends their time on the
> 40% that is genuinely new."

That claim is **achievable, measurable in 14 days, and defensible under questioning** — which the current
"detects deepfakes, voice clones, and cheapfakes in 2.2 seconds" claim is not.

---

## 11. Prioritised fix list

**P0 — do before writing another line of code**
1. Rewrite the verdict logic: evidence-gated, add `UNVERIFIED`; **never** output "AUTHENTIC" from absence of
   evidence; remove the LLM's authority over the verdict (A5, A7).
2. Build a real benchmark: ≥100/class, includes authentic negatives, generated from public datasets + a documented
   WhatsApp-degradation `ffmpeg` recipe (D1–D5).
3. Replace whisper-small with `whisper-large-v3-turbo` or an Indic checkpoint, and **cut the language claim to what
   you measure** (E1, C16).
4. Delete the fake `0.22` threshold and the fake `RawBoost`/pre-emphasis inference step (A2, E5).
5. Reconcile the contradictions: one latency number, one RAM number, one model ID (C1–C16).

**P1 — architecture**
6. Add a provenance/retrieval tier; demote SigLIP to a weak prior (A1).
7. Chunk the transcript to ≤64 tokens for SigLIP (A4).
8. Add vPDQ/TMK for video, or scope Tier 1 to images (A3).
9. Semaphore + bounded queue for concurrency; state the honest p95 (A6).
10. Deterministic template fact-card generator as the offline path (A8).
11. Fix the requirements file (sentencepiece, VAD, sqlalchemy, index-url) (Section 8).

**P2 — credibility**
12. Re-verify **every** number in the PRD against the PDFs; fix E1–E7, especially PDQ recall and Bengali.
13. Delete the leaked agent scaffolding and local absolute paths; move §3 to an appendix (Section 9).
14. Remove lip-sync from the threat model, or state it as out of scope (C12).
15. Add: README, model card, data-provenance statement, risk register, DPDP-Act note for the cloud LLM (C11).

---

## 12. Verification prompt — hand this to the other agent

Copy everything inside the fence. It is written to force independent checking rather than agreement.

```text
You are auditing an audit. Do not take anything I give you on trust, and do not "agree to be helpful".
Your job is to independently verify a list of claims, and to tell me which ones are TRUE, FALSE, or
UNVERIFIABLE — including the possibility that the auditor is wrong.

CONTEXT
Project: "WhatsApp Panic Shield" — an Indic-language fact-checking pipeline
(PDQ perceptual hash -> AASIST-L audio anti-spoof -> faster-whisper ASR -> multilingual SigLIP
cross-modal check -> LLM-generated vernacular fact card).
Audit report: docs/ARCHITECTURE_AUDIT_AND_FEEDBACK.md
Source papers: Research Papers/ (13 PDFs) and Research Papers/Base Papers/ (5 PDFs).

METHOD — use the actual artefacts, not your memory
1. For every claim about a paper, extract the text and quote the exact line:
       pdftotext -layout "Research Papers/<file>.pdf" /tmp/<file>.txt
   Then grep for the number and cite `file:line` plus the surrounding 3 lines. If you cannot find the
   number, say so explicitly and state what the paper DOES say about that quantity.
2. For claims about libraries/versions, check the package index and the real model config, e.g.
       pip index versions <pkg>
       curl https://huggingface.co/<model>/raw/main/config.json
3. For claims about code, run it. Do not eyeball it.
4. Never accept "it's probably fine". Either you have evidence, or the verdict is UNVERIFIABLE.

CLAIMS TO VERIFY — answer each TRUE / FALSE / PARTLY / UNVERIFIABLE, with evidence

A. Paper facts
 A1. Whisper paper Table 13 (Fleurs WER), row "Whisper small": Bengali is 104.4, and 39.4 belongs to
     Bosnian. Also report the whisper-small values for Hindi, Tamil, Telugu, Marathi, Kannada.
 A2. LipForensics Table 4: on LQ (c40) LipForensics achieves 94.2% *accuracy* and 98.1% *AUC* — i.e. the
     PRD mislabels 94.2 as AUC.
 A3. The PDQ report (paper 13) does NOT support ">98% recall across re-encodings, cropping and borders".
     Find what it says about (i) format changes, (ii) watermarks/text overlays, (iii) crops of <5%,
     (iv) rotation. Quote the sentences.
 A4. NewsCLIPpings: what is the human accuracy reported in Table 6 for (i) all samples, (ii) pristine pairs,
     (iii) falsified pairs? Does the paper support a claim that "humans are deceived 64% of the time"? Be
     precise about which denominator makes that claim true.
 A5. AASIST Table 2: AASIST-L = 85K params / min t-DCF 0.0309 / EER 0.99%; AASIST = 297K / 0.0275 / 0.83%.
 A6. Reis et al. (paper 05): 82.2% is the India figure, 40.7% is Brazil, 71.7% excludes one outlier.
     CRITICALLY: state the exact denominator — is it "of all misinformation circulating", or "of the shares
     of the 205 fact-checked images in the sampled public groups"? Quote Table 1.
 A7. ASVspoof 2021 (paper 09) Table VI: what is the best reported EER on the DF track, and what EER does a
     VAD-only baseline achieve? Is there any ">300% increase" statement in the paper?
 A8. RawBoost (paper 08): does RawBoost simulate Opus/AAC codecs, or is it a noise augmentation? Quote the
     description. Does the paper recommend applying it at inference time?
 A9. COSMOS (paper 02): confirm S_IC = max_i(b_i^T c), the 300-d embeddings, and the two-caption
     IoU + SBERT test-time rule.
 A10. Do the strings "92%", "over 90%", "8.2x", "530 million" appear anywhere in the 13 papers? Check with grep.

B. Repo facts
 B1. Run tools/mock_benchmark_dataset_generator.py in a scratch dir. How many samples does it actually
     produce, and how many are authentic (true negatives)? Does this match its own docstring?
 B2. List every source file the PRD's §8.1 directory layout specifies, and mark which ones actually exist.
 B3. Imports used by the design that are NOT in backend/requirements.txt. Specifically test: is
     `sentencepiece` required by google/siglip-base-patch16-256-multilingual's tokenizer? Is any VAD library
     pinned? Is any Chromaprint binding pinned? Is any SQLAlchemy/DuckDB pinned?
 B4. Does google/siglip-base-patch16-256-multilingual's tokenizer_config.json set model_max_length, and to
     what? What does that imply for embedding a 30-second voice-note transcript?
 B5. Sum the per-stage latencies in PRD §4.2. Does the total fit inside NFR-01? Which individual stages
     exceed their own stated SLA in §1.2?
 B6. Collect every distinct value stated for (i) end-to-end latency, (ii) peak RAM, (iii) the LLM model name,
     across all four docs. List them side by side.

C. Design reasoning — argue, don't just confirm
 C1. Does image-text semantic similarity (SigLIP cosine) actually detect out-of-context media? Construct a
     concrete Indian example (e.g. 2018 Haryana mock-drill footage captioned "live in Sector 4 today") and
     say whether each of Tier 1 and Tier 4 would fire, and why.
 C2. Is the VCS formula in §5.4 sound? What does it output for (a) a benign message with no evidence found,
     and (b) a genuine flood warning with high panic keywords? Is either output acceptable for this product?
 C3. Is "50 concurrent requests" compatible with "<1.5 GB peak RAM" given the per-stage footprints in §4.2?
     Show the arithmetic.
 C4. Should an LLM be permitted to emit the verdict and the authenticity score, or only the prose? Justify.

DELIVERABLE
Produce a table: claim ID | verdict | evidence (file:line or command output) | if FALSE, the corrected
statement. Then a short section: "Where the auditor is wrong or overstated". Do not soften a FALSE verdict,
and do not manufacture evidence for a claim you could not check — mark it UNVERIFIABLE and say what you tried.
```
