# Evaluator Rubric & Capstone Jury Alignment Guide

**Project:** Regional-Language Deepfake, Voice-Clone & Out-of-Context WhatsApp Panic Shield  
**Target Examination:** 4th Semester B.Tech CS / AI & Data Science / UID Capstone Viva  

---

## 1. Domain Relevance & Problem Statement Rigor (Weight: 25%)
- **Academic Grounding:** Addresses the empirical finding of Reis et al. (*HKS Misinformation Review 2020*), demonstrating that **82.2% of viral misinformation in India recirculates after already being debunked**.
- **Cheapfake Reality:** Shifts focus from computationally expensive diffusion video models (Sora/Runway) to real-world Indian misinformation: unaltered disaster footage re-captioned with regional kidnapping rumors and zero-shot voice notes.

---

## 2. Multi-Modal AI Engineering & Mathematical Depth (Weight: 30%)
- **Zero-GPU Architecture:** Runs entirely on CPU (AMD Ryzen 9 Zen 4 AVX-512 VNNI) under a **$< 1.2$ GiB RAM budget**.
- **AASIST-L Graph Attention:** Utilizes 85k parameter spectro-temporal graph attention networks operating directly on 16 kHz raw waveforms with calibrated logit probabilities:
  $$P(\text{spoof}) = \sigma(\text{logit}_0 - \text{logit}_1)$$
- **SigLIP Multilingual Alignment:** Eliminates COSMOS's two-caption limitation by directly projecting Indic vernacular text (Hindi, Tamil, Telugu) into 768-dimensional vision space using pairwise sigmoid loss, calibrated via learned temperature and bias:
  $$S_{\text{align}} = \sigma(\text{sim}(v, t) \cdot e^{t'} + b)$$

---

## 3. Systems Engineering & Production Readiness (Weight: 25%)
- **Low Latency Triage:** Five-stage hierarchical filter completes verification in **$\le 2.2$ seconds** on standard CPU threads.
- **Privacy Compliance:** Ingests media into `/dev/shm` RAM tmpfs with immediate unlinking, complying with zero chat-data retention mandates.
- **Robustness Against Codecs:** Pre-emphasis normalization mitigates WhatsApp 16 kHz Opus audio and 480p H.264 macroblock compression artifacts.

---

## 4. UI/UX & Societal Accessibility (Weight: 20%)
- **Vernacular Fact Cards:** LLM synthesis generates 3-bullet explanations in the recipient's native tongue without complex forensic jargon.
- **Panic Virality Index ($PVI$):** Quantifies emotional urgency and forwarding velocity to assist community moderators and fact-checkers.
