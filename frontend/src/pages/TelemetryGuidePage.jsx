import React from "react";
import { useAnalysis } from "../App.jsx";

const PIPELINE_STAGES = [
  {
    step: "1",
    name: "Preprocessor",
    detail: "In-memory decode, EXIF strip, 16 kHz mono WAV resample & keyframe extraction.",
  },
  {
    step: "2",
    name: "PDQ + FAISS",
    detail: "Tier 1 perceptual 256-bit hashing matched against certified fact-check debunks.",
  },
  {
    step: "3",
    name: "AASIST-L",
    detail: "INT8 ONNX audio anti-spoofing graph network detecting cloned or synthetic speech.",
  },
  {
    step: "4",
    name: "Whisper + SigLIP",
    detail: "Multilingual ASR transcription and cross-modal image-to-caption alignment check.",
  },
  {
    step: "5",
    name: "Fact Card",
    detail: "Evidence-gated verdict, VCS/PVI scoring & regional-script WhatsApp reply card.",
  },
];

const BENCHMARK_CHARTS = [
  {
    src: "/figures/latency_breakdown.png",
    title: "Per-Stage CPU Latency Breakdown",
    caption:
      "Measured CPU execution times across Preprocessor, PDQ+FAISS, AASIST-L ONNX INT8, Faster-Whisper ASR, SigLIP, and offline Fact Card generation.",
  },
  {
    src: "/figures/roc_curves.png",
    title: "Dual ROC Curves (Pure NumPy)",
    caption:
      "ROC curves and exact trapezoidal AUCs computed without scikit-learn for AASIST-L audio spoofing and cross-modal out-of-context detection on the mock benchmark.",
  },
  {
    src: "/figures/confusion_matrix.png",
    title: "4-Class Verdict Confusion Matrix",
    caption:
      "Ground-truth vs. predicted verdict counts across all 50 benchmark manifest entries (49 evaluated + 1 corrupt image safely rejected).",
  },
];

export default function TelemetryGuidePage() {
  const { analysis } = useAnalysis();
  const totalLatency = analysis?.latency_ms;
  const audioLatency = analysis?.audio_forensics?.inference_time_ms;

  return (
    <section className="page-container">
      <div className="page-header">
        <div>
          <h2 className="page-title">Telemetry &amp; Citizen Safety Guide</h2>
          <p className="page-lead">
            End-to-end 5-stage CPU pipeline architecture, real measured Viva benchmark
            visualizations, memory profile notes, and WhatsApp misinformation literacy tips.
          </p>
        </div>
      </div>

      {/* 5-Stage CPU Pipeline Stepper */}
      <article className="card">
        <h3 className="panel-title">5-Stage CPU Inference Pipeline</h3>
        <div className="stepper-grid">
          {PIPELINE_STAGES.map((stage) => (
            <div key={stage.step} className="stepper-card">
              <div className="stepper-number">{stage.step}</div>
              <div className="stepper-name">{stage.name}</div>
              <p className="stepper-detail">{stage.detail}</p>
            </div>
          ))}
        </div>

        <div className="telemetry-stats">
          <div className="stat-box">
            <span className="stat-label">Last Total Request Latency</span>
            <span className="stat-value">
              {typeof totalLatency === "number" ? `${totalLatency.toFixed(1)} ms` : "Run an analysis"}
            </span>
          </div>
          <div className="stat-box">
            <span className="stat-label">Last AASIST-L Inference</span>
            <span className="stat-value">
              {typeof audioLatency === "number" ? `${audioLatency.toFixed(1)} ms` : "—"}
            </span>
          </div>
          <div className="stat-box stat-box-warn">
            <span className="stat-label">Measured Memory (Parent + ASR Worker Sum)</span>
            <span className="stat-value">0.91 GiB idle &middot; 2.17 GiB peak</span>
            <span className="stat-sub">
              Exceeds 1.2 GiB target under concurrent load (1,202 MB resting, 2,113 MB peak RSS, 2,224 MB sum VmHWM with real SigLIP lazy-loaded + Whisper subprocess).
            </span>
          </div>
        </div>
      </article>

      {/* Benchmark Charts */}
      <article className="card">
        <h3 className="panel-title">Viva Benchmark Visualizations</h3>
        <p className="panel-subtitle">
          Generated directly by <code>tools/generate_viva_charts.py</code> from real local
          service runs over <code>tests/benchmark_data/manifest.json</code>.
        </p>
        <div className="charts-grid">
          {BENCHMARK_CHARTS.map((chart) => (
            <figure key={chart.src} className="chart-card">
              <img src={chart.src} alt={chart.title} className="chart-image" loading="lazy" />
              <figcaption>
                <strong>{chart.title}</strong>
                <p>{chart.caption}</p>
              </figcaption>
            </figure>
          ))}
        </div>
      </article>

      {/* Citizen Safety & Architecture Guide */}
      <div className="guide-grid">
        <article className="card guide-card">
          <div className="guide-icon" aria-hidden="true">🗜️</div>
          <h3>The WhatsApp &ldquo;Codec Trap&rdquo;</h3>
          <p>
            Every time media is forwarded on WhatsApp, it is aggressively recompressed
            (Opus audio, JPEG chroma subsampling, H.264 video transcoding) and EXIF
            metadata is stripped. Naive byte-hash (MD5/SHA-256) matching breaks instantly.
            Panic Shield uses perceptual PDQ hashing and raw waveform anti-spoofing to
            stay resilient under recompression.
          </p>
        </article>

        <article className="card guide-card">
          <div className="guide-icon" aria-hidden="true">🔒</div>
          <h3>Zero-Persistent-Disk Privacy Guarantee</h3>
          <p>
            Uploaded media bytes are read in memory and processed inside ephemeral RAM
            buffers (<code>/dev/shm</code> / <code>BytesIO</code>) with strict size
            limits and sanitized error handlers that redact internal paths. Family photos
            and private voice notes are never saved to permanent disk storage.
          </p>
        </article>

        <article className="card guide-card">
          <div className="guide-icon" aria-hidden="true">🚩</div>
          <h3>Spot Red-Flag Forwards Before Sharing</h3>
          <ul className="safety-list">
            <li>Urgent commands like &ldquo;share before delete&rdquo; or &ldquo;forward to all groups&rdquo;.</li>
            <li>No verifiable date, location, or official police / news attribution.</li>
            <li>&ldquo;Forwarded many times&rdquo; badge combined with frightening claims.</li>
            <li>Verify voice alerts directly by calling the sender or local authorities.</li>
          </ul>
        </article>

        <article className="card guide-card">
          <div className="guide-icon" aria-hidden="true">⚖️</div>
          <h3>Honest Phase 1 Model Limits</h3>
          <ul className="safety-list">
            <li>Real SigLIP runs lazily (calibrated in-sample on 12 photos, n=36), using panic-keyword gating + low similarity; subtle wrong-city/year edits are not detected (0/10 prior probe).</li>
            <li>AASIST-L flags 6/6 real Indic voices and struggles on 44.1 kHz web audio (domain shift).</li>
            <li>PDQ breaks on crops (5–20%), letterbox borders, and horizontal flips.</li>
            <li>Whisper small Indic LID is weak (Urdu confusion, 8 s Telugu timeouts).</li>
          </ul>
        </article>
      </div>
    </section>
  );
}
