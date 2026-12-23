import React, { useRef, useState } from "react";
import { useAnalysis } from "../App.jsx";
import WhatsAppBubble from "../components/WhatsAppBubble.jsx";
import { DEMO_SAMPLES, analyzeMedia } from "../services/api.js";
import { downloadVerificationBadge, isBenignForwardOnly } from "../utils/badgeCanvas.js";

const ACCEPTED_EXTENSIONS = ".mp4,.wav,.ogg,.mp3,.jpg,.jpeg,.png,.webp";

const VERDICT_META = {
  VERIFIED_AUTHENTIC: {
    label: "Verified Authentic",
    description: "No recycled debunk match or strong AI manipulation signals detected.",
    icon: "✅",
    className: "verdict-authentic",
  },
  SYNTHETIC_DEEPFAKE: {
    label: "Synthetic Deepfake",
    description: "Strong acoustic artifacts indicate likely AI-generated or cloned voice.",
    icon: "🚨",
    className: "verdict-synthetic",
  },
  MISLEADING_OUT_OF_CONTEXT: {
    label: "Misleading / Out-of-Context",
    description: "Matches a previously debunked item or conflicts with the accompanying claim.",
    icon: "⚠️",
    className: "verdict-misleading",
  },
  UNVERIFIED_RUMOR: {
    label: "Unverified Rumor",
    description: "Contains urgency or panic forwarding cues without verified corroboration.",
    icon: "ℹ️",
    className: "verdict-rumor",
  },
};

const BENIGN_FORWARD_META = {
  label: "Unverified Forward",
  description:
    "Marked as forwarded, with no panic keywords, debunk match, synthetic voice, or context mismatch detected. Check the original source before sharing.",
  icon: "🔎",
  className: "verdict-benign-forward",
};

function ScoreGauge({ title, score, subtitle, variant }) {
  const numeric = Number.isFinite(Number(score))
    ? Math.max(0, Math.min(100, Number(score)))
    : 0;
  const radius = 42;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference - (numeric / 100) * circumference;

  return (
    <div className="gauge-card">
      <div className="gauge-svg-wrap">
        <svg viewBox="0 0 110 110" className="gauge-svg" role="img" aria-label={`${title}: ${numeric.toFixed(1)} out of 100`}>
          <circle cx="55" cy="55" r={radius} className="gauge-track" />
          <circle
            cx="55"
            cy="55"
            r={radius}
            className={`gauge-fill gauge-${variant}`}
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
          />
        </svg>
        <div className="gauge-center">
          <span className="gauge-value">{numeric.toFixed(1)}</span>
          <span className="gauge-max">/100</span>
        </div>
      </div>
      <div className="gauge-copy">
        <div className="gauge-title">{title}</div>
        <div className="gauge-subtitle">{subtitle}</div>
      </div>
    </div>
  );
}

function copyTextFallback(text) {
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.top = "-9999px";
  document.body.appendChild(textarea);
  textarea.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  document.body.removeChild(textarea);
  return ok;
}

export default function LiveCheckerPage() {
  const {
    apiBaseUrl,
    targetLanguage,
    selectedFile,
    setSelectedFile,
    previewUrl,
    mediaMeta,
    caption,
    setCaption,
    isForwarded,
    setIsForwarded,
    analysis,
    setAnalysis,
    analysisError,
    setAnalysisError,
    isDemoMode,
    setIsDemoMode,
    demoSourceLabel,
    setDemoSourceLabel,
    loading,
    setLoading,
    loadDemoSample,
  } = useAnalysis();

  const fileInputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [copyFeedback, setCopyFeedback] = useState("");
  const [badgeFeedback, setBadgeFeedback] = useState("");

  function handleFileSelection(fileList) {
    if (!fileList || fileList.length === 0) return;
    setSelectedFile(fileList[0]);
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragActive(false);
    handleFileSelection(event.dataTransfer.files);
  }

  async function handleAnalyzeSubmit(event) {
    event.preventDefault();
    setAnalysisError(null);
    setCopyFeedback("");
    setBadgeFeedback("");

    if (!selectedFile) {
      setAnalysisError({
        status: 400,
        error: "MissingFile",
        message: "Please drop or choose a media file (.mp4, .wav, .ogg, .mp3, .jpg, .png, .webp) first.",
      });
      return;
    }

    setLoading(true);
    const result = await analyzeMedia({
      baseUrl: apiBaseUrl,
      file: selectedFile,
      caption,
      isForwarded,
      targetLanguage,
    });
    setLoading(false);

    if (result.ok) {
      setAnalysis(result.data);
      setIsDemoMode(false);
      setDemoSourceLabel("");
      setAnalysisError(null);
    } else {
      setAnalysisError(result);
    }
  }

  async function handleCopyReply() {
    const text = analysis?.verdict?.whatsapp_shareable_text;
    if (!text) return;
    let copied = false;
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch {
        copied = copyTextFallback(text);
      }
    } else {
      copied = copyTextFallback(text);
    }
    setCopyFeedback(copied ? "Copied WhatsApp reply!" : "Select and copy the text manually.");
    setTimeout(() => setCopyFeedback(""), 2800);
  }

  function handleDownloadBadge() {
    if (!analysis) return;
    try {
      downloadVerificationBadge(analysis);
      setBadgeFeedback("600×300 PNG Verification Seal downloaded.");
    } catch {
      setBadgeFeedback("Unable to generate PNG badge in this browser.");
    }
    setTimeout(() => setBadgeFeedback(""), 2800);
  }

  const verdict = analysis?.verdict;
  const benignForward = isBenignForwardOnly(analysis);
  const verdictMeta = verdict
    ? benignForward
      ? BENIGN_FORWARD_META
      : VERDICT_META[verdict.verdict_category] || VERDICT_META.UNVERIFIED_RUMOR
    : null;
  const displayRisk = benignForward ? "LOW-MEDIUM" : verdict?.risk_level;
  const bullets = verdict?.explanation_bullets_regional?.slice(0, 3) || [];

  return (
    <section className="page-container">
      <div className="page-header">
        <div>
          <h2 className="page-title">Live Forward Checker</h2>
          <p className="page-lead">
            Upload a WhatsApp image, voice note, or video forward to run recycled-debunk
            matching, voice anti-spoofing, cross-modal alignment, and panic scoring.
          </p>
        </div>
        <div className="demo-strip">
          {DEMO_SAMPLES.map((sample) => (
            <button
              key={sample.key}
              type="button"
              className="btn-secondary btn-compact"
              onClick={() => loadDemoSample(sample.key)}
            >
              {sample.label}
            </button>
          ))}
        </div>
      </div>

      <div className="checker-grid">
        <div className="checker-left">
          <form className="card upload-card" onSubmit={handleAnalyzeSubmit}>
            <div
              className={`dropzone ${dragActive ? "dropzone-active" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              onClick={(e) => {
                if (e.target === fileInputRef.current) return;
                fileInputRef.current?.click();
              }}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              aria-label="Drop media file or click to browse"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept={ACCEPTED_EXTENSIONS}
                className="sr-only"
                tabIndex={-1}
                aria-hidden="true"
                onClick={(e) => e.stopPropagation()}
                onChange={(e) => {
                  handleFileSelection(e.target.files);
                  e.target.value = "";
                }}
              />
              <div className="dropzone-icon" aria-hidden="true">
                {selectedFile ? "📎" : "⬆️"}
              </div>
              <div className="dropzone-title">
                {selectedFile
                  ? selectedFile.name
                  : "Drag & drop media here, or click to select"}
              </div>
              <div className="dropzone-sub">
                Supported: .mp4, .wav, .ogg, .mp3, .jpg, .png, .webp &middot; Max 50 MB
              </div>
              {selectedFile && (
                <div className="file-pill">
                  {(selectedFile.size / 1024).toFixed(1)} KB &middot;{" "}
                  {mediaMeta?.kind || "media"}
                </div>
              )}
            </div>

            <div className="form-group">
              <label htmlFor="forward-caption" className="form-label">
                Forwarded Message / Caption (optional)
              </label>
              <textarea
                id="forward-caption"
                className="form-textarea regional-text"
                rows="3"
                value={caption}
                onChange={(e) => setCaption(e.target.value)}
                placeholder="Paste the WhatsApp caption or rumour text in English, Hindi, Telugu, or Tamil..."
              />
            </div>

            <div className="toggle-row">
              <label className="switch-label">
                <input
                  type="checkbox"
                  checked={isForwarded}
                  onChange={(e) => setIsForwarded(e.target.checked)}
                />
                <span>Marked as &ldquo;Forwarded many times&rdquo;</span>
              </label>
              <span className="lang-hint">
                Output language: <strong>{targetLanguage.toUpperCase()}</strong>
              </span>
            </div>

            <div className="action-row">
              <button
                type="submit"
                className="btn-primary"
                disabled={loading}
              >
                {loading ? "Analyzing on CPU..." : "Analyze Forward"}
              </button>
              {selectedFile && (
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    setSelectedFile(null);
                    if (fileInputRef.current) {
                      fileInputRef.current.value = "";
                    }
                  }}
                >
                  Clear File
                </button>
              )}
            </div>

            {analysisError && (
              <div className="error-card" role="alert">
                <div className="error-card-title">
                  {analysisError.offline
                    ? "Backend Offline"
                    : `Analysis Error (${analysisError.status || "Client"})`}
                </div>
                <p className="error-card-body">{analysisError.message}</p>
                {analysisError.detail && (
                  <p className="error-card-detail">Detail: {analysisError.detail}</p>
                )}
                {analysisError.offline && (
                  <button
                    type="button"
                    className="btn-secondary btn-compact"
                    onClick={() => loadDemoSample("debunk_ooc")}
                  >
                    Load Offline Demo Report
                  </button>
                )}
              </div>
            )}
          </form>

          <WhatsAppBubble
            previewUrl={previewUrl}
            mediaMeta={mediaMeta}
            caption={caption}
            isForwarded={isForwarded}
            verdictCategory={verdict?.verdict_category}
          />
        </div>

        <div className="checker-right">
          {!analysis ? (
            <div className="card empty-verdict-card">
              <div className="empty-icon" aria-hidden="true">🛡️</div>
              <h3>Ready to inspect a WhatsApp forward</h3>
              <p>
                Drop an image, audio note, or video on the left and click{" "}
                <strong>Analyze Forward</strong>, or try one of the deterministic
                demo samples above to inspect every forensic view immediately.
              </p>
              <ul className="checklist">
                <li>Tier 1: Meta PDQ + FAISS perceptual debunk lookup</li>
                <li>Tier 2: AASIST-L INT8 ONNX voice clone detection</li>
                <li>Tier 3: Faster-Whisper multilingual ASR + transcription</li>
                <li>Tier 4: Cross-modal alignment &amp; Panic Virality Index</li>
              </ul>
            </div>
          ) : (
            <div className="results-stack">
              {isDemoMode && (
                <div className="demo-notice" role="note">
                  Viewing deterministic offline demo data ({demoSourceLabel}). Upload a
                  real file with the FastAPI backend running for live CPU inference.
                </div>
              )}

              <div className={`verdict-banner ${verdictMeta.className}`}>
                <div className="verdict-top-row">
                  <span className="verdict-icon" aria-hidden="true">
                    {verdictMeta.icon}
                  </span>
                  <div className="verdict-heading-group">
                    <div className="verdict-kicker">
                      {benignForward ? "UNVERIFIED FORWARD" : verdict.verdict_category} &middot; Risk: {displayRisk}
                    </div>
                    <h3 className="verdict-headline regional-text">
                      {verdict.headline_regional}
                    </h3>
                  </div>
                  <div className="auth-score-pill">
                    <span className="auth-score-num">{verdict.authenticity_score}</span>
                    <span className="auth-score-sub">Auth / 100</span>
                  </div>
                </div>
                <p className="verdict-desc">{verdictMeta.description}</p>
                <div className="verdict-meta-strip">
                  <span>Request: <code>{analysis.request_id}</code></span>
                  <span>Latency: <strong>{Number(analysis.latency_ms).toFixed(1)} ms</strong></span>
                  {verdict.debunk_source_url && (
                    <a
                      href={verdict.debunk_source_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="verdict-source-link"
                    >
                      Open Fact-Check Source &#8599;
                    </a>
                  )}
                </div>
              </div>

              <div className="gauges-grid">
                <ScoreGauge
                  title="VCS Score"
                  score={analysis.vcs_score}
                  subtitle="Veracity Confidence Score (higher = more credible)"
                  variant="vcs"
                />
                <ScoreGauge
                  title="PVI Score"
                  score={analysis.pvi_score}
                  subtitle="Panic Virality Index (urgency & forward cues)"
                  variant="pvi"
                />
              </div>

              <div className="card">
                <h4 className="section-title">Why this verdict? (Regional Explanation)</h4>
                <ul className="explanation-list regional-text">
                  {bullets.map((bullet, idx) => (
                    <li key={idx} className="explanation-item">
                      <span className="bullet-index">{idx + 1}</span>
                      <span>{bullet}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="card share-card">
                <div className="share-header">
                  <h4 className="section-title">Shareable WhatsApp Fact-Check Reply</h4>
                  <div className="share-actions">
                    <button
                      type="button"
                      className="btn-primary btn-compact"
                      onClick={handleCopyReply}
                    >
                      Copy WhatsApp Reply
                    </button>
                    <button
                      type="button"
                      className="btn-secondary btn-compact"
                      onClick={handleDownloadBadge}
                    >
                      Download 600&times;300 PNG Seal
                    </button>
                  </div>
                </div>
                {(copyFeedback || badgeFeedback) && (
                  <div className="action-feedback" role="status">
                    {copyFeedback || badgeFeedback}
                  </div>
                )}
                <pre className="share-preview regional-text">
                  {verdict.whatsapp_shareable_text}
                </pre>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
