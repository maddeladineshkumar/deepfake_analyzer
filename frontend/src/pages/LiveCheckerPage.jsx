import {
  Languages,
  ChevronDown,
  FileCheck2,
  Play,
  Image as ImageIcon,
  CirclePlay,
  AudioLines,
  X,
  ArrowRight,
  ShieldCheck,
  ArrowUpRight,
} from "lucide-react";
import PaperPlane from "../components/PaperPlane.jsx";
import React, { useRef, useState } from "react";
import { useAnalysis } from "../App.jsx";
import WhatsAppBubble from "../components/WhatsAppBubble.jsx";
import { DEMO_SAMPLES, analyzeMedia } from "../services/api.js";
import {
  downloadVerificationBadge,
  isBenignForwardOnly,
} from "../utils/badgeCanvas.js";

const ACCEPTED_EXTENSIONS = ".mp4,.wav,.ogg,.mp3,.jpg,.jpeg,.png,.webp";

const VERDICT_META = {
  VERIFIED_AUTHENTIC: {
    label: "Verified Authentic",
    description:
      "No recycled debunk match or strong AI manipulation signals detected.",
    icon: "✅",
    className: "verdict-authentic",
  },
  SYNTHETIC_DEEPFAKE: {
    label: "Synthetic Deepfake",
    description:
      "Strong acoustic artifacts indicate likely AI-generated or cloned voice.",
    icon: "🚨",
    className: "verdict-synthetic",
  },
  MISLEADING_OUT_OF_CONTEXT: {
    label: "Misleading / Out-of-Context",
    description:
      "Matches a previously debunked item or conflicts with the accompanying claim.",
    icon: "⚠️",
    className: "verdict-misleading",
  },
  UNVERIFIED_RUMOR: {
    label: "Unverified Rumor",
    description:
      "Contains urgency or panic forwarding cues without verified corroboration.",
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
        <svg
          viewBox="0 0 110 110"
          className="gauge-svg"
          role="img"
          aria-label={`${title}: ${numeric.toFixed(1)} out of 100`}
        >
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
    healthStatus,
    targetLanguage,
    setTargetLanguage,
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
    if (loading) return;
    const file = fileList[0];
    if (
      file.size > 50 * 1024 * 1024 ||
      !ACCEPTED_EXTENSIONS.split(",").some((ext) =>
        file.name.toLowerCase().endsWith(ext),
      )
    ) {
      setAnalysisError({
        message:
          "Choose a file up to 50 MB in one of these formats — " +
          ACCEPTED_EXTENSIONS.split(",").join(", "),
      });
      return;
    }
    if (isDemoMode && analysis) {
      setCaption("");
      setIsForwarded(false);
    }
    setSelectedFile(file);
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
        message:
          "Please drop or choose a media file (.mp4, .wav, .ogg, .mp3, .jpg, .png, .webp) first.",
      });
      return;
    }

    setAnalysis(null);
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
    setCopyFeedback(
      copied ? "Copied WhatsApp reply!" : "Select and copy the text manually.",
    );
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

  const samples = useRef(null);
  const report = useRef(null);
  React.useEffect(() => {
    if (analysis) report.current?.scrollIntoView({ block: "start" });
  }, [analysis]);
  function reset() {
    setSelectedFile(null);
    setCaption("");
    setIsForwarded(false);
    window.scrollTo(0, 0);
  }
  return (
    <section className="studio">
      <div className="landscape">
        <div className="hero-copy">
          <div className="eyebrow">
            <img src="/shield.svg" alt="" />
            WhatsApp deepfake analyzer
          </div>
          <h1>
            Is it <em>real?</em>
          </h1>
          <p>
            Check photos, videos, and voice notes for signs of manipulation
            before you forward them.
          </p>
        </div>
        <PaperPlane />
        <form className="workbench" onSubmit={handleAnalyzeSubmit}>
          <div className="bench-title">
            <h2>Check a forward</h2>
            <label className="language">
              <Languages size={17} />
              <select
                disabled={loading}
                aria-label="Report language"
                value={targetLanguage}
                onChange={(e) => setTargetLanguage(e.target.value)}
              >
                <option value="auto">Auto-detect</option>
                <option value="en">English</option>
                <option value="hi">हिन्दी</option>
                <option value="te">తెలుగు</option>
                <option value="ta">தமிழ்</option>
              </select>
              <ChevronDown size={14} />
            </label>
          </div>
          <div className="workspace">
            <input
              hidden
              type="file"
              ref={fileInputRef}
              accept={ACCEPTED_EXTENSIONS}
              onChange={(e) => {
                handleFileSelection(e.target.files);
                e.target.value = "";
              }}
            />
            <div className="upload">
              <button
                type="button"
                disabled={loading}
                className={"drop" + (dragActive ? " over" : "")}
                onClick={() => fileInputRef.current.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
              >
                {selectedFile ? (
                  <>
                    {mediaMeta.kind === "image" ? (
                      <img src={previewUrl} alt="" />
                    ) : (
                      <FileCheck2 size={40} />
                    )}
                    <strong>{selectedFile.name}</strong>
                    <small>
                      {(selectedFile.size / 1024).toFixed(1)} KB · Click to
                      replace
                    </small>
                  </>
                ) : (
                  <>
                    <span className="media-stack" aria-hidden="true">
                      <span>
                        <AudioLines size={30} />
                      </span>
                      <span>
                        <CirclePlay size={28} />
                      </span>
                      <span></span>
                    </span>
                    <strong>Drop your media here</strong>
                    <span>
                      or <b>choose a file</b> from your device
                    </span>
                    <small>Image, audio or video · Up to 50 MB</small>
                  </>
                )}
              </button>
              {selectedFile && (
                <button
                  type="button"
                  className="clear"
                  disabled={loading}
                  aria-label="Remove file"
                  onClick={() => setSelectedFile(null)}
                >
                  <X size={18} />
                </button>
              )}
            </div>
            <div className="inputs">
              <label htmlFor="caption">
                Message or caption <span>(optional)</span>
              </label>
              <textarea
                disabled={loading}
                id="caption"
                placeholder="Paste the message that came with the file…"
                value={caption}
                onChange={(e) => {
                  setCaption(e.target.value);
                  setAnalysis(null);
                }}
              />
              <label className="forward">
                Forwarded many times
                <input
                  disabled={loading}
                  type="checkbox"
                  checked={isForwarded}
                  onChange={(e) => {
                    setIsForwarded(e.target.checked);
                    setAnalysis(null);
                  }}
                />
              </label>
              <button className="analyze" disabled={loading}>
                {loading ? "Analyzing…" : "Analyze media"}
                <ArrowRight size={19} />
              </button>
            </div>
          </div>
          {analysisError && (
            <div className="error-card" role="alert">
              {analysisError.offline ||
              (analysisError.status >= 500 && healthStatus.state === "offline")
                ? "Analysis server unavailable. Check connection settings or try a sample below."
                : String(analysisError.message)}
            </div>
          )}
          <button
            type="button"
            className="show-samples"
            disabled={loading}
            onClick={() => samples.current.showModal()}
          >
            <Play size={13} fill="currentColor" />
            Try a sample
          </button>
        </form>
      </div>
      <dialog ref={samples} className="samples" aria-label="Sample reports">
        <button
          type="button"
          className="close"
          onClick={() => samples.current.close()}
          aria-label="Close"
        >
          <X size={19} />
        </button>
        <h2>Try a sample</h2>
        <div>
          {DEMO_SAMPLES.map(({ key }, i) => {
            const [Icon, title, type] = [
              [ImageIcon, "Recycled image", "Image"],
              [AudioLines, "Cloned voice", "Audio"],
              [ShieldCheck, "Authentic photo", "Image"],
            ][i];
            return (
              <button
                type="button"
                disabled={loading}
                key={key}
                onClick={() => {
                  samples.current.close();
                  loadDemoSample(key);
                  report.current?.scrollIntoView();
                }}
              >
                <span>
                  <Icon />
                </span>
                <div>
                  {title}
                  <small>{type} · Demo report</small>
                </div>
                <ArrowUpRight size={18} />
              </button>
            );
          })}
        </div>
      </dialog>
      {(analysis || selectedFile) && (
        <div className="report" ref={report}>
          <div className="bench-title">
            <h2>{analysis ? "Analysis report" : "Forward preview"}</h2>
            <button className="btn-ghost" disabled={loading} onClick={reset}>
              Start over
            </button>
          </div>
          <div className="report-grid">
            <WhatsAppBubble
              previewUrl={previewUrl}
              mediaMeta={mediaMeta}
              caption={caption}
              isForwarded={isForwarded}
              verdictCategory={verdict?.verdict_category}
            />
            {analysis && (
              <div className="results-stack">
                {isDemoMode && (
                  <div className="demo-notice" role="note">
                    {demoSourceLabel}. This sample report uses precomputed
                    results.
                  </div>
                )}

                <div className={`verdict-banner ${verdictMeta.className}`}>
                  <div className="verdict-top-row">
                    <span className="verdict-icon" aria-hidden="true">
                      {verdictMeta.icon}
                    </span>
                    <div className="verdict-heading-group">
                      <div className="verdict-kicker">
                        {benignForward
                          ? "UNVERIFIED FORWARD"
                          : verdict.verdict_category}{" "}
                        &middot; Risk: {displayRisk}
                      </div>
                      <h3 className="verdict-headline regional-text">
                        {verdict.headline_regional}
                      </h3>
                    </div>
                    <div className="auth-score-pill">
                      <span className="auth-score-num">
                        {verdict.authenticity_score}
                      </span>
                      <span className="auth-score-sub">Auth / 100</span>
                    </div>
                  </div>
                  <p className="verdict-desc">{verdictMeta.description}</p>
                  <div className="verdict-meta-strip">
                    <span>
                      Request: <code>{analysis.request_id}</code>
                    </span>
                    <span>
                      Latency:{" "}
                      <strong>
                        {Number(analysis.latency_ms).toFixed(1)} ms
                      </strong>
                    </span>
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
                  <h4 className="section-title">
                    Why this verdict? (Regional Explanation)
                  </h4>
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
                    <h4 className="section-title">
                      Shareable WhatsApp Fact-Check Reply
                    </h4>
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
      )}
    </section>
  );
}
