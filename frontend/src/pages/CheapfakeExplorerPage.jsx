import React, { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAnalysis } from "../App.jsx";
import { PANIC_KEYWORD_LIST, fetchDebunks } from "../services/api.js";

const FILTER_CATEGORIES = [
  "ALL",
  "KNOWN_DEBUNK",
  "OUT_OF_CONTEXT_CHEAPFAKE",
  "SYNTHETIC_VOICE",
  "VERIFIED_AUTHENTIC",
];

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildKeywordRegex(keywords) {
  const merged = Array.from(
    new Set((keywords || []).map((k) => String(k || "").trim()).filter(Boolean))
  ).sort((a, b) => b.length - a.length);
  if (merged.length === 0) return null;
  const alt = merged.map(escapeRegExp).join("|");
  return new RegExp(`(?<![\\p{L}\\p{N}_])(${alt})(?![\\p{L}\\p{N}_])`, "giu");
}

function highlightPanicKeywords(text, extraKeywords = []) {
  if (!text) return null;
  const merged = Array.from(
    new Set(
      [...PANIC_KEYWORD_LIST, ...(extraKeywords || [])]
        .map((k) => String(k || "").trim())
        .filter(Boolean)
    )
  ).sort((a, b) => b.length - a.length);

  const pattern = buildKeywordRegex(merged);
  if (!pattern) return text;
  const lowerSet = new Set(merged.map((kw) => kw.toLowerCase()));
  const parts = String(text).split(pattern);

  return parts.map((part, idx) => {
    if (lowerSet.has(part.toLowerCase())) {
      return (
        <mark key={idx} className="panic-highlight">
          {part}
        </mark>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function extractMatchedKeywords(text, backendKeywords = []) {
  const found = new Set((backendKeywords || []).map((k) => String(k).toLowerCase()));
  const safeText = String(text || "");
  for (const kw of PANIC_KEYWORD_LIST) {
    const pattern = buildKeywordRegex([kw]);
    if (pattern && pattern.test(safeText)) {
      found.add(kw.toLowerCase());
    }
  }
  return Array.from(found);
}

export default function CheapfakeExplorerPage() {
  const navigate = useNavigate();
  const {
    apiBaseUrl,
    previewUrl,
    mediaMeta,
    caption,
    analysis,
    prefillFromExplorer,
    loadDemoSample,
  } = useAnalysis();

  const [corpusState, setCorpusState] = useState({
    loading: true,
    offline: false,
    message: "",
    totalDebunks: 0,
    manifestTotal: 0,
    debunks: [],
    manifest: [],
  });
  const [searchQuery, setSearchQuery] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("ALL");

  useEffect(() => {
    let active = true;
    async function loadCorpus() {
      setCorpusState((prev) => ({ ...prev, loading: true }));
      const res = await fetchDebunks(apiBaseUrl);
      if (!active) return;
      const payload = res.data || {
        total_debunks: 0,
        manifest_total: 0,
        debunks: [],
        manifest: [],
      };
      setCorpusState({
        loading: false,
        offline: Boolean(res.offline),
        message: res.ok ? "" : res.message || "",
        totalDebunks: payload.total_debunks || 0,
        manifestTotal: payload.manifest_total || 0,
        debunks: Array.isArray(payload.debunks) ? payload.debunks : [],
        manifest: Array.isArray(payload.manifest) ? payload.manifest : [],
      });
    }
    loadCorpus();
    return () => {
      active = false;
    };
  }, [apiBaseUrl]);

  const crossModal = analysis?.cross_modal || null;
  const asr = analysis?.asr || null;
  const combinedText = [caption, asr?.transcript].filter(Boolean).join(" ").trim();
  const detectedKeywords = useMemo(
    () => extractMatchedKeywords(combinedText, crossModal?.matched_keywords),
    [combinedText, crossModal?.matched_keywords]
  );

  const calSim = crossModal?.calibrated_similarity;
  const hasCalSim = typeof calSim === "number";
  const calPct = hasCalSim ? Math.max(0, Math.min(100, calSim * 100)) : 0;

  const filteredEntries = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return corpusState.manifest.filter((entry) => {
      const type = String(entry.type || "");
      const gt = String(entry.ground_truth_verdict || "");
      if (categoryFilter !== "ALL") {
        if (categoryFilter === "VERIFIED_AUTHENTIC") {
          if (gt !== "VERIFIED_AUTHENTIC") return false;
        } else if (type !== categoryFilter) {
          return false;
        }
      }
      if (!q) return true;
      const haystack = [
        entry.id,
        entry.type,
        entry.caption,
        entry.ground_truth_verdict,
        entry.debunk_metadata?.factcheck_source,
        entry.debunk_metadata?.debunk_id,
        entry.debunk_metadata?.original_date,
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [corpusState.manifest, categoryFilter, searchQuery]);

  function handleLoadIntoChecker(entry) {
    prefillFromExplorer(entry);
    navigate("/");
  }

  return (
    <section className="page-container">
      <div className="page-header">
        <div>
          <h2 className="page-title">Cheapfake &amp; Debunk Explorer</h2>
          <p className="page-lead">
            Compare visual evidence against ASR transcripts and panic captions, and browse
            the indexed fact-check corpus returned by <code>GET /api/v1/debunks</code>.
          </p>
        </div>
        {!analysis && (
          <button
            type="button"
            className="btn-secondary btn-compact"
            onClick={() => loadDemoSample("debunk_ooc")}
          >
            Load Cheapfake Demo
          </button>
        )}
      </div>

      {/* Context Comparator */}
      <article className="card comparator-card">
        <div className="panel-header-row">
          <div>
            <h3 className="panel-title">Out-of-Context Visual vs. Claim Comparator</h3>
            <p className="panel-subtitle">
              Detects recycled real media paired with unrelated, panic-inducing captions
            </p>
          </div>
          {crossModal ? (
            <span
              className={`guard-badge ${
                crossModal.is_out_of_context ? "guard-error" : "guard-ok"
              }`}
            >
              {crossModal.is_out_of_context ? "OUT-OF-CONTEXT" : "ALIGNED"}
            </span>
          ) : (
            <span className="guard-badge guard-neutral">NO COMPARISON YET</span>
          )}
        </div>

        <div className="comparator-grid">
          <div className="comparator-visual">
            {previewUrl && mediaMeta?.kind === "image" ? (
              <img src={previewUrl} alt="Visual context preview" className="comparator-img" />
            ) : previewUrl && mediaMeta?.kind === "video" ? (
              <video src={previewUrl} controls preload="metadata" className="comparator-img" />
            ) : (
              <div className="comparator-placeholder">
                <span>🖼️</span>
                <p>
                  {mediaMeta?.name
                    ? `Current item: ${mediaMeta.name}`
                    : "Upload an image or video on Live Checker to compare visually against its caption/transcript."}
                </p>
              </div>
            )}
          </div>

          <div className="comparator-text-stack">
            <div className="text-box">
              <div className="text-box-label">Caption (panic keywords highlighted)</div>
              <p className="regional-text">
                {caption
                  ? highlightPanicKeywords(caption, crossModal?.matched_keywords)
                  : "No caption entered."}
              </p>
            </div>

            <div className="text-box">
              <div className="text-box-label">
                Whisper ASR Transcript{" "}
                {asr?.detected_language ? `(${asr.detected_language.toUpperCase()})` : ""}
              </div>
              <p className="regional-text">
                {asr?.transcript
                  ? highlightPanicKeywords(asr.transcript, crossModal?.matched_keywords)
                  : "No speech transcript available for the current media."}
              </p>
              {asr?.english_translation && asr.english_translation !== asr.transcript && (
                <p className="translation-note">
                  <strong>English Translation:</strong>{" "}
                  {highlightPanicKeywords(asr.english_translation, crossModal?.matched_keywords)}
                </p>
              )}
            </div>

            <div className="similarity-panel">
              <div className="split-label-row">
                <span>
                  Calibrated Similarity:{" "}
                  <strong>{hasCalSim ? calSim.toFixed(3) : "—"}</strong>
                </span>
                <span>
                  Raw Cosine:{" "}
                  <strong>
                    {typeof crossModal?.raw_similarity === "number"
                      ? crossModal.raw_similarity.toFixed(3)
                      : "—"}
                  </strong>
                </span>
              </div>
              <div className="similarity-bar">
                <div
                  className={`similarity-fill ${
                    crossModal?.is_out_of_context ? "sim-low" : "sim-high"
                  }`}
                  style={{ width: `${calPct}%` }}
                />
                <div className="similarity-threshold" style={{ left: "45%" }} title="OOC Threshold 0.45" />
              </div>
              <div className="field-note">OOC decision threshold: 0.45 (vertical marker)</div>
              <div className="keyword-chip-row">
                <span className="keyword-label">Matched Panic / Urgency Cues:</span>
                {detectedKeywords.length > 0 ? (
                  detectedKeywords.map((kw) => (
                    <span key={kw} className="panic-chip">
                      {kw}
                    </span>
                  ))
                ) : (
                  <span className="no-panic-label">None detected</span>
                )}
              </div>
            </div>
          </div>
        </div>
      </article>

      {/* Certified Debunk Corpus Browser */}
      <article className="card corpus-card">
        <div className="corpus-header">
          <div>
            <h3 className="panel-title">Certified Debunk &amp; Benchmark Corpus Browser</h3>
            <p className="panel-subtitle">
              {corpusState.totalDebunks} indexed debunk records &middot;{" "}
              {corpusState.manifestTotal} total manifest entries
            </p>
          </div>
          <input
            type="search"
            className="control-input search-input"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search captions, IDs, or sources..."
            aria-label="Search debunk corpus"
          />
        </div>

        {corpusState.message && (
          <div className="offline-inline-notice" role="status">
            {corpusState.message}
          </div>
        )}

        <div className="filter-pills" role="tablist" aria-label="Filter corpus by category">
          {FILTER_CATEGORIES.map((category) => (
            <button
              key={category}
              type="button"
              role="tab"
              aria-selected={categoryFilter === category}
              className={`filter-pill ${
                categoryFilter === category ? "filter-pill-active" : ""
              }`}
              onClick={() => setCategoryFilter(category)}
            >
              {category.replaceAll("_", " ")}
            </button>
          ))}
        </div>

        {corpusState.loading ? (
          <p className="loading-text">Loading debunk corpus from backend...</p>
        ) : filteredEntries.length === 0 ? (
          <p className="loading-text">No corpus entries match your current filter.</p>
        ) : (
          <div className="corpus-grid">
            {filteredEntries.map((entry) => (
              <div key={entry.id} className="corpus-item">
                <div className="corpus-item-top">
                  <span className="corpus-id">{entry.id}</span>
                  <span className="corpus-type-badge">{entry.type}</span>
                </div>
                <p className="corpus-caption regional-text">
                  {highlightPanicKeywords(entry.caption || "(no caption)")}
                </p>
                <div className="corpus-meta">
                  <span>Ground truth: <strong>{entry.ground_truth_verdict}</strong></span>
                  {entry.debunk_metadata?.factcheck_source && (
                    <span>Source: {entry.debunk_metadata.factcheck_source}</span>
                  )}
                </div>
                <div className="corpus-actions">
                  <button
                    type="button"
                    className="btn-primary btn-compact"
                    onClick={() => handleLoadIntoChecker(entry)}
                  >
                    Load in Live Checker
                  </button>
                  {entry.debunk_metadata?.debunk_url && (
                    <a
                      href={entry.debunk_metadata.debunk_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn-ghost btn-compact"
                    >
                      Source &#8599;
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </article>
    </section>
  );
}
