import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar.jsx";
import LiveCheckerPage from "./pages/LiveCheckerPage.jsx";
import ForensicLabPage from "./pages/ForensicLabPage.jsx";
import CheapfakeExplorerPage from "./pages/CheapfakeExplorerPage.jsx";
import TelemetryGuidePage from "./pages/TelemetryGuidePage.jsx";
import {
  DEFAULT_API_BASE,
  DEMO_SAMPLES,
  checkBackendHealth,
} from "./services/api.js";

const AnalysisContext = createContext(null);

export function useAnalysis() {
  const ctx = useContext(AnalysisContext);
  if (!ctx) {
    throw new Error("useAnalysis must be used inside AnalysisProvider");
  }
  return ctx;
}

function createMediaMeta(file) {
  if (!file) return null;
  const mime = (file.type || "").toLowerCase();
  const name = (file.name || "").toLowerCase();
  let kind = "unknown";
  if (mime.startsWith("image/") || /\.(jpg|jpeg|png|webp)$/i.test(name)) {
    kind = "image";
  } else if (mime.startsWith("video/") || /\.(mp4|mov|mkv|webm)$/i.test(name)) {
    kind = "video";
  } else if (mime.startsWith("audio/") || /\.(wav|ogg|mp3|m4a|opus)$/i.test(name)) {
    kind = "audio";
  }
  return {
    name: file.name,
    size: file.size,
    type: file.type || "application/octet-stream",
    kind,
  };
}

export default function App() {
  const [apiBaseUrl, setApiBaseUrl] = useState(DEFAULT_API_BASE);
  const [targetLanguage, setTargetLanguage] = useState("auto");
  const [healthStatus, setHealthStatus] = useState({
    state: "checking",
    message: "Checking backend...",
  });

  // Shared analysis workspace state preserved across all 4 pages
  const [selectedFile, setSelectedFileState] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [mediaMeta, setMediaMeta] = useState(null);
  const [caption, setCaption] = useState("");
  const [isForwarded, setIsForwarded] = useState(false);
  const [analysis, setAnalysis] = useState(null);
  const [analysisError, setAnalysisError] = useState(null);
  const [isDemoMode, setIsDemoMode] = useState(false);
  const [demoSourceLabel, setDemoSourceLabel] = useState("");
  const [loading, setLoading] = useState(false);

  const healthSeqRef = useRef(0);

  const refreshHealth = useCallback(async (overrideBase) => {
    const base = overrideBase !== undefined ? overrideBase : apiBaseUrl;
    const reqId = ++healthSeqRef.current;
    setHealthStatus({ state: "checking", message: "Checking..." });
    const res = await checkBackendHealth(base);
    if (reqId !== healthSeqRef.current) {
      return res;
    }
    if (res.ok) {
      setHealthStatus({ state: "online", message: "Backend Online" });
    } else {
      setHealthStatus({
        state: "offline",
        message: res.offline ? "Backend Offline" : "Health Error",
      });
    }
    return res;
  }, [apiBaseUrl]);

  useEffect(() => {
    const timerId = setTimeout(() => {
      refreshHealth(apiBaseUrl);
    }, 350);
    return () => clearTimeout(timerId);
  }, [apiBaseUrl, refreshHealth]);

  // Revoke object URL when replaced or unmounted
  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith("blob:")) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const setSelectedFile = useCallback((file) => {
    setSelectedFileState(file || null);
    setMediaMeta(createMediaMeta(file));
    setIsDemoMode(false);
    setDemoSourceLabel("");
    setAnalysis(null);
    setAnalysisError(null);
    if (file) {
      const objectUrl = URL.createObjectURL(file);
      setPreviewUrl(objectUrl);
    } else {
      setPreviewUrl("");
    }
  }, []);

  const loadDemoSample = useCallback((sampleKey) => {
    const sample = DEMO_SAMPLES.find((s) => s.key === sampleKey) || DEMO_SAMPLES[0];
    setSelectedFileState(null);
    setPreviewUrl("");
    setMediaMeta({
      name: sample.fileName,
      size: 0,
      type: sample.mediaType,
      kind: sample.mediaType,
    });
    setCaption(sample.caption);
    setIsForwarded(sample.isForwarded);
    setTargetLanguage(sample.targetLanguage || "auto");
    setAnalysis(sample.response);
    setAnalysisError(null);
    setIsDemoMode(true);
    setDemoSourceLabel(sample.label);
  }, []);

  const prefillFromExplorer = useCallback((entry) => {
    const nextCaption = entry?.caption || entry?.headline || "";
    // Clear previous upload/verdict so a stale verdict is never paired with a new corpus entry
    setSelectedFileState(null);
    setPreviewUrl("");
    setAnalysis(null);
    setIsDemoMode(false);
    setDemoSourceLabel("");
    setAnalysisError(null);
    setCaption(nextCaption);
    setIsForwarded(true);

    if (entry?.audio_path) {
      const name = entry.audio_path.split("/").pop() || `${entry?.id || "audio"}.wav`;
      setMediaMeta({ name, size: 0, type: "audio/wav", kind: "audio" });
    } else if (entry?.video_path) {
      const name = entry.video_path.split("/").pop() || `${entry?.id || "video"}.mp4`;
      setMediaMeta({ name, size: 0, type: "video/mp4", kind: "video" });
    } else if (entry?.image_path || entry?.type === "KNOWN_DEBUNK" || entry?.debunk_id) {
      const name = entry?.image_path?.split("/").pop() || `${entry?.id || entry?.debunk_id}.jpg`;
      setMediaMeta({ name, size: 0, type: "image/jpeg", kind: "image" });
    } else {
      setMediaMeta(null);
    }
  }, []);

  const contextValue = useMemo(
    () => ({
      apiBaseUrl,
      setApiBaseUrl,
      targetLanguage,
      setTargetLanguage,
      healthStatus,
      refreshHealth,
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
      prefillFromExplorer,
    }),
    [
      apiBaseUrl,
      targetLanguage,
      healthStatus,
      refreshHealth,
      selectedFile,
      setSelectedFile,
      previewUrl,
      mediaMeta,
      caption,
      isForwarded,
      analysis,
      analysisError,
      isDemoMode,
      demoSourceLabel,
      loading,
      loadDemoSample,
      prefillFromExplorer,
    ]
  );

  return (
    <AnalysisContext.Provider value={contextValue}>
      <BrowserRouter>
        <div className="app-shell">
          <Navbar />
          {healthStatus.state === "offline" && (
            <div className="offline-banner" role="status">
              <span className="offline-dot" aria-hidden="true" />
              <span>
                Backend API is currently unreachable at{" "}
                <code>{apiBaseUrl || "proxy (/api, /health -> localhost:8000)"}</code>.
                You can start the FastAPI server or load a deterministic demo sample on any page.
              </span>
              <button
                type="button"
                className="btn-link-light"
                onClick={() => refreshHealth()}
              >
                Retry Health Check
              </button>
            </div>
          )}
          <main className="app-main">
            <Routes>
              <Route path="/" element={<LiveCheckerPage />} />
              <Route path="/forensics" element={<ForensicLabPage />} />
              <Route path="/explorer" element={<CheapfakeExplorerPage />} />
              <Route path="/telemetry" element={<TelemetryGuidePage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
          <footer className="app-footer">
            <span>
              WhatsApp Panic Shield &middot; CPU-First Multimodal Misinformation Defense
            </span>
            <span>
              Zero-persistent-disk design &middot; Multilingual: EN / HI / TE / TA
            </span>
          </footer>
        </div>
      </BrowserRouter>
    </AnalysisContext.Provider>
  );
}
