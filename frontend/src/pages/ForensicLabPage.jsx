import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useAnalysis } from "../App.jsx";

function drawWaveform(canvas, samples) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  ctx.fillStyle = "#F8FAFC";
  ctx.fillRect(0, 0, width, height);

  // Midline
  ctx.strokeStyle = "#CBD5E1";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();

  if (!samples || samples.length === 0) return;

  const step = Math.max(1, Math.floor(samples.length / width));
  const amp = height / 2 - 12;

  ctx.fillStyle = "#0F766E";
  for (let x = 0; x < width; x += 2) {
    const start = Math.min(samples.length - 1, Math.floor((x / width) * samples.length));
    const end = Math.min(samples.length, start + step * 2);
    let maxVal = 0;
    for (let i = start; i < end; i += 1) {
      const absVal = Math.abs(samples[i]);
      if (absVal > maxVal) maxVal = absVal;
    }
    const barH = Math.max(2, maxVal * amp * 2);
    ctx.fillRect(x, (height - barH) / 2, 1.5, barH);
  }
}

function guardBadgeClass(status) {
  switch (status) {
    case "OK":
      return "guard-badge guard-ok";
    case "SILENT_AUDIO":
      return "guard-badge guard-warn";
    case "INSUFFICIENT_DURATION":
      return "guard-badge guard-warn";
    case "FAILED":
      return "guard-badge guard-error";
    default:
      return "guard-badge guard-neutral";
  }
}

export default function ForensicLabPage() {
  const { selectedFile, previewUrl, mediaMeta, analysis, isDemoMode, loadDemoSample } =
    useAnalysis();

  const waveformRef = useRef(null);
  const [audioMetrics, setAudioMetrics] = useState(null);
  const [waveformSamples, setWaveformSamples] = useState(null);
  const [audioDecodeNote, setAudioDecodeNote] = useState("");
  const [videoFrames, setVideoFrames] = useState([]);
  const [frameStatus, setFrameStatus] = useState("");
  const [hammingThreshold, setHammingThreshold] = useState(30);

  // Decode client-side audio waveform via Web Audio API when a raw file is loaded
  useEffect(() => {
    let cancelled = false;
    setAudioMetrics(null);
    setWaveformSamples(null);
    setAudioDecodeNote("");

    if (!selectedFile || (mediaMeta?.kind !== "audio" && mediaMeta?.kind !== "video")) {
      return undefined;
    }

    async function decode() {
      let audioCtx = null;
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) {
          setAudioDecodeNote("Web Audio API is unavailable in this browser.");
          return;
        }
        const arrayBuffer = await selectedFile.arrayBuffer();
        audioCtx = new AudioCtx();
        const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer.slice(0));

        if (cancelled) return;
        const channel = audioBuffer.getChannelData(0);
        let sumSq = 0;
        let peak = 0;
        for (let i = 0; i < channel.length; i += 1) {
          const val = channel[i];
          sumSq += val * val;
          if (Math.abs(val) > peak) peak = Math.abs(val);
        }
        const rms = Math.sqrt(sumSq / Math.max(1, channel.length));
        setAudioMetrics({
          rms,
          peak,
          duration: audioBuffer.duration,
          sampleRate: audioBuffer.sampleRate,
        });
        setWaveformSamples(channel);
      } catch {
        if (!cancelled) {
          setAudioDecodeNote(
            "Browser could not decode an audio track from this file (e.g., silent CCTV video or unsupported codec)."
          );
        }
      } finally {
        if (audioCtx && audioCtx.state !== "closed") {
          audioCtx.close().catch(() => {});
        }
      }
    }

    decode();
    return () => {
      cancelled = true;
    };
  }, [selectedFile, mediaMeta?.kind]);

  // Render waveform once the canvas mounts with decoded PCM samples
  useEffect(() => {
    if (waveformSamples && waveformRef.current) {
      drawWaveform(waveformRef.current, waveformSamples);
    }
  }, [waveformSamples]);

  // Extract 3 client-side video keyframes at 10%, 50%, 90%
  useEffect(() => {
    let cancelled = false;
    setVideoFrames([]);
    setFrameStatus("");

    if (!previewUrl || mediaMeta?.kind !== "video") {
      return undefined;
    }

    const video = document.createElement("video");
    video.src = previewUrl;
    video.muted = true;
    video.playsInline = true;
    video.preload = "metadata";

    const captureAt = (targetTime) =>
      new Promise((resolve) => {
        let settled = false;
        const finish = (value) => {
          if (settled) return;
          settled = true;
          clearTimeout(timerId);
          video.removeEventListener("seeked", onSeeked);
          video.removeEventListener("error", onError);
          resolve(value);
        };
        const snap = () => {
          try {
            const canvas = document.createElement("canvas");
            const scale = Math.min(1, 320 / Math.max(1, video.videoWidth));
            canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
            canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
            const ctx = canvas.getContext("2d");
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            return { time: targetTime, src: canvas.toDataURL("image/jpeg", 0.85) };
          } catch {
            return null;
          }
        };
        const onSeeked = () => finish(snap());
        const onError = () => finish(null);
        const timerId = setTimeout(() => finish(null), 2500);

        if (Math.abs(video.currentTime - targetTime) < 0.01 && video.readyState >= 2) {
          finish(snap());
          return;
        }
        video.addEventListener("seeked", onSeeked);
        video.addEventListener("error", onError);
        try {
          video.currentTime = targetTime;
        } catch {
          finish(null);
        }
      });

    const onLoadedMetadata = async () => {
      if (cancelled || !Number.isFinite(video.duration) || video.duration <= 0) return;
      setFrameStatus("Extracting 3 preview keyframes (10%, 50%, 90%)...");
      const ratios = [0.1, 0.5, 0.9];
      const extracted = [];
      for (const ratio of ratios) {
        if (cancelled) break;
        const shot = await captureAt(Math.max(0, Math.min(video.duration - 0.05, video.duration * ratio)));
        if (shot) extracted.push({ ratio: Math.round(ratio * 100), ...shot });
      }
      if (!cancelled) {
        setVideoFrames(extracted);
        setFrameStatus(
          extracted.length === 0
            ? "Could not extract preview frames from this video codec."
            : ""
        );
      }
    };

    const onVideoError = () => {
      if (!cancelled) {
        setFrameStatus("Client-side video frame preview unavailable for this codec.");
      }
    };

    video.addEventListener("loadedmetadata", onLoadedMetadata);
    video.addEventListener("error", onVideoError);

    return () => {
      cancelled = true;
      video.removeEventListener("loadedmetadata", onLoadedMetadata);
      video.removeEventListener("error", onVideoError);
      video.src = "";
    };
  }, [previewUrl, mediaMeta?.kind]);

  const audio = analysis?.audio_forensics || null;
  const debunk = analysis?.debunk_match || null;
  const distance = debunk?.hamming_distance;
  const hasDistance = typeof distance === "number";
  const withinThreshold = hasDistance ? distance <= hammingThreshold : false;

  const spoofPct = audio ? Math.round(audio.spoof_probability * 1000) / 10 : 0;
  const bonafidePct = audio ? Math.round(audio.bonafide_probability * 1000) / 10 : 0;

  return (
    <section className="page-container">
      <div className="page-header">
        <div>
          <h2 className="page-title">Forensic Lab</h2>
          <p className="page-lead">
            Inspect raw client-side audio waveforms, AASIST-L anti-spoofing probabilities,
            video keyframes, and perceptual Hamming distance against the debunk index.
          </p>
        </div>
        {!analysis && (
          <div className="demo-strip">
            <button
              type="button"
              className="btn-secondary btn-compact"
              onClick={() => loadDemoSample("synthetic_voice")}
            >
              Load Voice Clone Demo
            </button>
            <button
              type="button"
              className="btn-secondary btn-compact"
              onClick={() => loadDemoSample("debunk_ooc")}
            >
              Load Debunk Match Demo
            </button>
          </div>
        )}
      </div>

      {isDemoMode && (
        <div className="demo-notice">
          Showing deterministic demo telemetry. Upload a raw audio, image, or video file
          in <Link to="/">Live Checker</Link> to inspect client-side Web Audio waveforms
          and extracted video frames.
        </div>
      )}

      <div className="lab-grid">
        {/* Audio Forensics Workbench */}
        <article className="card lab-panel">
          <div className="panel-header-row">
            <div>
              <h3 className="panel-title">Audio Forensics Workbench</h3>
              <p className="panel-subtitle">
                Web Audio API amplitude trace + AASIST-L ONNX INT8 spoofing probabilities
              </p>
            </div>
            <span className={guardBadgeClass(audio?.status)}>
              {audio ? audio.status : "NO AUDIO"}
            </span>
          </div>

          <div className="waveform-box">
            {selectedFile && audioMetrics ? (
              <canvas
                ref={waveformRef}
                width={640}
                height={150}
                className="waveform-canvas"
                aria-label="Client-side decoded audio waveform"
              />
            ) : (
              <div className="waveform-empty">
                <p>
                  {audioDecodeNote ||
                    (selectedFile
                      ? "Upload an audio note (.wav, .ogg, .mp3) or video with audio to render its live waveform."
                      : "No raw audio File is loaded in memory — upload a file on Live Checker for a real client-side waveform trace.")}
                </p>
              </div>
            )}
          </div>

          <div className="metrics-strip">
            <div className="metric-tile">
              <span className="metric-label">Client RMS Energy</span>
              <span className="metric-value">
                {audioMetrics ? audioMetrics.rms.toFixed(4) : "—"}
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">Peak Amplitude</span>
              <span className="metric-value">
                {audioMetrics ? audioMetrics.peak.toFixed(3) : "—"}
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">Duration / Rate</span>
              <span className="metric-value">
                {audioMetrics
                  ? `${audioMetrics.duration.toFixed(2)}s · ${Math.round(audioMetrics.sampleRate / 1000)}kHz`
                  : "—"}
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-label">AASIST-L Time</span>
              <span className="metric-value">
                {audio ? `${Number(audio.inference_time_ms).toFixed(1)} ms` : "—"}
              </span>
            </div>
          </div>

          <div className="guard-row">
            {["OK", "SILENT_AUDIO", "INSUFFICIENT_DURATION", "FAILED"].map((status) => (
              <span
                key={status}
                className={`guard-chip ${audio?.status === status ? "guard-chip-active" : ""}`}
              >
                {status}
              </span>
            ))}
          </div>

          <div className="split-meter-section">
            <div className="split-label-row">
              <span className="spoof-text">
                Spoof Probability: <strong>{audio ? `${spoofPct.toFixed(1)}%` : "—"}</strong>
              </span>
              <span className="bonafide-text">
                Bonafide Probability: <strong>{audio ? `${bonafidePct.toFixed(1)}%` : "—"}</strong>
              </span>
            </div>
            <div className="split-bar" role="img" aria-label={`Spoof ${spoofPct}%, Bonafide ${bonafidePct}%`}>
              <div
                className="split-bar-spoof"
                style={{ width: `${audio ? spoofPct : 0}%` }}
              />
              <div
                className="split-bar-bonafide"
                style={{ width: `${audio ? bonafidePct : 0}%` }}
              />
            </div>
            <p className="field-note">
              {audio
                ? `Speech detected: ${audio.is_speech ? "Yes" : "No"} · Classification: ${
                    audio.is_synthetic ? "Likely Synthetic / Cloned" : "Likely Bonafide"
                  }`
                : "Run analysis on an audio or video forward to view AASIST-L probabilities."}
            </p>
          </div>
        </article>

        {/* Visual Provenance Workbench */}
        <article className="card lab-panel">
          <div className="panel-header-row">
            <div>
              <h3 className="panel-title">Visual Provenance Workbench</h3>
              <p className="panel-subtitle">
                Client-side frame preview &amp; Meta PDQ + FAISS Hamming distance meter
              </p>
            </div>
            <span
              className={`guard-badge ${
                !debunk
                  ? "guard-neutral"
                  : debunk.matched
                    ? debunk.record?.veracity_status === "VERIFIED_AUTHENTIC"
                      ? "guard-ok"
                      : "guard-error"
                    : "guard-ok"
              }`}
            >
              {!debunk
                ? "NO ANALYSIS"
                : debunk.matched
                  ? debunk.record?.veracity_status === "VERIFIED_AUTHENTIC"
                    ? "VERIFIED MATCH"
                    : "DEBUNK MATCH"
                  : "NO MATCH"}
            </span>
          </div>

          <div className="visual-preview-area">
            {mediaMeta?.kind === "image" && previewUrl && (
              <div className="single-preview-wrap">
                <img src={previewUrl} alt="Uploaded visual preview" className="lab-image-preview" />
                <span className="preview-caption">Client-side uploaded image preview</span>
              </div>
            )}

            {mediaMeta?.kind === "video" && videoFrames.length > 0 && (
              <div className="frames-grid">
                {videoFrames.map((frame) => (
                  <figure key={frame.ratio} className="frame-card">
                    <img src={frame.src} alt={`Frame at ${frame.ratio}%`} />
                    <figcaption>
                      {frame.ratio}% ({frame.time.toFixed(1)}s)
                    </figcaption>
                  </figure>
                ))}
              </div>
            )}

            {mediaMeta?.kind === "video" && videoFrames.length === 0 && (
              <div className="waveform-empty">
                <p>{frameStatus || "Preparing video preview frames..."}</p>
              </div>
            )}

            {(!previewUrl || mediaMeta?.kind === "audio") && (
              <div className="waveform-empty">
                <p>
                  {mediaMeta?.kind === "audio"
                    ? "Audio-only upload selected — visual provenance applies to image and video forwards."
                    : "No raw image or video preview loaded. Upload visual media in Live Checker to inspect keyframes."}
                </p>
              </div>
            )}
          </div>

          <div className="hamming-section">
            <div className="hamming-header">
              <span className="hamming-label">
                Hamming Distance (0–256 bits, bar zoomed 0–64):{" "}
                <strong>{hasDistance ? `${distance} bits` : "Not available"}</strong>
              </span>
              <span className="hamming-threshold-readout">
                Threshold: <strong>&le; {hammingThreshold}</strong>
              </span>
            </div>

            <div className="hamming-meter-track">
              <div
                className={`hamming-meter-fill ${withinThreshold ? "hamming-match" : "hamming-safe"}`}
                style={{ width: hasDistance ? `${Math.min(100, (distance / 64) * 100)}%` : "0%" }}
              />
              <div
                className="hamming-threshold-line"
                style={{ left: `${Math.min(100, (hammingThreshold / 64) * 100)}%` }}
                title={`Threshold ${hammingThreshold}`}
              />
            </div>

            <label className="slider-control">
              <span>Adjust visual match threshold (0–30 bits):</span>
              <input
                type="range"
                min="0"
                max="30"
                value={hammingThreshold}
                onChange={(e) => setHammingThreshold(Number(e.target.value))}
              />
            </label>

            <p className="field-note">
              Honesty note: the backend API returns the matched Hamming distance (and
              optional matched keyframe index) without exposing raw 256-bit PDQ bitstrings.
            </p>
          </div>

          {debunk?.matched && debunk?.record ? (
            <div className="debunk-source-card">
              <div className="debunk-source-tag">
                Matched Fact-Check Record &middot; {debunk.record.factcheck_source}
              </div>
              <h4 className="debunk-source-title">{debunk.record.headline}</h4>
              <div className="debunk-source-meta">
                <span>ID: <code>{debunk.record.debunk_id}</code></span>
                <span>Original Date: {debunk.record.original_date}</span>
                <span>Status: {debunk.record.veracity_status}</span>
                {typeof debunk.matched_keyframe_index === "number" && (
                  <span>Keyframe #{debunk.matched_keyframe_index}</span>
                )}
              </div>
              <a
                href={debunk.record.debunk_url}
                target="_blank"
                rel="noopener noreferrer"
                className="btn-secondary btn-compact"
              >
                Verify at {debunk.record.factcheck_source} &#8599;
              </a>
            </div>
          ) : (
            <div className="debunk-empty-card">
              No certified debunk match found for the current item at the backend threshold.
            </div>
          )}
        </article>
      </div>
    </section>
  );
}
