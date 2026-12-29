import React, { useEffect, useRef, useState } from "react";
import { Chapter, Switcher, EmptyStudy } from "../components/Chapter";
import { AudioLines, Images } from "lucide-react";
import { Link } from "react-router-dom";
import { useAnalysis } from "../App.jsx";

function drawWaveform(canvas, samples) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  ctx.fillStyle = "#f6f7ef";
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

  ctx.fillStyle = "#27563c";
  for (let x = 0; x < width; x += 2) {
    const start = Math.min(
      samples.length - 1,
      Math.floor((x / width) * samples.length),
    );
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
  const {
    selectedFile,
    previewUrl,
    mediaMeta,
    analysis,
    isDemoMode,
    loadDemoSample,
  } = useAnalysis();

  const [view, setView] = useState(mediaMeta?.kind === "image" ? 1 : 0);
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

    if (
      !selectedFile ||
      (mediaMeta?.kind !== "audio" && mediaMeta?.kind !== "video")
    ) {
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
        const audioBuffer = await audioCtx.decodeAudioData(
          arrayBuffer.slice(0),
        );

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
            "Browser could not decode an audio track from this file (e.g., silent CCTV video or unsupported codec).",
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
  }, [waveformSamples, view]);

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
            return {
              time: targetTime,
              src: canvas.toDataURL("image/jpeg", 0.85),
            };
          } catch {
            return null;
          }
        };
        const onSeeked = () => finish(snap());
        const onError = () => finish(null);
        const timerId = setTimeout(() => finish(null), 2500);

        if (
          Math.abs(video.currentTime - targetTime) < 0.01 &&
          video.readyState >= 2
        ) {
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
      if (cancelled || !Number.isFinite(video.duration) || video.duration <= 0)
        return;
      setFrameStatus("Extracting 3 preview keyframes (10%, 50%, 90%)...");
      const ratios = [0.1, 0.5, 0.9];
      const extracted = [];
      for (const ratio of ratios) {
        if (cancelled) break;
        const shot = await captureAt(
          Math.max(0, Math.min(video.duration - 0.05, video.duration * ratio)),
        );
        if (shot) extracted.push({ ratio: Math.round(ratio * 100), ...shot });
      }
      if (!cancelled) {
        setVideoFrames(extracted);
        setFrameStatus(
          extracted.length === 0
            ? "Could not extract preview frames from this video codec."
            : "",
        );
      }
    };

    const onVideoError = () => {
      if (!cancelled) {
        setFrameStatus(
          "Client-side video frame preview unavailable for this codec.",
        );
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
  const bonafidePct = audio
    ? Math.round(audio.bonafide_probability * 1000) / 10
    : 0;

  return (
    <Chapter
      title="Forensic"
      accent="Lab"
      description="Look closer at a voice note, a photo, or a video."
    >
      <Switcher
        items={[
          ["Audio analysis", AudioLines],
          ["Visual match", Images],
        ]}
        value={view}
        onChange={setView}
      />
      <div key={view} className="study">
        {(analysis || selectedFile) && (
          <p className="file-line">
            {isDemoMode ? "Sample report" : "Current file"} · {mediaMeta?.name}{" "}
            <Link className="source-link" to="/">
              {analysis ? "View report" : "Back to Analyzer"} ↗
            </Link>
          </p>
        )}
        {!(analysis || selectedFile) ? (
          view === 0 ? (
            <VoiceIntro />
          ) : (
            <VisualIntro />
          )
        ) : view === 0 ? (
          mediaMeta?.kind === "audio" || mediaMeta?.kind === "video" ? (
            <article className="lab-panel">
              <div className="panel-header-row">
                <h2>Voice analysis</h2>
                {audio && (
                  <span className={guardBadgeClass(audio.status)}>
                    {audio.status.replaceAll("_", " ")}
                  </span>
                )}
              </div>
              {previewUrl && (
                <audio src={previewUrl} controls preload="metadata" />
              )}
              {selectedFile && audioMetrics ? (
                <canvas
                  ref={waveformRef}
                  width={1200}
                  height={170}
                  className="waveform-canvas"
                  aria-label="Decoded audio waveform"
                />
              ) : (
                <p className="field-note">
                  {audioDecodeNote ||
                    (isDemoMode
                      ? "This sample includes model scores only. Upload audio to see its waveform."
                      : "Reading the audio track…")}
                </p>
              )}
              {audioMetrics && (
                <div className="metrics-strip">
                  <div className="metric-tile">
                    <span className="metric-label">RMS energy</span>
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
                </div>
              )}
              {audio && (
                <p className="field-note">
                  AASIST-L inference ·{" "}
                  {Number(audio.inference_time_ms).toFixed(1)} ms
                </p>
              )}
              {audio?.status === "OK" ? (
                <div className="split-meter-section">
                  <div className="split-label-row">
                    <span className="spoof-text">
                      Synthetic:{" "}
                      <strong>{audio ? `${spoofPct.toFixed(1)}%` : "—"}</strong>
                    </span>
                    <span className="bonafide-text">
                      Natural:{" "}
                      <strong>
                        {audio ? `${bonafidePct.toFixed(1)}%` : "—"}
                      </strong>
                    </span>
                  </div>
                  <div
                    className="split-bar"
                    role="img"
                    aria-label={`Spoof ${spoofPct}%, Bonafide ${bonafidePct}%`}
                  >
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
                          audio.is_synthetic
                            ? "Likely Synthetic / Cloned"
                            : "Likely natural"
                        }`
                      : "Run analysis on an audio or video forward to view AASIST-L probabilities."}
                  </p>
                </div>
              ) : (
                <p>
                  {audio
                    ? "This audio track could not be scored."
                    : "Run the analyzer to check for synthetic speech."}
                </p>
              )}
            </article>
          ) : (
            <VoiceIntro />
          )
        ) : mediaMeta?.kind === "image" || mediaMeta?.kind === "video" ? (
          <article className="lab-panel">
            <div className="panel-header-row">
              <h2>Visual evidence</h2>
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
                  <img
                    src={previewUrl}
                    alt="Uploaded visual preview"
                    className="lab-image-preview"
                  />
                  <span className="preview-caption">
                    Client-side uploaded image preview
                  </span>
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

              {!previewUrl && (
                <p className="field-note">
                  This sample includes match data only. Upload media to inspect
                  the original frames.
                </p>
              )}
            </div>
            {hasDistance && (
              <div className="hamming-section">
                <div className="hamming-header">
                  <span className="hamming-label">
                    Hamming distance ·{" "}
                    <strong>
                      {hasDistance ? `${distance} bits` : "Not available"}
                    </strong>
                  </span>
                  <span className="hamming-threshold-readout">
                    Threshold: <strong>&le; {hammingThreshold}</strong>
                  </span>
                </div>

                <div className="hamming-meter-track">
                  <div
                    className={`hamming-meter-fill ${withinThreshold ? "hamming-match" : "hamming-safe"}`}
                    style={{
                      width: hasDistance
                        ? `${Math.min(100, (distance / 64) * 100)}%`
                        : "0%",
                    }}
                  />
                  <div
                    className="hamming-threshold-line"
                    style={{
                      left: `${Math.min(100, (hammingThreshold / 64) * 100)}%`,
                    }}
                    title={`Threshold ${hammingThreshold}`}
                  />
                </div>

                <label className="slider-control">
                  <span>Adjust match threshold (0–30 bits)</span>
                  <input
                    type="range"
                    min="0"
                    max="30"
                    value={hammingThreshold}
                    onChange={(e) =>
                      setHammingThreshold(Number(e.target.value))
                    }
                  />
                </label>

                <p className="field-note">
                  {withinThreshold ? "Within" : "Outside"} your selected
                  threshold. Lower distances mean closer visual matches. The bar
                  shows the first 64 of 256 bits. Moving the slider does not
                  change the original verdict.
                </p>
              </div>
            )}

            {debunk?.matched && debunk?.record ? (
              <div className="debunk-source-card">
                <div className="debunk-source-tag">
                  Matched Fact-Check Record &middot;{" "}
                  {debunk.record.factcheck_source}
                </div>
                <h4 className="debunk-source-title">
                  {debunk.record.headline}
                </h4>
                <div className="debunk-source-meta">
                  <span>
                    ID: <code>{debunk.record.debunk_id}</code>
                  </span>
                  <span>Original Date: {debunk.record.original_date}</span>
                  <span>Status: {debunk.record.veracity_status}</span>
                  {typeof debunk.matched_keyframe_index === "number" && (
                    <span>Keyframe #{debunk.matched_keyframe_index}</span>
                  )}
                </div>
                {!isDemoMode && debunk.record.debunk_url && (
                  <a
                    href={debunk.record.debunk_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="btn-secondary btn-compact"
                  >
                    Verify at {debunk.record.factcheck_source} &#8599;
                  </a>
                )}
              </div>
            ) : (
              <div className="debunk-empty-card">
                {debunk
                  ? "No matching record was returned."
                  : "Run the analyzer to check for a matching fact-check."}
              </div>
            )}
          </article>
        ) : (
          <VisualIntro />
        )}
      </div>
    </Chapter>
  );
}

function VoiceIntro() {
  return (
    <EmptyStudy voice title="Listen for a cloned voice">
      Inspect an audio waveform and see how likely the voice is to be synthetic.
      Start with a voice note or a video.
    </EmptyStudy>
  );
}

function VisualIntro() {
  return (
    <EmptyStudy title="Trace a photo or video">
      Compare an image or video frame with known fact-checks to see where it has
      appeared before.
    </EmptyStudy>
  );
}
