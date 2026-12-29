import { Chapter, Switcher } from "../components/Chapter";
import {
  BookOpen,
  Workflow,
  ChartSpline,
  Forward,
  LockKeyhole,
  ScanEye,
  Scale,
  ChevronDown,
} from "lucide-react";
import React from "react";
import { useAnalysis } from "../App.jsx";

const PIPELINE_STAGES = [
  {
    step: "1",
    name: "Prepare the media",
    detail:
      "The analyzer removes photo metadata, converts audio to 16 kHz mono, and selects frames from videos.",
  },
  {
    step: "2",
    name: "Look for earlier appearances",
    detail:
      "PDQ creates a visual fingerprint. FAISS searches for similar images in the fact-check library.",
  },
  {
    step: "3",
    name: "Check the voice",
    detail:
      "AASIST-L looks for sound patterns associated with synthetic or cloned speech.",
  },
  {
    step: "4",
    name: "Compare the story with the media",
    detail:
      "Whisper transcribes speech. SigLIP checks how closely an image matches the words that accompany it.",
  },
  {
    step: "5",
    name: "Explain the findings",
    detail:
      "The report brings the evidence together, highlights urgent language, and prepares a reply in your chosen language.",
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
  const [view, setView] = React.useState(0);
  const { analysis, isDemoMode } = useAnalysis();
  const totalLatency = analysis?.latency_ms;
  const audioLatency = analysis?.audio_forensics?.inference_time_ms;

  return (
    <Chapter
      title="Field"
      accent="Guide"
      description="Learn what to check before you share a message."
    >
      <Switcher
        items={[
          ["Safety tips", BookOpen],
          ["How it works", Workflow],
          ["Benchmarks", ChartSpline],
        ]}
        value={view}
        onChange={setView}
      />
      <div className="study" key={view}>
        {view === 0 && (
          <article className="lessons">
            {[
              [
                Forward,
                "What should I check before forwarding?",
                <>
                  Look for the original source, date, and location. Pause if a
                  message asks you to “share before it’s deleted” or send it to
                  every group. A “Forwarded many times” label tells you how a
                  claim spread, not whether it’s true. For an urgent voice note,
                  call the sender using a number you already know.
                </>,
              ],
              [
                ScanEye,
                "Can forwarding change a file?",
                <>
                  WhatsApp can compress photos, videos, and voice notes and
                  remove metadata. Even small changes can break an exact file
                  match. Panic Shield compares visual patterns using PDQ and
                  examines the audio waveform for signs of synthetic speech.
                </>,
              ],
              [
                LockKeyhole,
                "Where does my media go?",
                <>
                  A live scan sends the file and caption to the analysis server
                  shown in connection settings. The default service processes
                  uploads in memory. Your local profile stores your display name
                  and preferred language. Check the server address before
                  uploading sensitive files.
                </>,
              ],
              [
                Scale,
                "When can the analyzer be wrong?",
                <>
                  <p>
                    Treat each result as a clue. Check the original source
                    before acting on a verdict.
                  </p>
                  <ul>
                    <li>
                      The voice model flagged all six genuine Indic voices in an
                      early test. It also struggled with 44.1 kHz web audio.
                    </li>
                    <li>
                      The image model missed all ten subtle city or year changes
                      in one test. Its calibration set covered just 12 photos
                      and 36 comparisons.
                    </li>
                    <li>
                      Crops of 5–20%, borders and horizontal flips can prevent a
                      match.
                    </li>
                    <li>
                      Speech recognition can confuse languages or time out on
                      short Telugu recordings.
                    </li>
                  </ul>
                </>,
              ],
            ].map(([Icon, label, content], i) => (
              <details className="record" key={label} open={i === 0}>
                <summary>
                  <span className="crest">
                    <Icon />
                  </span>
                  {label}
                  <ChevronDown />
                </summary>
                <div className="reading">{content}</div>
              </details>
            ))}
          </article>
        )}
        {view === 1 && (
          <article className="pipeline">
            <h2>Inside a scan</h2>
            {PIPELINE_STAGES.map((stage) => (
              <div key={stage.step} className="stage">
                <span className="crest">0{stage.step}</span>
                <div>
                  <strong>{stage.name}</strong>
                  <p>{stage.detail}</p>
                </div>
              </div>
            ))}
            <h2>{isDemoMode ? "Sample timing" : "Performance"}</h2>
            <div className="telemetry-stats">
              <div className="stat-box">
                <span className="stat-label">Total scan time</span>
                <span className="stat-value">
                  {typeof totalLatency === "number"
                    ? `${totalLatency.toFixed(1)} ms`
                    : "Run an analysis"}
                </span>
              </div>
              <div className="stat-box">
                <span className="stat-label">Voice analysis time</span>
                <span className="stat-value">
                  {typeof audioLatency === "number"
                    ? `${audioLatency.toFixed(1)} ms`
                    : "—"}
                </span>
              </div>
              <div className="stat-box stat-box-warn">
                <span className="stat-label">
                  Measured Memory (Parent + ASR Worker Sum)
                </span>
                <span className="stat-value">
                  0.91 GiB idle &middot; 2.17 GiB peak
                </span>
                <span className="stat-sub">
                  Exceeds 1.2 GiB target under concurrent load (1,202 MB
                  resting, 2,113 MB peak RSS, 2,224 MB sum VmHWM with real
                  SigLIP lazy-loaded + Whisper subprocess).
                </span>
              </div>
            </div>
          </article>
        )}
        {view === 2 && (
          <article>
            <h2>Benchmark results</h2>
            <p>
              Measurements from the local test set. Select a chart to see it at
              full size.
            </p>
            <div className="charts-grid">
              {BENCHMARK_CHARTS.map((chart) => (
                <figure key={chart.src} className="chart-card">
                  <a href={chart.src} target="_blank" rel="noreferrer">
                    <img
                      src={chart.src}
                      alt={chart.title}
                      className="chart-image"
                      loading="lazy"
                    />
                  </a>
                  <figcaption>
                    <strong>{chart.title}</strong>
                    <p>{chart.caption}</p>
                  </figcaption>
                </figure>
              ))}
            </div>
          </article>
        )}
      </div>
    </Chapter>
  );
}
