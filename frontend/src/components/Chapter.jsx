import React from "react";
import { Link } from "react-router-dom";
import { ArrowUpRight, Play } from "lucide-react";
import { useAnalysis } from "../App";

export function Chapter({ title, accent, description, filename, children }) {
  return (
    <section className="chapter">
      <header className="vista">
        <div>
          <h1>
            {title} <em>{accent}</em>
          </h1>
          <p className={filename ? "filename" : undefined}>
            {filename || description}
          </p>
        </div>
      </header>
      <div className="folio">{children}</div>
    </section>
  );
}

export function Switcher({ items, value, onChange }) {
  return (
    <div className="switcher" role="group" aria-label="Choose a section">
      {items.map(([label, Icon], index) => (
        <button
          key={label}
          aria-pressed={value === index}
          onClick={() => onChange(index)}
        >
          <Icon size={18} />
          {label}
        </button>
      ))}
    </div>
  );
}

export function EmptyStudy({ voice = false, title, children }) {
  const { loadDemoSample, loading, selectedFile, analysis } = useAnalysis();
  return (
    <div className="empty-study">
      <div>
        <h2>{title}</h2>
        <p>{children}</p>
        <div className="actions">
          <Link to="/" className="btn-primary">
            {analysis
              ? "View report"
              : selectedFile
                ? "Analyze file"
                : "Upload media"}{" "}
            <ArrowUpRight size={17} />
          </Link>
          <button
            className="btn-ghost"
            disabled={loading}
            onClick={() =>
              loadDemoSample(voice ? "synthetic_voice" : "debunk_ooc")
            }
          >
            <Play size={14} />
            Try a sample
          </button>
        </div>
      </div>
      {voice ? (
        <div className="sound-art" aria-hidden="true">
          {Array.from({ length: 85 }, (_, i) => {
            const envelope = Math.pow(Math.sin((i * Math.PI) / 84), 0.65);
            return (
              <i
                key={i}
                style={{
                  height:
                    4 +
                    envelope *
                      (24 + Math.sin(i * 0.19) ** 2 * 117) *
                      (0.5 + 0.5 * Math.cos(i * 4) ** 2),
                  animationDelay: -i * 0.14 + "s",
                }}
              />
            );
          })}
        </div>
      ) : (
        <div className="prints" aria-hidden="true">
          <img src="/cypress.webp" alt="" />
          <img src="/meadow.webp" alt="" />
        </div>
      )}
    </div>
  );
}
