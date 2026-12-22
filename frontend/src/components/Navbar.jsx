import React from "react";
import { NavLink } from "react-router-dom";
import { useAnalysis } from "../App.jsx";

const NAV_ITEMS = [
  { to: "/", label: "Live Checker", end: true },
  { to: "/forensics", label: "Forensic Lab" },
  { to: "/explorer", label: "Cheapfake Explorer" },
  { to: "/telemetry", label: "Telemetry & Guide" },
];

const LANGUAGES = [
  { code: "auto", label: "Auto Detect" },
  { code: "hi", label: "हिन्दी (HI)" },
  { code: "te", label: "తెలుగు (TE)" },
  { code: "ta", label: "தமிழ் (TA)" },
  { code: "en", label: "English (EN)" },
];

export default function Navbar() {
  const {
    apiBaseUrl,
    setApiBaseUrl,
    targetLanguage,
    setTargetLanguage,
    healthStatus,
    refreshHealth,
  } = useAnalysis();

  const statusClass =
    healthStatus.state === "online"
      ? "status-pill status-online"
      : healthStatus.state === "checking"
        ? "status-pill status-checking"
        : "status-pill status-offline";

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <div className="navbar-top">
          <div className="brand-block">
            <div className="brand-icon" aria-hidden="true">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <path
                  d="M12 2L4 5.5V11.2C4 16.4 7.4 21.1 12 22.5C16.6 21.1 20 16.4 20 11.2V5.5L12 2Z"
                  fill="#25D366"
                  fillOpacity="0.22"
                  stroke="#6EE7B7"
                  strokeWidth="1.8"
                />
                <path
                  d="M8.5 12.2L10.9 14.6L15.7 9.6"
                  stroke="#FFFFFF"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div>
              <h1 className="brand-title">WhatsApp Panic Shield</h1>
              <p className="brand-subtitle">
                Multilingual Deepfake, Voice Clone &amp; Cheapfake Analyzer
              </p>
            </div>
          </div>

          <div className="navbar-controls">
            <label className="control-field">
              <span className="control-label">API Base URL</span>
              <input
                type="text"
                className="control-input api-input"
                value={apiBaseUrl}
                placeholder="Vite Proxy (/api)"
                onChange={(e) => setApiBaseUrl(e.target.value)}
                aria-label="Editable API base URL"
              />
            </label>

            <label className="control-field">
              <span className="control-label">Target Language</span>
              <select
                className="control-select"
                value={targetLanguage}
                onChange={(e) => setTargetLanguage(e.target.value)}
                aria-label="Target language selector"
              >
                {LANGUAGES.map((lang) => (
                  <option key={lang.code} value={lang.code}>
                    {lang.label}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              className={statusClass}
              onClick={() => refreshHealth()}
              title="Click to re-check GET /health"
            >
              <span className="status-dot" aria-hidden="true" />
              <span>{healthStatus.message}</span>
            </button>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                isActive ? "nav-tab nav-tab-active" : "nav-tab"
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </div>
    </header>
  );
}
