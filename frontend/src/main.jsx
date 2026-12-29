import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles/global.css";
import "./styles/liveChecker.css";
import "./styles/forensicLab.css";
import "./styles/cheapfakeExplorer.css";
import "./styles/telemetryGuide.css";

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>
  );
}
import "./styles/studio.css";
