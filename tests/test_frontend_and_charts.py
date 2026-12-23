"""
Phase 5 automated verification tests for:
1. Viva benchmark chart generation (tools/generate_viva_charts.py)
2. Pure HTML5 + CSS3 + JS (React 18 + Vite) frontend structure & constraints
3. Production Vite build (npm run build)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
DOCS_FIGURES_DIR = REPO_ROOT / "docs" / "figures"
PUBLIC_FIGURES_DIR = FRONTEND_DIR / "public" / "figures"

EXPECTED_CHARTS = (
    "latency_breakdown.png",
    "roc_curves.png",
    "confusion_matrix.png",
)


def test_generate_viva_charts_script_and_outputs(tmp_path: Path) -> None:
    """Running generate_viva_charts.py into a temp dir produces valid high-res PNGs without mutating tracked assets."""
    script_path = REPO_ROOT / "tools" / "generate_viva_charts.py"
    assert script_path.exists(), "tools/generate_viva_charts.py is missing"

    out_docs = tmp_path / "docs_figures"
    out_public = tmp_path / "public_figures"

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--output-dir",
            str(out_docs),
            "--output-dir",
            str(out_public),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, (
        f"generate_viva_charts.py failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    summary = json.loads(result.stdout.strip().splitlines()[-1] if result.stdout.strip().startswith("[") else result.stdout)
    assert summary["total_manifest"] == 50
    assert summary["evaluated_count"] >= 45
    assert "aasist_auc" in summary["aucs"]
    assert "cross_modal_auc" in summary["aucs"]
    assert np.isfinite(summary["aucs"]["aasist_auc"])
    assert np.isfinite(summary["aucs"]["cross_modal_auc"])

    for target_dir in (out_docs, out_public):
        for filename in EXPECTED_CHARTS:
            png_path = target_dir / filename
            assert png_path.exists(), f"Missing generated chart: {png_path}"
            file_size = png_path.stat().st_size
            assert file_size > 10_000, f"{png_path} is too small ({file_size} bytes)"
            with Image.open(png_path) as img:
                width, height = img.size
                assert width >= 600, f"{png_path} width {width} < 600"
                assert height >= 400, f"{png_path} height {height} < 400"

    for filename in EXPECTED_CHARTS:
        assert (out_docs / filename).read_bytes() == (
            out_public / filename
        ).read_bytes(), f"Chart mismatch between generated docs and public dirs: {filename}"

    # Verify tracked PNGs remain present and identical without being overwritten by pytest
    for target_dir in (DOCS_FIGURES_DIR, PUBLIC_FIGURES_DIR):
        for filename in EXPECTED_CHARTS:
            assert (target_dir / filename).exists(), f"Missing tracked chart: {target_dir / filename}"
    for filename in EXPECTED_CHARTS:
        assert (DOCS_FIGURES_DIR / filename).read_bytes() == (
            PUBLIC_FIGURES_DIR / filename
        ).read_bytes(), f"Tracked chart mismatch between docs/figures and public/figures: {filename}"


def test_roc_curve_numpy_edge_cases() -> None:
    """Verify pure-NumPy ROC AUC calculation handles standard and edge inputs."""
    from tools.generate_viva_charts import compute_roc_curve_numpy

    y_true = np.array([0, 0, 1, 1])
    y_perfect = np.array([0.1, 0.2, 0.8, 0.9])
    _, _, auc_perfect = compute_roc_curve_numpy(y_true, y_perfect)
    assert abs(auc_perfect - 1.0) < 1e-6

    y_reversed = np.array([0.9, 0.8, 0.2, 0.1])
    _, _, auc_reversed = compute_roc_curve_numpy(y_true, y_reversed)
    assert abs(auc_reversed - 0.0) < 1e-6

    # Tied scores should yield exact AUC = 0.5
    _, _, auc_tied = compute_roc_curve_numpy(
        np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])
    )
    assert abs(auc_tied - 0.5) < 1e-6

    # Single-class input returns NaN safely instead of dividing by zero
    _, _, auc_single = compute_roc_curve_numpy(np.array([1, 1]), np.array([0.5, 0.9]))
    assert np.isnan(auc_single)


def test_frontend_structure_and_stack_constraints() -> None:
    """Verify pure React+Vite JS structure with zero TypeScript, Tailwind, or Streamlit."""
    assert (FRONTEND_DIR / "index.html").exists()
    assert (FRONTEND_DIR / "vite.config.js").exists()

    pkg_path = FRONTEND_DIR / "package.json"
    assert pkg_path.exists()
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}

    assert "react" in deps
    assert "react-dom" in deps
    assert "react-router-dom" in deps
    assert "vite" in deps
    assert "typescript" not in deps
    assert "tailwindcss" not in deps

    expected_pages = (
        "LiveCheckerPage.jsx",
        "ForensicLabPage.jsx",
        "CheapfakeExplorerPage.jsx",
        "TelemetryGuidePage.jsx",
    )
    for page in expected_pages:
        assert (FRONTEND_DIR / "src" / "pages" / page).exists(), f"Missing page {page}"

    # Verify zero .ts/.tsx files and zero Streamlit files/imports anywhere in frontend/
    for path in FRONTEND_DIR.rglob("*"):
        if "node_modules" in path.parts or "dist" in path.parts:
            continue
        if path.is_file():
            assert path.suffix not in {".ts", ".tsx"}, f"Forbidden TS file: {path}"
            assert path.name != "app.py", f"Forbidden Streamlit app.py: {path}"
            if path.suffix in {".js", ".jsx", ".py", ".html", ".css"}:
                content = path.read_text(encoding="utf-8")
                assert "import streamlit" not in content, f"Streamlit import in {path}"
                assert "from streamlit" not in content, f"Streamlit import in {path}"


def test_frontend_vite_production_build() -> None:
    """Verify npm run build succeeds cleanly and bundles all 3 public benchmark charts."""
    assert (FRONTEND_DIR / "node_modules").exists(), (
        "frontend/node_modules missing; run `cd frontend && npm install` first"
    )

    result = subprocess.run(
        ["npm", "run", "build"],
        cwd=str(FRONTEND_DIR),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, (
        f"npm run build failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )

    dist_dir = FRONTEND_DIR / "dist"
    assert (dist_dir / "index.html").exists()
    for filename in EXPECTED_CHARTS:
        assert (dist_dir / "figures" / filename).exists(), f"Chart missing from dist: {filename}"


def test_badge_canvas_wrap_and_demo_consistency() -> None:
    """Verify badgeCanvas.js never drops words/overflows and DEMO_SAMPLES stay backend-consistent."""
    script = r"""
import assert from "node:assert/strict";
import { renderVerificationBadge, wrapTextLines } from "./src/utils/badgeCanvas.js";
import { DEMO_SAMPLES } from "./src/services/api.js";

const makeCtx = (charWidth = 10) => {
  const calls = [];
  return {
    calls,
    ctx: {
      font: "",
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 0,
      textAlign: "left",
      textBaseline: "top",
      createLinearGradient: () => ({ addColorStop: () => {} }),
      fillRect: () => {},
      beginPath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      quadraticCurveTo: () => {},
      closePath: () => {},
      arc: () => {},
      fill: () => {},
      stroke: () => {},
      measureText: (txt) => ({ width: String(txt).length * charWidth }),
      fillText: (txt, x, y, maxW) => calls.push({ txt, x, y, maxW }),
    },
  };
};

// 1) Long unbreakable token followed by short words must not drop 'fourth'
const { ctx } = makeCtx(14);
const lines = wrapTextLines(ctx, "SUPERLONGUNBREAKABLETOKEN12345678901234567890 second third fourth fifth", 415, 3);
assert.equal(lines.length, 3);
assert.ok(lines.join(" ").includes("fourth"), `Expected 'fourth' in wrapped lines: ${JSON.stringify(lines)}`);
assert.ok(lines.join(" ").includes("fifth"), `Expected 'fifth' in wrapped lines: ${JSON.stringify(lines)}`);

// 2) Pill & footer calls must supply maxWidth and truncate oversized strings
const mock = makeCtx(10);
const canvas = { width: 0, height: 0, getContext: () => mock.ctx };
renderVerificationBadge(canvas, {
  request_id: "req_long_request_identifier_1234567890",
  vcs_score: 100,
  pvi_score: 100,
  verdict: {
    verdict_category: "MISLEADING_OUT_OF_CONTEXT",
    authenticity_score: 100,
    risk_level: "CRITICAL",
    headline_regional: "चेतावनी: भ्रामक या पुराने संदर्भ में साझा किया गया मीडिया",
  },
});
assert.equal(canvas.width, 600);
assert.equal(canvas.height, 300);
const pillAndFooter = mock.calls.filter((c) => c.y === 80 || c.y === 238);
assert.ok(pillAndFooter.length >= 4);
for (const call of pillAndFooter) {
  assert.equal(typeof call.maxW, "number", `Missing maxWidth on call: ${JSON.stringify(call)}`);
}
// Pill & ID strings are explicitly truncated to fit without horizontal squishing
const pillCall = pillAndFooter.find((c) => c.y === 80);
assert.ok(pillCall && pillCall.txt.length * 10 <= pillCall.maxW, `Pill not truncated: ${JSON.stringify(pillCall)}`);
const idCall = pillAndFooter.find((c) => c.x === 558);
assert.ok(idCall && idCall.txt.length * 10 <= idCall.maxW, `ID not truncated: ${JSON.stringify(idCall)}`);

// 3) DEMO_SAMPLES match backend contracts
const debunkSample = DEMO_SAMPLES.find((s) => s.key === "debunk_ooc");
for (const kw of debunkSample.response.cross_modal.matched_keywords) {
  assert.ok(debunkSample.caption.toLowerCase().includes(kw.toLowerCase()), `Keyword '${kw}' missing from debunk_ooc caption`);
}
const authSample = DEMO_SAMPLES.find((s) => s.key === "verified_authentic");
assert.equal(authSample.response.debunk_match.matched, false);
assert.equal(authSample.response.debunk_match.hamming_distance, null);
console.log("NODE_CHECKS_OK");
"""
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(FRONTEND_DIR),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"Node verification failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "NODE_CHECKS_OK" in result.stdout


def test_roc_subtitle_reflects_runtime_engine_modes(tmp_path: Path) -> None:
    """Verify ROC chart subtitle dynamically reflects AASIST-L and SigLIP fallback flags."""
    from unittest.mock import patch

    from tools import generate_viva_charts as gvc

    titles: list[str] = []
    orig_set_title = gvc.plt.Axes.set_title

    def capture_title(self, label, *args, **kwargs):  # type: ignore[no-untyped-def]
        titles.append(str(label))
        return orig_set_title(self, label, *args, **kwargs)

    for aasist_fallback in (True, False):
        for cross_modal_fallback in (True, False):
            titles.clear()
            metrics = {
                "audio_labels": np.array([0, 1]),
                "audio_scores": np.array([0.1, 0.9]),
                "cross_modal_labels": np.array([0, 1]),
                "cross_modal_scores": np.array([0.2, 0.8]),
                "engine_modes": {
                    "aasist_fallback": aasist_fallback,
                    "asr_fallback": True,
                    "cross_modal_fallback": cross_modal_fallback,
                },
            }
            with patch.object(gvc.plt.Axes, "set_title", capture_title):
                gvc.plot_roc_curves(metrics, [tmp_path])

            assert len(titles) == 1
            expected_audio = (
                "Audio: fallback" if aasist_fallback else "Audio: AASIST-L ONNX INT8"
            )
            expected_cm = (
                "Vision-Text: offline cosine fallback"
                if cross_modal_fallback
                else "Vision-Text: local SigLIP"
            )
            assert expected_audio in titles[0]
            assert expected_cm in titles[0]


def test_live_checker_dropzone_no_recursion_and_reupload() -> None:
    """Verify LiveCheckerPage dropzone stops click recursion, stays accessible, and allows same-file re-upload."""
    script = r"""
import assert from "node:assert/strict";
import fs from "node:fs";
import { transform } from "esbuild";
import React from "react";

const source = fs.readFileSync("./src/pages/LiveCheckerPage.jsx", "utf8");
const { code } = await transform(source, { loader: "jsx", jsx: "transform", format: "esm" });

const stubCode = code
  .replace(
    'import React, { useRef, useState } from "react";',
    'const React = globalThis.__React; const useRef = (init) => globalThis.__useRef(init); const useState = (init) => globalThis.__useState(init);'
  )
  .replace('import { useAnalysis } from "../App.jsx";', 'const useAnalysis = () => globalThis.__testCtx;')
  .replace('import WhatsAppBubble from "../components/WhatsAppBubble.jsx";', 'const WhatsAppBubble = () => null;')
  .replace('import { DEMO_SAMPLES, analyzeMedia } from "../services/api.js";', 'const DEMO_SAMPLES = []; const analyzeMedia = async () => ({ ok: false });')
  .replace('import { downloadVerificationBadge, isBenignForwardOnly } from "../utils/badgeCanvas.js";', 'const downloadVerificationBadge = () => {}; const isBenignForwardOnly = () => false;');

globalThis.__React = React;
const modUrl = "data:text/javascript;base64," + Buffer.from(stubCode).toString("base64");
const { default: LiveCheckerPage } = await import(modUrl);

function makeNode(type, props = {}, parent = null) {
  return {
    type,
    props,
    parent,
    value: "",
    files: [],
    clickCalls: 0,
    click() {
      this.clickCalls++;
      if (this.clickCalls > 20) {
        throw new RangeError("Maximum call stack size exceeded (click recursion)");
      }
      let cur = this;
      let stopped = false;
      const event = {
        target: this,
        currentTarget: cur,
        stopPropagation() { stopped = true; },
        preventDefault() {},
      };
      while (cur && !stopped) {
        event.currentTarget = cur;
        if (typeof cur.props?.onClick === "function") {
          cur.props.onClick(event);
        }
        cur = cur.parent;
      }
    },
  };
}

function findElement(el, pred) {
  if (!el || typeof el !== "object") return null;
  if (pred(el)) return el;
  const children = el.props?.children;
  const list = Array.isArray(children) ? children : children ? [children] : [];
  for (const child of list) {
    const hit = findElement(child, pred);
    if (hit) return hit;
  }
  return null;
}

const state = { selectedFile: null, history: [] };
const refs = [];
const states = [];
let refIdx = 0;
let stateIdx = 0;
globalThis.__useRef = (init) => {
  if (!refs[refIdx]) refs[refIdx] = { current: init };
  return refs[refIdx++];
};
globalThis.__useState = (init) => {
  const i = stateIdx++;
  if (!(i in states)) states[i] = typeof init === "function" ? init() : init;
  return [states[i], (v) => { states[i] = typeof v === "function" ? v(states[i]) : v; }];
};
globalThis.__testCtx = {
  apiBaseUrl: "",
  targetLanguage: "auto",
  get selectedFile() { return state.selectedFile; },
  setSelectedFile: (f) => { state.selectedFile = f; state.history.push(f); },
  previewUrl: "",
  mediaMeta: null,
  caption: "",
  setCaption: () => {},
  isForwarded: false,
  setIsForwarded: () => {},
  analysis: null,
  setAnalysis: () => {},
  analysisError: null,
  setAnalysisError: () => {},
  isDemoMode: false,
  setIsDemoMode: () => {},
  demoSourceLabel: "",
  setDemoSourceLabel: () => {},
  loading: false,
  setLoading: () => {},
  loadDemoSample: () => {},
};

const renderPage = () => {
  refIdx = 0;
  stateIdx = 0;
  return LiveCheckerPage();
};

const tree1 = renderPage();
const dropzoneEl = findElement(tree1, (e) => e.props?.role === "button");
const inputEl = findElement(dropzoneEl, (e) => e.type === "input" && e.props?.type === "file");
const titleEl = findElement(dropzoneEl, (e) => e.props?.className === "dropzone-title");
assert.ok(dropzoneEl && inputEl && titleEl);
assert.equal(inputEl.props.tabIndex, -1, "Hidden file input inside role=button should have tabIndex=-1");
assert.equal(inputEl.props["aria-hidden"], "true", "Hidden file input inside role=button should be aria-hidden");

const dropzoneNode = makeNode("div", dropzoneEl.props, null);
const inputNode = makeNode("input", inputEl.props, dropzoneNode);
const titleNode = makeNode("div", titleEl.props, dropzoneNode);
refs[0].current = inputNode;

// Click dropzone, child title, and input directly: no recursion
dropzoneNode.click();
assert.equal(inputNode.clickCalls, 1);
titleNode.click();
assert.equal(inputNode.clickCalls, 2);
inputNode.click();
assert.equal(inputNode.clickCalls, 3);

// Guard on dropzone onClick also prevents recursion even if bubbling isn't stopped
let guardCalls = 0;
const origInputClick = inputNode.click.bind(inputNode);
inputNode.click = () => { guardCalls++; };
dropzoneEl.props.onClick({ target: inputNode });
assert.equal(guardCalls, 0);
inputNode.click = origInputClick;

// Keyboard activation on dropzone opens picker once per keypress
let prevented = 0;
dropzoneEl.props.onKeyDown({ key: "Enter", preventDefault: () => { prevented++; } });
dropzoneEl.props.onKeyDown({ key: " ", preventDefault: () => { prevented++; } });
assert.equal(inputNode.clickCalls, 5);
assert.equal(prevented, 2);

// Same-file re-upload after Clear File still fires onChange
const sameFile = { name: "voice_note.wav", size: 2048 };
const selectFile = (file) => {
  const fakePath = `C:\\fakepath\\${file.name}`;
  if (inputNode.value === fakePath) return false;
  inputNode.value = fakePath;
  inputNode.files = [file];
  inputEl.props.onChange({ target: inputNode });
  return true;
};

assert.equal(selectFile(sameFile), true);
assert.equal(state.selectedFile, sameFile);
assert.equal(inputNode.value, "");

const tree2 = renderPage();
const clearBtn = findElement(tree2, (e) => e.type === "button" && e.props?.children === "Clear File");
assert.ok(clearBtn);
inputNode.value = `C:\\fakepath\\${sameFile.name}`; // simulate bfcache/stale DOM value
clearBtn.props.onClick();
assert.equal(state.selectedFile, null);
assert.equal(inputNode.value, "");

assert.equal(selectFile(sameFile), true);
assert.equal(state.selectedFile, sameFile);
assert.equal(inputNode.value, "");
assert.deepEqual(state.history, [sameFile, null, sameFile]);
console.log("DROPZONE_CHECKS_OK");
"""
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(FRONTEND_DIR),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"Dropzone verification failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "DROPZONE_CHECKS_OK" in result.stdout
