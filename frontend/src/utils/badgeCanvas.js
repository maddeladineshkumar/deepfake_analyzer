/**
 * Pure JavaScript HTML5 Canvas generator producing a crisp 600x300 PNG
 * Verification Badge suitable for sharing back into WhatsApp groups.
 * Handles word-wrapping for Latin and Indic scripts (Devanagari, Tamil, Telugu)
 * with zero overflow or clipping.
 */

const VERDICT_PALETTE = {
  VERIFIED_AUTHENTIC: {
    bgStart: "#065F46",
    bgEnd: "#047857",
    accent: "#6EE7B7",
    label: "VERIFIED AUTHENTIC",
    badgeFill: "#ECFDF5",
    badgeText: "#065F46",
  },
  SYNTHETIC_DEEPFAKE: {
    bgStart: "#7F1D1D",
    bgEnd: "#991B1B",
    accent: "#FCA5A5",
    label: "SYNTHETIC DEEPFAKE",
    badgeFill: "#FEF2F2",
    badgeText: "#991B1B",
  },
  MISLEADING_OUT_OF_CONTEXT: {
    bgStart: "#7C2D12",
    bgEnd: "#B45309",
    accent: "#FCD34D",
    label: "MISLEADING / OUT-OF-CONTEXT",
    badgeFill: "#FFFBEB",
    badgeText: "#92400E",
  },
  UNVERIFIED_RUMOR: {
    bgStart: "#1E3A8A",
    bgEnd: "#1D4ED8",
    accent: "#93C5FD",
    label: "UNVERIFIED RUMOR",
    badgeFill: "#EFF6FF",
    badgeText: "#1E3A8A",
  },
};

function splitGraphemes(text) {
  if (typeof Intl !== "undefined" && typeof Intl.Segmenter === "function") {
    const segmenter = new Intl.Segmenter(undefined, { granularity: "grapheme" });
    return Array.from(segmenter.segment(text), (part) => part.segment);
  }
  return Array.from(text);
}

function truncateToWidth(ctx, text, maxWidth) {
  const safe = String(text || "").trim();
  if (!safe || ctx.measureText(safe).width <= maxWidth) return safe;
  const graphemes = splitGraphemes(safe);
  while (graphemes.length > 1) {
    graphemes.pop();
    const candidate = `${graphemes.join("").trimEnd()}…`;
    if (ctx.measureText(candidate).width <= maxWidth) return candidate;
  }
  return "…";
}

export function wrapTextLines(ctx, text, maxWidth, maxLines = 3) {
  const safeText = String(text || "").trim().replace(/\s+/g, " ");
  if (!safeText) return [""];

  const words = safeText.split(" ");
  const lines = [];
  let current = "";

  for (let i = 0; i < words.length; i += 1) {
    const word = words[i];
    const isLastLine = lines.length === maxLines - 1;

    if (isLastLine) {
      const remaining = [current, ...words.slice(i)].filter(Boolean).join(" ");
      lines.push(truncateToWidth(ctx, remaining, maxWidth));
      return lines;
    }

    const candidate = current ? `${current} ${word}` : word;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
      continue;
    }

    if (current) {
      lines.push(current);
      current = "";
      i -= 1; // Re-process this word on the next line
      continue;
    }

    // Single word wider than maxWidth: split on grapheme boundaries so Indic matras stay intact
    const graphemes = splitGraphemes(word);
    let chunk = "";
    for (let g = 0; g < graphemes.length; g += 1) {
      const seg = graphemes[g];
      if (lines.length === maxLines - 1) {
        const tail = [chunk, graphemes.slice(g).join(""), ...words.slice(i + 1)]
          .filter(Boolean)
          .join(" ");
        lines.push(truncateToWidth(ctx, tail, maxWidth));
        return lines;
      }
      const nextChunk = chunk + seg;
      if (ctx.measureText(nextChunk).width > maxWidth && chunk) {
        lines.push(chunk);
        chunk = seg;
      } else {
        chunk = nextChunk;
      }
    }
    current = chunk;
  }

  if (current && lines.length < maxLines) {
    lines.push(truncateToWidth(ctx, current, maxWidth));
  }

  return lines.slice(0, maxLines);
}

function drawRoundedRect(ctx, x, y, width, height, radius) {
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + width - radius, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + radius);
  ctx.lineTo(x + width, y + height - radius);
  ctx.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
  ctx.lineTo(x + radius, y + height);
  ctx.quadraticCurveTo(x, y + height, x, y + height - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

export function isBenignForwardOnly(analysis) {
  const verdict = analysis?.verdict;
  if (!verdict || verdict.verdict_category !== "UNVERIFIED_RUMOR") return false;
  if (typeof analysis?.is_benign_forward === "boolean") {
    return analysis.is_benign_forward;
  }
  if (analysis?.debunk_match?.matched) return false;
  if (analysis?.audio_forensics?.is_synthetic) return false;
  const cm = analysis?.cross_modal;
  if (cm?.is_out_of_context || cm?.has_panic_keywords) return false;
  if (Array.isArray(cm?.matched_keywords) && cm.matched_keywords.length > 0) {
    return false;
  }
  // Legacy fallback when is_benign_forward is absent: forwarded flag adds +40 PVI,
  // while non-forwarded urgency+CTA alone maxes out at 35 PVI.
  const pvi = Number(analysis?.pvi_score);
  return Number.isFinite(pvi) && pvi >= 40 && pvi <= 48;
}

const BENIGN_FORWARD_PALETTE = {
  bgStart: "#334155",
  bgEnd: "#475569",
  accent: "#CBD5E1",
  label: "UNVERIFIED FORWARD",
  badgeFill: "#F1F5F9",
  badgeText: "#334155",
};

export function renderVerificationBadge(canvas, analysis) {
  const width = 600;
  const height = 300;
  canvas.width = width;
  canvas.height = height;

  const ctx = canvas.getContext("2d");
  const verdict = analysis?.verdict || {};
  const category = verdict.verdict_category || "UNVERIFIED_RUMOR";
  const benignForward = isBenignForwardOnly(analysis);
  const palette = benignForward
    ? BENIGN_FORWARD_PALETTE
    : VERDICT_PALETTE[category] || VERDICT_PALETTE.UNVERIFIED_RUMOR;
  const authScore = Number.isFinite(Number(verdict.authenticity_score))
    ? Math.round(Number(verdict.authenticity_score))
    : 50;
  const pviScore = Number.isFinite(Number(analysis?.pvi_score))
    ? Number(analysis.pvi_score).toFixed(1)
    : "0.0";
  const vcsScore = Number.isFinite(Number(analysis?.vcs_score))
    ? Number(analysis.vcs_score).toFixed(1)
    : "0.0";
  const riskLevel = benignForward
    ? "LOW-MEDIUM"
    : verdict.risk_level || "MEDIUM";

  // Background gradient
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, palette.bgStart);
  grad.addColorStop(1, palette.bgEnd);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Subtle decorative stripe on left
  ctx.fillStyle = palette.accent;
  ctx.fillRect(0, 0, 10, height);

  // Outer inner border card
  drawRoundedRect(ctx, 22, 18, width - 44, height - 36, 16);
  ctx.fillStyle = "rgba(255, 255, 255, 0.08)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Brand header
  ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
  ctx.font = '700 13px "Inter", "Noto Sans Devanagari", "Noto Sans Tamil", "Noto Sans Telugu", sans-serif';
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText("WHATSAPP PANIC SHIELD  •  VERIFICATION SEAL", 42, 46);

  // Verdict pill
  ctx.font = '800 12px "Inter", sans-serif';
  const pillText = `${palette.label}  (${riskLevel})`;
  const pillMaxW = 360;
  const pillTextMaxW = pillMaxW - 26;
  const pillW = Math.min(ctx.measureText(pillText).width + 26, pillMaxW);
  drawRoundedRect(ctx, 42, 66, pillW, 28, 14);
  ctx.fillStyle = palette.badgeFill;
  ctx.fill();
  ctx.fillStyle = palette.badgeText;
  ctx.fillText(truncateToWidth(ctx, pillText, pillTextMaxW), 55, 80, pillTextMaxW);

  // Score circle on top-right
  const cx = 516;
  const cy = 96;
  const r = 42;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(15, 23, 42, 0.35)";
  ctx.fill();
  ctx.strokeStyle = palette.accent;
  ctx.lineWidth = 4;
  ctx.stroke();

  ctx.fillStyle = "#FFFFFF";
  ctx.font = '800 26px "Inter", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText(`${authScore}`, cx, cy - 5);
  ctx.font = '600 10px "Inter", sans-serif';
  ctx.fillStyle = "rgba(255,255,255,0.85)";
  ctx.fillText("AUTH / 100", cx, cy + 16);

  // Wrapped regional headline
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#FFFFFF";
  ctx.font = '700 21px "Noto Sans Devanagari", "Noto Sans Tamil", "Noto Sans Telugu", "Inter", sans-serif';
  const headline = verdict.headline_regional || palette.label;
  const lines = wrapTextLines(ctx, headline, 415, 3);
  lines.forEach((line, index) => {
    ctx.fillText(line, 42, 112 + index * 30);
  });

  // Footer divider
  ctx.strokeStyle = "rgba(255, 255, 255, 0.2)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(42, 224);
  ctx.lineTo(width - 42, 224);
  ctx.stroke();

  // Metrics footer
  ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
  ctx.font = '600 13px "Inter", sans-serif';
  ctx.fillText(`VCS Score: ${vcsScore}/100`, 42, 238, 150);
  ctx.fillText(`Panic Index (PVI): ${pviScore}/100`, 200, 238, 185);
  ctx.textAlign = "right";
  const shortId = truncateToWidth(ctx, `ID: ${analysis?.request_id || "local"}`, 160);
  ctx.fillText(shortId, width - 42, 238, 160);

  ctx.textAlign = "left";
  ctx.fillStyle = "rgba(255, 255, 255, 0.68)";
  ctx.font = '500 11px "Inter", sans-serif';
  ctx.fillText("Zero-persistent-disk CPU forensics • Verify before forwarding", 42, 260, width - 84);
}

export function downloadVerificationBadge(analysis) {
  const canvas = document.createElement("canvas");
  renderVerificationBadge(canvas, analysis);
  const url = canvas.toDataURL("image/png");
  const link = document.createElement("a");
  const safeId = String(analysis?.request_id || "report").replace(/[^a-zA-Z0-9_-]/g, "_");
  link.download = `panic-shield-seal-${safeId}.png`;
  link.href = url;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}
