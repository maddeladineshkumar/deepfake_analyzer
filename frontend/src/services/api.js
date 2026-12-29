/**
 * Resilient HTTP client for the WhatsApp Panic Shield FastAPI backend.
 * Provides clean HTTP status error messages, timeout protection, and
 * deterministic offline demo fallbacks matching the exact AnalysisResponse schema.
 */

export const DEFAULT_API_BASE = "";

export const PANIC_KEYWORD_LIST = [
  "curfew",
  "bomb",
  "kidnapping",
  "riot",
  "danga",
  "bacha chor",
  "blast",
  "emergency",
  "attack",
  "khatra",
  "police",
  "warning",
  "144",
  "urgent",
  "share before delete",
  "forward to all",
  "jaldi share karo",
  "jaldi share",
  "dhyan se suno",
  "schools band",
  "sabko bhejo",
  "viral karo",
  "forwarded as received",
];

function normalizeBaseUrl(baseUrl) {
  const trimmed = (baseUrl || "").trim();
  if (!trimmed) return "";
  return trimmed.replace(/\/+$/, "");
}

function buildUrl(baseUrl, path) {
  const normalized = normalizeBaseUrl(baseUrl);
  return `${normalized}${path}`;
}

async function parseErrorPayload(response) {
  try {
    const data = await response.json();
    if (data && typeof data === "object") {
      return {
        error: data.error || `HTTP_${response.status}`,
        message: data.message || data.detail || response.statusText || "Request failed.",
        detail: typeof data.detail === "string" ? data.detail : "",
      };
    }
  } catch {
    // Non-JSON response body
  }
  return {
    error: `HTTP_${response.status}`,
    message: response.statusText || "Unexpected server response.",
    detail: "",
  };
}

function friendlyHttpMessage(status, payload) {
  const baseMsg = payload?.message || "Request could not be completed.";
  switch (status) {
    case 400:
      return `Invalid or corrupted media (HTTP 400): ${baseMsg}`;
    case 413:
      return `File too large (HTTP 413): Uploads must be 50 MB or smaller. ${baseMsg}`;
    case 415:
      return `Unsupported media format (HTTP 415): Please upload .mp4, .wav, .ogg, .mp3, .jpg, .png, or .webp. ${baseMsg}`;
    case 422:
      return `Validation error (HTTP 422): Check that a valid file and form parameters were submitted. ${baseMsg}`;
    case 504:
      return `Analysis timed out (HTTP 504): The server took too long to process this media. Please retry.`;
    default:
      return `Server error (HTTP ${status}): ${baseMsg}`;
  }
}

export async function checkBackendHealth(baseUrl = DEFAULT_API_BASE) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 4500);
  try {
    const response = await fetch(buildUrl(baseUrl, "/health"), {
      method: "GET",
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    if (!response.ok) {
      return { ok: false, status: response.status, message: "Health check returned non-200 status." };
    }
    const data = await response.json();
    return { ok: data?.status === "healthy", status: response.status, data };
  } catch (error) {
    clearTimeout(timeoutId);
    return {
      ok: false,
      status: 0,
      offline: true,
      message: error?.name === "AbortError" ? "Backend health check timed out." : "Backend is unreachable.",
    };
  }
}

export async function fetchDebunks(baseUrl = DEFAULT_API_BASE) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch(buildUrl(baseUrl, "/api/v1/debunks"), {
      method: "GET",
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    if (response.status >= 500) {
      return {
        ok: false,
        status: response.status,
        offline: true,
        message: "Corpus unavailable (HTTP "+response.status+"). Showing demo entries.",
        data: getDemoDebunksPayload(),
      };
    }
    if (!response.ok) {
      const payload = await parseErrorPayload(response);
      return {
        ok: false,
        status: response.status,
        offline: false,
        message: friendlyHttpMessage(response.status, payload),
        data: null,
      };
    }
    const data = await response.json();
    return { ok: true, status: response.status, offline: false, data };
  } catch (error) {
    clearTimeout(timeoutId);
    return {
      ok: false,
      status: 0,
      offline: true,
      message:
        error?.name === "AbortError"
          ? "Debunk corpus request timed out. Showing offline demo samples."
          : "Backend offline. Showing deterministic demo debunk entries.",
      data: getDemoDebunksPayload(),
    };
  }
}

export async function analyzeMedia({
  baseUrl = DEFAULT_API_BASE,
  file,
  caption = "",
  isForwarded = false,
  targetLanguage = "auto",
}) {
  if (!file) {
    return {
      ok: false,
      status: 400,
      offline: false,
      error: "MissingFile",
      message: "Please select or drop a media file before running analysis.",
    };
  }

  const formData = new FormData();
  formData.append("file", file);
  if (caption && caption.trim()) {
    formData.append("caption", caption.trim());
  }
  formData.append("is_forwarded", String(Boolean(isForwarded)));
  formData.append("target_language", targetLanguage || "auto");

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 60000);

  try {
    const response = await fetch(buildUrl(baseUrl, "/api/v1/analyze"), {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (!response.ok) {
      const payload = await parseErrorPayload(response);
      return {
        ok: false,
        status: response.status,
        offline: false,
        error: payload.error,
        detail: payload.detail,
        message: friendlyHttpMessage(response.status, payload),
      };
    }

    const data = await response.json();
    return {
      ok: true,
      status: response.status,
      offline: false,
      data,
    };
  } catch (error) {
    clearTimeout(timeoutId);
    const isTimeout = error?.name === "AbortError";
    return {
      ok: false,
      status: isTimeout ? 504 : 0,
      offline: !isTimeout,
      error: isTimeout ? "TimeoutError" : "NetworkError",
      message: isTimeout
        ? "Analysis timed out (HTTP 504): CPU inference exceeded 60s."
        : "Cannot reach the FastAPI backend. Start uvicorn on port 8000 or inspect one of the deterministic demo samples below.",
    };
  }
}

export const DEMO_SAMPLES = [
  {
    key: "debunk_ooc",
    label: "Demo: Recycled Debunk (Out-of-Context)",
    fileName: "debunk_1.jpg",
    mediaType: "image",
    caption: "URGENT: Child kidnapping alert in Ward 1! Share to all groups immediately!",
    isForwarded: true,
    targetLanguage: "en",
    response: {
      request_id: "demo_debunk_001",
      timestamp: "2026-12-21T10:15:00+00:00",
      vcs_score: 11.0,
      pvi_score: 76.0,
      latency_ms: 412.6,
      verdict: {
        verdict_category: "MISLEADING_OUT_OF_CONTEXT",
        authenticity_score: 12,
        risk_level: "CRITICAL",
        headline_regional: "Warning: Recycled image previously debunked by fact-checkers",
        explanation_bullets_regional: [
          "Visual perceptual fingerprint closely matched a previously debunked record in the local FAISS index.",
          "The caption contains urgent panic keywords designed to encourage rapid group forwarding.",
          "Check the original AltNews fact-check report before sharing this message further.",
        ],
        debunk_source_url: "https://www.altnews.in/fact-check-mock-drill-1/",
        whatsapp_shareable_text:
          "⚠️ *FACT CHECK: MISLEADING / OUT-OF-CONTEXT*\n\nThis viral image was previously debunked by AltNews (2021-08-14) and is NOT evidence of a current incident.\nAuthenticity Score: 12/100 | Panic Risk: CRITICAL\nSource: https://www.altnews.in/fact-check-mock-drill-1/\n\nPlease do NOT forward unverified panic alerts.",
      },
      debunk_match: {
        matched: true,
        hamming_distance: 4,
        record: {
          debunk_id: "debunk_sample_01",
          headline: "Viral claim regarding event #1: Child kidnapping alert in Ward 1",
          factcheck_source: "AltNews",
          debunk_url: "https://www.altnews.in/fact-check-mock-drill-1/",
          veracity_status: "MISLEADING_OUT_OF_CONTEXT",
          original_date: "2021-08-14",
        },
        matched_keyframe_index: 0,
      },
      audio_forensics: null,
      asr: null,
      cross_modal: {
        is_out_of_context: true,
        calibrated_similarity: 0.14,
        raw_similarity: -0.18,
        has_panic_keywords: true,
        matched_keywords: ["kidnapping"],
        status: "OK",
      },
    },
  },
  {
    key: "synthetic_voice",
    label: "Demo: Synthetic Voice Clone (Hindi)",
    fileName: "voice_clone_1.wav",
    mediaType: "audio",
    caption: "URGENT voice note: curfew declared tonight in town, keep kids home",
    isForwarded: true,
    targetLanguage: "hi",
    response: {
      request_id: "demo_audio_002",
      timestamp: "2026-12-21T10:18:00+00:00",
      vcs_score: 18.4,
      pvi_score: 68.5,
      latency_ms: 824.3,
      verdict: {
        verdict_category: "SYNTHETIC_DEEPFAKE",
        authenticity_score: 16,
        risk_level: "HIGH",
        headline_regional: "सावधान: संभवतः एआई द्वारा नकली आवाज़ (वॉइस क्लोन)",
        explanation_bullets_regional: [
          "ऑडियो फॉरेंसिक जांच में नकली या एआई-जनित आवाज़ के मज़बूत संकेत पाए गए हैं।",
          "इस वॉइस नोट के आधार पर किसी आपातकाल, धमकी या पैसे की मांग पर विश्वास न करें।",
          "अनुमानित प्रामाणिकता स्कोर: 16/100 (पैनिक इंडेक्स: 68.5/100)। कॉल करके सीधे पुष्टि करें।",
        ],
        debunk_source_url: null,
        whatsapp_shareable_text:
          "🚨 *चेतावनी: संभावित नकली एआई आवाज़*\n\nइस ऑडियो में सिंथेटिक/वॉइस क्लोन के मजबूत संकेत मिले हैं।\nप्रामाणिकता स्कोर: 16/100 | पैनिक इंडेक्स: 68.5/100\n\nकृपया इसे परिवार या मोहल्ले के ग्रुप में आगे न भेजें।",
      },
      debunk_match: {
        matched: false,
        hamming_distance: null,
        record: null,
        matched_keyframe_index: null,
      },
      audio_forensics: {
        is_synthetic: true,
        spoof_probability: 0.91,
        bonafide_probability: 0.09,
        is_speech: true,
        status: "OK",
        inference_time_ms: 142.8,
      },
      asr: {
        detected_language: "hi",
        language_probability: 0.94,
        transcript: "आज रात शहर में कर्फ्यू लगाया जा रहा है, बच्चों को घर में रखें।",
        english_translation: "Curfew is being imposed in the city tonight, keep children indoors.",
        duration_seconds: 4.2,
        has_speech: true,
        status: "OK",
      },
      cross_modal: null,
    },
  },
  {
    key: "verified_authentic",
    label: "Demo: Verified Authentic Image",
    fileName: "authentic_image_1.jpg",
    mediaType: "image",
    caption: "Beautiful sunny afternoon at the local community park.",
    isForwarded: false,
    targetLanguage: "en",
    response: {
      request_id: "demo_auth_003",
      timestamp: "2026-12-21T10:22:00+00:00",
      vcs_score: 84.5,
      pvi_score: 5.0,
      latency_ms: 215.4,
      verdict: {
        verdict_category: "VERIFIED_AUTHENTIC",
        authenticity_score: 91,
        risk_level: "LOW",
        headline_regional: "Verified: No manipulation or panic indicators detected",
        explanation_bullets_regional: [
          "No match was found in our database of known recycled or debunked media.",
          "Available audio and visual signals show no signs of AI synthesis or context tampering.",
          "Estimated authenticity score: 91/100 (Panic Virality Index: 5.0/100).",
        ],
        debunk_source_url: null,
        whatsapp_shareable_text:
          "✅ *VERIFIED: NO MANIPULATION DETECTED*\n\nNo match against known debunks and no panic indicators found.\nAuthenticity Score: 91/100 | Panic Index: 5.0/100",
      },
      debunk_match: {
        matched: false,
        hamming_distance: null,
        record: null,
        matched_keyframe_index: null,
      },
      audio_forensics: null,
      asr: null,
      cross_modal: {
        is_out_of_context: false,
        calibrated_similarity: 0.78,
        raw_similarity: 0.36,
        has_panic_keywords: false,
        matched_keywords: [],
        status: "OK",
      },
    },
  },
];

export function getDemoDebunksPayload() {
  return {
    total_debunks: 3,
    debunks: [
      {
        debunk_id: "debunk_sample_01",
        headline: "Viral claim regarding event #1: Child kidnapping alert in Ward 1",
        factcheck_source: "AltNews",
        debunk_url: "https://www.altnews.in/fact-check-mock-drill-1/",
        veracity_status: "MISLEADING_OUT_OF_CONTEXT",
        original_date: "2021-08-14",
      },
      {
        debunk_id: "debunk_sample_02",
        headline: "Viral claim regarding event #2: Child kidnapping alert in Ward 2",
        factcheck_source: "AltNews",
        debunk_url: "https://www.altnews.in/fact-check-mock-drill-2/",
        veracity_status: "MISLEADING_OUT_OF_CONTEXT",
        original_date: "2021-08-14",
      },
      {
        debunk_id: "debunk_sample_03",
        headline: "Viral claim regarding event #3: Child kidnapping alert in Ward 3",
        factcheck_source: "AltNews",
        debunk_url: "https://www.altnews.in/fact-check-mock-drill-3/",
        veracity_status: "MISLEADING_OUT_OF_CONTEXT",
        original_date: "2021-08-14",
      },
    ],
    manifest_total: 4,
    manifest: [
      {
        id: "sample_01",
        type: "KNOWN_DEBUNK",
        image_path: "tests/benchmark_data/images/debunk_1.jpg",
        caption: "Viral claim regarding event #1: Child kidnapping alert in Ward 1",
        ground_truth_verdict: "MISLEADING_OUT_OF_CONTEXT",
        debunk_metadata: {
          factcheck_source: "AltNews",
          original_date: "2021-08-14",
          debunk_url: "https://www.altnews.in/fact-check-mock-drill-1/",
        },
      },
      {
        id: "sample_16",
        type: "OUT_OF_CONTEXT_CHEAPFAKE",
        image_path: "tests/benchmark_data/images/ooc_cheapfake_1.jpg",
        caption: "EMERGENCY: Huge blast happened today at downtown station #1. Share immediately!",
        ground_truth_verdict: "MISLEADING_OUT_OF_CONTEXT",
      },
      {
        id: "sample_26",
        type: "SYNTHETIC_VOICE",
        audio_path: "tests/benchmark_data/audio/voice_clone_1.wav",
        caption: "URGENT voice note: curfew declared tonight in town, keep kids home",
        ground_truth_verdict: "SYNTHETIC_DEEPFAKE",
      },
      {
        id: "sample_41",
        type: "AUTHENTIC_IMAGE",
        image_path: "tests/benchmark_data/images/authentic_image_1.jpg",
        caption: "Beautiful sunny afternoon at the local community park #1.",
        ground_truth_verdict: "VERIFIED_AUTHENTIC",
      },
    ],
  };
}
