"""
Phase 1 close-out verification tests:
- Benign-forward-only UNVERIFIED_RUMOR wording across all 4 languages (en/hi/ta/te),
  offline fact-card templates, Gemini prompt instructions, API response handling,
  and React badgeCanvas.js helper logic.
- Distinct stronger wording retained for UNVERIFIED_RUMOR when panic, urgency, or
  share-CTA signals are present.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from backend.app.schemas.forensics import AudioSpoofResult, DebunkMatchResult
from backend.app.schemas.speech_vision import CrossModalResult
from backend.app.services.explainability import (
    _build_llm_prompt,
    compute_pvi,
    compute_vcs,
    decide_verdict,
    generate_offline_fact_card,
    is_benign_forward_only,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_BENIGN_HEADLINES = {
    "en": "Unverified - check before sharing",
    "hi": "अपुष्ट - साझा करने से पहले जांच लें",
    "ta": "உறுதிப்படுத்தப்படாதது - பகிரும் முன் சரிபார்க்கவும்",
    "te": "నిర్ధారణ కానిది - షేర్ చేసే ముందు తనిఖీ చేయండి",
}

EXPECTED_PANIC_HEADLINES = {
    "en": "Caution: Unverified forward with panic cues",
    "hi": "सतर्क रहें: अपुष्ट संदेश जिसमें घबराहट फैलाने वाले शब्द हैं",
    "ta": "கவனம்: பீதியைத் தூண்டும் உறுதிப்படுத்தப்படாத தகவல்",
    "te": "జాగ్రత్త: భయాందోళన కలిగించే నిర్ధారణ కాని సందేశం",
}


@pytest.mark.parametrize("lang", ["en", "hi", "ta", "te"])
def test_benign_forward_empty_and_caption_use_softer_wording(lang: str) -> None:
    """Forwarded message with empty or benign caption keeps enum/score but uses softer wording."""
    no_debunk = DebunkMatchResult(matched=False)
    cm_benign = CrossModalResult(
        is_out_of_context=False,
        calibrated_similarity=0.80,
        raw_similarity=0.10,
        has_panic_keywords=False,
        matched_keywords=[],
        status="OK",
    )

    for text in ("", "A green public park with trees and a walking path."):
        pvi = compute_pvi(text, is_forwarded=True)
        vcs = compute_vcs(
            pvi=pvi,
            debunk_match=no_debunk,
            cross_modal_sim=cm_benign.calibrated_similarity if text else None,
            has_panic_keywords=False,
        )
        verdict, auth, risk, url = decide_verdict(
            pvi=pvi,
            vcs=vcs,
            debunk_match=no_debunk,
            cross_modal=cm_benign if text else None,
        )
        assert verdict == "UNVERIFIED_RUMOR"
        assert risk == "MEDIUM"

        assert is_benign_forward_only(
            verdict_category=verdict,
            pvi=pvi,
            combined_text=text,
            debunk_match=no_debunk,
            cross_modal=cm_benign if text else None,
        )

        card = generate_offline_fact_card(
            verdict_category=verdict,
            language=lang,
            pvi=pvi,
            authenticity_score=auth,
            risk_level=risk,
            debunk_url=url,
            combined_text=text,
            debunk_match=no_debunk,
            cross_modal=cm_benign if text else None,
        )
        assert card.verdict_category == "UNVERIFIED_RUMOR"
        assert card.risk_level == "MEDIUM"
        assert card.headline_regional == EXPECTED_BENIGN_HEADLINES[lang]
        assert card.headline_regional != EXPECTED_PANIC_HEADLINES[lang]
        assert "LOW-MEDIUM" in card.whatsapp_shareable_text
        assert "UNVERIFIED FORWARD" in card.whatsapp_shareable_text
        assert "UNVERIFIED RUMOR" not in card.whatsapp_shareable_text


@pytest.mark.parametrize(
    ("lang", "caption"),
    [
        ("en", "EMERGENCY: Bomb blast near station! Police curfew declared!"),
        ("hi", "चेतावनी: स्टेशन के पास बम धमाका और दंगा! पुलिस कर्फ्यू लागू!"),
        ("ta", "அவசர எச்சரிக்கை: பேருந்து நிலையத்தில் குண்டு வெடிப்பு மற்றும் கலவரம்!"),
        ("te", "అత్యవసర హెచ్చరిక: నగరంలో బాంబు దాడి మరియు అల్లర్లు! కర్ఫ్యూ!"),
    ],
)
def test_panic_forward_keeps_stronger_wording(lang: str, caption: str) -> None:
    """UNVERIFIED_RUMOR with panic keywords keeps the distinct stronger headline."""
    no_debunk = DebunkMatchResult(matched=False)
    cm_panic = CrossModalResult(
        is_out_of_context=False,
        calibrated_similarity=0.75,
        raw_similarity=0.05,
        has_panic_keywords=True,
        matched_keywords=["panic"],
        status="OK",
    )
    pvi = compute_pvi(caption, is_forwarded=True)

    assert not is_benign_forward_only(
        verdict_category="UNVERIFIED_RUMOR",
        pvi=pvi,
        combined_text=caption,
        debunk_match=no_debunk,
        cross_modal=cm_panic,
    )

    card = generate_offline_fact_card(
        verdict_category="UNVERIFIED_RUMOR",
        language=lang,
        pvi=pvi,
        authenticity_score=50,
        risk_level="MEDIUM",
        combined_text=caption,
        debunk_match=no_debunk,
        cross_modal=cm_panic,
    )
    assert card.verdict_category == "UNVERIFIED_RUMOR"
    assert card.risk_level == "MEDIUM"
    assert card.headline_regional == EXPECTED_PANIC_HEADLINES[lang]
    assert "UNVERIFIED RUMOR" in card.whatsapp_shareable_text
    assert "Risk: MEDIUM" in card.whatsapp_shareable_text


def test_benign_forward_excludes_urgency_cta_audio_and_text_only_panic() -> None:
    """Only plain forwarded messages qualify for the softer benign-forward wording."""
    no_debunk = DebunkMatchResult(matched=False)

    # Audio-only / text-only panic caption (cross_modal=None) must NOT be softened.
    assert not is_benign_forward_only(
        verdict_category="UNVERIFIED_RUMOR",
        pvi=compute_pvi("Bomb blast reported", True),
        combined_text="Bomb blast reported",
        debunk_match=no_debunk,
        cross_modal=None,
    )

    # Urgency / share-CTA without panic keywords must NOT be softened.
    assert not is_benign_forward_only(
        verdict_category="UNVERIFIED_RUMOR",
        pvi=compute_pvi("URGENT forward to all groups", True),
        combined_text="URGENT forward to all groups",
        debunk_match=no_debunk,
        cross_modal=CrossModalResult(
            is_out_of_context=False,
            calibrated_similarity=0.80,
            raw_similarity=0.10,
            has_panic_keywords=False,
            matched_keywords=[],
            status="OK",
        ),
    )

    # Synthetic audio flag must NOT be softened.
    assert not is_benign_forward_only(
        verdict_category="UNVERIFIED_RUMOR",
        pvi=40.0,
        combined_text="",
        debunk_match=no_debunk,
        audio_forensics=AudioSpoofResult(
            is_synthetic=True,
            spoof_probability=0.92,
            bonafide_probability=0.08,
            is_speech=True,
            inference_time_ms=10.0,
            status="OK",
        ),
    )

    # Out-of-context flag must NOT be softened.
    assert not is_benign_forward_only(
        verdict_category="UNVERIFIED_RUMOR",
        pvi=40.0,
        combined_text="A park",
        debunk_match=no_debunk,
        cross_modal=CrossModalResult(
            is_out_of_context=True,
            calibrated_similarity=0.20,
            raw_similarity=-0.10,
            has_panic_keywords=False,
            matched_keywords=[],
            status="OK",
        ),
    )

    # Benign exclamation mark alone ("Good morning!") remains benign-forward.
    assert is_benign_forward_only(
        verdict_category="UNVERIFIED_RUMOR",
        pvi=compute_pvi("Good morning!", True),
        combined_text="Good morning!",
        debunk_match=no_debunk,
        cross_modal=CrossModalResult(
            is_out_of_context=False,
            calibrated_similarity=0.70,
            raw_similarity=0.05,
            has_panic_keywords=False,
            matched_keywords=[],
            status="OK",
        ),
    )


def test_llm_prompt_instructions_differentiate_benign_and_panic_forwards() -> None:
    """Gemini prompt instructs calm LOW-MEDIUM framing only for benign-forward UNVERIFIED_RUMOR."""
    no_debunk = DebunkMatchResult(matched=False)
    cm_benign = CrossModalResult(
        is_out_of_context=False,
        calibrated_similarity=0.80,
        raw_similarity=0.10,
        has_panic_keywords=False,
        matched_keywords=[],
        status="OK",
    )
    benign_prompt = _build_llm_prompt(
        verdict_category="UNVERIFIED_RUMOR",
        authenticity_score=52,
        risk_level="MEDIUM",
        pvi=40.0,
        vcs=52.0,
        language="hi",
        combined_text="",
        debunk_match=no_debunk,
        audio_forensics=None,
        cross_modal=None,
        debunk_url=None,
    )
    assert "Unverified - check before sharing" in benign_prompt
    assert "LOW-MEDIUM" in benign_prompt
    assert "do NOT accuse the sender" in benign_prompt

    cm_panic = CrossModalResult(
        is_out_of_context=False,
        calibrated_similarity=0.70,
        raw_similarity=0.05,
        has_panic_keywords=True,
        matched_keywords=["curfew"],
        status="OK",
    )
    panic_prompt = _build_llm_prompt(
        verdict_category="UNVERIFIED_RUMOR",
        authenticity_score=45,
        risk_level="MEDIUM",
        pvi=65.0,
        vcs=45.0,
        language="hi",
        combined_text="curfew declared",
        debunk_match=no_debunk,
        audio_forensics=None,
        cross_modal=cm_panic,
        debunk_url=None,
    )
    assert "stronger cautionary headline" in panic_prompt
    assert "do NOT accuse the sender" not in panic_prompt
    assert "Forward-only signal: True" not in panic_prompt
    assert cm_benign.has_panic_keywords is False


def test_frontend_badge_canvas_benign_forward_helper() -> None:
    """Verify badgeCanvas.js isBenignForwardOnly matches backend semantics."""
    script = """
import { isBenignForwardOnly } from './frontend/src/utils/badgeCanvas.js';

const benignEmpty = {
  verdict: { verdict_category: 'UNVERIFIED_RUMOR', risk_level: 'MEDIUM' },
  pvi_score: 40,
  debunk_match: { matched: false },
  audio_forensics: null,
  cross_modal: null,
};
const benignCaption = {
  ...benignEmpty,
  pvi_score: 44,
  cross_modal: { is_out_of_context: false, has_panic_keywords: false, matched_keywords: [] },
};
const panicCaption = {
  ...benignEmpty,
  pvi_score: 65,
  cross_modal: { is_out_of_context: false, has_panic_keywords: true, matched_keywords: ['bomb'] },
};
const urgencyForward = {
  ...benignEmpty,
  pvi_score: 65,
  cross_modal: { is_out_of_context: false, has_panic_keywords: false, matched_keywords: [] },
};
const benignExclamations = {
  ...benignEmpty,
  pvi_score: 52,
  is_benign_forward: true,
  cross_modal: { is_out_of_context: false, has_panic_keywords: false, matched_keywords: [] },
};
const nonFwdUrgentCtaExplicit = {
  ...benignEmpty,
  pvi_score: 35,
  is_benign_forward: false,
  cross_modal: { is_out_of_context: false, has_panic_keywords: false, matched_keywords: [] },
};
const nonFwdUrgentCtaLegacy = {
  ...benignEmpty,
  pvi_score: 35,
  cross_modal: { is_out_of_context: false, has_panic_keywords: false, matched_keywords: [] },
};
const verified = {
  ...benignEmpty,
  verdict: { verdict_category: 'VERIFIED_AUTHENTIC', risk_level: 'LOW' },
};

if (!isBenignForwardOnly(benignEmpty)) throw new Error('benignEmpty should be true');
if (!isBenignForwardOnly(benignCaption)) throw new Error('benignCaption should be true');
if (!isBenignForwardOnly(benignExclamations)) throw new Error('benignExclamations should be true');
if (isBenignForwardOnly(nonFwdUrgentCtaExplicit)) throw new Error('nonFwdUrgentCtaExplicit should be false');
if (isBenignForwardOnly(nonFwdUrgentCtaLegacy)) throw new Error('nonFwdUrgentCtaLegacy should be false');
if (isBenignForwardOnly(panicCaption)) throw new Error('panicCaption should be false');
if (isBenignForwardOnly(urgencyForward)) throw new Error('urgencyForward should be false');
if (isBenignForwardOnly(verified)) throw new Error('verified should be false');
console.log('OK');
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node check failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "OK" in proc.stdout


def test_benign_exclamations_and_non_forwarded_urgent_cta_sync() -> None:
    """Ensure BE classification matches FE expectations on boundary PVI cases (52.0 and 35.0)."""
    no_debunk = DebunkMatchResult(matched=False)

    # Forwarded benign wish with 3 exclamation marks: PVI=52, still forward-only.
    pvi_wish = compute_pvi("Happy birthday!!!", True)
    assert pvi_wish == 52.0
    v_wish, _, r_wish, _ = decide_verdict(pvi_wish, 60.0, no_debunk)
    assert v_wish == "UNVERIFIED_RUMOR"
    assert r_wish == "MEDIUM"
    assert is_benign_forward_only(
        verdict_category=v_wish,
        pvi=pvi_wish,
        combined_text="Happy birthday!!!",
        debunk_match=no_debunk,
    )

    # Non-forwarded urgent + share CTA: PVI=35, NOT forward-only.
    pvi_urgent = compute_pvi("urgent!! forward to all!", False)
    assert pvi_urgent == 35.0
    v_urgent, _, r_urgent, _ = decide_verdict(pvi_urgent, 60.0, no_debunk)
    assert v_urgent == "UNVERIFIED_RUMOR"
    assert r_urgent == "MEDIUM"
    assert not is_benign_forward_only(
        verdict_category=v_urgent,
        pvi=pvi_urgent,
        combined_text="urgent!! forward to all!",
        debunk_match=no_debunk,
    )


def test_analyze_endpoint_exposes_is_benign_forward_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/v1/analyze returns exact is_benign_forward matching offline card wording."""
    import io
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from backend.app.api.v1 import analyze as analyze_module

    monkeypatch.setenv("GEMINI_API_KEY", "")

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (100, 140, 180)).save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    fake_services = SimpleNamespace(
        matcher=SimpleNamespace(
            search_keyframes=lambda _kfs: DebunkMatchResult(matched=False)
        ),
        audio_classifier=SimpleNamespace(),
        asr_service=SimpleNamespace(),
        cross_modal_service=SimpleNamespace(
            evaluate_alignment=lambda _kfs, _txt: CrossModalResult(
                is_out_of_context=False,
                calibrated_similarity=0.80,
                raw_similarity=0.10,
                has_panic_keywords=False,
                matched_keywords=[],
                status="OK",
            )
        ),
    )

    test_app = FastAPI()
    test_app.include_router(analyze_module.router)
    test_app.state.services = fake_services

    with TestClient(test_app) as client:
        # 1. Forwarded benign wish with 3 exclamation marks -> PVI 52.0, benign-forward
        r1 = client.post(
            "/api/v1/analyze",
            files={"file": ("wish.jpg", img_bytes, "image/jpeg")},
            data={
                "caption": "Happy birthday!!!",
                "is_forwarded": "true",
                "target_language": "en",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["pvi_score"] == 52.0
        assert d1["verdict"]["verdict_category"] == "UNVERIFIED_RUMOR"
        assert d1["verdict"]["risk_level"] == "MEDIUM"
        assert d1["is_benign_forward"] is True
        assert d1["verdict"]["headline_regional"] == "Unverified - check before sharing"

        # 2. Non-forwarded urgent + share CTA -> PVI 35.0, NOT benign-forward
        r2 = client.post(
            "/api/v1/analyze",
            files={"file": ("urgent.jpg", img_bytes, "image/jpeg")},
            data={
                "caption": "urgent!! forward to all!",
                "is_forwarded": "false",
                "target_language": "en",
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["pvi_score"] == 35.0
        assert d2["verdict"]["verdict_category"] == "UNVERIFIED_RUMOR"
        assert d2["verdict"]["risk_level"] == "MEDIUM"
        assert d2["is_benign_forward"] is False
        assert (
            d2["verdict"]["headline_regional"]
            == "Caution: Unverified forward with panic cues"
        )
