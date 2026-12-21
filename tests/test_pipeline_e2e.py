"""
Phase 4 end-to-end QA and regression tests for WhatsApp Panic Shield.
Validates FastAPI endpoints, decision gating, modality-normalized scoring,
offline multilingual fact cards, error sanitization, and async concurrency.
"""

import asyncio
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1 import analyze as analyze_module
from backend.app.config import settings
from backend.app.core.errors import InvalidMediaError
from backend.app.main import _sanitize_error_text, app
from backend.app.schemas.forensics import (
    AudioSpoofResult,
    DebunkMatchResult,
    DebunkRecord,
)
from backend.app.schemas.speech_vision import CrossModalResult
from backend.app.schemas.verdict import VerdictCategory
from backend.app.services import explainability
from backend.app.services.explainability import (
    compute_pvi,
    compute_vcs,
    decide_verdict,
    generate_fact_card,
    generate_offline_fact_card,
)

BENCHMARK_DIR = Path("tests/benchmark_data")
VOICE_CLONE_1 = BENCHMARK_DIR / "audio" / "voice_clone_1.wav"
SILENT_VIDEO = BENCHMARK_DIR / "videos" / "edge_silent_cctv.mp4"
CORRUPT_IMAGE = BENCHMARK_DIR / "images" / "edge_corrupt.jpg"
DEBUNK_1 = BENCHMARK_DIR / "images" / "debunk_1.jpg"
AUTHENTIC_IMAGE_1 = BENCHMARK_DIR / "images" / "authentic_image_1.jpg"
OOC_CHEAPFAKE_1 = BENCHMARK_DIR / "images" / "ooc_cheapfake_1.jpg"


def test_health_check() -> None:
    """GET /health returns 200 with exact healthy status payload."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_unimodal_audio_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic voice note triggers Tier 2 AASIST-L SYNTHETIC_DEEPFAKE verdict."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    audio_bytes = VOICE_CLONE_1.read_bytes()
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("voice_clone_1.wav", audio_bytes, "audio/wav")},
            data={
                "caption": "URGENT voice note: curfew declared tonight",
                "is_forwarded": "true",
                "target_language": "en",
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"]["verdict_category"] == "SYNTHETIC_DEEPFAKE"
    assert body["verdict"]["risk_level"] == "HIGH"
    assert body["audio_forensics"] is not None
    assert body["audio_forensics"]["is_synthetic"] is True
    assert body["cross_modal"] is None
    assert body["debunk_match"]["matched"] is False
    assert body["latency_ms"] >= 0.0


def test_unimodal_silent_video(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silent CCTV video succeeds cleanly with audio_forensics=None and LOW/MEDIUM risk."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    video_bytes = SILENT_VIDEO.read_bytes()
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("edge_silent_cctv.mp4", video_bytes, "video/mp4")},
            data={
                "caption": "CCTV camera footage from entrance hallway",
                "is_forwarded": "false",
                "target_language": "en",
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"]["risk_level"] in ["LOW", "MEDIUM"]
    assert body["audio_forensics"] is None
    assert body["asr"] is None
    assert len(body["verdict"]["explanation_bullets_regional"]) >= 2


def test_corrupt_upload_400() -> None:
    """Corrupt image upload returns sanitized 400 or 422 with zero internal path leaks."""
    corrupt_bytes = CORRUPT_IMAGE.read_bytes()
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("edge_corrupt.jpg", corrupt_bytes, "image/jpeg")},
        )
    assert response.status_code in (400, 422)
    text = response.text
    assert "BytesIO" not in text
    assert "/dev/shm" not in text
    assert "Traceback" not in text


def test_empty_upload_400() -> None:
    """Zero-byte file upload is rejected with HTTP 400 InvalidMediaError."""
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
    assert response.status_code == 400
    assert response.json()["error"] == "InvalidMediaError"


def test_offline_fallback_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    """With GEMINI_API_KEY='', debunk_1.jpg hits PDQ index and returns offline card < 2200ms."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    image_bytes = DEBUNK_1.read_bytes()

    with TestClient(app) as client:
        # Warm up lazy/lifespan services so we measure request latency cleanly.
        assert client.get("/health").status_code == 200
        t0 = time.perf_counter()
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("debunk_1.jpg", image_bytes, "image/jpeg")},
            data={
                "caption": "Child kidnapping alert in Ward 1",
                "is_forwarded": "true",
                "target_language": "hi",
            },
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert response.status_code == 200
    body = response.json()
    assert body["debunk_match"]["matched"] is True
    assert body["verdict"]["verdict_category"] == "MISLEADING_OUT_OF_CONTEXT"
    assert body["verdict"]["risk_level"] == "CRITICAL"
    assert body["verdict"]["debunk_source_url"] is not None
    assert len(body["verdict"]["explanation_bullets_regional"]) >= 2
    assert elapsed_ms < 2200.0
    assert body["latency_ms"] < 2200.0


@pytest.mark.asyncio
async def test_concurrency_stress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Six concurrent async requests complete with HTTP 200 under semaphore gating."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    debunk_bytes = DEBUNK_1.read_bytes()
    auth_bytes = AUTHENTIC_IMAGE_1.read_bytes()
    audio_bytes = VOICE_CLONE_1.read_bytes()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        requests = [
            client.post(
                "/api/v1/analyze",
                files={"file": ("debunk_1.jpg", debunk_bytes, "image/jpeg")},
                data={"caption": "Alert #1", "is_forwarded": "true", "target_language": "en"},
            ),
            client.post(
                "/api/v1/analyze",
                files={"file": ("authentic_image_1.jpg", auth_bytes, "image/jpeg")},
                data={"caption": "Sunny park afternoon", "is_forwarded": "false", "target_language": "en"},
            ),
            client.post(
                "/api/v1/analyze",
                files={"file": ("voice_clone_1.wav", audio_bytes, "audio/wav")},
                data={"caption": "Urgent note", "is_forwarded": "true", "target_language": "hi"},
            ),
            client.post(
                "/api/v1/analyze",
                files={"file": ("debunk_1.jpg", debunk_bytes, "image/jpeg")},
                data={"caption": "Alert #2", "is_forwarded": "true", "target_language": "ta"},
            ),
            client.post(
                "/api/v1/analyze",
                files={"file": ("authentic_image_1.jpg", auth_bytes, "image/jpeg")},
                data={"caption": "Community park walk", "is_forwarded": "false", "target_language": "te"},
            ),
            client.post(
                "/api/v1/analyze",
                files={"file": ("voice_clone_1.wav", audio_bytes, "audio/wav")},
                data={"caption": "Voice check", "is_forwarded": "false", "target_language": "en"},
            ),
        ]
        responses = await asyncio.gather(*requests)

    assert len(responses) == 6
    assert all(r.status_code == 200 for r in responses)
    assert responses[0].json()["verdict"]["verdict_category"] == "MISLEADING_OUT_OF_CONTEXT"
    assert responses[2].json()["verdict"]["verdict_category"] == "SYNTHETIC_DEEPFAKE"


def test_pvi_guards_and_bounds() -> None:
    """PVI guards empty/None text and caps forwarded panic+CTA forwards at 100.0."""
    assert compute_pvi("", False) == 0.0
    assert compute_pvi(None, False) == 0.0
    assert compute_pvi("   ", False) == 0.0

    benign = compute_pvi("Meet me at the park at 5 pm.", False)
    assert 0.0 <= benign < 35.0

    extreme = compute_pvi(
        "URGENT EMERGENCY!!! Curfew bomb riot kidnapping blast attack khatra warning 144! "
        "Share before delete! Forward to all! Sabko bhejo! Viral karo!",
        True,
    )
    assert 90.0 <= extreme <= 100.0

    forwarded_empty = compute_pvi("", True)
    assert forwarded_empty == 40.0


def test_vcs_none_safety_all_modality_combinations() -> None:
    """VCS handles all 4 combinations of optional audio/cross-modal scores safely."""
    no_match = DebunkMatchResult(matched=False)

    # 1. Both None (PVI only)
    assert compute_vcs(0.0, no_match, None, None) == 100.0
    assert compute_vcs(40.0, no_match, None, None) == 60.0

    # 2. Audio only
    vcs_audio = compute_vcs(20.0, no_match, audio_spoof_prob=0.8, cross_modal_sim=None)
    expected_audio = round(((0.25 * 0.8 + 0.35 * 0.2) / 0.60) * 100.0, 2)
    assert vcs_audio == expected_audio

    # 3. Cross-modal only
    vcs_sim = compute_vcs(20.0, no_match, audio_spoof_prob=None, cross_modal_sim=0.5)
    expected_sim = round(((0.25 * 0.8 + 0.40 * 0.5) / 0.65) * 100.0, 2)
    assert vcs_sim == expected_sim

    # 4. Both present
    vcs_both = compute_vcs(20.0, no_match, audio_spoof_prob=0.1, cross_modal_sim=0.9)
    expected_both = round((0.25 * 0.8 + 0.35 * 0.9 + 0.40 * 0.9) * 100.0, 2)
    assert vcs_both == expected_both

    # Tier 1 debunk overrides
    debunk_hit = DebunkMatchResult(
        matched=True,
        hamming_distance=4,
        record=DebunkRecord(
            debunk_id="d1",
            headline="Old clip",
            factcheck_source="AltNews",
            debunk_url="https://example.org/debunk",
            veracity_status="MISLEADING_OUT_OF_CONTEXT",
            original_date="2021-01-01",
        ),
    )
    assert compute_vcs(0.0, debunk_hit, 0.0, 1.0) == 11.0

    auth_hit = DebunkMatchResult(
        matched=True,
        hamming_distance=0,
        record=DebunkRecord(
            debunk_id="a1",
            headline="Verified clip",
            factcheck_source="PIB",
            debunk_url="https://example.org/verified",
            veracity_status="VERIFIED_AUTHENTIC",
            original_date="2024-01-01",
        ),
    )
    assert compute_vcs(100.0, auth_hit, 0.99, 0.0) == 100.0


def test_decide_verdict_gates() -> None:
    """Verify Gate 1-4 precedence for authentic, panic rumor, OOC, and spoofed media."""
    no_match = DebunkMatchResult(matched=False)
    verified_rec = DebunkRecord(
        debunk_id="v1",
        headline="Verified official notice",
        factcheck_source="PIB",
        debunk_url="https://example.org/v1",
        veracity_status="VERIFIED_AUTHENTIC",
        original_date="2025-01-01",
    )
    assert decide_verdict(
        pvi=80.0,
        vcs=100.0,
        debunk_match=DebunkMatchResult(matched=True, hamming_distance=0, record=verified_rec),
    ) == ("VERIFIED_AUTHENTIC", 100, "LOW", "https://example.org/v1")

    # Gate 2 beats Gate 3
    spoof = AudioSpoofResult(
        is_synthetic=True,
        spoof_probability=0.92,
        bonafide_probability=0.08,
        is_speech=True,
        status="OK",
        inference_time_ms=10.0,
    )
    ooc = CrossModalResult(
        is_out_of_context=True,
        calibrated_similarity=0.12,
        raw_similarity=0.1,
        has_panic_keywords=True,
        matched_keywords=["curfew"],
    )
    verdict, score, risk, url = decide_verdict(
        pvi=70.0, vcs=15.0, debunk_match=no_match, audio_forensics=spoof, cross_modal=ooc
    )
    assert (verdict, risk, url) == ("SYNTHETIC_DEEPFAKE", "HIGH", None)
    assert score == 7 or score == 8  # int((1.0 - 0.92) * 100) float rounding guard

    # Gate 3
    assert decide_verdict(pvi=10.0, vcs=40.0, debunk_match=no_match, cross_modal=ooc) == (
        "MISLEADING_OUT_OF_CONTEXT",
        12,
        "HIGH",
        None,
    )

    # Gate 4 rumor vs benign
    assert decide_verdict(pvi=40.0, vcs=60.0, debunk_match=no_match) == (
        "UNVERIFIED_RUMOR",
        60,
        "MEDIUM",
        None,
    )
    assert decide_verdict(pvi=5.0, vcs=95.0, debunk_match=no_match) == (
        "VERIFIED_AUTHENTIC",
        95,
        "LOW",
        None,
    )


def test_authentic_control_and_panic_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Benign authentic image yields VERIFIED_AUTHENTIC/LOW; forwarded panic raises risk."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    image_bytes = AUTHENTIC_IMAGE_1.read_bytes()

    with TestClient(app) as client:
        benign_resp = client.post(
            "/api/v1/analyze",
            files={"file": ("authentic_image_1.jpg", image_bytes, "image/jpeg")},
            data={
                "caption": "Beautiful sunny afternoon at the local community park",
                "is_forwarded": "false",
                "target_language": "en",
            },
        )
        panic_resp = client.post(
            "/api/v1/analyze",
            files={"file": ("authentic_image_1.jpg", image_bytes, "image/jpeg")},
            data={
                "caption": "URGENT! Curfew declared tonight, forward to all!",
                "is_forwarded": "true",
                "target_language": "en",
            },
        )

    assert benign_resp.status_code == 200
    benign_body = benign_resp.json()
    assert benign_body["verdict"]["verdict_category"] == "VERIFIED_AUTHENTIC"
    assert benign_body["verdict"]["risk_level"] == "LOW"
    assert benign_body["debunk_match"]["matched"] is False

    assert panic_resp.status_code == 200
    panic_body = panic_resp.json()
    assert panic_body["pvi_score"] >= 35.0
    assert panic_body["verdict"]["verdict_category"] in (
        "UNVERIFIED_RUMOR",
        "MISLEADING_OUT_OF_CONTEXT",
    )
    assert panic_body["verdict"]["risk_level"] in ("MEDIUM", "HIGH")


def test_list_debunks_endpoint() -> None:
    """GET /api/v1/debunks returns 15 indexed debunks and 50 manifest entries."""
    with TestClient(app) as client:
        response = client.get("/api/v1/debunks")
    assert response.status_code == 200
    body = response.json()
    assert body["total_debunks"] == 15
    assert len(body["debunks"]) == 15
    assert body["manifest_total"] == 50
    assert len(body["manifest"]) == 50


def test_offline_fact_card_matrix() -> None:
    """All 4 languages x 4 verdicts generate valid cards with 3 bullets and share text."""
    languages = ("en", "hi", "ta", "te")
    verdicts: tuple[VerdictCategory, ...] = (
        "VERIFIED_AUTHENTIC",
        "SYNTHETIC_DEEPFAKE",
        "MISLEADING_OUT_OF_CONTEXT",
        "UNVERIFIED_RUMOR",
    )
    for lang in languages:
        for verdict in verdicts:
            card = generate_offline_fact_card(
                verdict_category=verdict,
                language=lang,
                pvi=52.5,
                debunk_url="https://altnews.in/example" if verdict == "MISLEADING_OUT_OF_CONTEXT" else None,
            )
            assert card.verdict_category == verdict
            assert card.headline_regional
            assert len(card.explanation_bullets_regional) == 3
            assert card.whatsapp_shareable_text
            if verdict == "MISLEADING_OUT_OF_CONTEXT":
                assert "https://altnews.in/example" in card.whatsapp_shareable_text

    # Unknown/auto defaults cleanly to English
    auto_card = generate_offline_fact_card("VERIFIED_AUTHENTIC", language="auto", pvi=0.0)
    assert "Verified" in auto_card.headline_regional


def test_ooc_cheapfake_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Out-of-context cheapfake triggers Tier 4 MISLEADING_OUT_OF_CONTEXT / HIGH."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    image_bytes = OOC_CHEAPFAKE_1.read_bytes()
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("ooc_cheapfake_1.jpg", image_bytes, "image/jpeg")},
            data={
                "caption": "EMERGENCY: Huge blast happened today at downtown station #1. Share immediately!",
                "is_forwarded": "true",
                "target_language": "en",
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["debunk_match"]["matched"] is False
    assert body["cross_modal"] is not None
    assert body["cross_modal"]["is_out_of_context"] is True
    assert body["verdict"]["verdict_category"] == "MISLEADING_OUT_OF_CONTEXT"
    assert body["verdict"]["risk_level"] == "HIGH"


def test_payload_too_large_413(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uploads exceeding MAX_UPLOAD_BYTES are rejected with HTTP 413 PayloadTooLargeError."""
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1024)
    oversized = b"x" * 2048
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("big.jpg", oversized, "image/jpeg")},
        )
    assert response.status_code == 413
    assert response.json()["error"] == "PayloadTooLargeError"


def test_gemini_mock_grounded_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini path anchors deterministic fields and falls back on malformed JSON or errors."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    # 1. Valid JSON, but LLM tries to alter verdict/score/url -> engine overrides them.
    good_json = (
        '{"verdict_category":"VERIFIED_AUTHENTIC","authenticity_score":99,"risk_level":"LOW",'
        '"headline_regional":"Custom AI headline","explanation_bullets_regional":["Bullet A","Bullet B","Bullet C"],'
        '"debunk_source_url":"https://evil.invalid","whatsapp_shareable_text":"Share safely"}'
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=good_json)
    captured_http_options: list[Any] = []

    def _fake_client(**kwargs: Any) -> MagicMock:
        captured_http_options.append(kwargs.get("http_options"))
        return mock_client

    monkeypatch.setattr(explainability.genai, "Client", _fake_client)

    card = generate_fact_card(
        verdict_category="MISLEADING_OUT_OF_CONTEXT",
        authenticity_score=15,
        risk_level="CRITICAL",
        pvi=70.0,
        vcs=15.0,
        language="en",
        combined_text="Fake claim",
        debunk_url="https://altnews.in/real",
        timeout_seconds=float("nan"),
    )
    assert card.verdict_category == "MISLEADING_OUT_OF_CONTEXT"
    assert card.authenticity_score == 15
    assert card.risk_level == "CRITICAL"
    assert card.debunk_source_url == "https://altnews.in/real"
    assert card.headline_regional == "Custom AI headline"
    assert mock_client.close.call_count == 1
    assert captured_http_options[0] is not None
    assert captured_http_options[0].timeout == int(settings.LLM_TIMEOUT_SECONDS * 1000)
    assert captured_http_options[0].retry_options is not None
    assert captured_http_options[0].retry_options.attempts == 1

    # 2. Malformed JSON -> deterministic offline fallback
    mock_client.models.generate_content.return_value = SimpleNamespace(text="{not-json")
    fallback_bad_json = generate_fact_card(
        verdict_category="SYNTHETIC_DEEPFAKE",
        authenticity_score=5,
        risk_level="HIGH",
        pvi=60.0,
        language="hi",
    )
    assert fallback_bad_json.verdict_category == "SYNTHETIC_DEEPFAKE"
    assert len(fallback_bad_json.explanation_bullets_regional) == 3
    assert mock_client.close.call_count == 2

    # 3. Timeout error -> deterministic offline fallback
    def _raise_timeout(*_args: object, **_kwargs: object) -> object:
        raise TimeoutError("timed out")

    mock_client.models.generate_content.side_effect = _raise_timeout
    fallback_timeout = generate_fact_card(
        verdict_category="UNVERIFIED_RUMOR",
        authenticity_score=50,
        risk_level="MEDIUM",
        pvi=45.0,
        language="ta",
    )
    assert fallback_timeout.verdict_category == "UNVERIFIED_RUMOR"
    assert len(fallback_timeout.explanation_bullets_regional) == 3
    assert mock_client.close.call_count == 3


def test_testclient_without_lifespan_lazy_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct TestClient(app) without entering lifespan initializes app.state.services lazily."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    had_services = hasattr(app.state, "services")
    prev_services = getattr(app.state, "services", None)
    if had_services:
        delattr(app.state, "services")
    try:
        client = TestClient(app)
        response = client.get("/api/v1/debunks")
        assert response.status_code == 200
        assert response.json()["total_debunks"] == 15
        assert getattr(app.state, "services", None) is not None
    finally:
        if had_services:
            app.state.services = prev_services
        elif hasattr(app.state, "services"):
            delattr(app.state, "services")


def test_hanging_llm_respects_async_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stalled Gemini call is bounded by asyncio.wait_for at LLM_TIMEOUT_SECONDS."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-hang-key")
    monkeypatch.setattr(settings, "LLM_TIMEOUT_SECONDS", 0.25)
    release_event = threading.Event()

    def _blocking_generate(*_args: object, **_kwargs: object) -> object:
        release_event.wait(timeout=3.0)
        return SimpleNamespace(text="")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _blocking_generate
    monkeypatch.setattr(explainability.genai, "Client", lambda **_kwargs: mock_client)

    image_bytes = DEBUNK_1.read_bytes()
    try:
        with TestClient(app) as client:
            t0 = time.perf_counter()
            response = client.post(
                "/api/v1/analyze",
                files={"file": ("debunk_1.jpg", image_bytes, "image/jpeg")},
                data={"caption": "Alert", "is_forwarded": "true", "target_language": "en"},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        release_event.set()

    assert response.status_code == 200
    body = response.json()
    assert body["verdict"]["verdict_category"] == "MISLEADING_OUT_OF_CONTEXT"
    assert body["verdict"]["risk_level"] == "CRITICAL"
    assert len(body["verdict"]["explanation_bullets_regional"]) == 3
    assert elapsed_ms < 1200.0


def test_error_sanitization_redacts_internal_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Error sanitizer strips /dev/shm paths, _io.BytesIO addresses, bare BytesIO, and tracebacks."""
    raw = "Failed <_io.BytesIO object at 0xdeadbeef> and <BytesIO> in /dev/shm/tmp_xyz/a.mp4\nTraceback (most recent call last):\n  File foo.py"
    cleaned = _sanitize_error_text(raw)
    assert "BytesIO" not in cleaned
    assert "0xdeadbeef" not in cleaned
    assert "/dev/shm" not in cleaned
    assert "Traceback" not in cleaned

    def _raising_preprocess(*_args: object, **_kwargs: object) -> object:
        raise InvalidMediaError(message=raw, detail="at /dev/shm/secret.bin <_io.BytesIO object at 0x1234>")

    monkeypatch.setattr(analyze_module, "preprocess_media", _raising_preprocess)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("bad.jpg", b"abc", "image/jpeg")},
        )
    assert response.status_code == 400
    assert "BytesIO" not in response.text
    assert "0xdeadbeef" not in response.text
    assert "/dev/shm" not in response.text
    assert "Traceback" not in response.text


def test_decide_verdict_threshold_boundary() -> None:
    """Exact threshold equality (spoof_probability == 0.75) does not trip Gate 2 (strict >)."""
    no_match = DebunkMatchResult(matched=False)
    borderline = AudioSpoofResult(
        is_synthetic=False,
        spoof_probability=settings.AASIST_SPOOF_THRESHOLD,
        bonafide_probability=1.0 - settings.AASIST_SPOOF_THRESHOLD,
        is_speech=True,
        status="OK",
        inference_time_ms=5.0,
    )
    verdict, _score, risk, _url = decide_verdict(
        pvi=10.0,
        vcs=60.0,
        debunk_match=no_match,
        audio_forensics=borderline,
    )
    assert verdict == "VERIFIED_AUTHENTIC"
    assert risk == "LOW"


def test_multimodal_video_with_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Video carrying a synthetic voice track triggers Tier 2 SYNTHETIC_DEEPFAKE under 2.5s."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg unavailable")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with tempfile.TemporaryDirectory() as td:
        out_mp4 = Path(td) / "spoof_video.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-i", str(AUTHENTIC_IMAGE_1),
                "-i", str(VOICE_CLONE_1),
                "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "64k", "-shortest",
                str(out_mp4),
            ],
            check=True,
        )
        video_bytes = out_mp4.read_bytes()

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("spoof_video.mp4", video_bytes, "video/mp4")},
            data={"caption": "Urgent alert!", "is_forwarded": "true", "target_language": "auto"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["audio_forensics"] is not None
    assert body["audio_forensics"]["is_synthetic"] is True
    assert body["verdict"]["verdict_category"] == "SYNTHETIC_DEEPFAKE"
    assert body["verdict"]["risk_level"] == "HIGH"
    assert body["latency_ms"] < 2500.0
