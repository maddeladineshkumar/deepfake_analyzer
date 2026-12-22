"""Regression tests for Phase 1 remaining fixes (A-E).

Covers:
- A/B: Shared Unicode L/N/M keyword matcher, PVI parity, zero-width obfuscation,
       native Hindi/Tamil/Telugu panic & CTA terms, and 28-caption benign-negative set.
- C:   Gemini default model alignment, >=10s X-Server-Timeout header, secret redaction,
       and thread-safe circuit breaker.
- D:   Faster-Whisper condition_on_previous_text=False, max_new_tokens cap,
       prompt-leakage post-filtering, and wall-clock decode timeout.
- E:   FastAPI lifespan shutdown calling CrossModalService.close() cleanly.
"""

from __future__ import annotations

import inspect
import logging
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import app
from backend.app.services import asr_service as asr_mod
from backend.app.services import explainability
from backend.app.services._text_utils import (
    find_cta_keywords,
    find_panic_keywords,
    has_urgency_keyword,
)
from backend.app.services.asr_service import (
    DEFAULT_DECODE_TIMEOUT_SECONDS,
    DEFAULT_MAX_NEW_TOKENS,
    NEUTRAL_INITIAL_PROMPT,
    ASRService,
    _is_prompt_leakage,
)
from backend.app.services.cross_modal import (
    _find_panic_keywords as cm_find_panic_keywords,
)
from backend.app.services.explainability import (
    compute_pvi,
    generate_fact_card,
    reset_llm_circuit_breaker,
)

# 28 harmless captions across EN, HI, TA, TE (21 clean + 7 ambiguous lexical traps)
BENIGN_CLEAN_CAPTIONS: list[tuple[str, str]] = [
    ("en", "Good morning everyone! Wishing you a peaceful and productive Monday."),
    ("en", "Homemade masala dosa recipe with coconut chutney and sambar."),
    ("en", "Happy Diwali to you and your family! May this festival bring joy and light."),
    ("en", "A patriot visited the chariot museum and recorded in 1440p quality."),
    ("en", "Old Bombay street food recipe video from 2019."),
    ("en", "Cotton summer kurta sale, available in all sizes, free delivery."),
    ("en", "Cute puppy sleeping peacefully on the living room sofa."),
    ("en", "Local cricket club wins the Sunday morning friendly tournament."),
    ("hi", "सभी को सुप्रभात! आपका दिन शुभ और मंगलमय हो।"),
    ("hi", "घर पर स्वादिष्ट पनीर बटर मसाला बनाने की आसान रेसिपी।"),
    ("hi", "दीपावली की हार्दिक शुभकामनाएँ! परिवार सहित खुशियाँ मनाएँ।"),
    ("hi", "ताज़ा आम और केले स्थानीय मंडी में उपलब्ध हैं।"),
    ("hi", "बम्बई की पुरानी गलियों में प्रसिद्ध चाय की दुकान।"),
    ("ta", "அனைவருக்கும் இனிய காலை வணக்கம்! நல்ல நாளாக அமையட்டும்."),
    ("ta", "வீட்டில் சுவையான இட்லி மற்றும் சாம்பார் செய்யும் முறை."),
    ("ta", "இனிய பொங்கல் நல்வாழ்த்துக்கள்! குடும்பத்துடன் மகிழ்ச்சியாக கொண்டாடுங்கள்."),
    ("ta", "புதிய பருத்தி புடவைகள் தள்ளுபடி விலையில் கிடைக்கின்றன."),
    ("te", "అందరికీ శుభోదయం! ఈ రోజు మీకు ఆనందంగా ఉండాలి."),
    ("te", "ఇంట్లో రుచికరమైన హైదరాబాదీ బిర్యానీ చేసే విధానం."),
    ("te", "ఉగాది శుభాకాంక్షలు! మీ కుటుంబానికి సుఖసంతోషాలు కలగాలి."),
    ("te", "తాజా కూరగాయలు మరియు పండ్లు రైతు బజార్‌లో అందుబాటులో ఉన్నాయి."),
]

BENIGN_AMBIGUOUS_CAPTIONS: list[tuple[str, str]] = [
    ("en", "Warning label printed clearly on the medicine bottle."),
    ("en", "Handmade lavender bath bomb gift box for birthdays."),
    ("en", "The new policy is a bold attack on poverty and illiteracy."),
    ("en", "Traffic police volunteers guided school children across the zebra crossing."),
    ("hi", "दवा की बोतल पर लिखी चेतावनी और निर्देश ध्यान से पढ़ें।"),
    ("ta", "மருந்து பாட்டிலில் உள்ள எச்சரிக்கை குறிப்பை படித்து பின்பற்றவும்."),
    ("te", "మందుల సీసాపై ఉన్న హెచ్చరిక లేబుల్‌ను తప్పకుండా చదవండి."),
]


# ---------------------------------------------------------------------------
# A & B: Shared Unicode keyword matcher, PVI parity, Indic terms, benign set
# ---------------------------------------------------------------------------


def test_pvi_and_cross_modal_share_exact_word_boundaries() -> None:
    false_pos_traps = [
        "A patriot visited the chariot museum and recorded in 1440p quality.",
        "Old Bombay street food recipe video from 2019.",
        "बम्बई की पुरानी गलियों में प्रसिद्ध चाय की दुकान।",
    ]
    for text in false_pos_traps:
        assert find_panic_keywords(text) == []
        assert cm_find_panic_keywords(text) == []
        assert compute_pvi(text, False) == 0.0

    zw_curfew = "c\u200burfew imposed tonight, k\u200bidnapping alert!"
    assert find_panic_keywords(zw_curfew) == ["curfew", "kidnapping"]
    assert cm_find_panic_keywords(zw_curfew) == ["curfew", "kidnapping"]
    assert compute_pvi(zw_curfew, False) == 29.0

    soft_hyphen = "b\u00adomb blast reported! jaldi\u200b share karo!"
    assert set(find_panic_keywords(soft_hyphen)) == {
        "bomb",
        "blast",
        "jaldi share karo",
    }
    assert set(cm_find_panic_keywords(soft_hyphen)) == {
        "bomb",
        "blast",
        "jaldi share karo",
    }
    assert compute_pvi(soft_hyphen, False) == 48.0

    # ASCII-bounded ZWNJ/ZWJ obfuscation is stripped while Indic ZWNJ stays intact
    assert find_panic_keywords("b\u200comb and c\u200durfew tonight") == [
        "curfew",
        "bomb",
    ]
    assert find_panic_keywords("మార్కెట్\u200cలో కూరగాయలు") == []

    # Indic decimal digits fold for Section 144 without breaking word boundaries
    assert find_panic_keywords("धारा १४४ लागू") == ["144"]
    assert find_panic_keywords("१४४०p वीडियो क्वालिटी") == []
    assert find_panic_keywords("ஊரடங்கில் மக்கள் வீட்டில் உள்ளனர்") == ["ஊரடங்கு"]


@pytest.mark.parametrize(
    ("text", "expected_subset"),
    [
        (
            "चेतावनी: स्टेशन के पास बम धमाका और दंगा! पुलिस कर्फ्यू और धारा 144 लागू!",
            {"चेतावनी", "बम", "धमाका", "दंगा", "पुलिस", "कर्फ्यू", "144"},
        ),
        (
            "आपातकाल: शहर में अपहरण और दंगा फैला है! पुलिस चेतावनी, सभी स्कूल बंद!",
            {"आपातकाल", "अपहरण", "दंगा", "पुलिस", "चेतावनी", "स्कूल बंद"},
        ),
        (
            "அவசர எச்சரிக்கை: பேருந்து நிலையத்தில் குண்டு வெடிப்பு மற்றும் கலவரம்! ஊரடங்கு உத்தரவு!",
            {"அவசர", "எச்சரிக்கை", "குண்டு", "வெடிப்பு", "கலவரம்", "ஊரடங்கு"},
        ),
        (
            "காவல்துறை எச்சரிக்கை: பள்ளியில் தாக்குதல் மற்றும் கலவரம்! உடனே அனைவருக்கும் பகிரவும்!",
            {"காவல்துறை", "எச்சரிக்கை", "தாக்குதல்", "கலவரம்", "உடனே பகிரவும்"},
        ),
        (
            "అత్యవసర హెచ్చరిక: నగరంలో బాంబు దాడి మరియు అల్లర్లు! పోలీసులు కర్ఫ్యూ విధించారు!",
            {"అత్యవసర", "హెచ్చరిక", "బాంబు", "దాడి", "అల్లర్లు", "పోలీసులు", "కర్ఫ్యూ"},
        ),
        (
            "పోలీసు హెచ్చరిక: మార్కెట్\u200cలో బాంబు పేలుడు మరియు అల్లర్లు! అత్యవసర పరిస్థితి!",
            {"పోలీసులు", "హెచ్చరిక", "బాంబు", "పేలుడు", "అల్లర్లు", "అత్యవసర"},
        ),
    ],
)
def test_indic_panic_captions_detected(text: str, expected_subset: set[str]) -> None:
    hits = set(find_panic_keywords(text))
    assert expected_subset <= hits
    assert set(cm_find_panic_keywords(text)) == hits
    assert compute_pvi(text, False) >= 33.0


def test_indic_cta_and_urgency_helpers() -> None:
    assert "जल्दी शेयर" in find_cta_keywords("इसे जल्दी शेयर करें")
    assert "உடனே பகிரவும்" in find_cta_keywords("தயவுசெய்து உடனே பகிரவும்")
    assert "వెంటనే షేర్ చేయండి" in find_cta_keywords("దీనిని వెంటనే షేర్ చేయండి")
    assert has_urgency_keyword("तुरंत देखें") is True
    assert has_urgency_keyword("அவசரம்") is True
    assert has_urgency_keyword("తక్షణమే") is True
    assert has_urgency_keyword("Have a great weekend!") is False
    # Telugu playful "అల్లరి" (mischief) must not trigger riot keyword "అల్లర్లు"
    assert find_panic_keywords("పిల్లలు ఇంట్లో అల్లరి చేస్తున్నారు.") == []


def test_benign_negative_keyword_layer() -> None:
    assert len(BENIGN_CLEAN_CAPTIONS) + len(BENIGN_AMBIGUOUS_CAPTIONS) >= 20
    clean_fps = [
        (lang, cap, find_panic_keywords(cap))
        for lang, cap in BENIGN_CLEAN_CAPTIONS
        if find_panic_keywords(cap)
    ]
    assert clean_fps == []

    # Lexical-ambiguity traps are explicitly tracked as a known keyword-layer limitation.
    ambig_fps = [
        cap for _, cap in BENIGN_AMBIGUOUS_CAPTIONS if find_panic_keywords(cap)
    ]
    assert len(ambig_fps) == len(BENIGN_AMBIGUOUS_CAPTIONS)


# ---------------------------------------------------------------------------
# C: Gemini defaults, X-Server-Timeout header, secret redaction, circuit breaker
# ---------------------------------------------------------------------------


def test_gemini_config_defaults() -> None:
    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    assert defaults.GEMINI_MODEL == "gemini-2.5-flash"
    assert defaults.LLM_TIMEOUT_SECONDS == 5.0
    assert defaults.LLM_CIRCUIT_BREAKER_THRESHOLD == 3
    assert defaults.LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS == 60.0


def test_gemini_server_timeout_header_and_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reset_llm_circuit_breaker()
    secret_key = "test-super-secret-gemini-key-xyz"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)
    monkeypatch.setattr(explainability.settings, "LLM_CIRCUIT_BREAKER_THRESHOLD", 2)
    monkeypatch.setattr(explainability.settings, "LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS", 60.0)

    captured_options: list[Any] = []
    call_count = 0

    def _fake_client(**kwargs: object) -> MagicMock:
        nonlocal call_count
        call_count += 1
        captured_options.append(kwargs.get("http_options"))
        client = MagicMock()
        client.models.generate_content.side_effect = RuntimeError(
            f"503 UNAVAILABLE key={secret_key}"
        )
        return client

    monkeypatch.setattr(explainability.genai, "Client", _fake_client)
    caplog.set_level(logging.WARNING, logger="backend.app.services.explainability")

    try:
        # Failure 1 & 2 open the circuit breaker
        for _ in range(2):
            card = generate_fact_card(
                verdict_category="UNVERIFIED_RUMOR",
                authenticity_score=50,
                risk_level="MEDIUM",
                pvi=40.0,
                language="en",
                timeout_seconds=5.0,
            )
            assert card.verdict_category == "UNVERIFIED_RUMOR"
        assert call_count == 2

        # Local httpx timeout remains 5000ms while server deadline header is >= 10s
        opts = captured_options[0]
        assert opts.timeout == 5000
        assert int(opts.headers["X-Server-Timeout"]) >= 10

        # Logs must contain exception class and message without leaking the API key
        combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "RuntimeError" in combined_logs
        assert "503 UNAVAILABLE" in combined_logs
        assert secret_key not in combined_logs
        assert "[REDACTED]" in combined_logs

        # Call 3 is skipped immediately because circuit breaker is open
        card_skipped = generate_fact_card(
            verdict_category="UNVERIFIED_RUMOR",
            authenticity_score=50,
            risk_level="MEDIUM",
            pvi=40.0,
            language="en",
            timeout_seconds=5.0,
        )
        assert card_skipped.verdict_category == "UNVERIFIED_RUMOR"
        assert call_count == 2

        # After cooldown resets (simulated via reset helper), calls resume
        good_json = (
            '{"verdict_category":"UNVERIFIED_RUMOR","authenticity_score":50,"risk_level":"MEDIUM",'
            '"headline_regional":"Recovered","explanation_bullets_regional":["A","B","C"],'
            '"debunk_source_url":null,"whatsapp_shareable_text":"Share"}'
        )

        def _healthy_client(**_kwargs: object) -> MagicMock:
            nonlocal call_count
            call_count += 1
            client = MagicMock()
            client.models.generate_content.return_value = SimpleNamespace(text=good_json)
            return client

        reset_llm_circuit_breaker()
        monkeypatch.setattr(explainability.genai, "Client", _healthy_client)
        recovered = generate_fact_card(
            verdict_category="UNVERIFIED_RUMOR",
            authenticity_score=50,
            risk_level="MEDIUM",
            pvi=40.0,
            language="en",
            timeout_seconds=5.0,
        )
        assert recovered.headline_regional == "Recovered"
        assert call_count == 3
    finally:
        reset_llm_circuit_breaker()


def test_gemini_half_open_single_probe_and_validation_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_llm_circuit_breaker()
    monkeypatch.setenv("GEMINI_API_KEY", "test-half-open-key")
    monkeypatch.setattr(explainability.settings, "LLM_CIRCUIT_BREAKER_THRESHOLD", 1)
    monkeypatch.setattr(explainability.settings, "LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS", 0.05)

    probe_entered = threading.Event()
    release_probe = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def _fail_once(**_kwargs: object) -> MagicMock:
        client = MagicMock()
        client.models.generate_content.side_effect = RuntimeError("503 down")
        return client

    def _blocking_invalid_schema(**_kwargs: object) -> MagicMock:
        nonlocal calls
        with calls_lock:
            calls += 1
        probe_entered.set()
        release_probe.wait(timeout=2.0)
        client = MagicMock()
        client.models.generate_content.return_value = SimpleNamespace(text="{not-json")
        return client

    try:
        # Open the circuit immediately (threshold=1)
        monkeypatch.setattr(explainability.genai, "Client", _fail_once)
        generate_fact_card(
            verdict_category="UNVERIFIED_RUMOR",
            authenticity_score=50,
            risk_level="MEDIUM",
            pvi=40.0,
            language="en",
            timeout_seconds=1.0,
        )
        # Wait for cooldown to elapse so circuit is half-open
        time.sleep(0.07)

        monkeypatch.setattr(explainability.genai, "Client", _blocking_invalid_schema)
        t1 = threading.Thread(
            target=generate_fact_card,
            kwargs={
                "verdict_category": "UNVERIFIED_RUMOR",
                "authenticity_score": 50,
                "risk_level": "MEDIUM",
                "pvi": 40.0,
                "language": "en",
                "timeout_seconds": 1.0,
            },
        )
        t1.start()
        assert probe_entered.wait(timeout=1.0)

        # While probe is in flight, a second concurrent caller must fall back without calling API
        generate_fact_card(
            verdict_category="UNVERIFIED_RUMOR",
            authenticity_score=50,
            risk_level="MEDIUM",
            pvi=40.0,
            language="en",
            timeout_seconds=1.0,
        )
        with calls_lock:
            assert calls == 1

        release_probe.set()
        t1.join(timeout=2.0)

        # ValidationError on the probe must release the half-open flag (not wedge it)
        def _healthy(**_kwargs: object) -> MagicMock:
            nonlocal calls
            with calls_lock:
                calls += 1
            client = MagicMock()
            client.models.generate_content.return_value = SimpleNamespace(
                text=(
                    '{"verdict_category":"UNVERIFIED_RUMOR","authenticity_score":50,'
                    '"risk_level":"MEDIUM","headline_regional":"Back online",'
                    '"explanation_bullets_regional":["A","B","C"],'
                    '"debunk_source_url":null,"whatsapp_shareable_text":"Share"}'
                )
            )
            return client

        monkeypatch.setattr(explainability.genai, "Client", _healthy)
        recovered = generate_fact_card(
            verdict_category="UNVERIFIED_RUMOR",
            authenticity_score=50,
            risk_level="MEDIUM",
            pvi=40.0,
            language="en",
            timeout_seconds=1.0,
        )
        assert recovered.headline_regional == "Back online"
        with calls_lock:
            assert calls == 2
    finally:
        release_probe.set()
        reset_llm_circuit_breaker()


# ---------------------------------------------------------------------------
# D: Faster-Whisper hardening
# ---------------------------------------------------------------------------


def test_whisper_hardening_defaults_and_static_options() -> None:
    assert DEFAULT_MAX_NEW_TOKENS == 128
    assert DEFAULT_DECODE_TIMEOUT_SECONDS == 8.0

    source = inspect.getsource(asr_mod)
    assert "condition_on_previous_text=False" in source
    assert "max_new_tokens=self.max_new_tokens" in source

    with pytest.raises(ValueError, match="max_new_tokens"):
        ASRService(model_size_or_path=None, max_new_tokens=0)
    with pytest.raises(ValueError, match="decode_timeout_seconds"):
        ASRService(model_size_or_path=None, decode_timeout_seconds=0.0)
    with pytest.raises(ValueError, match="decode_timeout_seconds"):
        ASRService(model_size_or_path=None, decode_timeout_seconds=float("nan"))


def test_whisper_prompt_leakage_filter() -> None:
    assert _is_prompt_leakage("", NEUTRAL_INITIAL_PROMPT) is False
    assert (
        _is_prompt_leakage(
            "Indian news, politics, and local events.", NEUTRAL_INITIAL_PROMPT
        )
        is True
    )
    assert (
        _is_prompt_leakage(
            "WhatsApp forwarded audio message", NEUTRAL_INITIAL_PROMPT
        )
        is True
    )
    assert (
        _is_prompt_leakage(
            "Indian news today is sunny and calm.", NEUTRAL_INITIAL_PROMPT
        )
        is False
    )
    # Benign short news sentences sharing a few words with the prompt must survive
    for benign in (
        "Breaking news and local events",
        "Local news and politics today.",
        "politics and events",
        "Indian news and events.",
    ):
        assert _is_prompt_leakage(benign, NEUTRAL_INITIAL_PROMPT) is False, benign
    # Repeated or near-exact prompt echoes must still be filtered
    assert (
        _is_prompt_leakage(
            "Indian news, politics, and local events. Indian news, politics, and local events.",
            NEUTRAL_INITIAL_PROMPT,
        )
        is True
    )
    assert (
        _is_prompt_leakage(
            "Today Indian news, politics, and local events.",
            NEUTRAL_INITIAL_PROMPT,
        )
        is True
    )

    # Full prompt echo yields has_speech=False
    echo_res = ASRService._build_asr_result(
        segments=[SimpleNamespace(text="Indian news, politics, and local events.")],
        detected_language="te",
        language_probability=0.52,
        duration_seconds=3.1,
        initial_prompt=NEUTRAL_INITIAL_PROMPT,
    )
    assert echo_res.has_speech is False
    assert echo_res.transcript == ""
    assert echo_res.language_probability == 0.0

    # Mixed segments strip leaked prompt echo while preserving genuine speech
    mixed_res = ASRService._build_asr_result(
        segments=[
            SimpleNamespace(text="Indian news, politics, and local events."),
            SimpleNamespace(text="Meeting moved to five pm."),
        ],
        detected_language="en",
        language_probability=0.91,
        duration_seconds=4.0,
        initial_prompt=NEUTRAL_INITIAL_PROMPT,
    )
    assert mixed_res.has_speech is True
    assert mixed_res.transcript == "Meeting moved to five pm."


def test_whisper_transcribe_kwargs_and_timeout() -> None:
    captured: list[dict[str, object]] = []

    class _FakeWhisper:
        def transcribe(self, _audio_arr: object, **kwargs: object) -> tuple[object, object]:
            captured.append(dict(kwargs))
            return (
                iter([SimpleNamespace(text="Actual spoken clip.")]),
                SimpleNamespace(language="en", language_probability=0.9),
            )

    with patch("backend.app.services.asr_service.WhisperModel", return_value=_FakeWhisper()):
        svc = ASRService(max_new_tokens=96, decode_timeout_seconds=2.0)

    wav = np.full(16000, 0.1, dtype=np.float32)
    res = svc.transcribe_audio(wav, sample_rate=16000)
    assert res.status == "OK"
    assert res.transcript == "Actual spoken clip."
    assert captured[0]["condition_on_previous_text"] is False
    assert captured[0]["max_new_tokens"] == 96

    # Slow decoder trips wall-clock timeout promptly and returns FAILED
    release = threading.Event()

    class _HungWhisper:
        def transcribe(self, _audio_arr: object, **_kwargs: object) -> tuple[object, object]:
            release.wait(timeout=3.0)
            return iter([]), SimpleNamespace(language="te", language_probability=0.1)

    with patch("backend.app.services.asr_service.WhisperModel", return_value=_HungWhisper()):
        hung_svc = ASRService(decode_timeout_seconds=0.15)

    try:
        t0 = time.perf_counter()
        timed_out = hung_svc.transcribe_audio(wav, sample_rate=16000)
        elapsed = time.perf_counter() - t0
    finally:
        release.set()

    assert timed_out.status == "FAILED"
    assert timed_out.has_speech is False
    assert timed_out.transcript == ""
    assert elapsed < 1.0


# ---------------------------------------------------------------------------
# E: FastAPI lifespan shutdown closes CrossModalService
# ---------------------------------------------------------------------------


def test_lifespan_closes_cross_modal_service() -> None:
    close_calls = 0

    def _counting_close() -> None:
        nonlocal close_calls
        close_calls += 1

    orig_close = None
    svc = None
    try:
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            svc = app.state.services.cross_modal_service
            orig_close = svc.close
            svc.close = _counting_close
        # Exiting context manager must close service and clear app.state.services
        assert close_calls == 1
        assert getattr(app.state, "services", None) is None
    finally:
        if svc is not None and orig_close is not None:
            svc.close = orig_close
            orig_close()
