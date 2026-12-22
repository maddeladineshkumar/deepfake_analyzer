"""
Phase 1b regression tests covering:
- Item 2 (P1): compute_vcs ignores cross_modal_sim when Tier 4 is gated off (has_panic_keywords=False)
- Item 3 (P1): AudioClassifier arena=False + run lock; lazy event-loop semaphore; torch thread cap
- Item 4 (P2): ASRService timed-out decode does not wedge subsequent calls; tightened prompt-leakage
  filter (20-phrase table); distinct FILTERED_PROMPT_LEAKAGE status with detected_language='unknown'
- Item 5 (P3): Raw FFmpeg [Errno ...] stripped from HTTP 415 error detail
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1 import analyze as analyze_mod
from backend.app.main import _sanitize_error_text, app
from backend.app.schemas.forensics import DebunkMatchResult
from backend.app.schemas.speech_vision import CrossModalResult
from backend.app.services import asr_service as asr_mod
from backend.app.services.asr_service import (
    NEUTRAL_INITIAL_PROMPT,
    STATUS_FILTERED_PROMPT_LEAKAGE,
    ASRService,
    _is_prompt_leakage,
)
from backend.app.services.audio_classifier import AudioClassifier
from backend.app.services.cross_modal import configure_torch_threads
from backend.app.services.explainability import compute_pvi, compute_vcs, decide_verdict
from backend.app.services.preprocessor import _sanitize_error_message, preprocess_media


def test_compute_vcs_ignores_cross_modal_when_no_panic_keywords() -> None:
    no_match = DebunkMatchResult(matched=False)

    # Without panic keywords, low cross-modal sim must NOT lower VCS
    assert compute_vcs(0.0, no_match, cross_modal_sim=0.05, has_panic_keywords=False) == 100.0
    assert compute_vcs(8.0, no_match, cross_modal_sim=0.0662, has_panic_keywords=False) == 92.0
    assert compute_vcs(48.0, no_match, cross_modal_sim=0.0662, has_panic_keywords=False) == 52.0

    # With audio + no panic keywords, weights normalize over pvi (0.25) + audio (0.35)
    expected_audio_only = round(((0.25 * 0.92 + 0.35 * 0.95) / 0.60) * 100.0, 2)
    assert (
        compute_vcs(
            8.0,
            no_match,
            audio_spoof_prob=0.05,
            cross_modal_sim=0.02,
            has_panic_keywords=False,
        )
        == expected_audio_only
    )

    # With panic keywords present, low cross-modal sim DOES lower VCS
    vcs_panic = compute_vcs(8.0, no_match, cross_modal_sim=0.05, has_panic_keywords=True)
    assert vcs_panic < 40.0


def test_benign_good_morning_and_panic_mismatch_verdicts() -> None:
    no_match = DebunkMatchResult(matched=False)
    benign_cap = "Good morning! Have a wonderful day ahead!"
    cm_benign = CrossModalResult(
        is_out_of_context=False,
        calibrated_similarity=0.0662,
        raw_similarity=0.01,
        has_panic_keywords=False,
        matched_keywords=[],
    )

    # Non-forwarded benign caption: VERIFIED_AUTHENTIC with high authenticity score
    pvi_nf = compute_pvi(benign_cap, False)
    vcs_nf = compute_vcs(
        pvi=pvi_nf,
        debunk_match=no_match,
        cross_modal_sim=cm_benign.calibrated_similarity,
        has_panic_keywords=cm_benign.has_panic_keywords,
    )
    verdict_nf, auth_nf, risk_nf, _ = decide_verdict(
        pvi=pvi_nf, vcs=vcs_nf, debunk_match=no_match, cross_modal=cm_benign
    )
    assert verdict_nf == "VERIFIED_AUTHENTIC"
    assert risk_nf == "LOW"
    assert auth_nf == 92

    # Forwarded benign caption: low cross_modal_sim does NOT drag VCS down below (100 - PVI)
    pvi_f = compute_pvi(benign_cap, True)
    vcs_f = compute_vcs(
        pvi=pvi_f,
        debunk_match=no_match,
        cross_modal_sim=cm_benign.calibrated_similarity,
        has_panic_keywords=cm_benign.has_panic_keywords,
    )
    assert vcs_f == round(100.0 - pvi_f, 2)

    # Panic + mismatch must still be flagged as MISLEADING_OUT_OF_CONTEXT
    cm_panic = CrossModalResult(
        is_out_of_context=True,
        calibrated_similarity=0.08,
        raw_similarity=0.01,
        has_panic_keywords=True,
        matched_keywords=["curfew"],
    )
    pvi_p = compute_pvi("URGENT: Curfew imposed! Bomb blast!", True)
    vcs_p = compute_vcs(
        pvi=pvi_p,
        debunk_match=no_match,
        cross_modal_sim=cm_panic.calibrated_similarity,
        has_panic_keywords=cm_panic.has_panic_keywords,
    )
    verdict_p, auth_p, risk_p, _ = decide_verdict(
        pvi=pvi_p, vcs=vcs_p, debunk_match=no_match, cross_modal=cm_panic
    )
    assert verdict_p == "MISLEADING_OUT_OF_CONTEXT"
    assert risk_p == "HIGH"
    assert auth_p == 8


def test_asr_timeout_does_not_wedge_subsequent_call() -> None:
    """Repro: 2.5s stubbed decode with 0.4s timeout fails cleanly; next fast call succeeds."""
    call_count = 0

    class _SlowThenFastWhisper:
        def transcribe(self, _audio_arr: object, **_kwargs: object) -> tuple[object, object]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                time.sleep(2.5)
                return iter([SimpleNamespace(text="Too late.")]), SimpleNamespace(
                    language="en", language_probability=0.5
                )
            return iter([SimpleNamespace(text="Fast call succeeded.")]), SimpleNamespace(
                language="en", language_probability=0.98
            )

    with patch.object(asr_mod, "WhisperModel", return_value=_SlowThenFastWhisper()):
        svc = ASRService(decode_timeout_seconds=0.4)

    wav = np.full(16000, 0.1, dtype=np.float32)

    t0 = time.perf_counter()
    res1 = svc.transcribe_audio(wav, sample_rate=16000)
    elapsed1 = time.perf_counter() - t0
    assert res1.status == "FAILED"
    assert res1.has_speech is False
    assert elapsed1 < 1.0

    t1 = time.perf_counter()
    res2 = svc.transcribe_audio(wav, sample_rate=16000)
    elapsed2 = time.perf_counter() - t1
    assert res2.status == "OK"
    assert res2.has_speech is True
    assert res2.transcript == "Fast call succeeded."
    assert res2.detected_language == "en"
    assert elapsed2 < 1.0


def test_asr_prompt_leakage_20_phrase_table_and_distinct_status() -> None:
    """20-phrase leakage precision/recall table."""
    cases = [
        # True prompt echoes (must be filtered)
        ("Indian news, politics, and local events.", True),
        ("WhatsApp forwarded audio message", True),
        ("WhatsApp forwarded audio message. Indian news, politics, and local events.", True),
        ("Indian news, politics, and local events. Indian news, politics, and local events.", True),
        ("Today Indian news, politics, and local events.", True),
        ("WhatsApp forwarded audio message.", True),
        ("news, politics, and local", True),
        ("Indian news, politics, and local events!", True),
        # Legitimate phrases sharing prompt words (must NOT be filtered)
        ("Breaking Indian news, politics, and local events tonight.", False),
        ("Local events in politics and news.", False),
        ("Message about Indian news and events.", False),
        ("Breaking news and local events", False),
        ("Local news and politics today.", False),
        ("politics and events", False),
        ("Indian news and events.", False),
        ("Indian news today is sunny and calm.", False),
        ("The local events committee met yesterday.", False),
        ("WhatsApp message from my uncle about cricket.", False),
        ("This forwarded audio message explains the bus schedule.", False),
        ("Politics, sports, and weather updates from Hyderabad.", False),
    ]
    assert len(cases) == 20
    for text, expected in cases:
        assert _is_prompt_leakage(text, NEUTRAL_INITIAL_PROMPT) is expected, text

    # Emptied by leakage -> unknown language + distinct status
    echo_res = ASRService._build_asr_result(
        segments=[SimpleNamespace(text="Indian news, politics, and local events.")],
        detected_language="te",
        language_probability=0.526,
        duration_seconds=3.17,
        initial_prompt=NEUTRAL_INITIAL_PROMPT,
    )
    assert echo_res.detected_language == "unknown"
    assert echo_res.language_probability == 0.0
    assert echo_res.has_speech is False
    assert echo_res.transcript == ""
    assert echo_res.status == STATUS_FILTERED_PROMPT_LEAKAGE

    # Silence / empty segments -> unknown language + OK status (distinguishable from leakage)
    silence_res = ASRService._build_asr_result(
        segments=[],
        detected_language="te",
        language_probability=0.5,
        duration_seconds=2.0,
        initial_prompt=NEUTRAL_INITIAL_PROMPT,
    )
    assert silence_res.detected_language == "unknown"
    assert silence_res.has_speech is False
    assert silence_res.status == "OK"


def test_audio_classifier_disables_arena_and_serializes_run() -> None:
    clf = AudioClassifier()
    assert hasattr(clf, "_run_lock")
    assert isinstance(clf._run_lock, type(threading.Lock()))
    if not clf.using_fallback and clf.session is not None:
        opts = clf.session.get_session_options()  # type: ignore[attr-defined]
        assert opts.enable_cpu_mem_arena is False


def test_lazy_concurrency_semaphore_and_torch_threads() -> None:
    assert not hasattr(analyze_mod, "concurrency_semaphore")

    async def _check() -> asyncio.Semaphore:
        s1 = analyze_mod.get_concurrency_semaphore()
        s2 = analyze_mod.get_concurrency_semaphore()
        assert s1 is s2
        return s1

    sem_a = asyncio.run(_check())
    sem_b = asyncio.run(_check())
    assert isinstance(sem_a, asyncio.Semaphore)
    assert isinstance(sem_b, asyncio.Semaphore)
    assert sem_a is not sem_b

    # Idempotent torch thread configuration (must not raise on repeated calls)
    configure_torch_threads(num_threads=2, num_interop_threads=1)
    configure_torch_threads(num_threads=2, num_interop_threads=1)


def test_ffmpeg_errno_stripped_from_error_detail() -> None:
    cleaned = _sanitize_error_message(
        RuntimeError("[Errno 1094995529] Invalid data found when processing input: '/dev/shm/tmp.txt'"),
        "/dev/shm/tmp.txt",
        "notes.txt",
    )
    assert "[Errno" not in cleaned
    assert "1094995529" not in cleaned
    assert "/dev/shm" not in cleaned

    assert "[Errno" not in _sanitize_error_text("[Errno 1094995529] Invalid data")

    with pytest.raises(Exception) as exc_info:
        preprocess_media(b"plain text payload", "notes.txt", "en")
    assert "[Errno" not in getattr(exc_info.value, "detail", "")
    assert "1094995529" not in getattr(exc_info.value, "detail", "")

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analyze",
            files={"file": ("notes.txt", b"plain text payload", "text/plain")},
            data={"caption": "hello", "is_forwarded": "false", "target_language": "en"},
        )
    assert resp.status_code == 415
    body = resp.json()
    assert "[Errno" not in body.get("detail", "")
    assert "1094995529" not in body.get("detail", "")


def test_asr_subprocess_worker_spawns_from_stdin_and_closes_cleanly() -> None:
    """Stdio subprocess worker must work from <stdin> without resource_tracker warnings."""
    script = (
        "from backend.app.services.asr_service import ASRService\n"
        "svc = ASRService(model_size_or_path='tiny', cpu_threads=1, local_files_only=True)\n"
        "svc.warmup()\n"
        "assert svc._worker_proc is not None and svc._worker_proc.poll() is None\n"
        "svc.close()\n"
        "assert svc._worker_proc is None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-"],
        input=script,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "<stdin>" not in proc.stderr
    assert "leaked semaphore" not in proc.stderr


def test_asr_subprocess_timeout_and_memory_error_handling() -> None:
    """_transcribe_subprocess must kill timed-out workers and propagate MemoryError."""
    svc = ASRService(model_size_or_path=None, decode_timeout_seconds=0.4)
    svc._use_subprocess = True

    wav = np.full(16000, 0.1, dtype=np.float32)
    stop_calls: list[bool] = []
    fake_proc = SimpleNamespace(
        stdin=SimpleNamespace(fileno=lambda: 1),
        stdout=SimpleNamespace(fileno=lambda: 2),
        poll=lambda: None,
    )

    def _fake_stop(*, graceful: bool = True) -> None:
        stop_calls.append(graceful)

    with (
        patch.object(svc, "_ensure_worker_unlocked", return_value=fake_proc),
        patch.object(asr_mod, "_write_frame"),
        patch.object(asr_mod, "_read_frame", side_effect=TimeoutError("timed out")),
        patch.object(svc, "_stop_worker_unlocked", side_effect=_fake_stop),
    ):
        res = svc.transcribe_audio(wav, sample_rate=16000)
    assert res.status == "FAILED"
    assert stop_calls == [False]

    stop_calls.clear()
    with (
        patch.object(svc, "_ensure_worker_unlocked", return_value=fake_proc),
        patch.object(asr_mod, "_write_frame"),
        patch.object(asr_mod, "_read_frame", side_effect=MemoryError("oom")),
        patch.object(svc, "_stop_worker_unlocked", side_effect=_fake_stop),
        pytest.raises(MemoryError),
    ):
        svc.transcribe_audio(wav, sample_rate=16000)
    assert stop_calls == [False]
