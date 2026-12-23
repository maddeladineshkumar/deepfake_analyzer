"""
Phase 4 asynchronous FastAPI endpoints for WhatsApp Panic Shield.
Provides POST /api/v1/analyze (multi-modal deepfake & panic analysis) and
GET /api/v1/debunks (indexed debunk records + benchmark manifest metadata).
"""

import asyncio
import json
import logging
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, File, Form, Request, UploadFile

from backend.app.config import settings
from backend.app.core.errors import InvalidMediaError, PayloadTooLargeError
from backend.app.schemas.forensics import AudioSpoofResult, DebunkMatchResult
from backend.app.schemas.speech_vision import ASRResult, CrossModalResult
from backend.app.schemas.verdict import AnalysisResponse
from backend.app.services.asr_service import ASRService
from backend.app.services.audio_classifier import AudioClassifier
from backend.app.services.cross_modal import CrossModalService, _trim_glibc_heap
from backend.app.services.explainability import (
    compute_pvi,
    compute_vcs,
    decide_verdict,
    generate_fact_card,
    generate_offline_fact_card,
    is_benign_forward_only,
)
from backend.app.services.perceptual_matcher import PerceptualMatcher
from backend.app.services.preprocessor import preprocess_media

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["analysis"])

_semaphores_by_loop: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncio.Semaphore
] = weakref.WeakKeyDictionary()
_init_lock = threading.Lock()
_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB chunked reads to bound peak upload buffering


def get_concurrency_semaphore() -> asyncio.Semaphore:
    """Lazily create the inference concurrency semaphore inside the active event loop."""
    loop = asyncio.get_running_loop()
    with _init_lock:
        semaphore = _semaphores_by_loop.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_INFERENCES)
            _semaphores_by_loop[loop] = semaphore
        return semaphore


@dataclass
class ServiceContainer:
    """Thread-safe container holding initialized Phase 1–3 inference engines."""

    matcher: PerceptualMatcher
    audio_classifier: AudioClassifier
    asr_service: ASRService
    cross_modal_service: CrossModalService
    manifest_path: Path


def _build_services() -> ServiceContainer:
    """Instantiate all inference engines offline-safely without blocking on downloads."""
    manifest_path = Path(settings.BENCHMARK_MANIFEST_PATH)
    matcher = PerceptualMatcher()
    if manifest_path.exists():
        try:
            count = matcher.populate_from_manifest(manifest_path, reset=True)
            logger.info("Indexed %d debunk records from %s.", count, manifest_path)
        except Exception as exc:  # noqa: BLE001 - startup continues gracefully if manifest fails
            logger.warning(
                "Failed to populate debunk index from %s (%s); continuing empty.",
                manifest_path,
                type(exc).__name__,
            )
    else:
        logger.warning("Benchmark manifest not found at %s; debunk index is empty.", manifest_path)

    audio_classifier = AudioClassifier(
        model_path=settings.AASIST_MODEL_PATH,
        intra_op_num_threads=settings.ONNX_INTRA_OP_THREADS,
        spoof_threshold=settings.AASIST_SPOOF_THRESHOLD,
    )
    if audio_classifier.using_fallback:
        logger.warning("AudioClassifier initialized in acoustic fallback mode.")

    asr_service = ASRService(
        cpu_threads=settings.ASR_CPU_THREADS,
        local_files_only=True,
    )
    if asr_service.using_fallback:
        logger.warning("ASRService initialized in fallback mode.")

    cross_modal_service = CrossModalService(
        local_files_only=True,
        ooc_threshold=settings.SIGLIP_OOC_THRESHOLD,
        lazy_text_tower=True,
        lazy_vision_tower=True,
        torch_num_threads=settings.TORCH_NUM_THREADS,
        torch_num_interop_threads=settings.TORCH_NUM_INTEROP_THREADS,
    )
    if cross_modal_service.using_fallback:
        logger.info("CrossModalService running offline cosine fallback mode.")
    else:
        logger.info(
            "CrossModalService loaded real SigLIP (%s, low_memory=%s, lazy_text_tower=%s, lazy_vision_tower=%s).",
            cross_modal_service.model_name,
            cross_modal_service.low_memory,
            cross_modal_service.lazy_text_tower,
            cross_modal_service.lazy_vision_tower,
        )

    return ServiceContainer(
        matcher=matcher,
        audio_classifier=audio_classifier,
        asr_service=asr_service,
        cross_modal_service=cross_modal_service,
        manifest_path=manifest_path,
    )


def get_or_init_services(app: FastAPI) -> ServiceContainer:
    """
    Retrieve the initialized ServiceContainer from app.state, initializing lazily
    under a thread lock if the ASGI lifespan context manager was not entered
    (e.g., direct `TestClient(app)` calls).
    """
    existing = getattr(app.state, "services", None)
    if isinstance(existing, ServiceContainer):
        return existing

    with _init_lock:
        existing = getattr(app.state, "services", None)
        if isinstance(existing, ServiceContainer):
            return existing
        container = _build_services()
        app.state.services = container
        return container


async def _read_upload_bytes(upload: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded bytes in chunks, enforcing payload size limit and non-empty body."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                message=f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
                detail=f"limit_bytes={max_bytes}",
            )
        chunks.append(chunk)
    if total == 0:
        raise InvalidMediaError(
            message="Uploaded media file is empty.",
            detail="received_bytes=0",
        )
    return b"".join(chunks)


def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    """Safely load benchmark manifest metadata entries from disk."""
    if not manifest_path.exists():
        return []
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [entry for entry in raw if isinstance(entry, dict)]
        logger.warning("Manifest at %s is not a JSON list.", manifest_path)
        return []
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read manifest metadata (%s).", type(exc).__name__)
        return []


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_media(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    caption: Annotated[str | None, Form()] = None,
    is_forwarded: Annotated[bool, Form()] = False,
    target_language: Annotated[str, Form()] = "auto",
) -> AnalysisResponse:
    """
    Analyze an uploaded image, audio note, or video for recycled debunks,
    synthetic voice spoofing, cross-modal out-of-context manipulation, and panic virality.
    """
    start_time = time.perf_counter()
    filename = Path(file.filename or "upload.bin").name or "upload.bin"
    lang_param = (target_language or "auto").strip() or "auto"

    try:
        file_bytes = await _read_upload_bytes(file, settings.MAX_UPLOAD_BYTES)
    finally:
        await file.close()

    async with get_concurrency_semaphore():
        services = await asyncio.to_thread(get_or_init_services, request.app)

        media = await asyncio.to_thread(
            preprocess_media,
            file_bytes,
            filename,
            lang_param,
        )

        # Tier 1: Perceptual PDQ debunk lookup for visual media
        if media.has_visual:
            debunk_match = await asyncio.to_thread(
                services.matcher.search_keyframes,
                media.keyframes,
                settings.HAMMING_THRESHOLD,
            )
        else:
            debunk_match = DebunkMatchResult(matched=False)

        # Tier 2 (AASIST-L anti-spoofing) + Tier 3 (Faster-Whisper ASR)
        audio_forensics: AudioSpoofResult | None = None
        asr_result: ASRResult | None = None
        if media.has_audio and media.audio_samples_16k is not None:
            asr_lang = None if lang_param.lower() == "auto" else lang_param
            audio_forensics, asr_result = await asyncio.gather(
                asyncio.to_thread(
                    services.audio_classifier.classify_waveform,
                    media.audio_samples_16k,
                    16000,
                ),
                asyncio.to_thread(
                    services.asr_service.transcribe_audio,
                    media.audio_samples_16k,
                    16000,
                    asr_lang,
                ),
            )
            await asyncio.to_thread(_trim_glibc_heap)

        # Combine user caption with speech transcript (when speech was detected)
        text_parts: list[str] = []
        if caption and caption.strip():
            text_parts.append(caption.strip())
        if (
            asr_result is not None
            and asr_result.has_speech
            and asr_result.transcript.strip()
        ):
            text_parts.append(asr_result.transcript.strip())
        combined_text = " ".join(text_parts)

        # Tier 4: Cross-modal alignment check for visual + non-empty text
        cross_modal_result: CrossModalResult | None = None
        if media.has_visual and combined_text:
            cross_modal_result = await asyncio.to_thread(
                services.cross_modal_service.evaluate_alignment,
                media.keyframes,
                combined_text,
            )

        # Scoring & evidence-gated verdict
        pvi = compute_pvi(combined_text, is_forwarded)
        vcs = compute_vcs(
            pvi=pvi,
            debunk_match=debunk_match,
            audio_spoof_prob=(
                audio_forensics.spoof_probability
                if audio_forensics is not None
                else None
            ),
            cross_modal_sim=(
                cross_modal_result.calibrated_similarity
                if cross_modal_result is not None
                else None
            ),
            has_panic_keywords=(
                cross_modal_result.has_panic_keywords
                if cross_modal_result is not None
                else False
            ),
        )
        verdict_category, auth_score, risk_level, debunk_url = decide_verdict(
            pvi=pvi,
            vcs=vcs,
            debunk_match=debunk_match,
            audio_forensics=audio_forensics,
            cross_modal=cross_modal_result,
        )

        effective_language = lang_param
        if lang_param.lower() == "auto":
            if (
                asr_result is not None
                and asr_result.has_speech
                and asr_result.detected_language
            ):
                effective_language = asr_result.detected_language
            else:
                effective_language = "en"

    # Network-bound LLM call runs outside the CPU inference semaphore and is hard-capped
    # at settings.LLM_TIMEOUT_SECONDS so a stalled SDK/DNS call cannot violate the SLA.
    try:
        fact_card = await asyncio.wait_for(
            asyncio.to_thread(
                generate_fact_card,
                verdict_category=verdict_category,
                authenticity_score=auth_score,
                risk_level=risk_level,
                pvi=pvi,
                vcs=vcs,
                language=effective_language,
                combined_text=combined_text,
                debunk_match=debunk_match,
                audio_forensics=audio_forensics,
                cross_modal=cross_modal_result,
                debunk_url=debunk_url,
            ),
            timeout=settings.LLM_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning(
            "Fact card generation exceeded %.2fs async timeout; returning offline fallback.",
            settings.LLM_TIMEOUT_SECONDS,
        )
        fact_card = generate_offline_fact_card(
            verdict_category=verdict_category,
            language=effective_language,
            pvi=pvi,
            authenticity_score=auth_score,
            risk_level=risk_level,
            debunk_url=debunk_url,
            combined_text=combined_text,
            debunk_match=debunk_match,
            audio_forensics=audio_forensics,
            cross_modal=cross_modal_result,
        )

    benign_forward = is_benign_forward_only(
        verdict_category=verdict_category,
        pvi=pvi,
        combined_text=combined_text,
        debunk_match=debunk_match,
        audio_forensics=audio_forensics,
        cross_modal=cross_modal_result,
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    return AnalysisResponse(
        verdict=fact_card,
        vcs_score=vcs,
        pvi_score=pvi,
        latency_ms=latency_ms,
        debunk_match=debunk_match,
        audio_forensics=audio_forensics,
        asr=asr_result,
        cross_modal=cross_modal_result,
        is_benign_forward=benign_forward,
    )


@router.get("/debunks")
async def list_debunks(request: Request) -> dict[str, Any]:
    """Return indexed debunk records plus benchmark manifest metadata for the Explorer UI."""
    services = await asyncio.to_thread(get_or_init_services, request.app)
    records = [
        record.model_dump()
        for _, record in sorted(dict(services.matcher.records).items())
    ]
    manifest_entries = await asyncio.to_thread(
        _load_manifest_entries, services.manifest_path
    )
    return {
        "total_debunks": len(records),
        "debunks": records,
        "manifest_total": len(manifest_entries),
        "manifest": manifest_entries,
    }
