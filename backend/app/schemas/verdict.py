"""
Pydantic v2 verdict and API response schemas for Phase 4 of WhatsApp Panic Shield.
"""

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from backend.app.schemas.forensics import AudioSpoofResult, DebunkMatchResult
from backend.app.schemas.speech_vision import ASRResult, CrossModalResult

VerdictCategory = Literal[
    "VERIFIED_AUTHENTIC",
    "SYNTHETIC_DEEPFAKE",
    "MISLEADING_OUT_OF_CONTEXT",
    "UNVERIFIED_RUMOR",
]

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class VernacularFactCard(BaseModel):
    """Structured multilingual fact-check card suitable for WhatsApp sharing."""

    verdict_category: VerdictCategory
    authenticity_score: int = Field(ge=0, le=100)
    risk_level: RiskLevel
    headline_regional: str
    explanation_bullets_regional: list[str] = Field(min_length=1)
    debunk_source_url: str | None = None
    whatsapp_shareable_text: str


class AnalysisResponse(BaseModel):
    """Full multi-modal forensic analysis response returned by POST /api/v1/analyze."""

    request_id: str = Field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    verdict: VernacularFactCard
    vcs_score: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    pvi_score: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    debunk_match: DebunkMatchResult
    audio_forensics: AudioSpoofResult | None = None
    asr: ASRResult | None = None
    cross_modal: CrossModalResult | None = None
    is_benign_forward: bool = False
