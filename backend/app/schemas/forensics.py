"""
Pydantic v2 forensic data contracts for Phase 2 of WhatsApp Panic Shield.
Defines schemas for certified debunk records, perceptual FAISS match results,
and AASIST-L audio anti-spoofing results.
"""

from typing import Literal

from pydantic import BaseModel, Field


class DebunkRecord(BaseModel):
    """Metadata record for a previously fact-checked / debunked media item."""

    debunk_id: str
    headline: str
    factcheck_source: str
    debunk_url: str
    veracity_status: Literal[
        "MISLEADING_OUT_OF_CONTEXT",
        "SYNTHETIC_DEEPFAKE",
        "VERIFIED_AUTHENTIC",
        "FALSE",
        "ALTERED_MEDIA",
    ]
    original_date: str


class DebunkMatchResult(BaseModel):
    """Result returned by Tier 1 Meta PDQ + FAISS binary index lookup."""

    matched: bool
    hamming_distance: int | None = Field(default=None, ge=0, le=256)
    record: DebunkRecord | None = None
    matched_keyframe_index: int | None = Field(default=None, ge=0)


class AudioSpoofResult(BaseModel):
    """Result returned by Tier 2 AASIST-L / acoustic fallback anti-spoofing engine."""

    is_synthetic: bool
    spoof_probability: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    bonafide_probability: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    is_speech: bool
    status: Literal["OK", "SILENT_AUDIO", "INSUFFICIENT_DURATION", "FAILED"]
    inference_time_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
