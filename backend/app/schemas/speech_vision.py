"""
Pydantic v2 schemas for Phase 3 (Multilingual Speech Transcription & Cross-Modal
Alignment) of WhatsApp Panic Shield.
"""

from pydantic import BaseModel, Field


class ASRResult(BaseModel):
    """Result returned by the Faster-Whisper CTranslate2 INT8 ASR engine."""

    detected_language: str
    language_probability: float = Field(
        default=0.0, ge=0.0, le=1.0, allow_inf_nan=False
    )
    transcript: str
    english_translation: str
    duration_seconds: float = Field(..., ge=0.0, allow_inf_nan=False)
    has_speech: bool
    status: str = "OK"


class CrossModalResult(BaseModel):
    """Result returned by the Multilingual SigLIP Cross-Modal Alignment engine."""

    is_out_of_context: bool
    calibrated_similarity: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    raw_similarity: float | None = Field(
        default=None, ge=-1.0, le=1.0, allow_inf_nan=False
    )
    has_panic_keywords: bool
    matched_keywords: list[str] = Field(default_factory=list)
    status: str = "OK"
