"""
Pydantic v2 schemas for the WhatsApp Panic Shield media preprocessor.
Guarantees strict types for normalized audio tensors, WAV PCM bytes, and visual keyframes.
"""

import math
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PreprocessedMedia(BaseModel):
    """Normalized media payload produced by the media preprocessor service."""

    media_type: Literal["video", "audio", "image"]
    has_audio: bool
    has_visual: bool
    duration_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    audio_pcm_bytes: bytes | None = None
    audio_samples_16k: np.ndarray | None = None
    keyframes: list[Image.Image] = Field(default_factory=list)
    client_language: str | None = "auto"
    original_filename: str = ""
    file_size_bytes: int = Field(default=0, ge=0)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _validate_modality_contracts(self) -> "PreprocessedMedia":
        if not math.isfinite(self.duration_seconds):
            raise ValueError("duration_seconds must be finite")

        if self.media_type == "image":
            if not self.has_visual or self.has_audio:
                raise ValueError("media_type='image' requires has_visual=True and has_audio=False")
        elif self.media_type == "audio":
            if not self.has_audio or self.has_visual:
                raise ValueError("media_type='audio' requires has_audio=True and has_visual=False")
        elif self.media_type == "video" and not self.has_visual:
            raise ValueError("media_type='video' requires has_visual=True")

        if self.has_audio:
            if self.audio_samples_16k is None:
                raise ValueError("audio_samples_16k must not be None when has_audio is True")
            if not isinstance(self.audio_samples_16k, np.ndarray):
                raise ValueError("audio_samples_16k must be a numpy.ndarray")
            if self.audio_samples_16k.ndim != 1:
                raise ValueError("audio_samples_16k must be a 1-D waveform array")
            if self.audio_samples_16k.dtype != np.float32:
                raise ValueError("audio_samples_16k must have dtype float32")
            if self.audio_samples_16k.size == 0:
                raise ValueError("audio_samples_16k must contain at least one sample when has_audio is True")
            if not bool(np.all(np.isfinite(self.audio_samples_16k))):
                raise ValueError("audio_samples_16k must contain only finite sample values")
            if self.audio_pcm_bytes is not None and len(self.audio_pcm_bytes) == 0:
                raise ValueError("audio_pcm_bytes must not be empty bytes when provided")
        else:
            if self.audio_samples_16k is not None or self.audio_pcm_bytes is not None:
                raise ValueError("audio_samples_16k and audio_pcm_bytes must be None when has_audio is False")

        if self.has_visual:
            if len(self.keyframes) == 0:
                raise ValueError("keyframes must be non-empty when has_visual is True")
            for kf in self.keyframes:
                if not isinstance(kf, Image.Image):
                    raise ValueError("Every keyframe must be a PIL.Image.Image instance")
                if kf.mode != "RGB":
                    raise ValueError(f"Keyframe mode must be 'RGB', got '{kf.mode}'")
                if kf.size[0] <= 0 or kf.size[1] <= 0:
                    raise ValueError("Keyframe dimensions must be positive")
        else:
            if len(self.keyframes) > 0:
                raise ValueError("keyframes must be empty when has_visual is False")

        return self
